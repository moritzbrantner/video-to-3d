//! Image-only camera and Z-depth proposals. They never enter sparse registration
//! or acquire geometric camera authority, even after successful reprojection.
use super::{export_grids, DepthGrids, Grid, Inventory, Source, SurfaceReport};
use crate::multi_view::RegisteredCamera;
use crate::reconstruction_stages::SparseReconstruction;
use crate::registered_sparse::RegisteredSparseInput;
use crate::scene_project::ContentHash;
use crate::SurfaceEvidenceRegion;
use crate::{ReconstructionProviderClass, ReconstructionProviderDescriptor, ReconstructionRequest};
use nalgebra::{Matrix3, Vector3};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LearnedDepth {
    version: u32,
    model: String,
    revision: String,
    stride: usize,
    views: Vec<Prediction>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Prediction {
    frame: usize,
    content_hash: ContentHash,
    width: u32,
    height: u32,
    focal_pixels: f64,
    // OpenCV camera-to-world transform, without the homogeneous bottom row.
    orientation: [f64; 9],
    center: [f64; 3],
    depth: Vec<f32>,
}

pub fn export_learned(
    request: &ReconstructionRequest,
    learned: LearnedDepth,
    registration: Option<RegisteredSparseInput>,
    inventory: Inventory<'_>,
) -> Result<(Vec<u8>, SurfaceReport), String> {
    crate::reconstruction::validate_request(request)?;
    let LearnedDepth {
        version,
        model,
        revision,
        stride,
        mut views,
    } = learned;
    if version != 1 || !(3..=36).contains(&views.len()) || revision.trim().is_empty() {
        return Err("unsupported learned depth version, view count or checkpoint".into());
    }
    let provider = ReconstructionProviderDescriptor::new(
        model,
        ReconstructionProviderClass::LearnedMultiView,
        Some(revision),
    )?;
    views.sort_by_key(|v| v.frame);
    let mut cameras = Vec::with_capacity(views.len());
    let mut focals = Vec::with_capacity(views.len());
    for view in &views {
        let frame = request
            .frames
            .get(view.frame)
            .ok_or("learned camera has no sampled frame")?;
        if (view.width, view.height) != (frame.width, frame.height)
            || view.content_hash != ContentHash::of_bytes(&frame.rgba)
        {
            return Err(format!(
                "learned depth does not match sampled frame {}",
                view.frame
            ));
        }
        let rotation = Matrix3::from_row_slice(&view.orientation).transpose();
        let extent = f64::from(frame.width.max(frame.height));
        if !view
            .orientation
            .iter()
            .chain(&view.center)
            .all(|x| x.is_finite())
            || (rotation * rotation.transpose() - Matrix3::identity()).norm() > 1e-4
            || (rotation.determinant() - 1.).abs() > 1e-4
            || !(0.1 * extent..=10. * extent).contains(&view.focal_pixels)
        {
            return Err(format!(
                "invalid learned pose or calibration for frame {}",
                view.frame
            ));
        }
        cameras.push(RegisteredCamera {
            frame_index: view.frame,
            rotation,
            translation: -rotation * Vector3::from(view.center),
        });
        focals.push(view.focal_pixels);
    }
    // A single fixed lens, as in the stereo pipeline. Median suppresses isolated
    // errors in self-calibration without consulting ground truth.
    focals.sort_by(f64::total_cmp);
    let mut focal = focals[focals.len() / 2];
    let mut anchored = false;
    if let Some(input) = registration {
        let (sparse, support) = input.sparse_with_support(request)?;
        if let Some(anchors) = find_anchors(&views, stride, &sparse, &support) {
            focal = f64::from(sparse.focal_length_pixels);
            for ((view, camera), (pose, scale)) in views.iter_mut().zip(&mut cameras).zip(anchors) {
                *camera = pose;
                for z in &mut view.depth {
                    *z *= scale;
                }
            }
            anchored = true;
        }
    }
    let maps = views
        .into_iter()
        .enumerate()
        .map(|(index, view)| {
            let mut neighbors: Vec<_> = (0..cameras.len()).filter(|&i| i != index).collect();
            neighbors.sort_by_key(|i| index.abs_diff(*i));
            Grid {
                frame: view.frame,
                sources: neighbors
                    .into_iter()
                    .take(4)
                    .map(|i| cameras[i].frame_index)
                    .collect(),
                depth: view.depth,
                photometric: None,
            }
        })
        .collect();
    export_grids(
        request,
        cameras,
        focal,
        DepthGrids {
            version,
            stride,
            reference_stride: None,
            maps,
        },
        inventory,
        Source::Learned { provider, anchored },
    )
}

/// Use only landmarks actually observed in each view and retained by sparse
/// reprojection checks. Do not mix the learned and registered coordinate systems.
fn find_anchors(
    views: &[Prediction],
    stride: usize,
    sparse: &SparseReconstruction,
    support: &[SurfaceEvidenceRegion],
) -> Option<Vec<(RegisteredCamera, f32)>> {
    if !(2..=64).contains(&stride) {
        return None;
    }
    let focal = f64::from(sparse.focal_length_pixels);
    views
        .iter()
        .map(|view| {
            let pose = sparse
                .dense_cameras
                .iter()
                .map(|c| c.registered())
                .find(|c| c.frame_index == view.frame)?;
            let cols = (view.width as usize).div_ceil(stride);
            let rows = (view.height as usize).div_ceil(stride);
            let mut ratios = Vec::new();
            for region in support {
                if region.reference_frame != Some(view.frame)
                    && !region.source_frames.contains(&view.frame)
                {
                    continue;
                }
                let point = sparse.dense_sparse_points[region.points.start];
                let q = pose.rotation * Vector3::from(point) + pose.translation;
                if q.z <= 0. {
                    continue;
                }
                let grid = |v: f64, size: u32| {
                    ((focal * v / q.z + f64::from(size) / 2. - 0.5) / stride as f64).round()
                };
                let x = grid(q.x, view.width);
                let y = grid(q.y, view.height);
                if !(0.0..cols as f64).contains(&x) || !(0.0..rows as f64).contains(&y) {
                    continue;
                }
                if let Some(&z) = view.depth.get(y as usize * cols + x as usize) {
                    if z > 0. {
                        ratios.push(q.z as f32 / z);
                    }
                }
            }
            robust_scale(&mut ratios).map(|scale| (pose, scale))
        })
        .collect()
}

fn robust_scale(ratios: &mut [f32]) -> Option<f32> {
    if ratios.len() < 12 {
        return None;
    }
    ratios.sort_by(f32::total_cmp);
    let median = ratios[ratios.len() / 2];
    let agreeing = ratios
        .iter()
        .filter(|&&r| (r - median).abs() <= 0.1 * median)
        .count();
    (median.is_finite() && median > 0. && agreeing * 2 > ratios.len()).then_some(median)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FrameInput;
    use serde_json::Value;

    #[test]
    fn scale_requires_local_consensus_and_resists_foreground_outliers() {
        assert_eq!(robust_scale(&mut [2.; 11]), None);
        let mut sample = [2.; 16];
        sample[..7].fill(5.);
        assert_eq!(robust_scale(&mut sample), Some(2.));
        let mut sample = [2.; 16];
        sample[..8].fill(5.);
        assert_eq!(robust_scale(&mut sample), None);
    }

    fn plane() -> (ReconstructionRequest, LearnedDepth) {
        let frames: Vec<_> = (0..3)
            .map(|_| FrameInput {
                width: 48,
                height: 36,
                rgba: vec![95; 48 * 36 * 4],
            })
            .collect();
        let views = frames
            .iter()
            .enumerate()
            .map(|(frame, image)| Prediction {
                frame,
                width: 48,
                height: 36,
                content_hash: ContentHash::of_bytes(&image.rgba),
                orientation: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
                center: [frame as f64 * 0.4, 0., 0.],
                focal_pixels: 40.,
                depth: vec![4.; 12 * 9],
            })
            .collect();
        (
            ReconstructionRequest {
                frames,
                options: Default::default(),
            },
            LearnedDepth {
                version: 1,
                model: "test/plane".into(),
                revision: "test-int8".into(),
                stride: 4,
                views,
            },
        )
    }

    #[test]
    fn use_registered_scale_only_when_every_view_has_independent_support() {
        use serde_json::json;
        for last_support in [8, 16] {
            let (request, mut input) = plane();
            // The plane is at Z=10 in the registered scene. Simulate different
            // model scale errors in each view, with varying support in the last view.
            input.views[1].depth.fill(6.);
            input.views[2].depth.fill(8.);
            let frames: Vec<_> = input
                .views
                .iter()
                .map(|v| {
                    json!({
                        "frame_index":v.frame, "content_hash":v.content_hash
                    })
                })
                .collect();
            let cameras: Vec<_> = input
                .views
                .iter()
                .map(|v| {
                    json!({
                        "frame_index":v.frame, "rotation":v.orientation,
                        "translation":[-(v.frame as f64),0.,0.]
                    })
                })
                .collect();
            let landmarks: Vec<_> = (0..16)
                .map(|i| {
                    let x = (i % 4) as f64 - 1.;
                    let y = (i / 4) as f64 - 1.;
                    let observations: Vec<_> = (0..if i < last_support { 3 } else { 2 })
                        .map(|frame| {
                            json!({
                                "frame_index":frame, "xy":[24.+4.*(x-frame as f64), 18.+4.*y]
                            })
                        })
                        .collect();
                    json!({"xyz":[x,y,10.],"rgb":[95,95,95],"observations":observations})
                })
                .collect();
            let registration = serde_json::from_value(json!({
                "schema_version":1,"provider":"colmap","version":"4.2.1",
                "width":48,"height":36,"focal_pixels":40., "frames":frames,
                "cameras":cameras,"landmarks":landmarks
            }))
            .unwrap();
            let (sparse, support) =
                RegisteredSparseInput::sparse_with_support(registration, &request).unwrap();
            let anchors = find_anchors(&input.views, input.stride, &sparse, &support);
            if last_support == 8 {
                assert!(anchors.is_none());
            } else {
                let anchors = anchors.unwrap();
                assert_eq!(anchors.len(), 3);
                for (v, (camera, scale)) in input.views.iter().zip(anchors) {
                    assert_eq!(camera.frame_index, v.frame);
                    assert_eq!(v.depth[0] * scale, 10.);
                }
            }
        }
    }

    #[test]
    fn reprojected_grid_keeps_learned_authority_on_mesh_cameras_and_textures() {
        let (request, input) = plane();
        let (bytes, report) = export_learned(&request, input, None, None).unwrap();
        assert!(report.textured_triangles > 0);
        assert!(report.preview.is_some());
        let length = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let document: Value = serde_json::from_slice(&bytes[20..20 + length]).unwrap();
        let meta = &document["asset"]["extras"]["video_to_3d"];
        assert_eq!(meta["provider"]["class"], "learned_multi_view");
        assert!(meta.get("camera_provider").is_none());
        assert_eq!(
            meta["calibration"]["source_image_size"],
            serde_json::json!([48, 36])
        );
        assert_eq!(meta["calibration"]["focal_pixels"], 40.);
        assert_eq!(report.diagnostics.meshing.reference_sites, 3 * 12 * 9);
        assert_eq!(document["nodes"][0]["name"], "learned-surface");
        assert_eq!(
            document["nodes"][0]["extras"]["video_to_3d"]["geometry_origin"],
            "learned_multi_view"
        );
        for camera in meta["accepted_camera_evidence"].as_array().unwrap() {
            assert_eq!(camera["authority"], "provider_estimated");
        }
        let material = &document["materials"][0]["extras"]["video_to_3d"];
        assert_eq!(
            material["provenance"],
            serde_json::json!(["learned_multi_view"])
        );
        assert_eq!(material["camera_authority"], "provider_estimated");
    }

    #[test]
    fn rejects_mismatched_pixels_reflections_and_repeated_or_stationary_cameras() {
        let (request, mut input) = plane();
        input.views[1].content_hash = ContentHash::of_bytes(b"other");
        assert!(export_learned(&request, input, None, None).is_err());
        let (_, mut input) = plane();
        input.views[1].orientation[0] = -1.;
        assert!(export_learned(&request, input, None, None).is_err());
        let (_, mut input) = plane();
        input.views[1].frame = 0;
        assert!(export_learned(&request, input, None, None).is_err());
        let (_, mut input) = plane();
        for v in &mut input.views {
            v.center = [0.; 3];
        }
        assert!(export_learned(&request, input, None, None).is_err());
    }

    #[test]
    fn learned_depth_needs_round_trip_and_image_agreement() {
        let (mut request, mut input) = plane();
        for v in &mut input.views {
            v.depth.fill(4. + 0.2 * v.frame as f32);
        }
        assert!(export_learned(&request, input, None, None).is_ok());
        let (_, mut input) = plane();
        for v in &mut input.views {
            v.depth.fill(4. + v.frame as f32);
        }
        assert!(export_learned(&request, input, None, None).is_err());
        let (_, mut input) = plane();
        for (frame, v) in request.frames.iter_mut().zip(&mut input.views) {
            frame.rgba.fill((v.frame * 100) as u8);
            v.content_hash = ContentHash::of_bytes(&frame.rgba);
        }
        assert!(export_learned(&request, input, None, None).is_err());
    }
}
