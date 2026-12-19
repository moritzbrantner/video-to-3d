//! Open, depth-supported cutouts. A reference mask supplies the boundary,
//! never a back surface. Other registered silhouettes test the placement.
use super::{camera_center, raster_iou, ray_at, View};
use crate::object_identity::{front_points, FrameCamera, SceneObject};
use crate::semantic_inventory::SemanticObservation;
use crate::{
    EvidenceOrigin, EvidenceRange, EvidenceScale, FrameInput, MeshTriangle, Point3,
    ReconstructionEvidenceView, ReconstructionProviderClass, ReconstructionProviderDescriptor,
    ReconstructionRequest, SurfaceEvidenceRegion,
};
use serde::Serialize;
use std::collections::{BTreeMap, VecDeque};

const MIN_ANCHORS: usize = 6;
const MAX_CELLS: usize = 32768;
const MIN_IOU: f64 = 0.4;

#[derive(Serialize)]
pub struct Outline {
    pub object: String,
    pub label: String,
    pub observations: Vec<String>,
    pub camera: FrameCamera,
    pub bbox: [f64; 4],
    pub depth: f64,
    pub mask_pixels: usize,
    pub anchors: usize,
    pub coverage: f64,
    pub checks: Vec<(usize, f64)>,
    pub triangles: usize,
    pub edges: usize,
    pub reason: String,
}

pub(crate) struct Patch {
    pub points: Vec<Point3>,
    pub faces: Vec<MeshTriangle>,
    pub boundary: Vec<[u32; 2]>,
}

impl Patch {
    fn evidence(&self) -> Result<ReconstructionEvidenceView<'_>, String> {
        ReconstructionEvidenceView::new(
            provider(),
            EvidenceScale::ProviderLocal,
            vec![],
            vec![SurfaceEvidenceRegion {
                origin: EvidenceOrigin::GenerativeCompletion,
                reference_frame: None,
                source_frames: vec![],
                points: EvidenceRange::new(0, self.points.len()),
            }],
            &self.points,
            &self.faces,
        )
    }
}

pub(crate) fn provider() -> ReconstructionProviderDescriptor {
    ReconstructionProviderDescriptor::new(
        "mask-depth-outline",
        ReconstructionProviderClass::GenerativeCompletion,
        Some("1".into()),
    )
    .expect("static provider")
}

type Observation<'a> = (&'a SemanticObservation, &'a FrameCamera);

pub(crate) fn extract(
    object: &SceneObject,
    views: &[Observation<'_>],
    points: &[[f64; 3]],
    request: &ReconstructionRequest,
) -> (Outline, Option<Patch>) {
    let area = |o: &SemanticObservation| {
        o.mask.as_ref().map_or(0, |m| {
            m.counts.iter().skip(1).step_by(2).sum::<u64>() as usize
        })
    };
    let &(obs, cam) = views
        .iter()
        .max_by_key(|(o, c)| (area(o), std::cmp::Reverse(c.frame_index)))
        .expect("at least two registered masks");
    let mut report = Outline {
        object: object.id.clone(),
        label: object.label.clone(),
        observations: views.iter().map(|(o, _)| o.id.clone()).collect(),
        camera: *cam,
        bbox: obs.bbox,
        depth: 0.,
        mask_pixels: area(obs),
        anchors: 0,
        coverage: 0.,
        checks: vec![],
        triangles: 0,
        edges: 0,
        reason: String::new(),
    };
    let result = build(&mut report, obs, views, points, request);
    match result {
        Ok(patch) => {
            report.triangles = patch.faces.len();
            report.edges = patch.boundary.len();
            report.reason = "Inferred open surface. Check the label and placement.".into();
            (report, Some(patch))
        }
        Err(reason) => {
            report.reason = reason;
            (report, None)
        }
    }
}

fn build(
    report: &mut Outline,
    obs: &SemanticObservation,
    views: &[Observation<'_>],
    points: &[[f64; 3]],
    request: &ReconstructionRequest,
) -> Result<Patch, String> {
    let cam = &report.camera;
    let reference = View::new(cam, obs).ok_or("Missing source mask.")?;
    let image = request
        .frames
        .get(cam.frame_index)
        .ok_or("Missing source pixels.")?;
    let mut depth = vec![f64::INFINITY; reference.mask.len()];
    let mut samples = front_points(obs, cam, points);
    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    report.depth = samples
        .get(samples.len() / 2)
        .ok_or("No foreground depth near this mask.")?
        .0;
    for (z, p) in samples {
        if let Some(i) = reference.pixel(p) {
            depth[i] = depth[i].min(z);
        }
    }
    report.anchors = depth.iter().filter(|z| z.is_finite()).count();
    if report.anchors < MIN_ANCHORS {
        return Err("Too few distinct foreground depth samples.".into());
    }
    let [x0, y0, x1, y1] = obs.bbox;
    let radius = (((x1 - x0).max(y1 - y0) * 0.15).ceil() as usize).clamp(4, 32);
    spread(&mut depth, reference.width, &reference.mask, radius);
    report.coverage =
        depth.iter().filter(|z| z.is_finite()).count() as f64 / report.mask_pixels.max(1) as f64;
    if report.coverage < 0.5 {
        return Err("Less than half the mask is near reliable depth.".into());
    }
    let stride = ((report.mask_pixels as f64 / MAX_CELLS as f64).sqrt().ceil() as usize).max(1);
    let (patch, covered) = mesh(cam, image, &depth, stride);
    report.coverage = covered as f64 / report.mask_pixels.max(1) as f64;
    if report.coverage < 0.5 {
        return Err("Too little connected foreground after downsampling.".into());
    }
    if patch.faces.is_empty() {
        return Err("No connected foreground surface.".into());
    }
    let evidence = patch.evidence()?;
    for &(other, camera) in views {
        if camera.frame_index == cam.frame_index
            || (camera_center(cam) - camera_center(camera)).norm() <= report.depth * 1e-5
            || report.checks.iter().any(|(i, _)| *i == camera.frame_index)
        {
            continue;
        }
        let Some(view) = View::new(camera, other) else {
            continue;
        };
        let iou = raster_iou(
            &view,
            evidence
                .points
                .iter()
                .map(|p| [p.x, p.y, p.z].map(f64::from)),
            evidence
                .triangles
                .iter()
                .map(|t| [t.a, t.b, t.c].map(|i| i as u32)),
        );
        report.checks.push((camera.frame_index, iou));
    }
    if report
        .checks
        .iter()
        .filter(|(_, iou)| *iou >= MIN_IOU)
        .count()
        * 2
        <= report.checks.len()
    {
        return Err("Projected outline missed too many other masks.".into());
    }
    Ok(patch)
}

// Multi-source geodesic propagation cannot jump a hole or reach an
// unanchored island. Each breadth layer averages the previous layer only.
fn spread(depth: &mut [f64], w: usize, mask: &[bool], radius: usize) {
    let mut queue = VecDeque::new();
    let mut distance = vec![usize::MAX; depth.len()];
    for (i, z) in depth.iter_mut().enumerate() {
        if !mask[i] {
            *z = f64::INFINITY;
        } else if z.is_finite() {
            distance[i] = 0;
            queue.push_back(i);
        }
    }
    let mut counts = vec![0u8; depth.len()];
    while let Some(i) = queue.pop_front() {
        let next = distance[i] + 1;
        if next > radius {
            break;
        }
        let left = if i.is_multiple_of(w) { i } else { i - 1 };
        let right = if (i + 1).is_multiple_of(w) { i } else { i + 1 };
        for j in [i.wrapping_sub(w), i + w, left, right] {
            if j >= depth.len() || !mask[j] || distance[j] < next {
                continue;
            }
            if distance[j] > next {
                distance[j] = next;
                depth[j] = 0.;
                queue.push_back(j);
            }
            counts[j] += 1;
            depth[j] += (depth[i] - depth[j]) / f64::from(counts[j]);
        }
    }
}

fn mesh(cam: &FrameCamera, image: &FrameInput, depth: &[f64], stride: usize) -> (Patch, usize) {
    let mut covered = 0;
    let (w, h) = (image.width as usize, image.height as usize);
    let eye = camera_center(cam);
    let mut patch = Patch {
        points: vec![],
        faces: vec![],
        boundary: vec![],
    };
    let mut corners = BTreeMap::new();
    let mut border = BTreeMap::new();
    for y in (0..h).step_by(stride) {
        for x in (0..w).step_by(stride) {
            let right = (x + stride).min(w);
            let bottom = (y + stride).min(h);
            // Never span a missing pixel, including a narrow gap between legs.
            if (y..bottom).any(|row| {
                depth[row * w + x..row * w + right]
                    .iter()
                    .any(|z| !z.is_finite())
            }) {
                continue;
            }
            covered += (right - x) * (bottom - y);
            let [a, b, c, d] = [(x, y), (x, bottom), (right, bottom), (right, y)].map(|(u, v)| {
                *corners.entry((u, v)).or_insert_with(|| {
                    let mut sum = [0.; 4];
                    let mut n = 0.;
                    for row in v.saturating_sub(1)..=(v.min(h - 1)) {
                        for col in u.saturating_sub(1)..=(u.min(w - 1)) {
                            let i = row * w + col;
                            if !depth[i].is_finite() {
                                continue;
                            }
                            sum[0] += depth[i];
                            for k in 0..3 {
                                sum[k + 1] += f64::from(image.rgba[i * 4 + k]);
                            }
                            n += 1.;
                        }
                    }
                    let p = eye + ray_at(cam, [u as f64, v as f64]) * (sum[0] / n);
                    let [r, g, b] = [1, 2, 3].map(|k| (sum[k] / n).round() as u8);
                    let index = patch.points.len();
                    patch.points.push(Point3 {
                        x: p.x as f32,
                        y: p.y as f32,
                        z: p.z as f32,
                        r,
                        g,
                        b,
                        confidence: 0.,
                    });
                    index
                })
            });
            for [i, j] in [[a, b], [b, c], [c, d], [d, a]] {
                if border.remove(&(j, i)).is_none() {
                    border.insert((i, j), ());
                }
            }
            for [a, b, c] in [[a, b, c], [a, c, d]] {
                patch.faces.push(MeshTriangle {
                    a,
                    b,
                    c,
                    confidence: 0.,
                });
            }
        }
    }
    patch.boundary = border
        .into_keys()
        .map(|(i, j)| [i as u32, j as u32])
        .collect();
    soften_pixel_steps(&mut patch, stride);
    (patch, covered)
}

// Filter boundary vertices only, using the same indices for lines and faces.
// Limit motion to a fraction of one source pixel even on coarse grids.
// At a diagonal contact multiple loops share a vertex. Leave it fixed.
fn soften_pixel_steps(patch: &mut Patch, stride: usize) {
    let mut neighbors = BTreeMap::<usize, Vec<usize>>::new();
    for &[a, b] in &patch.boundary {
        neighbors.entry(a as usize).or_default().push(b as usize);
        neighbors.entry(b as usize).or_default().push(a as usize);
    }
    let weight = 0.25 / stride as f32;
    let changes: Vec<_> = neighbors
        .into_iter()
        .filter_map(|(i, adj)| {
            let &[a, b] = adj.as_slice() else { return None };
            let [left, mut center, right] = [a, i, b].map(|k| patch.points[k]);
            let smooth = |l: f32, c: f32, r: f32| c + weight * ((l - c) + (r - c));
            center.x = smooth(left.x, center.x, right.x);
            center.y = smooth(left.y, center.y, right.y);
            center.z = smooth(left.z, center.z, right.z);
            Some((i, center))
        })
        .collect();
    for (i, p) in changes {
        patch.points[i] = p;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn follows_mask_paths_without_wrapping_rows_or_reaching_distant_islands() {
        let mut depth = [f64::INFINITY; 10];
        depth[1] = 2.;
        depth[7] = 3.;
        spread(
            &mut depth,
            2,
            &[
                false, true, true, false, true, false, false, true, true, true,
            ],
            2,
        );
        assert!(depth[2].is_infinite());
        assert_eq!(depth[8], 3.);
        let mut strip = [2., f64::INFINITY, 4., f64::INFINITY, f64::INFINITY];
        spread(&mut strip, 5, &[true; 5], 1);
        assert_eq!(strip, [2., 3., 4., 4., f64::INFINITY]);
    }

    #[test]
    fn preserves_inner_and_outer_edges_without_sampling_background() {
        let cam = FrameCamera {
            frame_index: 0,
            rotation: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
            translation: [0.; 3],
            focal_pixels: 3.,
            principal_point: [1.5, 1.5],
        };
        let mut image = FrameInput {
            width: 3,
            height: 3,
            rgba: vec![30; 36],
        };
        image.rgba[16..20].fill(255);
        let mut depth = [2.; 9];
        depth[4] = f64::INFINITY;
        depth[8] = 2.1;
        let (patch, covered) = mesh(&cam, &image, &depth, 1);
        assert_eq!(
            (covered, patch.faces.len(), patch.boundary.len()),
            (8, 16, 16)
        );
        assert!(patch
            .points
            .iter()
            .all(|p| p.r == 30 && p.g == 30 && p.b == 30));
        assert!(patch.points.iter().any(|p| p.z > 2.05));
        let p = patch.points[0];
        let (pixel, _) =
            crate::object_identity::project(&cam, [p.x, p.y, p.z].map(f64::from)).unwrap();
        assert!(pixel.iter().all(|v| (v - 0.25).abs() < 1e-5));
        assert_eq!(mesh(&cam, &image, &depth, 2).1, 5);
    }
}
