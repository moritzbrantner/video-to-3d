use super::*;
use crate::semantic_inventory::MaskEncoding;
use crate::{EvidenceOrigin, EvidenceRange, FrameInput, SurfaceEvidenceRegion};

pub(super) fn view(frame: usize) -> View {
    let x = (frame as f64 - 2.) * 0.2;
    View {
        frame,
        eye: V::new(x, 0., 0.),
        rotation: M::identity(),
        f: 100.,
        size: [96.; 2],
        bounds: [28. - 25. * x, 23., 68. - 25. * x, 73.],
    }
}

pub(super) fn rectangle(v: &View) -> SemanticObservation {
    let mut counts = vec![23 * 96 + v.bounds[0] as u64, 40];
    for _ in 1..50 {
        counts.extend([56, 40]);
    }
    counts.push(96 * 96 - counts.iter().sum::<u64>());
    SemanticObservation {
        id: format!("view-{}", v.frame),
        frame_index: v.frame,
        label: "unknown".into(),
        bbox: v.bounds,
        detection_confidence: 1.,
        mask_confidence: Some(1.),
        mask: Some(SemanticMask {
            encoding: MaskEncoding::RleRowMajor,
            width: 96,
            height: 96,
            counts,
        }),
    }
}

// Sixteen features on a 1.6 by 2 face at depth 4. A parallel patch
// behind and outside the footprint constrains its hidden extent.
fn reconstruct(
    scale: f64,
    held_color: u8,
    shift: f64,
    rear: bool,
    observed: bool,
) -> Result<(Fit, Surface), String> {
    reconstruct_face(scale, held_color, shift, rear, observed, rectangle)
}

pub(super) fn reconstruct_face(
    scale: f64,
    held_color: u8,
    shift: f64,
    rear: bool,
    observed: bool,
    observation: impl Fn(&View) -> SemanticObservation,
) -> Result<(Fit, Surface), String> {
    let mut views = (0..5).map(view).collect::<Vec<_>>();
    views[2].bounds[0] += shift;
    views[2].bounds[2] += shift;
    for v in &mut views {
        v.eye *= scale;
    }
    let obs = views.iter().map(observation).collect::<Vec<_>>();
    let map = obs.iter().map(|o| (o.frame_index, o)).collect();
    let mut points = vec![];
    for x in [-0.6, -0.2, 0.2, 0.6] {
        for y in [-0.75, -0.25, 0.25, 0.75] {
            points.push([scale * x, scale * y, 4. * scale]);
            if rear {
                points.push([scale * (1.9 + x), scale * y, 4.6 * scale]);
            }
        }
    }
    let regions = [SurfaceEvidenceRegion {
        origin: EvidenceOrigin::GeometricMultiView,
        reference_frame: Some(if observed { 0 } else { 2 }),
        source_frames: if observed { vec![1, 3, 4] } else { vec![7] },
        points: EvidenceRange::new(0, points.len()),
    }];
    let request = ReconstructionRequest {
        frames: (0..5)
            .map(|i| FrameInput {
                width: 96,
                height: 96,
                rgba: vec![if i == 2 { held_color } else { 37 }; 96 * 96 * 4],
            })
            .collect(),
        options: Default::default(),
    };
    carve(
        &views,
        &map,
        &points,
        &regions,
        &request,
        Default::default(),
    )
}

#[test]
fn plane_preserves_observed_face_and_recovers_supported_back_at_any_scale() {
    for scale in [1., 0.1] {
        let (fit, s) = reconstruct(scale, 255, 0., true, true).unwrap();
        assert_eq!(s.origin, EvidenceOrigin::RevalidatedCompletion);
        assert!(s.check > 0.98 && fit.score > 0.98);
        assert_eq!(s.plane.as_ref().unwrap().back_landmarks, 16);
        assert!(
            (fit.size / scale - V::new(1.6, 2., 0.6)).norm() < 0.025,
            "{fit:?}"
        );
        assert!((fit.center / scale - V::new(0., 0., 4.3)).norm() < 0.025);
        assert_eq!(s.faces.len(), 12);
        for triangle in s.faces {
            let [a, b, c] = triangle.map(|index| V::from(s.vertices[index as usize]));
            assert!((b - a).cross(&(c - a)).dot(&a) > 0.);
        }
        let atlas = s.atlas.unwrap();
        assert_eq!(atlas["uv"].as_array().unwrap().len(), 36);
        assert!(atlas["primary_frames"]
            .as_array()
            .unwrap()
            .iter()
            .all(|i| i != 2));
    }
}

#[test]
fn check_view_cannot_paint_or_supply_the_plane_and_can_veto_it() {
    let (_, a) = reconstruct(1., 255, 0., false, true).unwrap();
    let (_, b) = reconstruct(1., 0, 0., false, true).unwrap();
    assert_eq!(a.plane.as_ref().unwrap().back_landmarks, 0);
    assert!(a.atlas.is_some() && a.atlas == b.atlas);
    assert!(reconstruct(1., 255, 27., false, true).is_err());
    let (_, c) = reconstruct(1., 255, 0., false, false).unwrap();
    assert!(c.plane.is_none() && c.atlas.is_none());
}

#[test]
fn partial_ends_keep_original_check_and_interior_disagreements() {
    let mut views = (0..9).map(view).collect::<Vec<_>>();
    for i in [0, 1, 4, 8] {
        views[i].bounds[3] = 28.;
    }
    // A majority of fitting views must still describe the full object.
    assert_eq!(trim_partial_ends(&mut views), [0, 1, 8]);
    assert_eq!(views.remove(views.len() / 2).frame, 4);
    assert_eq!(
        views.iter().map(|v| v.frame).collect::<Vec<_>>(),
        [2, 3, 5, 6, 7]
    );
    views[1].bounds[3] = 28.;
    assert!(trim_partial_ends(&mut views).is_empty());
}

#[test]
fn repeated_camera_centers_cannot_confirm_a_solid() {
    let v = view(0);
    let observations = (0..5)
        .map(|i| (i, rectangle(&v)))
        .collect::<BTreeMap<_, _>>();
    let views = (0..5)
        .map(|frame| View { frame, ..v.clone() })
        .collect::<Vec<_>>();
    let map = observations.iter().map(|(&i, o)| (i, o)).collect();
    let points = [-0.5, 0., 0.5]
        .into_iter()
        .flat_map(|x| [[x, -0.5, 4.], [x, 0.5, 4.]])
        .collect::<Vec<_>>();
    let regions = [SurfaceEvidenceRegion {
        origin: EvidenceOrigin::GeometricMultiView,
        reference_frame: Some(0),
        source_frames: vec![1, 3, 4],
        points: EvidenceRange::new(0, points.len()),
    }];
    let request = ReconstructionRequest {
        frames: (0..5)
            .map(|_| FrameInput {
                width: 96,
                height: 96,
                rgba: vec![10; 96 * 96 * 4],
            })
            .collect(),
        options: Default::default(),
    };
    assert!(
        matches!(carve(&views,&map,&points,&regions,&request,Default::default()), Err(e) if e.contains("angular separation"))
    );
}

// Analytic ray intersections are independent of the triangle rasterizer.
pub(super) fn box_observation(v: &View, scale: f64) -> SemanticObservation {
    let mut obs = rectangle(&view(v.frame));
    let mut counts = vec![0];
    let mut previous = false;
    for y in 0..96 {
        for x in 0..96 {
            let mut near: f64 = 3.;
            let mut far: f64 = 4.;
            for (pixel, eye, extent) in [(x, v.eye.x / scale, 0.8), (y, v.eye.y / scale, 1.)] {
                let slope = (f64::from(pixel) + 0.5 - 48.) / 100.;
                let a = (-extent - eye) / slope;
                let b = (extent - eye) / slope;
                near = near.max(a.min(b));
                far = far.min(a.max(b));
            }
            if (near <= far) != previous {
                counts.push(0);
                previous = !previous;
            }
            *counts.last_mut().unwrap() += 1;
        }
    }
    let mask = obs.mask.as_mut().unwrap();
    mask.counts = counts;
    obs.bbox = mask.foreground_bounds().unwrap();
    obs
}

#[test]
fn clipped_views_constrain_box_depth_without_using_reserved_contour() {
    for scale in [1., 0.07] {
        let views: Vec<_> = [-1.6, -1.15, -0.5, 0., 0.5, 1.15, 1.6]
            .into_iter()
            .enumerate()
            .map(|(i, x)| View {
                eye: V::new(x * scale, 0., 0.),
                ..view(i)
            })
            .collect();
        let cams: Vec<_> = views
            .iter()
            .map(|v| mv::tests::camera(v.eye.x, v.frame))
            .collect();
        let mut obs: Vec<_> = views.iter().map(|v| box_observation(v, scale)).collect();
        assert_eq!(obs[0].bbox[2], 96.);
        let fitting: Vec<_> = views.iter().filter(|v| v.frame != 3).collect();
        let points: Vec<_> = [-0.6, 0., 0.6]
            .into_iter()
            .flat_map(|x| [-0.65, 0.65].map(|y| [x * scale, y * scale, 3. * scale]))
            .collect();
        let estimate = |obs: &[SemanticObservation]| {
            let checked: Vec<_> = obs.iter().zip(&cams).collect();
            let masks: Vec<_> = checked
                .iter()
                .map(|&(o, c)| mv::View::new(c, o).unwrap())
                .collect();
            contour::estimate(&fitting, &checked, &points, 2. * scale, &masks).unwrap()
        };
        let solid = estimate(&obs);
        assert!(
            (solid.center / scale - V::new(0., 0., 3.5)).norm() < 0.1,
            "{solid:?}"
        );
        assert!(
            (solid.size / scale - V::new(1.6, 2., 1.)).norm() < 0.15,
            "{solid:?}"
        );
        obs[3] = rectangle(&view(0));
        assert_eq!(solid.corners(), estimate(&obs).corners());
    }
}

#[test]
fn foreground_requires_another_track_with_repeated_observed_depth() {
    use crate::semantic_inventory::*;
    let cams = [mv::tests::camera(-0.02, 0), mv::tests::camera(0.02, 1)];
    let mut observations = Vec::new();
    let mut tracks = Vec::new();
    for (name, left) in [("main", 8.), ("part", 48.)] {
        let mut ids = Vec::new();
        for frame in 0..2 {
            let mut obs = rectangle(&View {
                bounds: [left, 23., left + 40., 73.],
                ..view(frame)
            });
            obs.id = format!("{name}-{frame}");
            ids.push(obs.id.clone());
            observations.push(obs);
        }
        tracks.push(SemanticTrack {
            id: name.into(),
            label: "unknown".into(),
            observations: ids,
            association_confidence: 1.,
        });
    }
    let inventory = SemanticInventoryArtifact {
        schema_version: 1,
        status: SegmentationStatus::Available,
        unavailable_reason: None,
        provider: SemanticProvider {
            id: "fixture".into(),
            revision: "1".into(),
            models: vec![],
            runtime: None,
        },
        frames: vec![],
        vocabulary: SemanticVocabulary {
            source: VocabularySource::Project,
            terms: vec!["unknown".into()],
        },
        observations,
        tracks,
        uncertainties: vec![],
        measurements: None,
        review: None,
    };
    let checked: Vec<_> = inventory.observations.iter().zip(&cams).collect();
    let vertices = planar::Solid::box_vertices(V::new(0., 0., 4.5), V::new(3.2, 2., 1.));
    let faces = planar::Solid::triangles();
    let check = |z, source_frames| {
        let points = [[0.4, 0., z], [0.6, 0.2, z], [0.6, -0.2, z]];
        let regions = [SurfaceEvidenceRegion {
            origin: EvidenceOrigin::GeometricMultiView,
            reference_frame: Some(0),
            source_frames,
            points: EvidenceRange::new(0, points.len()),
        }];
        occlusion::foreground(&inventory, &checked, &points, &regions, &vertices, &faces)
    };
    assert!(check(3., vec![2]).is_empty());
    assert!(check(5., vec![1]).is_empty());
    let hidden = check(3., vec![1]);
    assert_eq!(hidden.len(), 2);
    assert!(hidden[&0][48 * 96 + 56] && !hidden[&0][48 * 96 + 40]);
}

#[test]
fn contact_respects_footprint_and_leaves_suspended_objects_alone() {
    let (fit, s) = reconstruct(1., 0, 0., true, true).unwrap();
    let plane = s.plane.unwrap();
    let base = fit.center.z - fit.size.z * 0.5;
    let top = base + fit.size.z;
    let mut plate = fit.clone();
    plate.size = V::new(0.5, 0.5, 0.02);
    plate.center.z = top + 0.04;
    let aligned = floor_contact(&fit, &plane, base - 0.05, &[plate.clone()])
        .unwrap()
        .solid;
    assert!((aligned.center.z + aligned.size.z * 0.5 - top - 0.03).abs() < 1e-8);
    assert!((aligned.center.z - aligned.size.z * 0.5 - base + 0.05).abs() < 1e-8);
    plate.center.x += 1.;
    let outside = floor_contact(&fit, &plane, base - 0.05, &[plate])
        .unwrap()
        .solid;
    assert!((outside.center.z + outside.size.z * 0.5 - top).abs() < 1e-8);
    assert!(floor_contact(&fit, &plane, base - 1., &[]).is_none());
}

#[test]
fn weak_tail_needs_a_run_and_preserves_the_original_reserved_camera() {
    let mut views = (0..13).map(view).collect::<Vec<_>>();
    let weak = |i| {
        if [0, 4, 5, 6, 11, 12].contains(&i) {
            0.6
        } else {
            0.9
        }
    };
    assert_eq!(trim_weak_ends(&mut views, weak), [11, 12]);
    assert_eq!(views[views.len() / 2].frame, 6);
    assert_eq!(views[0].frame, 0);
    assert!(views.iter().any(|v| v.frame == 4));
    assert!(trim_weak_ends(&mut views, |_| 0.5).is_empty());
}

#[test]
fn horizontal_fit_needs_repeated_surface_evidence_and_respects_the_reserved_view() {
    let views = (0..9)
        .map(|i| {
            let mut v = view(i);
            v.eye = V::new((i as f64 - 4.) * 0.12, 0., 4.);
            v.rotation = M::from_diagonal(&V::new(1., -1., -1.));
            v.bounds = [28. - 25. * v.eye.x, 23., 68. - 25. * v.eye.x, 73.];
            v
        })
        .collect::<Vec<_>>();
    let points = (0..6)
        .flat_map(|x| (0..6).map(move |y| [(x as f64 - 2.5) * 0.25, (y as f64 - 2.5) * 0.3, 0.]))
        .collect::<Vec<_>>();
    let test = |observed: bool, shift: f64| {
        let mut images = views.iter().map(rectangle).collect::<Vec<_>>();
        let mut held = view(2);
        held.frame = 4;
        held.bounds[0] += shift;
        held.bounds[2] += shift;
        images[4] = rectangle(&held);
        let cameras = views.iter().map(View::camera).collect::<Vec<_>>();
        let checked = images.iter().zip(&cameras).collect::<Vec<_>>();
        let masks = checked
            .iter()
            .map(|&(o, c)| mv::View::new(c, o).unwrap())
            .collect::<Vec<_>>();
        let regions = [SurfaceEvidenceRegion {
            origin: EvidenceOrigin::GeometricMultiView,
            reference_frame: Some(0),
            source_frames: if observed {
                vec![1, 2, 3, 5, 6, 7, 8]
            } else {
                vec![4]
            },
            points: EvidenceRange::new(0, points.len()),
        }];
        span::fit(&views, &masks, &checked, &points, &regions)
    };
    let fitted = test(true, 0.).unwrap();
    assert!(fitted.plane.span.unwrap().raw_check > 0.9);
    assert!(test(false, 0.).is_none());
    assert!(test(true, 22.).is_none());
}
