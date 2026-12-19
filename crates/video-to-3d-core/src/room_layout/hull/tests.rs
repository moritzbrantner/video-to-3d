use super::*;
use crate::semantic_inventory::MaskEncoding;
use crate::{EvidenceOrigin, EvidenceRange, FrameInput, SurfaceEvidenceRegion};

fn view(frame: usize) -> View {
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

fn rectangle(v: &View) -> SemanticObservation {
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
    let mut views = (0..5).map(view).collect::<Vec<_>>();
    views[2].bounds[0] += shift;
    views[2].bounds[2] += shift;
    for v in &mut views {
        v.eye *= scale;
    }
    let obs = views.iter().map(rectangle).collect::<Vec<_>>();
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
    carve(&views, &map, &points, &regions, &request, None)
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
        matches!(carve(&views,&map,&points,&regions,&request,None), Err(e) if e.contains("angular separation"))
    );
}
