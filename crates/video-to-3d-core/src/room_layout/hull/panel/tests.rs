use super::*;
use crate::{EvidenceOrigin, EvidenceRange, SurfaceEvidenceRegion};

fn anchors(long: usize, end: f64) -> End {
    let points = (0..24)
        .map(|i| {
            let mut p = [0., 0., (i / 2) as f64 / 11.];
            p[long] = end;
            p[1 - long] = 0.05 * f64::from(i % 2);
            p
        })
        .collect();
    End::new(0, points).unwrap()
}

#[test]
fn opposite_edges_need_an_observed_face_crossing_the_space_between_them() {
    for long in [0, 1] {
        let a = anchors(long, -1.);
        let b = anchors(long, 1.);
        let interior = (0..24)
            .map(|i| {
                let mut p = [0., 0., (i % 4) as f64 / 4.];
                p[long] = (i / 4) as f64 * 0.2 - 0.5;
                p
            })
            .collect::<Vec<_>>();
        let mut region = SurfaceEvidenceRegion {
            origin: EvidenceOrigin::GeometricMultiView,
            reference_frame: Some(0),
            source_frames: vec![1, 2],
            points: EvidenceRange::new(0, interior.len()),
        };
        let (proposal, points) = connect(&a, &b, &interior, std::slice::from_ref(&region)).unwrap();
        assert_eq!(proposal.axis, 1 - long);
        assert_eq!(proposal.size[long], 2.);
        assert_eq!(points.len(), 18);
        assert!(connect(&a, &a, &interior, std::slice::from_ref(&region)).is_none());
        assert!(connect(&a, &b, &[interior[0]; 24], std::slice::from_ref(&region)).is_none());
        region.origin = EvidenceOrigin::RevalidatedCompletion;
        assert!(connect(&a, &b, &interior, &[region]).is_none());
    }
}
fn panel_check(shift: Option<usize>, check_color: u8) -> Option<(Fit, Surface)> {
    use crate::semantic_inventory::MaskEncoding;
    let points = (0..24)
        .map(|i| [(i / 4) as f64 * 0.2 - 0.5, 0., (i % 4) as f64 / 4.])
        .collect::<Vec<_>>();
    let regions = [SurfaceEvidenceRegion {
        origin: EvidenceOrigin::GeometricMultiView,
        reference_frame: Some(0),
        source_frames: vec![1, 2],
        points: EvidenceRange::new(0, points.len()),
    }];
    let proposal = connect(&anchors(0, -1.), &anchors(0, 1.), &points, &regions)?;
    let mut images = vec![];
    let mut frames = vec![];
    let mut views = vec![];
    for i in 0..12 {
        let eye = V::new((i as f64 - 5.5) * 0.24, -4., 0.5);
        let x = (48. - (1. + eye.x) * 20.).round() as u64 + if shift == Some(i) { 16 } else { 0 };
        let mut counts = vec![38 * 96 + x, 40];
        for _ in 1..20 {
            counts.extend([56, 40]);
        }
        counts.push(96 * 96 - counts.iter().sum::<u64>());
        let bounds = [x as f64, 38., x as f64 + 40., 58.];
        images.push(SemanticObservation {
            id: format!("mask-{i}"),
            label: "item".into(),
            frame_index: i,
            bbox: bounds,
            mask: Some(SemanticMask {
                width: 96,
                height: 96,
                counts,
                encoding: MaskEncoding::RleRowMajor,
            }),
            detection_confidence: 1.,
            mask_confidence: Some(1.),
        });
        views.push(View {
            eye,
            frame: i,
            rotation: M::new(1., 0., 0., 0., 0., -1., 0., 1., 0.),
            f: 80.,
            size: [96.; 2],
            bounds,
        });
        frames.push(crate::FrameInput {
            width: 96,
            height: 96,
            rgba: vec![if i == 3 || i == 9 { check_color } else { 57 }; 96 * 96 * 4],
        });
    }
    let spec = Model::unconstrained();
    let track = |id, start: usize| Track {
        id,
        label: "item",
        spec: &spec,
        masks: BTreeMap::new(),
        held: views[start + 3].clone(),
        views: (start..start + 6)
            .filter(|&i| i != start + 3)
            .map(|i| views[i].clone())
            .collect(),
        partial_frames: vec![],
        model: V::zeros(),
        free: Fit {
            center: V::zeros(),
            size: V::repeat(1.),
            scale: 1.,
            score: 0.,
            angle: 0,
        },
    };
    let request = ReconstructionRequest {
        frames,
        options: Default::default(),
    };
    let obs = images.iter().map(|o| (o.frame_index, o)).collect();
    check(
        &track("a", 0),
        &track("b", 6),
        &obs,
        proposal,
        &points,
        &regions,
        &request,
    )
}

#[test]
fn both_reserved_views_can_veto_the_panel_and_neither_paints_it() {
    let (_, surface) = panel_check(None, 255).unwrap();
    assert_eq!(surface.origin, EvidenceOrigin::RevalidatedCompletion);
    assert!(surface.check > 0.95);
    assert_eq!(surface.atlas, panel_check(None, 0).unwrap().1.atlas);
    assert!(panel_check(Some(3), 255).is_none());
    assert!(panel_check(Some(9), 255).is_none());
}

#[test]
fn thin_detail_needs_full_containment_and_no_measured_back() {
    let host = Solid {
        center: V::zeros(),
        size: V::new(0.08, 1.8, 1.),
        axis: 0,
        front_sign: 1.,
        support: 30,
        back_support: 0,
        contour: false,
    };
    let mut part = Fit {
        center: V::new(-0.03, 0., 0.),
        size: V::new(0.01, 0.2, 0.15),
        scale: 0.2,
        score: 0.85,
        angle: 0,
    };
    let mut plane = Plane {
        axis: 0,
        front_sign: -1.,
        landmarks: 8,
        back_landmarks: 0,
        contour: false,
        occluded_frames: vec![],
        floor_contact: false,
        surface_detail: false,
        panel: None,
        span: None,
    };
    let (adjusted, detail) = contact(host, &part, &plane).unwrap();
    let outside = adjusted.center.x - adjusted.size.x * 0.5;
    let inside = detail.solid.center.x + detail.solid.size.x * 0.5;
    assert!((outside - inside).abs() < 1e-10);
    plane.back_landmarks = 12;
    assert!(contact(host, &part, &plane).is_none());
    plane.back_landmarks = 0;
    part.center.z = 0.5;
    assert!(contact(host, &part, &plane).is_none());
}
