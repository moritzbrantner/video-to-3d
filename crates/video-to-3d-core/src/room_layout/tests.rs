use super::*;
use crate::{multi_view::RegisteredCamera, FrameInput};

// Analytic silhouettes of a box. World Y is depth and image rows run down.
fn observation(frame: usize, eye: V, c: V, d: V) -> View {
    let mut bounds = [640., 480., 0., 0.];
    for i in 0..8 {
        let v = c - eye
            + V::from_fn(|k, _| {
                if i & (1 << k) == 0 {
                    d[k] / 2.
                } else {
                    -d[k] / 2.
                }
            });
        for (k, x) in [320. + 420. * v.x / v.y, 240. - 420. * v.z / v.y]
            .into_iter()
            .enumerate()
        {
            let px = x.clamp(0., [640., 480.][k]);
            bounds[k] = f64::min(bounds[k], px);
            bounds[k + 2] = f64::max(bounds[k + 2], px);
        }
    }
    View {
        frame,
        eye,
        bounds,
        f: 420.,
        size: [640., 480.],
        rotation: M::new(1., 0., 0., 0., 0., -1., 0., 1., 0.),
    }
}

fn fixture(label: &'static str, center: V, d: V) -> Track<'static> {
    let view = |i: usize, x: f64| observation(i, V::new(x, 0., 1.4), center, d);
    let views = vec![view(0, -1.2), view(1, -0.5), view(3, 0.3), view(4, 1.3)];
    let model = dimensions(label).unwrap();
    let free = fit::fit(&views, model, None, 0.15).unwrap();
    Track {
        id: "track-test",
        label,
        views,
        held: view(2, 0.),
        model,
        free,
    }
}

#[test]
fn fits_joint_scale_and_perpendicular_facades_with_a_clipped_view() {
    for (angle, model) in [
        (0, V::new(0.75, 0.055, 0.39)),
        (90, V::new(0.055, 0.75, 0.39)),
    ] {
        let center = V::new(-1., 3., 1.5);
        let t = fixture("microwave", center, model * 1.35);
        assert_eq!(t.free.angle, angle);
        assert!((t.free.center - center).norm() < 0.01);
        assert!((t.free.scale - 1.35).abs() < 0.01);
        assert!(t.free.score > 0.99);
        assert_eq!(t.views.last().unwrap().bounds[0], 0.);
    }
}

#[test]
fn rejects_zero_baseline_behind_camera_and_contradictory_check_view() {
    let mut t = fixture("oven", V::new(0., 3., 0.4575), dimensions("oven").unwrap());
    assert!(fit::fit(&vec![t.views[0].clone(); 4], t.model, None, 0.15).is_none());
    assert_eq!(t.held.iou(V::new(0., -3., 0.), t.model), 0.);
    let original = catalog::propose(&t, 1., 0.).unwrap();
    assert!(original.supported());
    let base = original.base;
    t.held.bounds = [0., 0., 50., 50.];
    let revised = catalog::propose(&t, 1., 0.).unwrap();
    assert_eq!(revised.base, base);
    assert!(!revised.supported());
}

#[test]
fn shared_seam_preserves_support_and_suppresses_duplicate_tracks() {
    let counter = |x| fixture("cabinet", V::new(x, 4., 0.4575), V::new(1., 0.05, 0.915));
    let a = counter(-0.56);
    let b = counter(0.56);
    let unit = |t| catalog::cabinet(t, 0., &[(0, 4.66)]).unwrap();
    let mut units = [unit(&a), unit(&b)];
    assert!(units[0].overlaps(&unit(&a)));
    assert!(!units[0].overlaps(&units[1]));
    catalog::reconcile(&mut units);
    let gap = units[1].bounds().0.x - units[0].bounds().1.x;
    assert!((gap - 0.004).abs() < 1e-5, "{gap}");
    assert!(units.iter().all(catalog::Candidate::supported));
}

fn camera(frame_index: usize) -> RegisteredCamera {
    RegisteredCamera {
        frame_index,
        rotation: M::identity(),
        translation: V::new(-(frame_index as f64), 0., 0.),
    }
}

#[test]
fn alignment_uses_every_registered_pose_and_fails_on_stale_appearance() {
    let cameras = [camera(0), camera(1), camera(2)];
    let mut poses: Vec<_> = (0..3)
        .map(|frame| AppearanceCamera {
            frame,
            eye: [10. + 2. * frame as f64, 1., 0.],
            rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        })
        .collect();
    poses.reverse();
    let basis = gauge(&poses, &cameras).unwrap();
    assert_eq!(basis.baseline, 2.);
    assert_eq!(basis.origin, V::new(10., 1., 0.));
    poses[0].eye[1] += 0.01;
    assert!(gauge(&poses, &cameras).is_err());
    poses[0].frame = 1;
    assert!(gauge(&poses, &cameras).is_err());
}

#[test]
fn axes_need_contrast_and_return_a_right_handed_basis() {
    let mut frames: Vec<_> = (0..3)
        .map(|_| FrameInput {
            width: 128,
            height: 128,
            rgba: vec![0; 128 * 128 * 4],
        })
        .collect();
    let cams = [camera(0), camera(1), camera(2)];
    assert!(axes::estimate(&cams, &frames, 100.).is_err());
    for image in &mut frames {
        for y in 0..128 {
            for x in 0..128 {
                let i = 4 * (y * 128 + x);
                image.rgba[i..i + 3].fill(if (x / 32 + y / 32) % 2 == 0 { 255 } else { 0 });
            }
        }
    }
    let r = axes::estimate(&cams, &frames, 100.).unwrap();
    assert!((r.determinant() - 1.).abs() < 1e-8);
    assert!((r * V::x() - V::x()).norm() < 0.05);
    assert!((r * (-V::y()) - V::z()).norm() < 0.05);
}
