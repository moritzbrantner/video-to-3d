use super::*;

fn cameras() -> Vec<View> {
    (0..12)
        .map(|i| {
            let angle = (i as f64 - 5.5) * 0.20;
            let rotation = Rotation3::from_euler_angles(-0.2, angle, 0.);
            View {
                frame: i,
                eye: rotation.inverse() * V::new(0., 0., -3.),
                rotation: rotation.into_inner(),
                f: 400.,
                size: [640., 480.],
                bounds: [100., 100., 540., 380.],
            }
        })
        .collect()
}

fn projected<'a>(view: &'a View, vertices: &[[f64; 3]], pose: &Shape) -> Outline<'a> {
    let limits = directions().map(|d| {
        vertices
            .iter()
            .map(|&v| {
                let p = pose.center + pose.rotation * pose.size.component_mul(&V::from(v));
                let (pixel, _) = crate::object_identity::project(&view.camera(), p.into()).unwrap();
                d.dot(&(Vector2::from(pixel) - Vector2::from(view.size) * 0.5))
            })
            .fold(f64::NEG_INFINITY, f64::max)
    });
    Outline { view, limits }
}

#[test]
fn tilted_objects_keep_their_own_profile_and_disjoint_views_must_agree() {
    let views = cameras();
    let vertices = Solid::box_vertices(V::zeros(), V::repeat(1.));
    let mut tapered = vertices.clone();
    for p in &mut tapered {
        if p[2] > 0. {
            p[0] *= 0.5;
            p[1] *= 0.65;
        }
    }
    let initial = Fit {
        center: V::zeros(),
        size: V::new(1.1, 0.65, 0.8),
        scale: 1.1,
        score: 0.,
        angle: 0,
    };
    for surface in [vertices, tapered] {
        let target = Shape {
            center: V::new(0.01, -0.01, 0.02),
            size: V::new(1.08, 0.68, 0.76),
            rotation: Rotation3::from_euler_angles(0.06, 0.02, -0.015),
        };
        let mut rows = views
            .iter()
            .map(|v| projected(v, &surface, &target))
            .collect::<Vec<_>>();
        let recovered = consensus(&rows, &surface, &initial).unwrap();
        assert!(target.rotation.angle_to(&recovered.rotation) < 1e-4);
        assert!((target.center - recovered.center).norm() < 1e-4);
        assert!((target.size - recovered.size).norm() < 1e-4);
        assert!(consensus(&rows[..5], &surface, &initial).is_none());
        let opposite = Shape {
            rotation: target.rotation.inverse(),
            ..target
        };
        for r in rows.iter_mut().step_by(2) {
            *r = projected(r.view, &surface, &opposite);
        }
        assert!(consensus(&rows, &surface, &initial).is_none());
    }
}

#[test]
fn raster_support_ignores_clipped_views_and_uses_pixel_centers() {
    let mut view = super::super::tests::view(2);
    let obs = super::super::tests::rectangle(&view);
    let mask = obs.mask.as_ref().unwrap();
    let row = outline(&view, mask).unwrap();
    assert_eq!(row.limits[0], 19.5);
    assert!((row.limits[COUNT / 4] - 24.5).abs() < 1e-9);
    view.bounds[0] = 0.;
    assert!(outline(&view, mask).is_none());
}
