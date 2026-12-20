use super::*;
use crate::{multi_view_objects::tests::sphere_mask, object_identity::FrameCamera};

const W: usize = 144;
const H: usize = 112;
const F: f64 = 160.;

// Render two differently textured layers analytically at their actual ray
// intersections. The base mesh is deliberately displaced by 0.05.
fn fixture(gap: f64, vertical: bool, corrupt_check: bool, blank: bool) -> Value {
    let eyes =
        [-0.7, -0.36, -0.08, 0.27, 0.58].map(|x| if vertical { V::y() * x } else { V::x() * x });
    let cameras = eyes
        .iter()
        .enumerate()
        .map(|(i, eye)| FrameCamera {
            frame_index: i,
            rotation: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
            translation: (-eye).into(),
            principal_point: [W as f64 / 2., H as f64 / 2.],
            focal_pixels: F,
        })
        .collect::<Vec<_>>();
    let mut obs = sphere_mask(&cameras[2], 0);
    obs.bbox = [0., 0., W as f64, H as f64];
    obs.mask = None;
    let parent = ObservationIndex::new(&obs);
    let mut pixels = vec![];
    let mut masks = vec![];
    for (i, c) in cameras.iter().enumerate() {
        let mut rgba = vec![];
        let mut mask = vec![];
        let depth = if i == 2 && corrupt_check {
            3.
        } else {
            3. - gap
        };
        for y in 0..H {
            for x in 0..W {
                let ray = mv::ray_at(c, [x as f64 + 0.5, y as f64 + 0.5]);
                let p = eyes[i] + ray * depth;
                let inside = if vertical {
                    p.x * p.x + 1.6 * p.y * p.y < 0.042
                } else {
                    p.x.abs() < 0.25 && p.y.abs() < 0.15 && (p.x < 0. || p.y < 0.04)
                };
                let v = if inside { p } else { eyes[i] + ray * 3. };
                let l = if blank {
                    128.
                } else {
                    if inside {
                        169.
                    } else {
                        81.
                    }
                };
                let contrast = if blank {
                    0.
                } else {
                    26. * (v.x * 47. + v.y * 13.).sin() + 31. * (v.y * 39. - v.x * 7.).cos()
                };
                let b = (l + contrast) as u8;
                rgba.extend([b, b, b, 255]);
                mask.push(inside);
            }
        }
        pixels.push(rgba);
        masks.push(mask);
    }
    let frames = pixels
        .iter()
        .enumerate()
        .map(|(i, p)| (i, W, H, &p[..]))
        .collect::<Vec<_>>();
    let images = cameras
        .into_iter()
        .enumerate()
        .map(|(i, c)| {
            let center = [
                W as f64 / 2. - eyes[i].x * F / (3. - gap),
                H as f64 / 2. - eyes[i].y * F / (3. - gap),
            ];
            sweep::Image {
                camera: c,
                eye: eyes[i],
                frame: &frames[i],
                parent: &parent,
                mask: &masks[i],
                bounds: [
                    center[0] - 18.,
                    center[1] - 14.,
                    center[0] + 18.,
                    center[1] + 14.,
                ],
            }
        })
        .collect::<Vec<_>>();
    sweep::measure(
        &images,
        Plane {
            origin: V::z() * 2.95,
            n: -V::z(),
        },
        V::z() * 2.9,
        0.36,
        2,
    )
    .report
}

#[test]
fn patch_motion_distinguishes_relief_from_print_and_holds_out_check_pixels() {
    for vertical in [false, true] {
        let raised = fixture(0.25, vertical, false, false);
        let flat = fixture(0., vertical, false, false);
        let altered = fixture(0.25, vertical, true, false);
        for (report, gap) in [(&raised, 0.25), (&flat, 0.)] {
            let measured = report["offset"].as_f64().unwrap() - report["base"].as_f64().unwrap();
            assert!((measured - gap).abs() < 0.025, "{report}");
        }
        assert_eq!(raised["status"], "raised", "{raised}");
        assert_eq!(flat["status"], "shared depth", "{flat}");
        assert_ne!(altered["status"], "raised", "{altered}");
        assert_eq!(raised["offset"], altered["offset"]);
        assert_eq!(raised["base"], altered["base"]);
        assert_ne!(raised["check"], altered["check"]);
    }
}

#[test]
fn no_depth_from_blank_pixels() {
    assert_eq!(
        fixture(0.25, false, false, true)["status"],
        "weak texture match"
    );
}

#[test]
fn depth_interval_recuts_silhouettes_and_keeps_original_on_failed_validation() {
    use crate::multi_view_objects::tests::camera;
    let cameras = [-0.8, -0.4, 0., 0.4, 0.8].map(|x| camera(x, ((x + 0.8) * 10.).round() as usize));
    let obs = cameras
        .iter()
        .map(|cam| sphere_mask(cam, 0))
        .collect::<Vec<_>>();
    let masks = cameras
        .iter()
        .zip(&obs)
        .map(|(cam, obs)| mv::View::new(cam, obs).unwrap())
        .collect::<Vec<_>>();
    let mut result = mv::HullOutcome::default();
    mv::reconstruct_one(
        &masks,
        &[],
        false,
        &mut result,
        &[],
        mv::Carving::Intersection { clip: None },
    )
    .unwrap();
    let mut mesh = result.mesh.unwrap();
    let plane = Plane {
        origin: V::z() * 3.2,
        n: -V::z(),
    };
    let report = refine(
        plane,
        sweep::Band {
            heights: [0.4, 0.],
            tolerance: 0.,
        },
        &masks,
        &[],
        &mut mesh,
    );
    assert_eq!(report["accepted"], true, "{report}");
    assert!(mesh.vertices.iter().all(|p| (2.78..3.22).contains(&p[2])));
    assert!(
        report["proposed_extent"].as_f64().unwrap() < report["previous_extent"].as_f64().unwrap()
    );
    assert_eq!(mesh.validation.verdict, PlacementVerdict::Accepted);
    let before = mesh.vertices.clone();
    let rejected = refine(
        plane,
        sweep::Band {
            heights: [2., 1.9],
            tolerance: 0.,
        },
        &masks,
        &[],
        &mut mesh,
    );
    assert_eq!(rejected["accepted"], false);
    assert_eq!(before, mesh.vertices);
}

#[test]
fn narrow_arc_limits_the_unseen_extent_for_different_surface_orientations() {
    use crate::multi_view_objects::tests::camera;
    let cameras = [-0.5, -0.25, 0., 0.25, 0.5]
        .into_iter()
        .enumerate()
        .map(|(i, x)| camera(x, i))
        .collect::<Vec<_>>();
    let observations = cameras
        .iter()
        .map(|c| sphere_mask(c, 0))
        .collect::<Vec<_>>();
    let masks = cameras
        .iter()
        .zip(&observations)
        .map(|(c, m)| mv::View::new(c, m).unwrap())
        .collect::<Vec<_>>();
    let center = V::z() * 3.;
    assert!(mv::Taper::oblique(&masks, center, -V::z()).is_none());
    for direction in [V::x(), V::y()] {
        let n = (direction * 2. - V::z()).normalize();
        let mut outcome = mv::HullOutcome::default();
        mv::reconstruct_one(
            &masks,
            &[],
            false,
            &mut outcome,
            &[],
            mv::Carving::Intersection { clip: None },
        )
        .unwrap();
        let extent = |mesh: &mv::HullMesh| {
            mesh.vertices
                .iter()
                .map(|p| (p[2] - 3.).abs())
                .fold(0., f64::max)
        };
        let before = extent(outcome.mesh.as_ref().unwrap());
        let taper = mv::Taper::oblique(&masks, center, n).unwrap();
        let clip = mv::DepthInterval {
            normal: n,
            min: n.dot(&center) - 0.45,
            max: n.dot(&center) + 0.45,
            taper: Some(taper),
        };
        let mut trial = mv::HullOutcome::default();
        mv::reconstruct_one(
            &masks,
            &[],
            false,
            &mut trial,
            &[],
            mv::Carving::Intersection { clip: Some(clip) },
        )
        .unwrap();
        let mesh = trial.mesh.unwrap();
        assert!(extent(&mesh) < before);
        assert!(trial.holdout_mask_iou.unwrap() > 0.85);
        assert!(single_surface(&mesh.triangles, mesh.vertices.len()));
    }
}

#[test]
fn attachment_requires_one_closed_surface() {
    let tetra = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
    assert!(single_surface(&tetra, 4));
    assert!(!single_surface(&tetra[..3], 4));
    for shared in 0..=2 {
        let mut two = tetra.to_vec();
        two.extend(tetra.map(|f| f.map(|i| if i < shared { i } else { i + 4 - shared })));
        assert!(!single_surface(&two, 8 - shared as usize));
    }
}
