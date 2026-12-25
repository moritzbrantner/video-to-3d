//! Correct systematic erosion from intersecting many masks. Directional
//! extrema propose a fit, but the complete masks including gaps can veto it.
use super::*;
use crate::{object_identity::FrameCamera, placement_validation::PlacedMesh};
use correspondence::Sample;

pub(super) fn adjust(
    samples: &[&Sample],
    cameras: &[FrameCamera],
    masks: &[mv::View<'_>],
    bounds: (V, V),
    mesh: &mut mv::HullMesh,
) -> Value {
    let held = masks.len() / 2;
    let fitting = samples
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != held)
        .map(|(_, s)| (s.view, s.obs));
    let pose = match hull::tangents::similarity::estimate(fitting, &mesh.vertices) {
        Ok(p) => p,
        Err(reason) => return json!({"accepted":false,"reason":reason}),
    };
    // Outer tangents ignore concavities. Choose a step using the complete
    // fitting masks before looking at the reserved view.
    let before = scores(masks, mesh);
    let mut best = before[0];
    let mut fraction = 0.;
    let mut vertices = Vec::with_capacity(mesh.vertices.len());
    let place = |amount: f64, vertices: &mut Vec<[f64; 3]>| {
        vertices.clear();
        vertices.extend(mesh.vertices.iter().map(|&p| {
            let p = V::from(p);
            <[f64; 3]>::from(p + (pose.shift + (p - pose.center) * (pose.scale - 1.)) * amount)
        }));
    };
    for step in 1..=4 {
        let amount = step as f64 / 4.;
        place(amount, &mut vertices);
        if !within_parent(&vertices, bounds, None) {
            continue;
        }
        let score = hull::training_iou(masks, &vertices, &mesh.triangles);
        if score > best {
            best = score;
            fraction = amount;
        }
    }
    if fraction == 0. || best < 0.55 {
        return json!({"accepted":false,"reason":"no fit improvement"});
    }
    place(fraction, &mut vertices);
    let after = [best, mv::mask_iou(&masks[held], &vertices, &mesh.triangles)];
    let mut result = json!({"accepted":false,"before":before,"after":after,"scale":1.+(pose.scale-1.)*fraction,"shift":(pose.shift*fraction).as_slice()});
    if after[1] < before[1].max(0.55) {
        result["reason"] = json!("outline mismatch");
        return result;
    }
    let checked = samples
        .iter()
        .zip(cameras)
        .map(|(s, c)| (s.obs, c))
        .collect::<Vec<_>>();
    let placed = PlacedMesh {
        rotation: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
        scale: 1.,
        translation: [0.; 3],
        vertices: &vertices,
        reference_frame: cameras[0].frame_index,
    };
    let validation = mv::validate_surface(&placed, &mesh.triangles, masks, &checked, &[], &[]);
    if validation.verdict != PlacementVerdict::Accepted {
        result["reason"] = json!("placement failed");
        return result;
    }
    result["previous_outline"] = json!(mv::check_outline(&masks[held], mesh).1);
    result["accepted"] = json!(true);
    mesh.vertices = vertices;
    mesh.validation = validation;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        multi_view_objects::tests::sphere_mask, placement_validation::PlacementValidation,
    };
    use nalgebra::Rotation3;

    fn trial(narrow: bool, veto: bool, skew: f64) -> (Value, f64) {
        let views = (-3..=3)
            .enumerate()
            .map(|(frame, i)| {
                let rotation = Rotation3::from_euler_angles(
                    0.25,
                    i as f64 * if narrow { 0.02 } else { 0.32 },
                    0.,
                );
                View {
                    frame,
                    eye: rotation.inverse() * V::new(0., 0., -3.),
                    rotation: rotation.into_inner(),
                    f: 100.,
                    size: [96.; 2],
                    bounds: [0.; 4],
                }
            })
            .collect::<Vec<_>>();
        let cameras = views.iter().map(View::camera).collect::<Vec<_>>();
        let mut mesh = mv::HullMesh {
            vertices: vec![
                [0.6, 0., 0.],
                [-0.6, 0., 0.],
                [0., 0.55, 0.],
                [0., -0.55, 0.],
                [skew, 0., 0.45],
                [0., 0., -0.45],
            ],
            triangles: vec![
                [0, 2, 4],
                [2, 1, 4],
                [1, 3, 4],
                [3, 0, 4],
                [2, 0, 5],
                [1, 2, 5],
                [3, 1, 5],
                [0, 3, 5],
            ],
            validation: PlacementValidation {
                verdict: PlacementVerdict::Approximate,
                needs_review: true,
                views: vec![],
                reason: String::new(),
            },
        };
        let target = mesh.vertices.clone();
        let initial = target
            .iter()
            .map(|&p| (V::from(p) * 0.90 + V::new(0.02, -0.01, 0.015)).into())
            .collect::<Vec<_>>();
        let nodes = cameras
            .iter()
            .map(|c| {
                let mut obs = sphere_mask(c, 0);
                let image = mv::View::new(c, &obs).unwrap();
                if veto && c.frame_index == 3 {
                    mesh.vertices.clone_from(&initial);
                }
                let runs = mv::check_outline(&image, &mesh).1;
                mesh.vertices.clone_from(&target);
                let mask = obs.mask.as_mut().unwrap();
                mask.counts = runs.into_iter().map(|n| n as u64).collect();
                obs.bbox = mask.foreground_bounds().unwrap();
                Proposal {
                    contrast: false,
                    obs,
                    level: 1,
                    parent: None,
                }
            })
            .collect::<Vec<_>>();
        let samples = nodes
            .iter()
            .zip(&views)
            .map(|(n, v)| Sample::new(n, v))
            .collect::<Vec<_>>();
        let masks = samples
            .iter()
            .zip(&cameras)
            .map(|(s, c)| mv::View::new(c, s.obs).unwrap())
            .collect::<Vec<_>>();
        mesh.vertices.clone_from(&initial);
        let report = adjust(
            &samples.iter().collect::<Vec<_>>(),
            &cameras,
            &masks,
            (-V::repeat(2.), V::repeat(2.)),
            &mut mesh,
        );
        if report["accepted"] == false {
            assert_eq!(initial, mesh.vertices);
        }
        let error = mesh
            .vertices
            .iter()
            .zip(&target)
            .map(|(&a, &b)| (V::from(a) - V::from(b)).norm())
            .fold(0., f64::max);
        (report, error)
    }

    #[test]
    fn aligns_distinct_profiles_and_reserves_one_mask_for_veto() {
        for skew in [0., 0.3] {
            let (good, error) = trial(false, false, skew);
            assert_eq!(good["accepted"], true, "{good}");
            assert!(error < 0.03, "{error}");
            let (bad, _) = trial(false, true, skew);
            assert_eq!(bad["reason"], "outline mismatch");
            assert_eq!(good["scale"], bad["scale"]);
            assert_eq!(good["shift"], bad["shift"]);
            assert_eq!(trial(true, false, skew).0["reason"], "limited angles");
        }
    }
}
