//! Can a single flat mask explain this silhouette track? A successful transfer
//! makes depth ambiguous. Failure cannot establish that the object is raised.
use super::*;
use correspondence::Sample;

// Split foreground runs at scanline boundaries. Each strip becomes two
// triangles on the trial plane, preserving holes in the source mask.
fn strips(sample: &Sample<'_>) -> Vec<[V; 4]> {
    let source = sample.obs.mask.as_ref().unwrap();
    let w = u64::from(source.width);
    let view = sample.view;
    let ray = |u: u64, v: u64| {
        view.rotation.transpose()
            * V::new(
                u as f64 - view.size[0] * 0.5,
                v as f64 - view.size[1] * 0.5,
                view.f,
            )
    };
    let mut at = 0;
    let mut rows = vec![];
    for pair in source.counts.as_chunks::<2>().0 {
        at += pair[0];
        let end = at + pair[1];
        while at < end {
            let (x, y) = (at % w, at / w);
            let stop = (x + end - at).min(w);
            rows.push([ray(x, y), ray(stop, y), ray(stop, y + 1), ray(x, y + 1)]);
            at += stop - x;
        }
    }
    rows
}

pub(super) fn compare(
    samples: &[&Sample<'_>],
    masks: &[mv::View<'_>],
    hull: &[[f64; 3]],
) -> Option<Value> {
    let held = samples.len() / 2;
    let fitting = (0..samples.len()).filter(|&i| i != held);
    let anchor = fitting.clone().max_by_key(|&i| {
        samples[i]
            .obs
            .mask
            .as_ref()
            .unwrap()
            .counts
            .iter()
            .skip(1)
            .step_by(2)
            .sum::<u64>()
    })?;
    let rays = strips(samples[anchor]);
    let eye = samples[anchor].view.eye;
    let faces = (0..rays.len() as u32)
        .flat_map(|i| {
            let j = 4 * i;
            [[j, j + 1, j + 2], [j, j + 2, j + 3]]
        })
        .collect::<Vec<_>>();
    let center = hull.iter().map(|&v| V::from(v)).sum::<V>() / hull.len() as f64;
    let radius = hull
        .iter()
        .map(|&v| (V::from(v) - center).norm())
        .fold(0., f64::max);
    let mut vertices = Vec::with_capacity(rays.len() * 4);
    let mut best = None;
    let mut best_fit = 0.;
    // Each opposed pair of normals describes the same family of planes.
    for i in 14..=26 {
        let n = V::from_fn(|k, _| ((i / 3i32.pow(k as u32)) % 3 - 1) as f64).normalize();
        let extent = hull
            .iter()
            .map(|&v| n.dot(&(V::from(v) - center)).abs())
            .fold(0., f64::max);
        'trial: for shift in [0., -0.5, 0.5] {
            let distance = n.dot(&(center - eye)) + shift * extent;
            vertices.clear();
            for ray in rays.iter().flatten() {
                let t = distance / n.dot(ray);
                let point = eye + ray * t;
                if !t.is_finite() || t <= 0. || (point - center).norm() > 2. * radius {
                    continue 'trial;
                }
                vertices.push(point.into());
            }
            let fit = fitting
                .clone()
                .filter(|&i| i != anchor)
                .map(|i| mv::mask_iou(&masks[i], &vertices, &faces))
                .sum::<f64>()
                / (samples.len() - 2) as f64;
            if fit > best_fit {
                best_fit = fit;
                best = Some(vertices.clone());
            }
        }
    }
    let check = mv::mask_iou(&masks[held], &best?, &faces);
    Some(
        json!({"source_frame":samples[anchor].view.frame, "fit_iou":best_fit, "held_iou":check,
        "ambiguous":best_fit >= 0.55 && check >= 0.55}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multi_view_objects::tests::sphere_mask;

    #[test]
    fn held_pixels_only_score_the_selected_plane() {
        // Translating a fixed cutout six pixels per view corresponds to
        // a front-facing plane at depth three in these cameras.
        let views = (0..5)
            .map(|frame| View {
                frame,
                eye: V::new((frame as f64 - 2.) * 0.18, 0., 0.),
                rotation: M::identity(),
                f: 100.,
                size: [96.; 2],
                bounds: [0.; 4],
            })
            .collect::<Vec<_>>();
        let cameras = views.iter().map(View::camera).collect::<Vec<_>>();
        let compare_shift = |shift| {
            let nodes = views
                .iter()
                .map(|view| Proposal {
                    contrast: false,
                    obs: sphere_mask(
                        &cameras[2],
                        if view.frame == 2 {
                            shift
                        } else {
                            12 - 6 * view.frame as i32
                        },
                    ),
                    level: 1,
                    parent: None,
                })
                .collect::<Vec<_>>();
            let samples = nodes
                .iter()
                .zip(&views)
                .map(|(p, v)| Sample::new(p, v))
                .collect::<Vec<_>>();
            let masks = nodes
                .iter()
                .zip(&cameras)
                .map(|(p, c)| mv::View::new(c, &p.obs).unwrap())
                .collect::<Vec<_>>();
            compare(
                &samples.iter().collect::<Vec<_>>(),
                &masks,
                &[[-0.5, -0.5, 2.9], [0.5, 0.5, 3.1]],
            )
            .unwrap()
        };
        let aligned = compare_shift(0);
        let shifted = compare_shift(28);
        assert_eq!(aligned["ambiguous"], true);
        assert_eq!(shifted["ambiguous"], false);
        assert_eq!(aligned["source_frame"], shifted["source_frame"]);
        assert_eq!(aligned["fit_iou"], shifted["fit_iou"]);
        assert!(aligned["fit_iou"].as_f64().unwrap() > 0.99);
        assert!(aligned["held_iou"].as_f64().unwrap() > 0.99);
    }
}
