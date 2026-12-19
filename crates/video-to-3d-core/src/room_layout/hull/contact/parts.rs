//! Look for a raised block and narrower vertical portions beneath it.
//! Each added part has to explain additional foreground in multiple views.
use super::*;

#[derive(Clone, Copy)]
struct Block {
    lo: V,
    hi: V,
}

fn mesh(parts: &[Block]) -> Mesh {
    let mut vertices = Vec::new();
    let mut faces = Vec::new();
    for b in parts {
        let start = vertices.len() as u32;
        vertices.extend(Solid::box_vertices((b.lo + b.hi) * 0.5, b.hi - b.lo));
        faces.extend(Solid::triangles().into_iter().map(|f| f.map(|k| start + k)));
    }
    (vertices, faces)
}

fn scores(parts: &[Block], masks: &[mv::View<'_>]) -> Vec<f64> {
    let (vertices, faces) = mesh(parts);
    masks
        .iter()
        .map(|m| mv::mask_iou(m, &vertices, &faces))
        .collect()
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn fit_block(samples: &[V], masks: &[mv::View<'_>], floor: f64, span: f64) -> Option<Block> {
    let corner =
        |q| V::from_fn(|k, _| oblique::quantile(samples.iter().map(|p| p[k]).collect(), q));
    let mut b = Block {
        lo: corner(10),
        hi: corner(90),
    };
    if (b.hi - b.lo).xy().min() < span * 0.18
        || b.lo.z < floor + span * 0.15
        || b.hi.z - b.lo.z > span * 0.4
    {
        return None;
    }
    let observed = b;
    let mut score = mean(&scores(&[b], masks));
    for step in [0.08, 0.04, 0.02, 0.01] {
        for _ in 0..3 {
            for i in 0..6 {
                for dir in [-1., 1.] {
                    let mut trial = b;
                    if i < 3 {
                        trial.lo[i] += span * step * dir;
                    } else {
                        trial.hi[i - 3] += span * step * dir;
                    }
                    if (trial.lo - observed.lo).abs().max() > span * 0.22
                        || (trial.hi - observed.hi).abs().max() > span * 0.22
                        || trial.lo.z < floor + span * 0.16
                        || (trial.hi - trial.lo).min() < span * 0.04
                    {
                        continue;
                    }
                    let next = mean(&scores(&[trial], masks));
                    if next > score {
                        b = trial;
                        score = next;
                    }
                }
            }
        }
    }
    (score >= 0.6).then_some(b)
}

fn supports(top: Block, floor: f64, masks: &[mv::View<'_>]) -> Vec<Block> {
    let mut parts = vec![top];
    let span = (top.hi - top.lo).xy().min();
    let mut prior = scores(&parts, masks);
    loop {
        let mut best = None;
        let mut gain = 0.005;
        for i in 0..=12 {
            for j in 0..=12 {
                for fraction in [0.08, 0.14, 0.2] {
                    let w = span * fraction;
                    let x = top.lo.x + (top.hi.x - top.lo.x) * f64::from(i) / 12. - 0.5 * w;
                    let y = top.lo.y + (top.hi.y - top.lo.y) * f64::from(j) / 12. - 0.5 * w;
                    let b = Block {
                        lo: V::new(x, y, floor),
                        hi: V::new(x + w, y + w, top.lo.z),
                    };
                    if parts[1..]
                        .iter()
                        .any(|a| (a.hi.inf(&b.hi) - a.lo.sup(&b.lo)).xy().min() > -0.10 * span)
                    {
                        continue;
                    }
                    parts.push(b);
                    let next = scores(&parts, masks);
                    parts.pop();
                    let delta = mean(&next) - mean(&prior);
                    if delta > gain
                        && next
                            .iter()
                            .zip(&prior)
                            .filter(|(new, old)| **new > **old + 0.015)
                            .count()
                            >= 2
                    {
                        gain = delta;
                        best = Some((b, next));
                    }
                }
            }
        }
        let Some((b, next)) = best else {
            break;
        };
        parts.push(b);
        prior = next;
    }
    parts
}

pub(super) fn infer(
    t: &Track,
    views: &[View],
    masks: &[mv::View<'_>],
    floor: f64,
    samples: &[V],
) -> Option<Mesh> {
    let span = t.free.scale;
    if views.len() < 7 || (t.free.center.z - t.free.size.z * 0.5 - floor).abs() > 0.2 * span {
        return None;
    }
    if samples.len() < 12 {
        return None;
    }
    let fit = || (0..views.len()).filter(|&i| i != views.len() / 2);
    let cameras = fit().map(|i| masks[i].reduced_camera()).collect::<Vec<_>>();
    let small = fit()
        .zip(&cameras)
        .map(|(i, c)| masks[i].reduced(c))
        .collect::<Vec<_>>();
    let b = fit_block(samples, &small, floor, span)?;
    let observed = t.free.center.z - t.free.size.z * 0.5;
    let mut blocks = supports(b, observed, &small);
    for block in blocks.iter_mut().skip(1) {
        block.lo.z = floor;
    }
    (blocks.len() > 2).then(|| mesh(&blocks))
}

#[test]
fn infer_only_vertical_parts_exposed_in_multiple_masks() {
    use crate::room_layout::hull::tests::{rectangle, view};
    let plateau = Block {
        lo: V::new(-1., 3., 0.),
        hi: V::new(1., 4., 0.4),
    };
    let pillar = |x| Block {
        lo: V::new(x - 0.1, 3.15, -1.),
        hi: V::new(x + 0.1, 3.35, 0.),
    };
    let cameras = (0..4)
        .map(|i| {
            View {
                rotation: M::new(1., 0., 0., 0., 0., -1., 0., 1., 0.),
                ..view(i)
            }
            .camera()
        })
        .collect::<Vec<_>>();
    for seen in [0, 1, 4] {
        let observations = cameras
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let mut obs = rectangle(&view(i));
                let (v, f) = if i < seen {
                    mesh(&[plateau, pillar(-2. / 3.), pillar(2. / 3.)])
                } else {
                    mesh(&[plateau])
                };
                let depth = mv::View::new(c, &obs).unwrap().surface_depth(&v, &f);
                let mut counts = vec![0];
                for z in depth {
                    if z.is_finite() != (counts.len() % 2 == 0) {
                        counts.push(0);
                    }
                    *counts.last_mut().unwrap() += 1;
                }
                obs.mask.as_mut().unwrap().counts = counts;
                obs
            })
            .collect::<Vec<_>>();
        let masks = cameras
            .iter()
            .zip(&observations)
            .map(|(c, o)| mv::View::new(c, o).unwrap())
            .collect::<Vec<_>>();
        let blocks = supports(plateau, -1., &masks);
        assert_eq!(blocks.len(), if seen == 4 { 3 } else { 1 });
    }
}
