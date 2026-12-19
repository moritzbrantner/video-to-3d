//! Refine the sides of a surface from oblique silhouettes. A camera
//! looking down from within the footprint cannot locate an underside.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct Extent {
    pub lo: V,
    pub hi: V,
}

impl Extent {
    pub fn vertices(self, basis: M) -> Vec<[f64; 3]> {
        Solid::box_vertices((self.lo + self.hi) * 0.5, self.hi - self.lo)
            .into_iter()
            .map(|p| (basis.transpose() * V::from(p)).into())
            .collect()
    }
}

// Which sides were actually seen? Keep edges on the far side of the
// surface fixed, even if a partial mask rewards cutting the shape short.
fn visible(initial: Extent, eyes: &[V], margin: f64) -> [bool; 4] {
    std::array::from_fn(|i| {
        let k = i % 2;
        let mut outside = eyes.iter().filter(|v| {
            if i < 2 {
                v[k] < initial.lo[k] - margin
            } else {
                v[k] > initial.hi[k] + margin
            }
        });
        outside
            .next()
            .is_some_and(|a| outside.any(|b| (b - a).norm() >= margin))
    })
}

pub(super) fn refine(
    initial: Extent,
    basis: M,
    samples: &[[f64; 3]],
    views: &[View],
    masks: &[mv::View<'_>],
) -> Option<Extent> {
    let size = initial.hi - initial.lo;
    let span = size.x.max(size.y);
    let held = views.len() / 2;
    let fit = || (0..views.len()).filter(|&i| i != held);
    let eyes = fit().map(|i| basis * views[i].eye).collect::<Vec<_>>();
    let edges = visible(initial, &eyes, span * 0.04);
    let mut lower = vec![];
    let mut positions: [Vec<f64>; 4] = Default::default();
    for &p in samples {
        let p = basis * V::from(p);
        let drop = initial.hi.z - p.z;
        if drop <= size.z || drop > span * 0.55 {
            continue;
        }
        let mut counted = false;
        for (i, list) in positions.iter_mut().enumerate() {
            let k = i % 2;
            let edge = if i < 2 { initial.lo[k] } else { initial.hi[k] };
            if edges[i]
                && (p[k] - edge).abs() <= span * 0.2
                && p[1 - k] >= initial.lo[1 - k] - span * 0.05
                && p[1 - k] <= initial.hi[1 - k] + span * 0.05
            {
                list.push(p[k]);
                counted = true;
            }
        }
        if counted {
            lower.push(drop);
        }
    }
    if lower.len() < 8 {
        return None;
    }
    let observed = quantile(lower, 90);
    if observed < size.z * 1.25 {
        return None;
    }
    let cameras = fit().map(|i| masks[i].reduced_camera()).collect::<Vec<_>>();
    let small = fit()
        .zip(&cameras)
        .map(|(i, c)| masks[i].reduced(c))
        .collect::<Vec<_>>();
    let faces = Solid::triangles();
    let quality = |bounds: Extent| {
        let vertices = bounds.vertices(basis);
        small
            .iter()
            .map(|m| mv::mask_iou(m, &vertices, &faces))
            .sum::<f64>()
            / small.len() as f64
    };
    let mut best = initial;
    let start = quality(initial);
    // Seed from observed sides. Subpixel moves may not change a reduced
    // mask, and an unconstrained silhouette can cut off a measured face.
    best.lo.z = best.hi.z - observed;
    let mut fixed = [None; 4];
    for (i, values) in positions.into_iter().enumerate() {
        if values.len() >= 8
            && quantile(values.clone(), 75) - quantile(values.clone(), 25) < span * 0.055
        {
            let at = quantile(values, 50);
            let k = i % 2;
            if i < 2 {
                best.lo[k] = at;
            } else {
                best.hi[k] = at;
            }
            fixed[i] = Some(at);
        }
    }
    if (best.hi - best.lo).xy().min() <= 0. {
        return None;
    }
    let mut score = quality(best);
    for step in [0.08, 0.04, 0.02, 0.01, 0.005] {
        for _ in 0..3 {
            for i in [4, 0, 1, 2, 3] {
                if i < 4 && !edges[i] {
                    continue;
                }
                for dir in [-1., 1.] {
                    let mut trial = best;
                    let delta = span * step * dir;
                    if i == 4 {
                        trial.lo.z += delta;
                        let depth = trial.hi.z - trial.lo.z;
                        if depth < size.z || depth > observed * 1.7 {
                            continue;
                        }
                    } else {
                        let k = i % 2;
                        let (edge, start) = if i < 2 {
                            (&mut trial.lo[k], initial.lo[k])
                        } else {
                            (&mut trial.hi[k], initial.hi[k])
                        };
                        *edge += delta;
                        if (*edge - start).abs() > size[k] * 0.2
                            || fixed[i].is_some_and(|v| (*edge - v).abs() > 0.045 * span)
                        {
                            continue;
                        }
                    }
                    let q = quality(trial);
                    if q > score {
                        best = trial;
                        score = q;
                    }
                }
            }
        }
    }
    (score > start + 0.02 && best.hi.z - best.lo.z >= observed * 0.9).then_some(best)
}

#[test]
fn refine_uses_repeated_side_evidence_and_never_moves_the_hidden_edges() {
    use crate::room_layout::hull::tests::{box_observation, view};
    for scale in [1., 0.07] {
        let views = [-1.6, -1.45, 1.6, -1.2, -1.05]
            .into_iter()
            .enumerate()
            .map(|(i, x)| View {
                eye: V::new(x * scale, 0., 0.),
                rotation: M::from_diagonal(&V::new(1., -1., -1.)),
                ..view(i)
            })
            .collect::<Vec<_>>();
        let cameras = views.iter().map(View::camera).collect::<Vec<_>>();
        let obs = views
            .iter()
            .map(|v| box_observation(v, scale))
            .collect::<Vec<_>>();
        let masks = cameras
            .iter()
            .zip(&obs)
            .map(|(c, o)| mv::View::new(c, o).unwrap())
            .collect::<Vec<_>>();
        let initial = Extent {
            lo: V::new(-0.8, -1., -3.18) * scale,
            hi: V::new(0.8, 1., -3.) * scale,
        };
        let samples = (0..12)
            .map(|i| {
                [
                    -0.8 * scale,
                    (f64::from(i) - 5.) * 0.1 * scale,
                    -3.95 * scale,
                ]
            })
            .collect::<Vec<_>>();
        assert_eq!(
            visible(initial, &[views[0].eye; 4], scale * 0.04),
            [false; 4]
        );
        assert!(refine(initial, M::identity(), &samples[..7], &views, &masks).is_none());
        let next = refine(initial, M::identity(), &samples, &views, &masks).unwrap();
        assert_eq!(next.hi, initial.hi);
        assert_eq!(next.lo.y, initial.lo.y);
        assert!(
            (next.lo.z / scale + 4.).abs() < 0.15,
            "{:?}",
            next.lo / scale
        );
    }
}

// Equal weight per strip limits the influence of a single textured end.
// Only correct a slope that persists across most of the measured span.
pub(super) fn balance(samples: &[V], basis: M, z: f64, lo: V, hi: V) -> Option<(M, f64)> {
    let size = hi - lo;
    let span = size.x.max(size.y);
    let points = samples
        .iter()
        .map(|p| basis * p)
        .filter(|p| {
            (p.z - z).abs() < 0.045 * span && (0..2).all(|k| p[k] >= lo[k] && p[k] <= hi[k])
        })
        .collect::<Vec<_>>();
    let mut normal = V::z();
    for axis in 0..2 {
        let mut centers = vec![];
        for i in 0..6 {
            let other = 1 - axis;
            let group = points
                .iter()
                .filter(|p| {
                    let u = (p[axis] - lo[axis]) / size[axis];
                    let v = (p[other] - lo[other]) / size[other];
                    (0.10..=0.90).contains(&v)
                        && (0.15..=0.85).contains(&u)
                        && (u * 6.).floor() == f64::from(i)
                })
                .collect::<Vec<_>>();
            if group.len() >= 4 {
                let med = |k: usize| quantile(group.iter().map(|p| p[k]).collect(), 50);
                centers.push((med(axis), med(2)));
            }
        }
        if centers.len() < 4 || centers.last()?.0 - centers[0].0 < 0.40 * size[axis] {
            continue;
        }
        let mean = centers.iter().map(|p| p.0).sum::<f64>() / centers.len() as f64;
        let slope = centers
            .iter()
            .map(|(x, h)| (x - mean) * (h - z))
            .sum::<f64>()
            / centers.iter().map(|(x, _)| (x - mean).powi(2)).sum::<f64>();
        let residual = |m: f64| {
            let heights = centers.iter().map(|(x, h)| h - m * x).collect::<Vec<_>>();
            let offset = quantile(heights.clone(), 50);
            quantile(heights.iter().map(|h| (h - offset).abs()).collect(), 50)
        };
        if (0.02..0.08).contains(&slope.abs()) && residual(slope) < residual(0.) {
            normal[axis] = -slope;
        }
    }
    if normal == V::z() {
        return None;
    }
    let n = basis.transpose() * normal.normalize();
    let y = n.cross(&basis.row(0).transpose()).normalize();
    let x = y.cross(&n);
    let anchor = quantile(
        points.iter().map(|p| normal.normalize().dot(p)).collect(),
        50,
    );
    Some((
        M::from_rows(&[x.transpose(), y.transpose(), n.transpose()]),
        anchor,
    ))
}

#[test]
fn slope_needs_distributed_support_and_is_independent_of_sampling_density() {
    let lo = V::zeros();
    let hi = V::new(1., 1., 0.);
    let mut samples = vec![];
    for i in 0..6 {
        let y = (f64::from(i) + 0.5) / 6.;
        for j in 0..if i == 0 { 100 } else { 5 } {
            samples.push(V::new(0.3 + f64::from(j % 5) * 0.1, y, 0.02 - 0.04 * y));
        }
    }
    let (b, z) = balance(&samples, M::identity(), 0., lo, hi).unwrap();
    assert!(samples.iter().all(|p| ((b * p).z - z).abs() < 1e-8));
    assert!(balance(&samples[..110], M::identity(), 0., lo, hi).is_none());
}

// The longest axis of the surface texture need not follow its edge.
// A narrow band of points on an exposed side can correct the heading.
pub(super) fn heading(points: &[V], basis: M, lo: V, hi: V, z: f64) -> Option<M> {
    let span = (hi - lo).xy().max();
    let mut best = None;
    let mut count = 0;
    for i in 0..4 {
        let k = i % 2;
        let edge = if i < 2 { lo[k] } else { hi[k] };
        let line = points
            .iter()
            .map(|p| basis * p)
            .filter(|p| {
                let u = (p[1 - k] - lo[1 - k]) / (hi[1 - k] - lo[1 - k]);
                (0.10..0.90).contains(&u)
                    && (0.07..0.4).contains(&((z - p.z) / span))
                    && (p[k] - edge).abs() < 0.18 * span
            })
            .collect::<Vec<_>>();
        if line.len() < 12 || line.len() <= count {
            continue;
        }
        let mean = line.iter().sum::<V>() / line.len() as f64;
        let variance = line
            .iter()
            .map(|p| (p[1 - k] - mean[1 - k]).powi(2))
            .sum::<f64>();
        if variance < line.len() as f64 * (0.07 * span).powi(2) {
            continue;
        }
        let slope = line
            .iter()
            .map(|p| (p[k] - mean[k]) * (p[1 - k] - mean[1 - k]))
            .sum::<f64>()
            / variance;
        let residual = line
            .iter()
            .map(|p| (p[k] - mean[k] - slope * (p[1 - k] - mean[1 - k])).abs())
            .collect();
        if slope.abs() <= 0.16 && quantile(residual, 75) < span * 0.015 {
            count = line.len();
            best = Some(if k == 0 { -slope } else { slope });
        }
    }
    let angle = best?.atan();
    Some(nalgebra::Rotation3::from_axis_angle(&V::z_axis(), -angle).into_inner() * basis)
}

#[test]
fn side_direction_needs_a_distributed_patch() {
    let line = (0..18)
        .map(|i| {
            let y = f64::from(i) / 20.;
            V::new(1. - 0.1 * y, y, -0.15)
        })
        .collect::<Vec<_>>();
    let fit = |p: &[V]| heading(p, M::identity(), V::zeros(), V::new(1., 1., 0.), 0.);
    let r = fit(&line).unwrap();
    assert!(((r * line[0]).x - (r * line[17]).x).abs() < 1e-10);
    assert!(fit(&line[..10]).is_none());
    assert!(fit(&[line[8]; 16]).is_none());
}
