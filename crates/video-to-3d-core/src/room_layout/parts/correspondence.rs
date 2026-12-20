//! Propose correspondences from two centre rays and verify them in other
//! frames of the same parent. The reserved camera never seeds an intersection.
use super::*;
use std::collections::BTreeSet;

pub(super) struct Sample<'a> {
    pub view: &'a View,
    pub obs: &'a SemanticObservation,
    center: nalgebra::Vector2<f64>,
    size: nalgebra::Vector2<f64>,
    ray: V,
}

impl<'a> Sample<'a> {
    pub fn new(node: &'a Proposal, view: &'a View) -> Self {
        let obs = &node.obs;
        let [x, y, u, v] = obs.bbox;
        let center = nalgebra::Vector2::new((x + u) * 0.5, (y + v) * 0.5);
        let size = nalgebra::Vector2::new(u - x, v - y);
        let ray = view.rotation.transpose()
            * V::new(
                center.x - view.size[0] / 2.,
                center.y - view.size[1] / 2.,
                view.f,
            )
            .normalize();
        Self {
            view,
            obs,
            center,
            size,
            ray,
        }
    }

    fn intersect(&self, other: &Self) -> Option<V> {
        let cross = self.ray.cross(&other.ray);
        let delta = other.view.eye - self.view.eye;
        if cross.norm() < 2f64.to_radians().sin() {
            return None;
        }
        let d = delta.cross(&other.ray).dot(&cross) / cross.norm_squared();
        let e = delta.cross(&self.ray).dot(&cross) / cross.norm_squared();
        if d <= 0. || e <= 0. {
            return None;
        }
        Some((self.view.eye + self.ray * d + other.view.eye + other.ray * e) * 0.5)
    }

    fn error(&self, p: V, span: f64) -> Option<f64> {
        let (xy, z) = project(&self.view.camera(), p.into())?;
        let ratio = self.size.max() * z / self.view.f / span;
        let dist = (self.center - nalgebra::Vector2::from(xy))
            .component_div(&self.size.map(|v| v.max(6.)))
            .norm();
        (dist < 0.45 && (0.5..2.).contains(&ratio)).then_some(dist + 0.25 * ratio.ln().abs())
    }
}

pub(super) fn associate<'a>(
    frames: &'a [Vec<Sample<'a>>],
    (lo, hi): (V, V),
) -> Vec<Vec<&'a Sample<'a>>> {
    let mut candidates = vec![];
    let frames = frames.iter().filter(|g| !g.is_empty()).collect::<Vec<_>>();
    if frames.len() < 4 {
        return vec![];
    }
    let held = frames.len() / 2;
    let padding = (hi - lo).max() * 0.06;
    for (i, left) in frames.iter().enumerate() {
        if i == held {
            continue;
        }
        for (j, right) in frames.iter().enumerate().skip(i + 1) {
            if j == held {
                continue;
            }
            for a in left.iter() {
                for b in right.iter() {
                    let Some(p) = a.intersect(b) else { continue };
                    if (p - lo).min() < -padding || (hi - p).min() < -padding {
                        continue;
                    }
                    let span = a.size.max() * (a.view.rotation * (p - a.view.eye)).z / a.view.f;
                    if a.error(p, span).is_none() || b.error(p, span).is_none() {
                        continue;
                    }
                    let mut group = vec![];
                    let mut cost = 0.;
                    let mut check = None;
                    for (k, options) in frames.iter().enumerate() {
                        let best = options
                            .iter()
                            .filter_map(|s| s.error(p, span).map(|d| (d, s)))
                            .min_by(|a, b| a.0.total_cmp(&b.0));
                        if let Some((error, s)) = best {
                            if k == held {
                                check = Some(s);
                            } else {
                                cost += error;
                                group.push(s);
                            }
                        }
                    }
                    if let Some(s) = check.filter(|_| group.len() >= 3) {
                        group.insert(group.len().div_ceil(2), s);
                        candidates.push((group, cost));
                    }
                }
            }
        }
    }
    candidates.sort_by(|(a, x), (b, y)| b.len().cmp(&a.len()).then(x.total_cmp(y)));
    let mut used = BTreeSet::new();
    candidates
        .into_iter()
        .filter_map(|(group, _)| {
            if group.iter().any(|s| used.contains(&s.obs.id)) {
                return None;
            }
            used.extend(group.iter().map(|s| &s.obs.id));
            Some(group)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn correspondence_needs_baseline_three_fitting_views_and_a_distinct_check() {
        for axis in [V::x(), V::y()] {
            let run = |baseline: f64, bad_check: bool| {
                let views = (0..5)
                    .map(|i| View {
                        frame: i,
                        eye: axis * ((i as f64 - 2.) * baseline),
                        rotation: M::identity(),
                        size: [300., 300.],
                        f: 200.,
                        bounds: [0.; 4],
                    })
                    .collect::<Vec<_>>();
                let nodes = views
                    .iter()
                    .map(|v| {
                        let ([x, y], _) = project(&v.camera(), [0., 0., 4.]).unwrap();
                        let x = if bad_check && v.frame == 2 {
                            x + 50.
                        } else {
                            x
                        };
                        Proposal {
                            parent: None,
                            level: 1,
                            obs: SemanticObservation {
                                id: v.frame.to_string(),
                                frame_index: v.frame,
                                label: "shape".into(),
                                bbox: [x - 8., y - 8., x + 8., y + 8.],
                                mask: None,
                                mask_confidence: None,
                                detection_confidence: 0.8,
                            },
                        }
                    })
                    .collect::<Vec<_>>();
                let groups = nodes
                    .iter()
                    .zip(&views)
                    .map(|(n, v)| vec![Sample::new(n, v)])
                    .collect::<Vec<_>>();
                let hits = associate(&groups, (V::new(-1., -1., 3.), V::new(1., 1., 5.)));
                hits.iter()
                    .map(|g| g[g.len() / 2].view.frame)
                    .collect::<Vec<_>>()
            };
            assert_eq!(run(0.25, false), [2]);
            assert!(run(0., false).is_empty());
            assert!(run(0.25, true).is_empty());
        }
    }
}
