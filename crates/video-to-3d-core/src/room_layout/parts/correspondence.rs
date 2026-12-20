//! Propose correspondences from two centre rays and verify them in other
//! frames of the same parent. The reserved camera never seeds an intersection.
use super::*;
use std::collections::BTreeSet;

pub(super) struct Sample<'a> {
    pub view: &'a View,
    pub contrast: bool,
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
            contrast: node.contrast,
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
    let mut used = BTreeSet::new();
    let mut matches = vec![];
    // Preserve native proposals and their check cameras. A second exposure
    // can complete a missing correspondence but cannot compete for its masks.
    let native = frames
        .iter()
        .map(|g| g.iter().filter(|s| !s.contrast).collect::<Vec<_>>())
        .filter(|g| !g.is_empty())
        .collect::<Vec<_>>();
    let mid = native.len() / 2;
    for side in [
        &native[..],
        &native[..mid],
        &native[(mid + 1).min(native.len())..],
    ] {
        matches.extend(window(side, (lo, hi), &mut used, false));
    }
    if frames.iter().flatten().any(|s| s.contrast) {
        let remaining = frames
            .iter()
            .filter(|g| !g.is_empty())
            .map(|g| {
                g.iter()
                    .filter(|s| !used.contains(&s.obs.id))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        matches.extend(window(&remaining, (lo, hi), &mut used, true));
    }
    matches
}

fn window<'a>(
    frames: &[Vec<&'a Sample<'a>>],
    (lo, hi): (V, V),
    used: &mut BTreeSet<&'a String>,
    supplemental: bool,
) -> Vec<Vec<&'a Sample<'a>>> {
    let mut candidates = vec![];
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
                            .copied()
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
                        if !supplemental || group.iter().any(|s| s.contrast) {
                            candidates.push((group, cost));
                        }
                    }
                }
            }
        }
    }
    candidates.sort_by(|(a, x), (b, y)| b.len().cmp(&a.len()).then(x.total_cmp(y)));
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
                            contrast: false,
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

    #[test]
    fn occlusion_at_the_middle_of_a_pan_does_not_hide_side_tracks() {
        let views = (0..9)
            .map(|i| View {
                frame: i,
                eye: V::x() * (i as f64 - 4.) * 0.25,
                rotation: M::identity(),
                size: [300., 300.],
                f: 200.,
                bounds: [0.; 4],
            })
            .collect::<Vec<_>>();
        let nodes = views
            .iter()
            .map(|view| {
                let frame = view.frame;
                let region = |height: f64, part: usize| {
                    let ([x, y], _) = project(&view.camera(), [0., height, 4.]).unwrap();
                    Proposal {
                        contrast: false,
                        parent: None,
                        level: 1,
                        obs: SemanticObservation {
                            id: format!("{frame}/{part}"),
                            frame_index: frame,
                            label: "part".into(),
                            bbox: [x - 7., y - 7., x + 7., y + 7.],
                            mask: None,
                            mask_confidence: None,
                            detection_confidence: 1.,
                        },
                    }
                };
                let mut out = vec![region(0., 0)];
                if frame < 4 {
                    out.push(region(0.7, 1));
                }
                if frame > 4 {
                    out.push(region(-0.7, 2));
                }
                out
            })
            .collect::<Vec<_>>();
        let groups = nodes
            .iter()
            .zip(&views)
            .map(|(nodes, v)| nodes.iter().map(|n| Sample::new(n, v)).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let hits = associate(&groups, (V::new(-1., -1., 3.), V::new(1., 1., 5.)));
        assert_eq!(
            hits.iter()
                .map(|g| (g.len(), g[g.len() / 2].view.frame))
                .collect::<Vec<_>>(),
            [(9, 4), (4, 2), (4, 7)]
        );
        let ids = hits
            .iter()
            .flatten()
            .map(|s| &s.obs.id)
            .collect::<BTreeSet<_>>();
        assert_eq!(ids.len(), 17);

        // A separate detail has only a contrast-adjusted mask in the check
        // image. Keep the two local matches and the full native match intact.
        let mut more = nodes;
        for (frame, row) in more.iter_mut().enumerate() {
            if !(2..=6).contains(&frame) {
                continue;
            }
            let mut obs = row[0].obs.clone();
            obs.id = format!("{frame}/extra");
            obs.bbox[1] += 18.;
            obs.bbox[3] += 18.;
            row.push(Proposal {
                obs,
                contrast: frame == 4,
                parent: None,
                level: 1,
            });
        }
        let recover = |rows: &[Vec<Proposal>]| {
            let groups = rows
                .iter()
                .zip(&views)
                .map(|(row, v)| row.iter().map(|n| Sample::new(n, v)).collect::<Vec<_>>())
                .collect::<Vec<_>>();
            associate(&groups, (V::new(-1., -1., 3.), V::new(1., 1., 5.)))
                .iter()
                .map(|g| g.iter().map(|s| s.obs.id.clone()).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        let observed = recover(&more);
        assert_eq!(observed.len(), 4);
        assert_eq!(
            observed[3],
            ["2/extra", "3/extra", "4/extra", "5/extra", "6/extra"]
        );
        more[4].last_mut().unwrap().obs.bbox = [0., 0., 14., 14.];
        assert_eq!(recover(&more), observed[..3]);
        assert_eq!(observed[0].len(), 9);
        assert!(observed[0].iter().all(|id| id.ends_with("/0")));
    }
}
