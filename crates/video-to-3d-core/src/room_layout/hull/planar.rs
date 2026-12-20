//! Test a straight-sided alternative to a carved silhouette. A fitted face
//! needs a distributed plane of triangulated points within the fitting masks.
//! No object label, physical dimensions or catalog entries enter this fit.
use super::*;
use crate::placement_validation::PlacedMesh;

#[derive(Clone, Copy, Debug)]
pub(in crate::room_layout) struct Solid {
    pub center: V,
    pub size: V,
    pub axis: usize,
    pub front_sign: f64,
    pub support: usize,
    pub back_support: usize,
    pub contour: bool,
}

impl Solid {
    pub fn corners(self) -> Vec<[f64; 3]> {
        Self::box_vertices(self.center, self.size)
    }

    pub(in crate::room_layout) fn box_vertices(center: V, size: V) -> Vec<[f64; 3]> {
        (0..8)
            .map(|i| {
                (center + V::from_fn(|k, _| size[k] * if i & (1 << k) == 0 { -0.5 } else { 0.5 }))
                    .into()
            })
            .collect()
    }

    pub fn sides() -> impl Iterator<Item = [u32; 4]> {
        (0..3).flat_map(|k| {
            let a = 1 << k;
            let b = 1 << ((k + 1) % 3);
            let c = 1 << ((k + 2) % 3);
            [[0, c, b + c, b], [a, a + b, 7, a + c]]
        })
    }

    pub fn triangles() -> Vec<[u32; 3]> {
        Self::sides()
            .flat_map(|[a, b, c, d]| [[a, b, c], [a, c, d]])
            .collect()
    }

    pub(super) fn validate(
        self,
        masks: &[mv::View<'_>],
        checked: &[(&SemanticObservation, &FrameCamera)],
        points: &[[f64; 3]],
        support: &[[f64; 3]],
        hidden: &BTreeMap<usize, Vec<bool>>,
    ) -> crate::placement_validation::PlacementValidation {
        let corners = self.corners();
        let placed = PlacedMesh {
            rotation: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
            translation: [0.; 3],
            scale: 1.,
            vertices: &corners,
            reference_frame: checked[0].1.frame_index,
        };
        mv::validate_visible_surface(
            &placed,
            &Self::triangles(),
            masks,
            checked,
            points,
            support,
            hidden,
        )
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    values[values.len() / 2]
}

// Most populated plane within the masks. Use a sliding window instead of
// histogram bins to make the answer invariant to a change of scene origin.
fn peak(mut depths: Vec<f64>, width: f64) -> (f64, usize) {
    depths.sort_unstable_by(f64::total_cmp);
    let mut start = 0;
    let mut best = &depths[..1];
    for end in 0..depths.len() {
        while depths[end] - depths[start] > width {
            start += 1;
        }
        if end + 1 - start > best.len() {
            best = &depths[start..=end];
        }
    }
    (best[best.len() / 2], best.len())
}

fn propose(axis: usize, views: &[&View], support: &[[f64; 3]], span: f64) -> Option<Solid> {
    let band = span * 0.075;
    let (plane, count) = peak(support.iter().map(|p| p[axis]).collect(), band);
    if count < 6 || count * 4 < support.len() {
        return None;
    }
    let side = median(views.iter().map(|v| v.eye[axis] - plane).collect()).signum();
    let mut lows = vec![];
    let mut highs = vec![];
    for v in views {
        let [l, t, r, b] = v.bounds;
        let mut lo = V::repeat(f64::INFINITY);
        let mut hi = -lo;
        for x in [l, r] {
            for y in [t, b] {
                let ray =
                    v.rotation.transpose() * V::new(x - v.size[0] * 0.5, y - v.size[1] * 0.5, v.f);
                if -ray[axis] * side < v.f * 0.3 {
                    continue;
                }
                let p = v.eye + ray * ((plane - v.eye[axis]) / ray[axis]);
                lo = lo.inf(&p);
                hi = hi.sup(&p);
            }
        }
        if lo.min().is_finite() && lo.max().is_finite() {
            lows.push(lo);
            highs.push(hi);
        }
    }
    if lows.len() < 2 {
        // At grazing incidence a small mask error expands without bound.
        // Seed tangent dimensions from the tracked physical extent.
        if count * 2 < support.len() {
            return None;
        }
        let bounds = |tail: usize| {
            V::from_fn(|k, _| {
                let mut s = support
                    .iter()
                    .filter(|p| (p[axis] - plane).abs() <= band)
                    .map(|p| p[k])
                    .collect::<Vec<_>>();
                s.sort_by(f64::total_cmp);
                s[(s.len() - 1) * tail / 100]
            })
        };
        lows = vec![bounds(2)];
        highs = vec![bounds(98)];
    }
    let bound = |values: &[V]| V::from_fn(|k, _| median(values.iter().map(|v| v[k]).collect()));
    let (lo, hi) = (bound(&lows), bound(&highs));
    let mut center = (lo + hi) * 0.5;
    let mut size = hi - lo;
    for k in 0..3 {
        if k == axis {
            continue;
        }
        if size[k] < span * 0.08 || size[k] > span * 2.5 {
            return None;
        }
        let samples = support
            .iter()
            .filter(|p| (p[axis] - plane).abs() <= band && p[k] >= lo[k] && p[k] <= hi[k])
            .map(|p| p[k]);
        let a = samples.clone().reduce(f64::min)?;
        let b = samples.reduce(f64::max)?;
        if b - a < size[k] * 0.18 {
            return None;
        }
    }
    let depth = size.max() * 0.10;
    size[axis] = depth;
    center[axis] = plane - side * depth * 0.5;
    let quality = |c: V, d: V| {
        views.iter().map(|v| v.iou(c, d)).sum::<f64>() / views.len() as f64
            - 0.035 * (d[axis] / span).powi(2)
    };
    let mut score = quality(center, size);
    // Keep the observed face fixed while refining its four edges and
    // searching for side extent visible from oblique cameras.
    for factor in [0.18, 0.09, 0.045, 0.0225, 0.01125, 0.005625] {
        for _ in 0..3 {
            for k in 0..3 {
                for dir in [-1., 1.] {
                    for edge in [-1., 1.] {
                        if k == axis && edge == side {
                            continue;
                        }
                        let delta = span * factor * dir;
                        let mut c = center;
                        let mut d = size;
                        d[k] += delta;
                        c[k] += edge * delta * 0.5;
                        if d[k] < span * 0.03 || d[k] > span * 1.7 {
                            continue;
                        }
                        let q = quality(c, d);
                        if q > score {
                            score = q;
                            center = c;
                            size = d;
                        }
                    }
                }
            }
        }
    }
    (score > 0.67).then_some(Solid {
        center,
        size,
        axis,
        front_sign: side,
        support: count,
        back_support: 0,
        contour: false,
    })
}

// A hidden back is a hypothesis. Look for an extended parallel patch
// behind the face and outside the footprint on both tangent axes.
fn rear_plane(solid: Solid, fitting: &[&View], points: &[[f64; 3]]) -> Option<Solid> {
    let axis = solid.axis;
    let side = median(
        fitting
            .iter()
            .map(|v| v.eye[axis] - solid.center[axis])
            .collect(),
    )
    .signum();
    let front = solid.center[axis] + side * solid.size[axis] * 0.5;
    let tangent = [(axis + 1) % 3, (axis + 2) % 3];
    let span = solid.size[tangent[0]].max(solid.size[tangent[1]]);
    let neighborhood: Vec<_> = points
        .iter()
        .filter(|p| {
            let depth = (front - p[axis]) * side;
            depth > (0.14 * span).max(solid.size[axis])
                && depth < span * 0.98
                && tangent
                    .iter()
                    .all(|&k| (p[k] - solid.center[k]).abs() < span * 1.35)
                && tangent
                    .iter()
                    .any(|&k| (p[k] - solid.center[k]).abs() > solid.size[k] * 0.52)
        })
        .collect();
    if neighborhood.len() < 15 {
        return None;
    }
    let (back, count) = peak(neighborhood.iter().map(|p| p[axis]).collect(), span * 0.05);
    if count < 15 {
        return None;
    }
    for k in tangent {
        let mut supported = neighborhood
            .iter()
            .filter(|p| (p[axis] - back).abs() < span * 0.05)
            .map(|p| p[k])
            .collect::<Vec<_>>();
        supported.sort_unstable_by(f64::total_cmp);
        let last = supported.len() - 1;
        if supported[last * 9 / 10] - supported[last / 10] < 0.18 * span {
            return None;
        }
    }
    let mut result = solid;
    result.center[axis] = (front + back) * 0.5;
    result.size[axis] = (front - back).abs();
    result.back_support = count;
    Some(result)
}

pub(super) struct Candidate {
    pub plane: Plane,
    pub mesh: mv::HullMesh,
    pub score: f64,
    pub check: f64,
}

pub(super) struct Support {
    pub observed: Vec<[f64; 3]>,
    pub support: Vec<[f64; 3]>,
}

pub(super) fn fitting_support(
    views: &[View],
    masks: &[mv::View<'_>],
    points: &[[f64; 3]],
    regions: &[crate::SurfaceEvidenceRegion],
) -> Option<Support> {
    let held = views.len() / 2;
    // A projected landmark may be hidden by this object. Require one
    // actual feature observation and repeated fitting-mask agreement.
    let support: Vec<_> = regions
        .iter()
        .filter(|region| region.origin == crate::EvidenceOrigin::GeometricMultiView)
        .flat_map(|region| {
            let start = region.points.start;
            points
                .get(start..start.saturating_add(region.points.count))
                .unwrap_or_default()
                .iter()
                .map(move |p| (p, region))
        })
        .filter_map(|(&p, region)| {
            let mut observed = 0;
            let mut hits = 0;
            for (i, mask) in masks.iter().enumerate() {
                if i == held || !mask.contains(p) {
                    continue;
                }
                let frame = views[i].frame;
                hits += 1;
                observed += usize::from(
                    region.reference_frame == Some(frame) || region.source_frames.contains(&frame),
                );
            }
            (observed > 0 && hits * 3 >= (views.len() - 1) * 2).then_some((p, observed))
        })
        .collect();
    if support.len() < 6 {
        return None;
    }
    // Prefer direct tracks seen in multiple source masks when enough exist.
    let repeated = support.iter().filter(|(_, count)| *count >= 2).count();
    let observed: Vec<_> = support.iter().map(|(p, _)| *p).collect();
    let support: Vec<_> = support
        .into_iter()
        .filter(|(_, count)| repeated < 6 || *count >= 2)
        .map(|(p, _)| p)
        .collect();
    Some(Support { observed, support })
}

pub(super) fn fit_solid(
    views: &[View],
    masks: &[mv::View<'_>],
    checked: &[(&SemanticObservation, &FrameCamera)],
    points: &[[f64; 3]],
    regions: &[crate::SurfaceEvidenceRegion],
    baseline: Option<(&mv::HullMesh, f64)>,
    constraints: &Constraints<'_>,
) -> Option<Candidate> {
    let held = views.len() / 2;
    let fitting: Vec<_> = views
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != held)
        .map(|(_, v)| v)
        .collect();
    let Support { observed, support } = fitting_support(views, masks, points, regions)?;
    let mean = V::from_fn(|k, _| median(support.iter().map(|p| p[k]).collect()));
    let span = median(
        fitting
            .iter()
            .map(|v| {
                let [l, t, r, b] = v.bounds;
                (v.rotation * (mean - v.eye)).z * (r - l).max(b - t) / v.f
            })
            .collect(),
    );
    if !span.is_finite() || span <= 1e-8 {
        return None;
    }
    let triangles = Solid::triangles();
    let training: Vec<_> = checked
        .iter()
        .copied()
        .enumerate()
        .filter_map(|(i, p)| (i != held).then_some(p))
        .collect();
    let with_back = |solid: Solid, score: f64, support: &[[f64; 3]]| {
        if let Some(rear) = rear_plane(solid, &fitting, points) {
            let q = training_iou(masks, &rear.corners(), &triangles);
            if q >= 0.9 * score
                && q >= 0.70
                && rear
                    .validate(masks, &training, points, support, &BTreeMap::new())
                    .verdict
                    == PlacementVerdict::Accepted
            {
                return (rear, q);
            }
        }
        (solid, score)
    };
    let plane = || {
        let mut best = None;
        let mut score = 0.;
        for k in 0..3 {
            let Some(solid) = propose(k, &fitting, &support, span) else {
                continue;
            };
            let vertices = solid.corners();
            let q = training_iou(masks, &vertices, &triangles);
            if q > score {
                best = Some(solid);
                score = q;
            }
        }
        Some(with_back(best?, score, &support))
    };
    let assess = |solid: Solid, support: &[[f64; 3]], score: f64| {
        if score < 0.7 {
            return None;
        }
        let contour = solid.contour;
        mv::camera_separation(solid.center, fitting.iter().map(|v| v.eye)).ok()?;
        let vertices = solid.corners();
        let triangles = Solid::triangles();
        let mut validation = solid.validate(masks, checked, points, support, &BTreeMap::new());
        let mut occluded_frames = vec![];
        if contour
            && validation.views.iter().any(|v| {
                v.frame_index != views[held].frame
                    && v.verdict == crate::placement_validation::ViewVerdict::Contradicts
            })
        {
            let hidden = occlusion::foreground(
                constraints.inventory?,
                &training,
                points,
                regions,
                &vertices,
                &triangles,
            );
            if !hidden.is_empty() {
                validation = solid.validate(masks, checked, points, support, &hidden);
                occluded_frames = hidden.into_keys().collect();
            }
        }
        let check = mv::mask_iou(&masks[held], &vertices, &triangles);
        if validation.verdict != PlacementVerdict::Accepted || check < 0.55 {
            return None;
        }
        let mesh = mv::HullMesh {
            vertices,
            triangles,
            validation,
        };
        if let Some((other, other_score)) = baseline {
            // A hull can fill a silhouette perfectly but bulge towards the
            // camera. Compare the first visible surface on the same rays in
            // object-size units, bounding the influence of depth outliers.
            let error = |candidate: &mv::HullMesh| {
                let mut errors = vec![];
                for (i, mask) in masks.iter().enumerate() {
                    if i != held {
                        mask.depth_errors(candidate, support, &mut errors);
                    }
                }
                if contour {
                    errors.iter().map(|d| (d / span).min(0.5)).sum::<f64>() / errors.len() as f64
                } else {
                    (median(errors) / span).min(0.25)
                }
            };
            let (ours, theirs) = (error(&mesh), error(other));
            if score - ours < other_score - theirs {
                return None;
            }
        }
        Some(Candidate {
            mesh,
            score,
            check,
            plane: Plane {
                axis: solid.axis,
                front_sign: solid.front_sign,
                landmarks: solid.support,
                back_landmarks: solid.back_support,
                contour: solid.contour,
                occluded_frames,
                floor_contact: constraints.contact.is_some(),
                surface_detail: false,
                span: None,
                panel: None,
            },
        })
    };
    if let Some(contact) = &constraints.contact {
        let solid = contact.solid;
        let q = training_iou(masks, &solid.corners(), &triangles);
        if q < contact.score - 0.1 {
            return None;
        }
        return assess(solid, if solid.contour { &observed } else { &support }, q);
    }
    if let Some(ok) = plane().and_then(|(s, q)| assess(s, &support, q)) {
        return Some(ok);
    }
    let solid = contour::estimate(&fitting, checked, &observed, span, masks)?;
    let score = training_iou(masks, &solid.corners(), &triangles);
    let (solid, score) = if solid.axis != 2 && solid.size.min() < 0.25 * solid.size.max() {
        with_back(solid, score, &observed)
    } else {
        (solid, score)
    };
    assess(solid, &observed, score)
}
