//! Two disjoint camera runs can each see only one end of an upright panel.
//! Require evidence between the ends and check both original reserved masks.
use super::*;

#[derive(serde::Serialize)]
pub(in crate::room_layout) struct Panel {
    pub other_track: String,
    pub other_frame: usize,
    pub raw_fit: f64,
    pub raw_check: f64,
    pub check: f64,
    pub other_raw: f64,
    pub other_check: f64,
    pub interior: usize,
}

struct End {
    index: usize,
    samples: Vec<[f64; 3]>,
    center: V,
    height: f64,
}

fn quantile(points: &[[f64; 3]], axis: usize, percent: usize) -> f64 {
    let mut values = points.iter().map(|p| p[axis]).collect::<Vec<_>>();
    let n = values.len();
    *values
        .select_nth_unstable_by((n - 1) * percent / 100, f64::total_cmp)
        .1
}

impl End {
    fn new(index: usize, samples: Vec<[f64; 3]>) -> Option<Self> {
        if samples.len() < 10 {
            return None;
        }
        let center = V::from_fn(|k, _| quantile(&samples, k, 50));
        let spread = V::from_fn(|k, _| quantile(&samples, k, 95) - quantile(&samples, k, 5));
        if spread.z <= 1e-8 || spread.x.max(spread.y) > 0.26 * spread.z {
            return None;
        }
        Some(Self {
            index,
            samples,
            center,
            height: spread.z,
        })
    }

    fn from_track(
        index: usize,
        t: &Track,
        points: &[[f64; 3]],
        regions: &[crate::SurfaceEvidenceRegion],
        obs: &BTreeMap<usize, &SemanticObservation>,
    ) -> Option<Self> {
        let cameras = t.views.iter().map(View::camera).collect::<Vec<_>>();
        let masks = cameras
            .iter()
            .map(|c| mv::View::new(c, obs[&c.frame_index]))
            .collect::<Option<Vec<_>>>()?;
        let mut samples = vec![];
        for r in geometric(regions) {
            let start = r.points.start;
            for &p in points.get(start..start.checked_add(r.points.count)?)? {
                if cameras
                    .iter()
                    .zip(&masks)
                    .filter(|(c, m)| {
                        (r.reference_frame == Some(c.frame_index)
                            || r.source_frames.contains(&c.frame_index))
                            && m.contains(p)
                    })
                    .take(2)
                    .count()
                    == 2
                {
                    samples.push(p);
                }
            }
        }
        Self::new(index, samples)
    }
}

fn geometric(
    regions: &[crate::SurfaceEvidenceRegion],
) -> impl Iterator<Item = &crate::SurfaceEvidenceRegion> {
    regions
        .iter()
        .filter(|r| r.origin == crate::EvidenceOrigin::GeometricMultiView)
}

fn distributed(face: &[[f64; 3]], size: V, long: usize) -> bool {
    face.len() >= 12
        && quantile(face, 2, 90) - quantile(face, 2, 10) >= size.z * 0.12
        && quantile(face, long, 90) - quantile(face, long, 10) >= size[long] * 0.1
}

fn connect(
    a: &End,
    b: &End,
    points: &[[f64; 3]],
    regions: &[crate::SurfaceEvidenceRegion],
) -> Option<(Solid, Vec<[f64; 3]>)> {
    let delta = (a.center - b.center).abs();
    let long = usize::from(delta.y > delta.x);
    let axis = 1 - long;
    let height = a.height.max(b.height);
    if delta[axis] > height * 0.13
        || delta[long] < height * 0.65
        || delta[long] > height * 5.
        || a.height.min(b.height) < height * 0.5
    {
        return None;
    }
    let both = a
        .samples
        .iter()
        .chain(&b.samples)
        .copied()
        .collect::<Vec<_>>();
    let mut lo = a.center.inf(&b.center);
    let mut hi = a.center.sup(&b.center);
    // Nearby foreground leaks into one edge of a mask. Prefer the
    // tightest interval covering three quarters of both ends together.
    let mut depths = both.iter().map(|p| p[axis]).collect::<Vec<_>>();
    depths.sort_unstable_by(f64::total_cmp);
    let count = (depths.len() * 3).div_ceil(4);
    let width = |v: &[f64]| v[count - 1] - v[0];
    let best = depths
        .windows(count)
        .min_by(|a, b| width(a).total_cmp(&width(b)))?;
    lo[axis] = best[0];
    hi[axis] = best[count - 1];
    lo.z = quantile(&both, 2, 2);
    hi.z = quantile(&both, 2, 98);
    let size = hi - lo;
    if size[axis] < 0.008 * size.z || size[axis] > 0.18 * size.z || size.z > height * 1.6 {
        return None;
    }
    let center = (hi + lo) * 0.5;
    let mut face = vec![];
    for region in geometric(regions) {
        let start = region.points.start;
        for &p in points.get(start..start.checked_add(region.points.count)?)? {
            let d = (V::from(p) - center).abs();
            if d[long] < size[long] * 0.32
                && d.z < size.z * 0.5
                && (d[axis] - size[axis] * 0.5).abs() < size[axis] * 0.25
            {
                face.push(p);
            }
        }
    }
    if !distributed(&face, size, long) {
        return None;
    }
    Some((
        Solid {
            center,
            size,
            axis,
            front_sign: 1.,
            support: both.len() + face.len(),
            back_support: 0,
            contour: false,
        },
        face,
    ))
}

fn check(
    a: &Track,
    b: &Track,
    obs: &BTreeMap<usize, &SemanticObservation>,
    proposal: (Solid, Vec<[f64; 3]>),
    points: &[[f64; 3]],
    regions: &[crate::SurfaceEvidenceRegion],
    request: &ReconstructionRequest,
) -> Option<(Fit, Surface)> {
    let (solid, interior) = proposal;
    // The cameras must really see opposing ends. Disjoint frame
    // ranges alone do not rule out two passes along the same edge.
    let long = 1 - solid.axis;
    let beyond = |track: &Track, sign: f64| {
        track
            .views
            .iter()
            .filter(|v| (v.eye[long] - solid.center[long]) * sign > solid.size[long] * 0.5)
            .take(2)
            .count()
            == 2
    };
    if ![1., -1.]
        .iter()
        .any(|&sign| beyond(a, sign) && beyond(b, -sign))
    {
        return None;
    }

    let mut views = a.views.clone();
    views.extend_from_slice(&b.views);
    mv::camera_separation(solid.center, views.iter().map(|v| v.eye)).ok()?;
    // The painter always excludes the middle image. Keep the second
    // reserved camera beyond its input range.
    let held = views.len().div_ceil(2);
    views.insert(held, a.held.clone());
    let other = views.len();
    views.push(b.held.clone());
    let cameras = views.iter().map(View::camera).collect::<Vec<_>>();
    let checked = cameras
        .iter()
        .map(|c| (obs[&c.frame_index], c))
        .collect::<Vec<_>>();
    let masks = checked
        .iter()
        .map(|&(o, c)| mv::View::new(c, o))
        .collect::<Option<Vec<_>>>()?;
    let vertices = solid.corners();
    let triangles = Solid::triangles();
    let mut hidden = BTreeMap::new();
    let mut scores = vec![];
    for (i, &(o, camera)) in checked.iter().enumerate() {
        let visibility = span::Visibility {
            view: &views[i],
            camera,
            mask: &masks[i],
            points,
            regions,
        };
        let depths = masks[i].surface_depth(&vertices, &triangles);
        let score = visibility.score(o.mask.as_ref()?, depths, false, &mut hidden)?;
        scores.push(score);
    }
    let mean = |k: usize| {
        (0..other)
            .filter(|&i| i != held)
            .map(|i| scores[i][k])
            .sum::<f64>()
            / (other - 1) as f64
    };
    let validation = solid.validate(&masks, &checked, points, &interior, &hidden);
    if validation.verdict != PlacementVerdict::Accepted
        || mean(0) < 0.32
        || mean(1) < 0.68
        || mean(2) < 0.80
        || [held, other]
            .iter()
            .any(|&i| scores[i][0] < 0.30 || scores[i][1] < 0.60 || scores[i][2] < 0.72)
    {
        return None;
    }
    let atlas = atlas::paint(
        &vertices,
        &views[..other],
        &cameras[..other],
        &masks[..other],
        request,
        Some(solid.axis),
    )
    .ok()?;
    let mesh = mv::HullMesh {
        vertices,
        triangles,
        validation,
    };
    let outcome = mv::HullOutcome {
        views: views.iter().map(|v| v.frame).collect(),
        holdout_frame: Some(a.held.frame),
        holdout_mask_iou: Some(scores[held][0]),
        ..Default::default()
    };
    let (colored, _, origin) = mv::checked_surface(
        &mesh,
        &outcome,
        &[],
        std::iter::empty(),
        &cameras,
        mv::ColorGaps::Neutral,
    )
    .ok()?;
    let panel = Panel {
        other_track: b.id.into(),
        other_frame: b.held.frame,
        raw_fit: mean(0),
        raw_check: scores[held][0],
        check: scores[held][1],
        other_raw: scores[other][0],
        other_check: scores[other][1],
        interior: interior.len(),
    };
    let fit = Fit {
        center: solid.center,
        size: solid.size,
        angle: 0,
        scale: solid.size.max(),
        score: mean(1),
    };
    let plane = Plane {
        axis: solid.axis,
        front_sign: 1.,
        landmarks: solid.support,
        back_landmarks: 0,
        contour: false,
        floor_contact: false,
        surface_detail: false,
        occluded_frames: hidden.into_keys().collect(),
        span: None,
        panel: Some(panel),
    };
    let surface = Surface {
        vertices: Solid::box_vertices(V::zeros(), V::repeat(1.)),
        faces: mesh.triangles,
        colors: colored.iter().map(|p| [p.r, p.g, p.b]).collect(),
        atlas: Some(atlas),
        plane: Some(plane),
        profile: None,
        removed_vertices: 0,
        check: scores[held][1],
        origin,
    };
    Some((fit, surface))
}

// A small planar track entirely inside a candidate can describe a marking
// on its face. Constrain the face by the marking's observed front and
// recheck both shapes. Never hide a separate measured back or a protrusion.
fn contact(solid: Solid, fit: &Fit, plane: &Plane) -> Option<(Solid, Contact)> {
    let k = solid.axis;
    if plane.axis != k
        || plane.back_landmarks > 0
        || plane.panel.is_some()
        || plane.surface_detail
        || fit.size[k] > solid.size[k] * 0.4
        || (0..3).any(|axis| {
            (fit.center[axis] - solid.center[axis]).abs() + 0.5 * fit.size[axis]
                > 0.5 * solid.size[axis]
        })
        || fit.size.z * fit.size[1 - k] > solid.size.z * solid.size[1 - k] * 0.2
    {
        return None;
    }
    let sign = plane.front_sign;
    let front = fit.center[k] + sign * fit.size[k] * 0.5;
    let thickness = fit.size.z.min(fit.size[1 - k]) * 0.01;
    let back = front - sign * thickness;
    let shift = solid.size[k] * 0.5 - (back - solid.center[k]) * sign;
    if shift < 0. || shift > solid.size[k] * 0.25 || thickness >= fit.size[k] {
        return None;
    }
    let mut adjusted = solid;
    adjusted.size[k] -= shift;
    adjusted.center[k] -= sign * shift * 0.5;
    let mut size = fit.size;
    let mut center = fit.center;
    size[k] = thickness;
    center[k] = (front + back) * 0.5;
    let detail = Solid {
        center,
        size,
        axis: k,
        front_sign: sign,
        support: plane.landmarks,
        back_support: 0,
        contour: plane.contour,
    };
    Some((
        adjusted,
        Contact {
            solid: detail,
            score: fit.score,
        },
    ))
}

fn surface_detail(
    scene: &Solution,
    solid: Solid,
    regions: &[crate::SurfaceEvidenceRegion],
    inventory: &SemanticInventoryArtifact,
    request: &ReconstructionRequest,
) -> Option<(Solid, usize, Fit, Surface)> {
    for (index, t) in scene.tracks.iter().enumerate() {
        let Some(p) = scene.surfaces.get(t.id).and_then(|s| s.plane.as_ref()) else {
            continue;
        };
        let Some((adjusted, contact)) = contact(solid, &t.free, p) else {
            continue;
        };
        let mut views = t.views.clone();
        views.insert(views.len().div_ceil(2), t.held.clone());
        let source = inventory.tracks.iter().find(|x| x.id == t.id)?;
        let obs = inventory
            .observations
            .iter()
            .filter(|o| source.observations.contains(&o.id))
            .map(|o| (o.frame_index, o))
            .collect();
        let constraints = Constraints {
            inventory: Some(inventory),
            contact: Some(contact),
            floor: None,
        };
        let res = carve(
            &views,
            &obs,
            scene.landmarks.as_deref()?,
            regions,
            request,
            constraints,
        );
        if let Ok((fit, mut surface)) = res {
            let plane = surface.plane.as_mut()?;
            plane.floor_contact = false;
            plane.surface_detail = true;
            return Some((adjusted, index, fit, surface));
        }
    }
    None
}

pub(in crate::room_layout) fn recover_panels(
    scene: &mut Solution,
    regions: &[crate::SurfaceEvidenceRegion],
    inventory: &SemanticInventoryArtifact,
    request: &ReconstructionRequest,
) {
    if scene.grounded || scene.tracks.iter().any(|t| t.spec.fit != Mode::Hull) {
        return;
    }
    let Some(points) = scene.landmarks.as_deref() else {
        return;
    };
    let observations = inventory
        .observations
        .iter()
        .map(|o| (&o.id, o))
        .collect::<BTreeMap<_, _>>();
    let mut maps = BTreeMap::new();
    let mut ends = vec![];
    for (index, t) in scene.tracks.iter().enumerate() {
        if t.views.len() < 5 || t.free.score >= 0.65 || scene.surfaces[t.id].plane.is_some() {
            continue;
        }
        let Some(source) = inventory.tracks.iter().find(|x| x.id == t.id) else {
            continue;
        };
        let obs = source
            .observations
            .iter()
            .map(|id| observations[id])
            .map(|o| (o.frame_index, o))
            .collect();
        if let Some(end) = End::from_track(index, t, points, regions, &obs) {
            maps.insert(index, obs);
            ends.push(end);
        }
    }
    let mut required = std::collections::BTreeSet::new();
    let mut merged = std::collections::BTreeSet::new();
    for (i, a) in ends.iter().enumerate() {
        for b in &ends[..i] {
            if merged.contains(&a.index)
                || merged.contains(&b.index)
                || maps[&a.index]
                    .keys()
                    .any(|k| maps[&b.index].contains_key(k))
            {
                continue;
            }
            let Some(mut proposal) = connect(a, b, points, regions) else {
                continue;
            };
            let detail = surface_detail(scene, proposal.0, regions, inventory, request);
            if let Some((adjusted, _, _, _)) = &detail {
                proposal.0 = *adjusted;
                let axis = adjusted.axis;
                let half = adjusted.size[axis] * 0.5;
                let before = proposal.1.len();
                proposal.1.retain(|p| {
                    ((adjusted.center[axis] - p[axis]).abs() - half).abs() < half * 0.5
                });
                proposal.0.support -= before - proposal.1.len();
                if !distributed(&proposal.1, adjusted.size, 1 - axis) {
                    continue;
                }
            }
            let mut obs = maps[&a.index].clone();
            obs.extend(&maps[&b.index]);
            let (first, second) = (&scene.tracks[a.index], &scene.tracks[b.index]);
            if let Some((fit, surface)) =
                check(first, second, &obs, proposal, points, regions, request)
            {
                // Test selection before committing either change. A stronger
                // overlapping object must not leave a detail without its host.
                // Track masks are references. No mesh or atlas is copied.
                let mut joined = first.clone();
                joined.free = fit;
                joined.views.extend_from_slice(&second.views);
                joined.masks.extend(&second.masks);
                joined
                    .partial_frames
                    .extend_from_slice(&second.partial_frames);
                let patch = detail.as_ref().map(|(_, index, fit, part)| {
                    let mut track = scene.tracks[*index].clone();
                    track.free = fit.clone();
                    (track, part.check)
                });
                let candidates = scene.tracks.iter().enumerate().filter_map(|(i, t)| {
                    if i == b.index {
                        return None;
                    }
                    if i == a.index {
                        return Some((&joined, surface.check));
                    }
                    if let Some((track, check)) = &patch {
                        if t.id == track.id {
                            return Some((track, *check));
                        }
                    }
                    Some((t, scene.surfaces.get(t.id)?.check))
                });
                let selected = recipe::selected_hulls(candidates, 1.);
                let kept = |t: &Track| selected.iter().any(|c| c.track.id == t.id);
                if !kept(&joined)
                    || patch.as_ref().is_some_and(|(t, _)| !kept(t))
                    || required
                        .iter()
                        .any(|&id| !selected.iter().any(|c| c.track.id == id))
                {
                    continue;
                }
                required.insert(first.id);
                scene.surfaces.insert(first.id, surface);
                scene.surfaces.remove(second.id);
                scene
                    .diagnostics
                    .push(json!({"track":second.id,"label":second.label,
                    "reason":format!("Joined opposite edges with {}",first.id)}));
                if let Some((_, index, fit, part)) = detail {
                    required.insert(scene.tracks[index].id);
                    scene.tracks[index].free = fit;
                    scene.surfaces.insert(scene.tracks[index].id, part);
                }
                scene.tracks[a.index] = joined;
                merged.extend([a.index, b.index]);
            }
        }
    }
    scene.tracks.retain(|t| scene.surfaces.contains_key(t.id));
}

#[cfg(test)]
mod tests;
