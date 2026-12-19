//! A thin inset can hide a cavity. Require rays through the opening to
//! actual features below its support. Keep the two meshes independently
//! removable, with a matching pocket in the larger object.
use super::*;
use crate::{
    multi_view_objects as mv,
    object_identity::{project, ObservationIndex},
};

struct Opening {
    low: V,
    high: V,
    rim: f64,
}

impl Opening {
    // Limit the lip height by the point where each sightline enters
    // the opening. Features behind the exterior side cannot support a cut.
    fn clearance(&self, p: V, eye: V) -> Option<f64> {
        if eye.z <= self.high.z || p.z >= self.low.z {
            return None;
        }
        let mut height = self.high.z;
        let delta = eye - p;
        for k in 0..2 {
            let min = self.low[k] + self.rim;
            let max = self.high[k] - self.rim;
            if p[k] <= min || p[k] >= max {
                return None;
            }
            if delta[k].abs() > 1e-10 {
                let edge = if delta[k] > 0. { max } else { min };
                height = height.min(p.z + (edge - p[k]) / delta[k] * delta.z);
            }
        }
        (height > self.low.z).then_some(height)
    }
}

pub(super) struct Cut {
    low: V,
    high: V,
    bottom: f64,
    top: f64,
    pub info: Value,
    pub score: Option<f64>,
}

// The top face has the original atlas's XY parameterization. Preserve
// all exterior side seams when replacing the top with two nested rings.
impl Cut {
    pub fn apply(&self, surface: &mut hull::Surface, dims: V) {
        let uv = surface.atlas.as_mut().unwrap()["uv"]
            .as_array_mut()
            .unwrap();
        let tile = &uv[30..36];
        let corner = |i: usize, j: usize| tile[i][j].as_f64().unwrap();
        let u0 = corner(0, 0);
        let v0 = corner(0, 1);
        let du = corner(1, 0) - u0;
        let dv = corner(2, 1) - v0;
        uv.truncate(30);
        surface.faces.truncate(10);
        let vertices = &mut surface.vertices;
        for p in &mut vertices[..4] {
            p[2] = self.bottom;
        }
        for p in &mut vertices[4..8] {
            p[2] = self.top;
        }
        for z in [self.top, self.low.z] {
            let (l, r, b, t) = (self.low.x, self.high.x, self.low.y, self.high.y);
            vertices.extend([[l, b, z], [r, b, z], [r, t, z], [l, t, z]]);
        }
        surface.colors.clear();
        let mut quad = |[a, b, c, d]: [u32; 4]| {
            surface.faces.extend([[a, b, c], [a, c, d]]);
            for i in [a, b, c, a, c, d] {
                let mut p = vertices[i as usize];
                // Allocate a strip of the top texture to the reveal. A
                // straight XY projection collapses vertical faces to a line.
                if i >= 12 {
                    for (k, x) in p.iter_mut().enumerate().take(2) {
                        let middle = (self.low[k] + self.high[k]) * 0.5;
                        *x = middle + (*x - middle) * 0.90;
                    }
                }
                uv.push(json!([
                    u0 + du * (0.5 + p[0] / dims.x),
                    v0 + dv * (0.5 + p[1] / dims.y)
                ]));
            }
        };
        let outer = [4, 5, 7, 6];
        for i in 0..4 {
            let j = (i + 1) % 4;
            quad([outer[i], outer[j], 8 + j as u32, 8 + i as u32]);
            quad([8 + i as u32, 8 + j as u32, 12 + j as u32, 12 + i as u32]);
        }
        quad([12, 13, 14, 15]);
    }
    pub fn bottom(&self) -> f64 {
        self.bottom
    }
}

fn fit(
    a: &Candidate,
    host: &Candidate,
    evidence: &backing::Evidence,
    inventory: &SemanticInventoryArtifact,
) -> Option<(Cut, Cut)> {
    let (lo, hi) = a.bounds();
    let (base, top) = host.bounds();
    let width = a.dims.x.min(a.dims.y);
    let rim = width * 0.03;
    if a.dims.z > width * 0.15
        || (lo.z - top.z).abs() > 1e-6
        || !(0..2).all(|k| lo[k] > base[k] + rim && hi[k] < top[k] - rim)
    {
        return None;
    }
    let opening = Opening {
        low: lo,
        high: hi,
        rim,
    };
    let track = inventory.tracks.iter().find(|t| t.id == a.track.id)?;
    let observations: BTreeMap<_, _> = inventory
        .observations
        .iter()
        .filter(|o| track.observations.contains(&o.id))
        .map(|o| (o.frame_index, o))
        .collect();
    let views = a
        .track
        .views
        .iter()
        .map(|view| {
            Some((
                view,
                view.camera(),
                ObservationIndex::new(observations.get(&view.frame)?),
            ))
        })
        .collect::<Option<Vec<_>>>()?;
    let mut hits = vec![];
    for region in evidence
        .regions
        .iter()
        .filter(|r| r.origin == crate::EvidenceOrigin::GeometricMultiView)
    {
        let start = region.points.start;
        for &point in evidence
            .landmarks
            .get(start..start.checked_add(region.points.count)?)?
        {
            let p = V::from(point) / evidence.scale - V::z() * evidence.floor;
            if lo.z - p.z < width * 0.03 || lo.z - p.z > width * 0.6 || p.z < base.z + rim {
                continue;
            }
            let mut eyes = vec![];
            let mut limit = hi.z;
            for (v, camera, index) in &views {
                if region.reference_frame != Some(v.frame)
                    && !region.source_frames.contains(&v.frame)
                {
                    continue;
                }
                let Some(z) = opening.clearance(p, v.eye) else {
                    continue;
                };
                if project(camera, p.into()).is_some_and(|(uv, _)| index.contains(uv)) {
                    eyes.push(v.eye);
                    limit = limit.min(z);
                }
            }
            if mv::camera_separation(p, eyes).is_ok() {
                hits.push((p, limit));
            }
        }
    }
    if hits.len() < 2
        || !hits
            .iter()
            .any(|(p, _)| (p - hits[0].0).xy().norm() > width * 0.1)
    {
        return None;
    }
    hits.sort_by(|a, b| a.0.z.total_cmp(&b.0.z));
    let floor = hits[hits.len() / 2].0.z;
    let lip = hits.iter().map(|(_, z)| *z).fold(hi.z, f64::min);
    let bottom = floor - rim * 0.25;
    if lip <= lo.z || bottom - rim <= base.z {
        return None;
    }
    let corners = |z: f64| {
        hull::Solid::box_vertices(
            a.base + V::z() * ((z + lip) * 0.5 - lo.z),
            V::new(a.dims.x, a.dims.y, lip - z),
        )
    };
    let faces = hull::Solid::triangles();
    let visible = corners(lo.z);
    let mut fit = 0.;
    for (_, camera, _) in &views {
        let mask = mv::View::new(camera, observations.get(&camera.frame_index)?)?;
        let iou = mv::mask_iou(&mask, &visible, &faces);
        if iou < 0.5 {
            return None;
        }
        fit += iou;
    }
    if fit / (views.len() as f64) < 0.70 {
        return None;
    }
    let held = a.track.held.camera();
    let mask = mv::View::new(&held, observations.get(&held.frame_index)?)?;
    let exposed = mv::mask_iou(&mask, &visible, &faces);
    let full = mv::mask_iou(&mask, &corners(bottom), &faces);
    if exposed < 0.55 || full < 0.55 {
        return None;
    }
    let gap = width * 0.002;
    let inset = Cut {
        low: lo - a.base + V::new(rim, rim, floor - lo.z),
        high: hi - a.base - V::new(rim, rim, 0.),
        bottom: bottom - lo.z,
        top: lip - lo.z,
        info: json!({"host":host.track.id,"landmarks":hits.len(),"exposed_iou":exposed,"depth":lip-floor}),
        score: Some(full),
    };
    let pocket = Cut {
        low: lo - host.base + V::new(-gap, -gap, bottom - lo.z - gap),
        high: hi - host.base + V::new(gap, gap, 0.),
        bottom: 0.,
        top: host.dims.z,
        info: json!({"insert":a.track.id}),
        score: None,
    };
    Some((inset, pocket))
}

pub(super) fn infer(
    accepted: &[Candidate],
    surfaces: &BTreeMap<&str, hull::Surface>,
    evidence: &backing::Evidence,
    inventory: &SemanticInventoryArtifact,
) -> BTreeMap<String, Cut> {
    let horizontal: Vec<_> = accepted
        .iter()
        .filter(|a| {
            let s = &surfaces[a.track.id];
            s.plane
                .as_ref()
                .is_some_and(|p| p.axis == 2 && p.front_sign > 0.)
                && !s.is_prism()
                && s.atlas.is_some()
        })
        .collect();
    let mut cuts = BTreeMap::new();
    for &a in &horizontal {
        for &host in &horizontal {
            if a.track.id == host.track.id
                || cuts.contains_key(a.track.id)
                || cuts.contains_key(host.track.id)
            {
                continue;
            }
            if let Some((inset, pocket)) = fit(a, host, evidence, inventory) {
                cuts.insert(a.track.id.to_string(), inset);
                cuts.insert(host.track.id.to_string(), pocket);
            }
        }
    }
    cuts
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_observations_through_the_opening_bound_the_lip() {
        for scale in [0.2, 3.] {
            let opening = Opening {
                low: V::new(-1., -1., 0.) * scale,
                high: V::new(1., 1., 0.2) * scale,
                rim: 0.1 * scale,
            };
            let eye = V::new(0., -3., 1.) * scale;
            let z = opening
                .clearance(V::new(0., 0., -0.25) * scale, eye)
                .unwrap();
            assert!((z / scale - 0.125).abs() < 1e-8);
            for p in [
                V::new(0., 0., -1.),
                V::new(0., 0., 0.1),
                V::new(0.98, 0., -0.1),
            ] {
                assert!(opening.clearance(p * scale, eye).is_none());
            }
        }
    }

    #[test]
    fn pocket_preserves_uv_seams_and_is_closed_with_outward_winding() {
        let dims = V::new(2., 2., 1.);
        let mut surface = hull::Surface {
            removed_vertices: 0,
            vertices: hull::Solid::box_vertices(V::z() * 0.5, dims),
            faces: hull::Solid::triangles(),
            colors: vec![],
            check: 1.,
            plane: None,
            profile: None,
            origin: crate::EvidenceOrigin::RevalidatedCompletion,
            atlas: Some(
                json!({"uv":(0..6).flat_map(|i|hull::tile_uv(i,256,4)).collect::<Vec<_>>()}),
            ),
        };
        let cut = Cut {
            low: V::new(-0.2, -0.5, 0.6),
            high: V::new(0.7, 0.3, 1.),
            bottom: 0.,
            top: 1.,
            info: Value::Null,
            score: None,
        };
        cut.apply(&mut surface, dims);
        let mut edges = std::collections::BTreeSet::new();
        let uv = surface.atlas.as_ref().unwrap()["uv"].as_array().unwrap();
        assert_eq!(uv.len(), 3 * surface.faces.len());
        let mut volume = 0.;
        for (face, coords) in surface.faces.iter().zip(uv.as_chunks::<3>().0) {
            let [a, b, c] = *face;
            for edge in [(a, b), (b, c), (c, a)] {
                assert!(edges.insert(edge));
            }
            let [a, b, c] = face.map(|i| V::from(surface.vertices[i as usize]));
            volume += a.dot(&b.cross(&c)) / 6.;
            let point = |i: usize| {
                V::new(
                    coords[i][0].as_f64().unwrap(),
                    coords[i][1].as_f64().unwrap(),
                    0.,
                )
            };
            assert!((point(1) - point(0)).cross(&(point(2) - point(0))).norm() > 1e-9);
        }
        assert!(edges.iter().all(|(a, b)| edges.contains(&(*b, *a))));
        assert!((volume - (4. - 0.9 * 0.8 * 0.4)).abs() < 1e-8);
    }
}
