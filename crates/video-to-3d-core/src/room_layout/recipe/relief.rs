//! Recover repeated narrow surface details without a class or a scale prior.
//! The plane and image support locate the marks. Their relief is inferred.
use super::*;
use crate::{
    multi_view_objects as mv,
    object_identity::{project, ObservationIndex},
    semantic_inventory::SemanticObservation,
};
use nalgebra::Vector2;
mod finish;
mod profile;
use profile::Profile;
mod ridges;
use ridges::Ridge;
type P = Vector2<f64>;
struct Face {
    origin: V,
    x: V,
    y: V,
    normal: V,
    step: f64,
    width: usize,
    height: usize,
}
impl Face {
    fn new(a: &Candidate, p: &hull::Plane) -> Option<Self> {
        let k = p.axis;
        let (u, v) = ((k + 1) % 3, (k + 2) % 3);
        let step = a.dims[u].max(a.dims[v]) / 240.;
        let width = (a.dims[u] / step).round() as usize;
        let height = (a.dims[v] / step).round() as usize;
        if width.min(height) < 24 {
            return None;
        }
        let normal = V::ith(k, p.front_sign);
        let origin = a.base + V::z() * a.dims.z * 0.5 + normal * a.dims[k] * 0.5
            - V::ith(u, a.dims[u] * 0.5)
            - V::ith(v, a.dims[v] * 0.5);
        Some(Self {
            origin,
            x: V::ith(u, 1.),
            y: V::ith(v, 1.),
            normal,
            step,
            width,
            height,
        })
    }
    fn point(&self, p: P) -> V {
        self.origin + (self.x * p.x + self.y * p.y) * self.step
    }
    fn sample(
        &self,
        v: &View,
        obs: &SemanticObservation,
        request: &ReconstructionRequest,
    ) -> Vec<u8> {
        let camera = v.camera();
        let index = ObservationIndex::new(obs);
        let frame = &request.frames[v.frame];
        let width = frame.width as usize;
        let luma = |x: usize, y: usize| {
            let i = 4 * (y * width + x);
            frame.rgba[i..i + 3]
                .iter()
                .map(|&b| f32::from(b))
                .sum::<f32>()
                / 3.
        };
        let mut image = vec![-1.; self.width * self.height];
        for (i, pixel) in image.iter_mut().enumerate() {
            let p = self.point(P::new(
                (i % self.width) as f64 + 0.5,
                (i / self.width) as f64 + 0.5,
            ));
            let Some(([x, y], _)) = project(&camera, p.into()) else {
                continue;
            };
            if x < 0.5
                || y < 0.5
                || x >= frame.width as f64 - 0.5
                || y >= frame.height as f64 - 0.5
                || !index.contains([x, y])
            {
                continue;
            }
            let (x, y) = (x - 0.5, y - 0.5);
            let (a, b) = (x as usize, y as usize);
            let (dx, dy) = (x.fract() as f32, y.fract() as f32);
            let row = |j| luma(a, j) * (1. - dx) + luma(a + 1, j) * dx;
            *pixel = row(b) * (1. - dy) + row(b + 1) * dy;
        }
        ridges::response(self.width, &image)
    }
    fn check(&self, r: &Ridge, profile: Profile, v: &View, scores: &[u8]) -> f64 {
        // Project the proposed arch back onto the support along the
        // validation rays. A bright mark elsewhere on the plane cannot vote.
        let mut matches = 0;
        let mut peak = 0;
        for i in 0..11 {
            let p = profile.point(self, r, i as f64 / 10.);
            let Some(q) = self.rectify(v.eye, p) else {
                return 0.;
            };
            let x = q.x.floor() as isize;
            let y = q.y.floor() as isize;
            if x < 2 || y < 2 || x + 2 >= self.width as isize || y + 2 >= self.height as isize {
                return 0.;
            }
            let mut best = 0;
            for row in y - 2..=y + 2 {
                let j = row as usize * self.width + x as usize;
                best = best.max(*scores[j - 2..=j + 2].iter().max().unwrap());
            }
            peak = peak.max(best);
            matches += usize::from(best >= 10);
        }
        if peak < 28 {
            return 0.;
        }
        matches as f64 / 11.
    }
}

pub(super) struct Parts {
    pub meshes: Vec<Value>,
    pub evidence: Vec<Value>,
    pub bounds: Vec<[f64; 6]>,
}

impl Face {
    fn mesh(&self, r: &Ridge, profile: Profile, base: V) -> Option<hull::Mesh> {
        let direction = self.x * r.axis.x + self.y * r.axis.y;
        let curve = (0..=24)
            .map(|i| profile.arc(r, i as f64 / 24.))
            .collect::<Vec<_>>();
        hull::tube(
            &curve,
            self.point(r.center + profile.offset) - base,
            direction.cross(&self.normal),
            direction,
            self.step,
            true,
        )
    }

    fn contained(&self, eye: V, p: V) -> bool {
        let Some(q) = self.rectify(eye, p) else {
            return false;
        };
        (1. ..self.width as f64 - 1.).contains(&q.x)
            && (1. ..self.height as f64 - 1.).contains(&q.y)
    }
}

pub(super) fn infer(
    a: &Candidate,
    surface: &mut hull::Surface,
    request: &ReconstructionRequest,
    inventory: &SemanticInventoryArtifact,
) -> Option<Parts> {
    let plane = surface.plane.as_ref()?;
    if surface.profile.is_some()
        && !matches!(
            surface.profile,
            Some(hull::Profile::Outline { sides: None, .. })
        )
        || plane.span.is_some()
        || plane.panel.is_some()
        || plane.surface_detail
        || surface.atlas.is_none()
    {
        return None;
    }
    let face = Face::new(a, plane)?;
    let t = a.track;
    let track = inventory.tracks.iter().find(|r| r.id == t.id)?;
    let obs = inventory
        .observations
        .iter()
        .filter(|o| track.observations.contains(&o.id))
        .map(|o| (o.frame_index, o))
        .collect::<BTreeMap<_, _>>();
    let center = a.base + V::z() * a.dims.z * 0.5 + face.normal * a.dims[plane.axis] * 0.5;
    let visible = |v: &View| face.normal.dot(&(v.eye - center).normalize()) > 0.4;
    if !visible(&t.held) {
        return None;
    }
    let views = t.views.iter().filter(|v| visible(v)).collect::<Vec<_>>();
    if views.len() < 3 {
        return None;
    }
    let scores = views
        .iter()
        .map(|v| face.sample(v, obs[&v.frame], request))
        .collect::<Vec<_>>();
    let detected = ridges::detect(face.width, &scores);
    if detected.len() < 2 {
        return None;
    }
    let held = face.sample(&t.held, obs[&t.held.frame], request);
    let mut details = vec![];
    for r in &detected {
        let p = face.point(r.center);
        let fit = profile::estimate(&face, r, &views, &scores, &t.held, &held);
        let profile = fit
            .as_ref()
            .map_or_else(|| Profile::prior(r), |f| f.profile);
        let check = face.check(r, profile, &t.held, &held);
        let support = r
            .support
            .iter()
            .copied()
            .filter(|&j| face.check(r, profile, views[j], &scores[j]) >= 0.6)
            .collect::<Vec<_>>();
        if check < 0.72
            || support.len() < 3
            || mv::camera_separation(p, support.iter().map(|&j| views[j].eye)).is_err()
        {
            continue;
        }
        let Some((vertices, faces)) = face.mesh(r, profile, a.base) else {
            continue;
        };
        if !vertices
            .iter()
            .all(|&p| face.contained(t.held.eye, V::from(p) + a.base))
        {
            continue;
        }
        let evidence = json!({
            "profile": if profile.rounded_bar {"rounded_bar"} else {"elliptical"},
            "rise":profile.rise*face.step, "radius":r.radius*face.step,
            "contact_span":(r.length-2.*r.radius)*face.step,
            "fit_frames":support.iter().map(|&i| views[i].frame).collect::<Vec<_>>(),
            "held_support":check,"held_frame":t.held.frame,
            "parallax_fit":fit.map(|f|json!({"cross_shift_cells":f.parallax,"gain":f.gain,"held_gain":f.held_gain,
                "frames":r.support.iter().map(|&i| views[i].frame).collect::<Vec<_>>() }))
        });
        details.push((r, evidence, vertices, faces));
    }
    let keep = details
        .iter()
        .map(|d| details.iter().any(|e| d.0.matches(e.0)))
        .collect::<Vec<_>>();
    let mut detected = details
        .into_iter()
        .zip(keep)
        .filter_map(|(d, k)| k.then_some(d))
        .collect::<Vec<_>>();
    if detected.is_empty() {
        return None;
    }
    let mut parts = Parts {
        meshes: vec![],
        evidence: vec![],
        bounds: vec![],
    };
    let k = plane.axis;
    let size = P::new(a.dims[(k + 1) % 3], a.dims[(k + 2) % 3]) / face.step;
    let tile = 2 * k + usize::from(plane.front_sign > 0.);
    hull::separate(surface.atlas.as_mut()?, tile, |side, pixels| {
        for (r, mut evidence, vertices, faces) in detected.drain(..) {
            let tone = finish::separate(size, plane.front_sign < 0., side, pixels, r);
            let mut lo = V::repeat(f64::INFINITY);
            let mut hi = -lo;
            for &v in &vertices {
                let p = V::from(v) + a.base;
                lo = lo.inf(&p);
                hi = hi.sup(&p);
            }
            parts.bounds.push([lo.x, lo.y, lo.z, hi.x, hi.y, hi.z]);
            parts.evidence.push(evidence.clone());
            evidence["colors"] = json!(vec![tone; vertices.len()]);
            evidence["vertices"] = json!(vertices);
            evidence["faces"] = json!(faces);
            evidence["origin"] = json!(crate::EvidenceOrigin::RevalidatedCompletion);
            parts.meshes.push(evidence);
        }
    })?;
    Some(parts)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (Face, Ridge) {
        let face = Face {
            origin: V::zeros(),
            x: V::x(),
            y: V::y(),
            normal: V::z(),
            step: 0.01,
            width: 100,
            height: 100,
        };
        let ridge = Ridge {
            center: P::repeat(50.),
            axis: P::x(),
            length: 24.,
            radius: 2.,
            support: vec![0, 1, 2],
        };
        (face, ridge)
    }
    #[test]
    fn inferred_arch_is_closed_and_both_feet_contact_the_measured_plane() {
        let (face, r) = fixture();
        let (vertices, triangles) = face.mesh(&r, Profile::prior(&r), V::zeros()).unwrap();
        let mut edges = std::collections::BTreeSet::new();
        for [a, b, c] in triangles {
            for pair in [(a, b), (b, c), (c, a)] {
                assert!(edges.insert(pair));
            }
        }
        assert!(edges.iter().all(|&(i, j)| edges.contains(&(j, i))));
        for p in &vertices {
            assert!(p[2] >= -1e-10, "{p:?}");
        }
        for x in [0.4, 0.6] {
            assert!(vertices
                .iter()
                .any(|p| (p[0] - x).abs() < 1e-8 && p[2].abs() < 1e-8));
        }
    }

    #[test]
    fn raised_grip_needs_cross_view_parallax_and_independent_support() {
        let (face, mut r) = fixture();
        r.support = (0..4).collect();
        let camera = |frame, y| View {
            frame,
            eye: V::new(0.5, y, 1.),
            rotation: M::identity(),
            size: [100.; 2],
            f: 100.,
            bounds: [0.; 4],
        };
        let views = [
            camera(0, -0.5),
            camera(1, 0.),
            camera(2, 1.),
            camera(3, 1.5),
        ];
        let held = camera(4, 1.25);
        let refs = views.iter().collect::<Vec<_>>();
        let render = |eye: V, rise: f64| {
            // A straight middle with two quarter-circle bends, sampled
            // independently of the optimizer and projected through each eye.
            let mut field = vec![0u8; 10000];
            for i in 0..=200 {
                let x = (i as f64 - 100.) * 0.001;
                let d = (x.abs() + rise - 0.1).max(0.);
                let h = (rise * rise - d * d).max(0.).sqrt();
                let p = V::new(0.5 + x, 0.5, h);
                let q = eye + (p - eye) * (eye.z / (eye.z - h));
                let (u, v) = ((q.x * 100.) as usize, (q.y * 100.) as usize);
                field[100 * v + u] = 60;
            }
            field
        };
        let images = |h| views.iter().map(|v| render(v.eye, h)).collect::<Vec<_>>();
        let marks = images(0.0475);
        let check = render(held.eye, 0.0475);
        let fit = profile::estimate(&face, &r, &refs, &marks, &held, &check).unwrap();
        assert!(fit.profile.rounded_bar);
        assert!((fit.profile.rise - 4.75).abs() < 0.6);
        assert!(fit.held_gain > 1.);
        assert!(
            profile::estimate(&face, &r, &refs, &marks, &held, &render(held.eye, 0.)).is_none()
        );
        assert!(profile::estimate(&face, &r, &refs, &images(0.), &held, &check).is_none());
        assert!(profile::estimate(&face, &r, &[&views[0]; 4], &marks, &held, &check).is_none());
        let (mesh, _) = face.mesh(&r, fit.profile, V::zeros()).unwrap();
        assert!(mesh.iter().all(|v| v[2] >= -1e-10));
        assert_eq!(mesh.iter().filter(|v| v[2].abs() < 1e-10).count(), 32);
    }

    #[test]
    fn check_view_must_support_the_reprojected_line() {
        let (face, r) = fixture();
        let v = View {
            frame: 4,
            eye: V::new(0.5, 0.5, 2.),
            rotation: M::identity(),
            size: [100.; 2],
            f: 100.,
            bounds: [0.; 4],
        };
        let mut scores = vec![0; 10000];
        scores[5039..5061].fill(42);
        assert!(face.check(&r, Profile::prior(&r), &v, &scores) > 0.9);
        scores.rotate_right(1000);
        assert_eq!(face.check(&r, Profile::prior(&r), &v, &scores), 0.);
    }
}
