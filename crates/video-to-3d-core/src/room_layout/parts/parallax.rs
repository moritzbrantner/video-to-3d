//! Measure a part relative to its immediate surroundings. The parent mesh
//! supplies an orientation, never an assumed gap or a component shape.
use super::*;
use crate::object_identity::ObservationIndex;
use correspondence::Sample;
mod sweep;

pub(super) struct Parent<'a> {
    base: V,
    size: V,
    surface: &'a hull::Surface,
    roots: BTreeMap<usize, ObservationIndex<'a>>,
}

#[derive(Clone, Copy)]
struct Plane {
    n: V,
    origin: V,
}

impl<'a> Parent<'a> {
    pub fn new(
        a: &catalog::Candidate,
        surface: &'a hull::Surface,
        crops: &BTreeMap<usize, Crop<'a>>,
    ) -> Self {
        Self {
            base: a.base + V::z() * a.dims.z * 0.5,
            size: a.dims,
            surface,
            roots: crops
                .iter()
                .map(|(&id, c)| (id, ObservationIndex::new(c.root)))
                .collect(),
        }
    }

    // Nearest triangle on the parent along the mean fitting ray. Avoid
    // extrapolating the tangent of a small facet over a large part.
    fn plane(&self, eye: V, center: V, span: f64) -> Option<Plane> {
        let ray = (center - eye).try_normalize(1e-9)?;
        let mut nearest = f64::INFINITY;
        let mut plane = None;
        for face in &self.surface.faces {
            let [a, b, c] = face.map(|i| {
                self.base + V::from(self.surface.vertices[i as usize]).component_mul(&self.size)
            });
            let (u, v) = (b - a, c - a);
            let cross = u.cross(&v);
            let det = cross.dot(&ray);
            if det.abs() < 1e-12 {
                continue;
            }
            let distance = cross.dot(&(a - eye)) / det;
            if distance <= 0. || distance >= nearest {
                continue;
            }
            let p = eye + ray * distance;
            let x = (p - a).cross(&v).dot(&ray) / det;
            let y = u.cross(&(p - a)).dot(&ray) / det;
            if x.min(y) < -1e-8 || x + y > 1.00000001 {
                continue;
            }
            nearest = distance;
            let n = cross.normalize() * -det.signum();
            plane =
                (n.dot(&ray) < -0.1 && cross.norm() >= span * span && (p - center).norm() <= span)
                    .then_some(Plane { n, origin: p });
        }
        plane
    }

    pub fn measure(
        &self,
        samples: &[&Sample],
        masks: &[mv::View<'_>],
        frames: &[mv::FramePixels<'_>],
        mesh: &mut mv::HullMesh,
    ) -> Value {
        let held = samples.len() / 2;
        let eye = samples
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != held)
            .map(|(_, s)| s.view.eye)
            .sum::<V>()
            / (samples.len() - 1) as f64;
        let center =
            mesh.vertices.iter().map(|&p| V::from(p)).sum::<V>() / mesh.vertices.len() as f64;
        let radius = mesh
            .vertices
            .iter()
            .map(|&p| (V::from(p) - center).norm())
            .fold(0., f64::max);
        let Some(plane) = self.plane(eye, center, 2. * radius) else {
            return json!({"status":"no local plane"});
        };
        let images = samples
            .iter()
            .enumerate()
            .map(|(i, s)| sweep::Image {
                camera: s.view.camera(),
                eye: s.view.eye,
                frame: &frames[i],
                parent: &self.roots[&s.view.frame],
                mask: masks[i].pixels(),
                bounds: s.obs.bbox,
            })
            .collect::<Vec<_>>();
        let sweep::Result { mut report, raised } =
            sweep::measure(&images, plane, center, radius, held);
        if let Some(band) = raised {
            let trial = refine(plane, band, masks, frames, mesh);
            if trial["accepted"] == true {
                let heights = mesh
                    .vertices
                    .iter()
                    .map(|&v| (V::from(v) - plane.origin).dot(&plane.n));
                let outside = heights.clone().filter(|&d| d > 0.).count();
                // Only attach a region that meets the fitted surface with
                // most of its geometry in front. Deeper bodies stay separate.
                // The atlas projects onto the six bounding planes. A tangent
                // on an interior or inclined face cannot use that texture map.
                let axis = plane.n.iamax();
                let face = self.base[axis] + plane.n[axis].signum() * self.size[axis] * 0.5;
                if outside * 2 > mesh.vertices.len()
                    && outside < mesh.vertices.len()
                    && plane.n[axis].abs() > 0.999
                    && (plane.origin[axis] - face).abs() <= self.size.max() * 1e-6
                {
                    report["contact_tile"] = json!(2 * axis + usize::from(plane.n[axis] > 0.));
                }
            }
            report["geometry"] = trial;
        }
        report["normal"] = json!(plane.n.as_slice());
        report
    }
}

#[cfg(test)]
mod tests;

// Reuse the same occupancy grid and surface validation with one extra
// constraint. Silhouettes, including their holes, still decide the outline.
fn refine(
    plane: Plane,
    band: sweep::Band,
    masks: &[mv::View<'_>],
    frames: &[mv::FramePixels<'_>],
    mesh: &mut mv::HullMesh,
) -> Value {
    let origin = plane.n.dot(&plane.origin);
    let held = masks.len() / 2;
    let score = |m: &mv::HullMesh| hull::training_iou(masks, &m.vertices, &m.triangles);
    let extent = |m: &mv::HullMesh| {
        let (lo, hi) = m
            .vertices
            .iter()
            .map(|&p| plane.n.dot(&V::from(p)))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), d| {
                (lo.min(d), hi.max(d))
            });
        hi - lo
    };
    let before = extent(mesh);
    let baseline = score(mesh);
    let [front, back] = band.heights;
    // Find the narrowest interval that preserves the fitting silhouettes.
    // Only the selected interval’s check score may veto the result.
    let mut best_fit = 0f64;
    let center = mesh.vertices.iter().map(|&v| V::from(v)).sum::<V>() / mesh.vertices.len() as f64;
    let taper = mv::Taper::oblique(masks, center, plane.n);
    for step in 0..=4 {
        let margin = band.tolerance * step as f64 / 4.;
        let clip = mv::DepthInterval {
            normal: plane.n,
            min: origin + back - margin,
            max: origin + front + margin,
            taper,
        };
        let mut trial = mv::HullOutcome::default();
        if mv::reconstruct_one(
            masks,
            &[],
            false,
            &mut trial,
            frames,
            mv::Carving::Intersection { clip: Some(clip) },
        )
        .is_err()
        {
            continue;
        }
        let Some(candidate) = trial.mesh else {
            continue;
        };
        let fit = score(&candidate);
        best_fit = best_fit.max(fit);
        if fit < 0.55 || fit + 0.05 < baseline {
            continue;
        }
        let after = extent(&candidate);
        let check = |m: &mv::HullMesh| mv::mask_iou(&masks[held], &m.vertices, &m.triangles);
        let reserved = [check(mesh), check(&candidate)];
        let closed = single_surface(&candidate.triangles, candidate.vertices.len());
        let accepted = closed
            && candidate.validation.verdict == PlacementVerdict::Accepted
            && after < before
            && reserved[1] >= 0.55
            && reserved[1] + 0.05 >= reserved[0];
        if accepted {
            *mesh = candidate;
        }
        return json!({"accepted":accepted,"fit_iou":[baseline,fit],"check_iou":reserved,
            "closed":closed,"compact":taper.is_some(),"margin":margin,"previous_extent":before,"proposed_extent":after});
    }
    json!({"accepted":false,"reason":"insufficient silhouette support","fit_iou":[baseline,best_fit]})
}

// Each vertex of an editable solid must have one oriented fan of faces.
// Crossing edges, open seams and two fans that just touch all fail.
fn single_surface(faces: &[[u32; 3]], count: usize) -> bool {
    if count < 4 {
        return false;
    }
    let mut links = vec![Vec::new(); count];
    for &[a, b, c] in faces {
        for (i, u, v) in [(a, b, c), (b, c, a), (c, a, b)] {
            links[i as usize].push((u, v));
        }
    }
    let mut seen = vec![false; count];
    let mut stack = vec![0usize];
    while let Some(i) = stack.pop() {
        if std::mem::replace(&mut seen[i], true) {
            continue;
        }
        let fan = &mut links[i];
        if fan.len() < 3 {
            return false;
        }
        let (first, mut next) = fan.pop().unwrap();
        while next != first {
            stack.push(next as usize);
            let mut candidates = fan.iter().enumerate().filter(|(_, pair)| pair.0 == next);
            let Some((index, _)) = candidates.next() else {
                return false;
            };
            if candidates.next().is_some() {
                return false;
            }
            next = fan.swap_remove(index).1;
        }
        if !fan.is_empty() {
            return false;
        }
        stack.push(first as usize);
    }
    seen.into_iter().all(|v| v)
}
