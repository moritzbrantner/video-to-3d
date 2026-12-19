//! Check how the inferred surfaces constrain nearby bodies and the room frame.
use super::*;

impl Solution<'_> {
    pub(super) fn level(&self) -> Option<(M, f64)> {
        if self.grounded || self.tracks.iter().any(|t| t.spec.fit != Mode::Hull) {
            return None;
        }
        let spans = self
            .tracks
            .iter()
            .filter_map(|t| {
                let (axis, grade) = self.surfaces[t.id].plane.as_ref()?.span.as_ref()?.grade?;
                Some((axis, grade, &t.free))
            })
            .collect::<Vec<_>>();
        axes::consensus(&spans)
    }

    // A small object can be tilted relative to the room. Keep its original
    // geometry in the new basis when refitting it to the axes loses mask
    // agreement. Camera rays, texture coordinates and projected scores
    // are invariant to the shared rigid change of coordinates.
    pub(super) fn keep_stronger_faces(&mut self, next: &mut Self, rotation: M) {
        for t in &self.tracks {
            let Some(n) = next.tracks.iter_mut().find(|n| n.id == t.id) else {
                continue;
            };
            let (Some(old), Some(new)) = (self.surfaces.get_mut(t.id), next.surfaces.get_mut(t.id))
            else {
                continue;
            };
            if !retain_face(t, n, old, new) {
                continue;
            }
            std::mem::swap(old, new);
            n.free = reorient(&t.free, &mut new.vertices, rotation);
        }
    }

    pub(super) fn preserves_tracks(&self, next: &Self) -> bool {
        self.tracks.iter().all(|t| {
            next.tracks.iter().any(|n| {
                t.id == n.id
                    && ((n.free.score >= t.free.score - 0.05
                        && next.surfaces[t.id].check >= self.surfaces[t.id].check - 0.05)
                        || retain_face(t, n, &self.surfaces[t.id], &next.surfaces[t.id]))
            })
        })
    }
}

fn retain_face(t: &Track, n: &Track, old: &hull::Surface, new: &hull::Surface) -> bool {
    old.plane.as_ref().is_some_and(|p| p.span.is_none())
        && n.free.score < t.free.score
        && old.check >= new.check
        && n.held.frame == t.held.frame
        && n.views
            .iter()
            .map(|v| v.frame)
            .eq(t.views.iter().map(|v| v.frame))
}

fn reorient(original: &Fit, vertices: &mut [[f64; 3]], rotation: M) -> Fit {
    let mut placed = original.clone();
    placed.center = rotation * original.center;
    placed.size = rotation.abs() * original.size;
    placed.scale = placed.size.max();
    for p in vertices {
        *p = (rotation * V::from(*p).component_mul(&original.size))
            .component_div(&placed.size)
            .into();
    }
    placed
}

#[test]
fn adjusting_the_frame_keeps_face_vertices_at_the_same_camera_positions() {
    let original = Fit {
        center: V::new(-1., 2., 3.),
        size: V::new(0.5, 2., 0.035),
        scale: 2.,
        score: 0.87,
        angle: 0,
    };
    let mut points = hull::Solid::box_vertices(V::zeros(), V::repeat(1.));
    let before = hull::Solid::box_vertices(original.center, original.size);
    let r = nalgebra::Rotation3::from_euler_angles(0.03, 0., 0.).into_inner();
    let placed = reorient(&original, &mut points, r);
    for (p, q) in points.into_iter().zip(before) {
        let v = V::from(p).component_mul(&placed.size) + placed.center;
        assert!((r.transpose() * v - V::from(q)).norm() < 1e-10);
    }
}

// A silhouette can extrude down a viewing ray through a separately
// measured support. Check the actual carved vertices inside the panel
// footprint so an adjacent object can still extend underneath it.
pub(super) fn straddles(fit: &Fit, vertices: &[[f64; 3]], panel: &Fit) -> bool {
    let dz = panel.center.z - fit.center.z;
    if dz.abs() > fit.size.z * 0.35 {
        return false;
    }
    let mut above = 0;
    let mut below = 0;
    for &p in vertices {
        let v = V::from(p).component_mul(&fit.size) + (fit.center - panel.center);
        if (0..2).all(|k| v[k].abs() < 0.45 * panel.size[k]) {
            if v.z > panel.size.z * 2. {
                above += 1;
            }
            if v.z < -panel.size.z * 2. {
                below += 1;
            }
        }
    }
    above.min(below) * 10 > vertices.len()
}

#[cfg(test)]
mod contact_tests {
    use super::*;
    #[test]
    fn rejects_a_body_crossing_a_span_but_keeps_adjacent_and_seated_bodies() {
        let mut a = Fit {
            center: V::zeros(),
            size: V::repeat(1.),
            scale: 1.,
            score: 1.,
            angle: 0,
        };
        let panel = Fit {
            size: V::new(1.5, 2., 0.05),
            ..a.clone()
        };
        let vs = hull::Solid::box_vertices(V::zeros(), a.size);
        assert!(straddles(&a, &vs, &panel));
        a.center.z = 0.5;
        assert!(!straddles(&a, &vs, &panel));
        a.center = V::x() * 1.25;
        assert!(!straddles(&a, &vs, &panel));
    }
}
