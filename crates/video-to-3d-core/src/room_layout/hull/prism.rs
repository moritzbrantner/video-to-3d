//! Test whether a fitted plane has a nonrectangular boundary. Silhouette
//! tangents constrain an extrusion on both end planes, even in oblique views.
use super::*;
use nalgebra::Vector2;
type P = Vector2<f64>;
const DIRECTIONS: usize = 32;

fn direction(i: usize) -> P {
    let (y, x) = (std::f64::consts::TAU * i as f64 / DIRECTIONS as f64).sin_cos();
    P::new(x, y)
}

// In normalized face coordinates each side of the starting box has length one.
// A clipped image or a ray parallel to the face cannot bound its silhouette.
fn limits(view: &View, mask: &SemanticMask, lo: V, size: V, k: usize) -> Option<[f64; DIRECTIONS]> {
    let [l, t, r, b] = view.bounds;
    if l < 1. || t < 1. || r > view.size[0] - 1. || b > view.size[1] - 1. {
        return None;
    }
    let eye = (view.eye - lo).component_div(&size);
    if (0.0..=1.0).contains(&eye[k]) {
        return None;
    }
    let mut bounds = [[f64::NEG_INFINITY; DIRECTIONS]; 2];
    let dirs: [P; DIRECTIONS] = std::array::from_fn(direction);
    for (row, left, right) in outer_rows(mask) {
        for x in [left, right] {
            for y in [row, row + 1] {
                let ray = view.rotation.transpose()
                    * V::new(
                        x as f64 - view.size[0] * 0.5,
                        y as f64 - view.size[1] * 0.5,
                        view.f,
                    );
                if ray[k].abs() < 0.1 * ray.norm() || ray[k] * eye[k] >= 0. {
                    return None;
                }
                let ray = ray.component_div(&size);
                for (cap, bound) in bounds.iter_mut().enumerate() {
                    let p = eye + ray * ((cap as f64 - eye[k]) / ray[k]);
                    let point = P::new(p[(k + 1) % 3], p[(k + 2) % 3]);
                    for (dst, d) in bound.iter_mut().zip(&dirs) {
                        *dst = dst.max(d.dot(&point));
                    }
                }
            }
        }
    }
    Some(std::array::from_fn(|i| bounds[0][i].min(bounds[1][i])))
}

fn outline(views: &[[f64; DIRECTIONS]]) -> Option<Vec<P>> {
    if views.len() < 3 {
        return None;
    }
    let mut ring = vec![P::zeros(), P::x(), P::repeat(1.), P::y()];
    for i in 0..DIRECTIONS {
        // A cut must be supported by at least three quarters of views.
        let d = direction(i);
        let mut offsets = views.iter().map(|v| v[i]).collect::<Vec<_>>();
        offsets.sort_unstable_by(f64::total_cmp);
        let limit = offsets[views.len() - 1 - views.len() / 4];
        if !limit.is_finite() {
            return None;
        }
        let mut clipped = vec![];
        let mut a = *ring.last()?;
        for &b in &ring {
            let (da, db) = (a.dot(&d) - limit, b.dot(&d) - limit);
            if (da > 0.) != (db > 0.) {
                clipped.push(a + (b - a) * (da / (da - db)));
            }
            if db <= 0. {
                clipped.push(b);
            }
            a = b;
        }
        ring = clipped;
    }
    ring.dedup_by(|a, b| (*a - *b).norm() < 1e-5);
    if (*ring.first()? - *ring.last()?).norm() < 1e-5 {
        ring.pop();
    }
    let area = ring
        .iter()
        .zip(ring.iter().cycle().skip(1))
        .map(|(a, b)| a.perp(b))
        .sum::<f64>()
        * 0.5;
    (ring.len() >= 3 && (0.50..0.985).contains(&area)).then_some(ring)
}

fn extrude(ring: &[P], lo: V, size: V, k: usize) -> Mesh {
    let n = ring.len() as u32;
    let mut vertices = vec![];
    let mut triangles = vec![];
    for cap in [0., 1.] {
        for p in ring {
            let mut v = V::zeros();
            v[k] = cap;
            v[(k + 1) % 3] = p.x;
            v[(k + 2) % 3] = p.y;
            vertices.push((lo + size.component_mul(&v)).into());
        }
    }
    for i in 1..n - 1 {
        triangles.extend([[0, i + 1, i], [n, n + i, n + i + 1]]);
    }
    for i in 0..n {
        let j = (i + 1) % n;
        triangles.extend([[i, j, j + n], [i, j + n, i + n]]);
    }
    (vertices, triangles)
}

pub(super) struct Refinement {
    pub mesh: mv::HullMesh,
    pub score: f64,
    pub check: f64,
    pub sides: Option<usize>,
}
pub(super) fn fit(
    candidate: &planar::Candidate,
    views: &[View],
    masks: &[mv::View<'_>],
    checked: &[(&SemanticObservation, &FrameCamera)],
    points: &[[f64; 3]],
) -> Option<Refinement> {
    let plane = &candidate.plane;
    if plane.span.is_some() || !plane.occluded_frames.is_empty() || plane.floor_contact {
        return None;
    }
    let lo = V::from(candidate.mesh.vertices[0]);
    let size = V::from(candidate.mesh.vertices[7]) - lo;
    let held = views.len() / 2;
    let fitting = || (0..views.len()).filter(|&i| i != held);
    let bounds = fitting()
        .filter_map(|i| limits(&views[i], checked[i].0.mask.as_ref()?, lo, size, plane.axis))
        .collect::<Vec<_>>();
    let ring = outline(&bounds)?;
    // A shifted straight edge can look like several clipped corners.
    // Fit the four edges at the same depth before crediting a bevel.
    let mut low = lo;
    let mut high = lo + size;
    let mut score = candidate.score;
    let faces = Solid::triangles();
    for step in [0.08, 0.04, 0.02, 0.01] {
        for k in (0..3).filter(|&k| k != plane.axis) {
            for side in [false, true] {
                for sign in [-1., 1.] {
                    let mut a = low;
                    let mut b = high;
                    let edge = if side { &mut b } else { &mut a };
                    edge[k] += size[k] * step * sign;
                    let corners = Solid::box_vertices((a + b) * 0.5, b - a);
                    let q = training_iou(masks, &corners, &faces);
                    if q > score {
                        low = a;
                        high = b;
                        score = q;
                    }
                }
            }
        }
    }
    let corners = Solid::box_vertices((low + high) * 0.5, high - low);
    let (vertices, triangles) = extrude(&ring, lo, size, plane.axis);
    // Compare the competitors on the same fitting masks. Reserve the middle
    // view for validation. A new corner needs repeated evidence of its own.
    let polygon = training_iou(masks, &vertices, &triangles) >= score + 0.015
        && fitting()
            .filter(|&i| {
                mv::mask_iou(&masks[i], &vertices, &triangles)
                    > mv::mask_iou(&masks[i], &corners, &faces) + 0.005
            })
            .count()
            * 3
            >= (views.len() - 1) * 2;
    let (vertices, triangles, sides) = if polygon {
        (vertices, triangles, Some(ring.len()))
    } else if score >= candidate.score + 0.015 {
        (corners, faces, None)
    } else {
        return None;
    };
    let wins = fitting()
        .filter(|&i| {
            mv::mask_iou(&masks[i], &vertices, &triangles)
                > mv::mask_iou(
                    &masks[i],
                    &candidate.mesh.vertices,
                    &candidate.mesh.triangles,
                ) + 0.005
        })
        .count();
    if wins * 3 < (views.len() - 1) * 2 {
        return None;
    }
    let (mesh, score, check) = validate_profile(
        views,
        masks,
        checked,
        points,
        candidate.score + 0.015,
        vertices,
        triangles,
    )?;
    Some(Refinement {
        mesh,
        score,
        check,
        sides,
    })
}

#[cfg(test)]
mod tests {
    use super::super::tests::{rectangle, view};
    use super::*;

    fn boundary(frame: usize, inset: impl Fn(u64) -> u64) -> [f64; DIRECTIONS] {
        let v = view(frame);
        let obs = trimmed(&v, inset);
        limits(
            &v,
            obs.mask.as_ref().unwrap(),
            V::new(-0.8, -1., 4.),
            V::new(1.6, 2., 0.04),
            2,
        )
        .unwrap()
    }

    fn trimmed(v: &View, inset: impl Fn(u64) -> u64) -> SemanticObservation {
        let mut obs = rectangle(v);
        let mask = obs.mask.as_mut().unwrap();
        let mut counts = vec![];
        let mut end = 0;
        for row in 0..50 {
            let trim = inset(row);
            let start = (23 + row) * 96 + v.bounds[0] as u64 + trim;
            counts.extend([start - end, 40 - 2 * trim]);
            end = start + 40 - 2 * trim;
        }
        counts.push(96 * 96 - end);
        mask.counts = counts;
        obs
    }

    #[test]
    fn clipped_outline_beats_a_refitted_box_without_reading_the_check_mask() {
        let run = |plain_check: bool| {
            super::super::tests::reconstruct_face(1., 255, 0., false, true, |v| {
                if plain_check && v.frame == 2 {
                    return rectangle(v);
                }
                trimmed(v, |y| 11u64.saturating_sub(y.min(49 - y)))
            })
            .unwrap()
        };
        let (fit, mesh) = run(false);
        let (_, other) = run(true);
        assert!(mesh.is_prism(), "{:?} {}", fit, mesh.vertices.len());
        assert!(mesh.check > 0.95, "{}", mesh.check);
        assert_eq!(mesh.vertices, other.vertices);
        assert_eq!(mesh.faces, other.faces);
        assert!(other.check < mesh.check);
        assert_eq!(
            mesh.atlas.unwrap()["uv"].as_array().unwrap().len(),
            mesh.faces.len() * 3
        );
    }

    #[test]
    fn one_cut_mask_cannot_round_a_rectangle() {
        let cut = boundary(1, |y| 12u64.saturating_sub(y.min(49 - y)));
        assert!(outline(&[cut, cut]).is_none());
        assert!(outline(&[
            cut,
            boundary(0, |_| 0),
            boundary(3, |_| 0),
            boundary(4, |_| 0)
        ])
        .is_none());
    }

    #[test]
    fn distinct_outlines_form_closed_outward_wound_meshes_at_any_axis() {
        for shape in [|y: u64| 12u64.saturating_sub(y.min(49 - y)), |y: u64| y / 4] {
            let measurements = [0, 1, 3, 4].map(|i| boundary(i, shape));
            let ring = outline(&measurements).unwrap();
            assert!(ring.len() >= 4);
            for k in 0..3 {
                let (vertices, faces) = extrude(&ring, V::repeat(-0.5), V::repeat(1.), k);
                let mut edges = BTreeMap::new();
                for f in faces {
                    let [a, b, c] = f.map(|i| V::from(vertices[i as usize]));
                    assert!((b - a).cross(&(c - a)).dot(&a) > 1e-12);
                    for i in 0..3 {
                        *edges.entry((f[i], f[(i + 1) % 3])).or_insert(0) += 1;
                    }
                }
                assert!(edges
                    .iter()
                    .all(|(&(i, j), &n)| n == 1 && edges.get(&(j, i)) == Some(&1)));
            }
        }
    }
}
