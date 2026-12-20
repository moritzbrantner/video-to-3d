//! A clipped silhouette can leave floating islands far from the main body.
//! Return a replacement only when a single connected component dominates.
use super::{section, surface_nets, TriangleSurface};

pub(crate) fn dominant(vertices: &[[f64; 3]], faces: &[[u32; 3]]) -> Option<TriangleSurface> {
    let mut groups = (0..vertices.len()).collect::<Vec<_>>();
    fn root(groups: &mut [usize], mut x: usize) -> usize {
        while groups[x] != x {
            groups[x] = groups[groups[x]];
            x = groups[x];
        }
        x
    }
    for &[a, b, c] in faces {
        let r = root(&mut groups, a as usize);
        for i in [b, c] {
            let other = root(&mut groups, i as usize);
            groups[other] = r;
        }
    }
    let mut sizes = vec![0; groups.len()];
    for i in 0..groups.len() {
        let r = root(&mut groups, i);
        sizes[r] += 1;
    }
    let (main, &n) = sizes.iter().enumerate().max_by_key(|(_, n)| *n)?;
    if n == vertices.len() || n * 4 < vertices.len() * 3 {
        return None;
    }
    let mut points = Vec::with_capacity(n);
    let mut indices = vec![None; groups.len()];
    for (i, &p) in vertices.iter().enumerate() {
        if root(&mut groups, i) == main {
            indices[i] = Some(points.len() as u32);
            points.push(p);
        }
    }
    let triangles = faces
        .iter()
        .filter_map(|&[a, b, c]| {
            Some([
                indices[a as usize]?,
                indices[b as usize]?,
                indices[c as usize]?,
            ])
        })
        .collect();
    Some((points, triangles))
}

// Each vertex of an editable solid must have one oriented fan of faces.
// Crossing edges, open seams and two fans that just touch all fail.
pub(crate) fn single_surface(faces: &[[u32; 3]], count: usize) -> bool {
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

// Only topology chooses between the two regularizations. Never consult a
// reserved image to choose how to resolve a corner or a disconnected fan.
pub(super) fn repair(
    mut field: Vec<bool>,
    resolution: usize,
    world: impl Fn([f64; 3]) -> [f64; 3],
) -> TriangleSurface {
    let extract = |values: &[bool]| {
        let (vertices, triangles) = surface_nets(values, resolution, &world);
        dominant(&vertices, &triangles).unwrap_or((vertices, triangles))
    };
    let mut bridged = field.clone();
    section::bridge_contacts(&mut bridged, &field, resolution);
    let result = extract(&bridged);
    if single_surface(&result.1, result.0.len()) {
        return result;
    }
    // A majority pass can remove a thin feature, so retry from the original
    // field only when local bridging cannot produce a single surface.
    section::smooth_section(&mut field, resolution);
    extract(&field)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn joins_diagonal_contacts_without_filling_a_visible_opening() {
        let n = 20;
        for axis in 0..3 {
            let mut field = vec![false; n * n * n];
            let mut set = |mut p: [usize; 3]| {
                p.rotate_left(axis);
                field[p[0] + n * (p[1] + n * p[2])] = true;
            };
            // A thin ring, one diagonal spur and an unrelated speck.
            for x in 3..16 {
                for y in 3..16 {
                    if !(6..13).contains(&x) || !(6..13).contains(&y) {
                        set([x, y, 9]);
                    }
                }
            }
            set([16, 16, 9]);
            set([1, 1, 1]);
            let (raw, faces) = surface_nets(&field, n, |p| p);
            assert!(!single_surface(&faces, raw.len()));
            let (points, faces) = repair(field, n, |mut p| {
                p.rotate_right(axis);
                p
            });
            assert!(single_surface(&faces, points.len()));
            assert!(points.iter().all(|p| p[2] > 8. && p[2] < 10.));
            // One through hole on a closed orientable triangulated surface.
            assert_eq!(faces.len(), 2 * points.len());
            assert!(points.iter().any(|p| p[0] > 16.));
        }
    }

    #[test]
    fn reindexes_only_a_dominant_connected_body() {
        let vertices = [[0.; 3]; 12];
        let mut faces = vec![[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]];
        assert!(dominant(&vertices, &faces).is_none());
        faces.extend([[6, 9, 10], [4, 5, 7]]);
        let (points, filtered) = dominant(&vertices, &faces).unwrap();
        assert_eq!(points.len(), 9);
        assert_eq!(filtered[0], [0, 1, 2]);
        assert_eq!(filtered.len(), 5);
        assert!(dominant(&points, &filtered).is_none());
    }
}
