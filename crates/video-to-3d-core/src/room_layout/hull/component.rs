//! A clipped silhouette can leave floating islands far from the main body.
//! Return a replacement only when a single connected component dominates.
use super::Mesh;

pub(super) fn dominant(vertices: &[[f64; 3]], faces: &[[u32; 3]]) -> Option<Mesh> {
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

#[cfg(test)]
mod tests {
    use super::*;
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
