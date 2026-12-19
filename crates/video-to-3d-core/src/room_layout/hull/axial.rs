//! Recover a surface of revolution from narrow, upright silhouettes. Wide
//! depth uncertainty along the viewing rays can otherwise split a thin stem.
use super::*;
use crate::placement_validation::PlacedMesh;
use nalgebra::{Matrix2, Vector2};
type Horizontal = Vector2<f64>;

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    values[values.len() / 2]
}

struct Strip {
    eye: V,
    normal: Horizontal,
    rays: Vec<[V; 2]>,
}

impl Strip {
    fn new(v: &View, mask: &SemanticMask) -> Option<Self> {
        let [l, t, r, b] = v.bounds;
        if b - t < 2.5 * (r - l) || t < 1. || b > v.size[1] - 1. {
            return None;
        }
        let mut rays = vec![];
        let mut directions = vec![];
        for (row, left, right) in outer_rows(mask) {
            if left == 0 || right == mask.width {
                continue;
            }
            let edge = [left, right].map(|x| {
                v.rotation.transpose()
                    * V::new(
                        x as f64 - v.size[0] * 0.5,
                        row as f64 + 0.5 - v.size[1] * 0.5,
                        v.f,
                    )
            });
            let mid = (edge[0] + edge[1]).xy().try_normalize(1e-10)?;
            directions.push(mid);
            rays.push(edge);
        }
        if rays.len() < 20 {
            return None;
        }
        let direction =
            Horizontal::from_fn(|k, _| median(directions.iter().map(|d| d[k]).collect()));
        let normal = Horizontal::new(-direction.y, direction.x).try_normalize(1e-10)?;
        Some(Self {
            eye: v.eye,
            normal,
            rays,
        })
    }

    fn widths(&self, axis: Horizontal) -> Option<Vec<(f64, f64)>> {
        let offset = axis - self.eye.xy();
        let mut widths = Vec::new();
        for pair in &self.rays {
            if pair.iter().any(|d| d.xy().dot(&offset) <= 0.) {
                return None;
            }
            let [left, right] =
                pair.map(|d| self.eye + d * (offset.norm_squared() / d.xy().dot(&offset)));
            let z = (left.z + right.z) * 0.5;
            let radius = (left - right).xy().norm() * 0.5;
            if !z.is_finite() || !radius.is_finite() {
                return None;
            }
            widths.push((z, radius));
        }
        widths.sort_by(|a, b| a.0.total_cmp(&b.0));
        Some(widths)
    }
}

fn triangulate(strips: &[Strip]) -> Option<Horizontal> {
    let mut a = Matrix2::<f64>::zeros();
    let mut b = Horizontal::zeros();
    for s in strips {
        let constraint = s.normal * s.normal.transpose();
        a += constraint;
        b += constraint * s.eye.xy();
    }
    if a.determinant() < 1e-4 * a.trace().powi(2) {
        return None;
    }
    a.lu().solve(&b)
}

fn profile(axis: Horizontal, strips: &[Strip]) -> Option<Vec<(f64, f64)>> {
    let widths = strips
        .iter()
        .map(|s| s.widths(axis))
        .collect::<Option<Vec<_>>>()?;
    let low = median(widths.iter().map(|w| w[0].0).collect());
    let high = median(widths.iter().map(|w| w.last().unwrap().0).collect());
    let height = high - low;
    if height <= 1e-8
        || strips
            .iter()
            .any(|s| s.normal.dot(&(axis - s.eye.xy())).abs() > 0.025 * height)
    {
        return None;
    }
    let mut profile = vec![];
    for i in 0..=80 {
        let z = low + height * i as f64 / 80.;
        let mut samples = vec![];
        for w in &widths {
            let &(h, r) = w
                .iter()
                .min_by(|a, b| (a.0 - z).abs().total_cmp(&(b.0 - z).abs()))?;
            if (h - z).abs() <= 0.015 * height {
                samples.push(r);
            }
        }
        if samples.len() < 2 {
            continue;
        }
        let radius = median(samples);
        if radius > 0.23 * height || radius <= 0. {
            return None;
        }
        profile.push((z, radius));
    }
    // Reject gaps instead of connecting unrelated fragments. Suppress
    // pixel-scale oscillation in a thin stem while retaining abrupt steps.
    if profile.len() < 72 || profile.windows(2).any(|p| p[1].0 - p[0].0 > height * 0.05) {
        return None;
    }
    let raw = profile.clone();
    for (sample, window) in profile[2..].iter_mut().zip(raw.windows(5)) {
        sample.1 = median(window.iter().map(|p| p.1).collect());
    }
    Some(profile)
}

fn revolve(axis: Horizontal, profile: &[(f64, f64)]) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    const N: u32 = 24;
    let mut vertices = vec![];
    let mut faces = vec![];
    for (i, &(z, r)) in profile.iter().enumerate() {
        for j in 0..N {
            let (y, x) = (std::f64::consts::TAU * j as f64 / N as f64).sin_cos();
            vertices.push([axis.x + r * x, axis.y + r * y, z]);
            if i > 0 {
                let a = (i as u32 - 1) * N + j;
                let b = (i as u32 - 1) * N + (j + 1) % N;
                faces.extend([[a, b, b + N], [a, b + N, a + N]]);
            }
        }
    }
    let top = (profile.len() as u32 - 1) * N;
    for j in 1..N - 1 {
        faces.extend([[0, j + 1, j], [top, top + j, top + j + 1]]);
    }
    (vertices, faces)
}

pub(super) fn fit(
    views: &[View],
    masks: &[mv::View<'_>],
    checked: &[(&SemanticObservation, &FrameCamera)],
    points: &[[f64; 3]],
    baseline: f64,
) -> Option<(mv::HullMesh, f64, f64)> {
    let held = views.len() / 2;
    let strips = views
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != held)
        .map(|(i, v)| Strip::new(v, checked[i].0.mask.as_ref()?))
        .collect::<Option<Vec<_>>>()?;
    let axis = triangulate(&strips)?;
    let profile = profile(axis, &strips)?;
    mv::camera_separation(
        axis.push(profile[profile.len() / 2].0),
        strips.iter().map(|s| s.eye),
    )
    .ok()?;
    let (vertices, triangles) = revolve(axis, &profile);
    let score = training_iou(masks, &vertices, &triangles);
    let placed = PlacedMesh {
        rotation: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
        translation: [0.; 3],
        scale: 1.,
        vertices: &vertices,
        reference_frame: views[0].frame,
    };
    let validation = mv::validate_surface(&placed, &triangles, masks, checked, points, points);
    let check = mv::mask_iou(&masks[held], &vertices, &triangles);
    if score < 0.7
        || score < baseline
        || check < 0.55
        || validation.verdict != PlacementVerdict::Accepted
    {
        return None;
    }
    Some((
        mv::HullMesh {
            vertices,
            triangles,
            validation,
        },
        score,
        check,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semantic_inventory::MaskEncoding;

    fn tapered_strip(x: i32, scale: f64) -> Strip {
        let center = 48 - x;
        let view = View {
            frame: 0,
            eye: V::new(f64::from(x) * 0.03, -3., 0.) * scale,
            rotation: M::new(1., 0., 0., 0., 0., -1., 0., 1., 0.),
            f: 100.,
            size: [96.; 2],
            bounds: [f64::from(center - 6), 18., f64::from(center + 6), 78.],
        };
        let mut counts = vec![];
        let mut end = 0;
        for row in 18..78 {
            let radius = if row < 55 { 3 } else { 6 };
            let start = row * 96 + center - radius;
            counts.extend([(start - end) as u64, (2 * radius) as u64]);
            end = start + 2 * radius;
        }
        counts.push((96 * 96 - end) as u64);
        Strip::new(
            &view,
            &SemanticMask {
                width: 96,
                height: 96,
                encoding: MaskEncoding::RleRowMajor,
                counts,
            },
        )
        .unwrap()
    }

    #[test]
    fn different_widths_survive_triangulation_at_any_scale() {
        for scale in [0.1, 4.] {
            let strips = [-10, 0, 10].map(|x| tapered_strip(x, scale));
            let axis = triangulate(&strips).unwrap();
            assert!(axis.norm() < 1e-8);
            let rings = profile(axis, &strips).unwrap();
            assert!((rings[0].1 / scale - 0.18).abs() < 0.002);
            assert!((rings.last().unwrap().1 / scale - 0.09).abs() < 0.002);
            let (vertices, faces) = revolve(axis, &rings);
            let mut edges = BTreeMap::new();
            for [a, b, c] in faces {
                for edge in [(a, b), (b, c), (c, a)] {
                    assert!(edges.insert(edge, ()).is_none());
                }
            }
            assert!(edges.keys().all(|&(a, b)| edges.contains_key(&(b, a))));
            assert_eq!(vertices.len(), edges.len() / 6 + 2);
        }
    }

    #[test]
    fn parallel_or_conflicting_axes_do_not_define_a_profile() {
        assert!(triangulate(&[tapered_strip(0, 1.), tapered_strip(0, 1.)]).is_none());
        let mut strips = [-10, 0, 10].map(|x| tapered_strip(x, 1.));
        strips[1].eye.x += 0.5;
        assert!(profile(Horizontal::zeros(), &strips).is_none());
    }
}
