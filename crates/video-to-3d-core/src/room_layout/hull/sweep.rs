//! Thin bent objects can carve into a deep curtain along the viewing rays.
//! Test a round sweep through a majority silhouette in the room frame.
//! The skeleton, radii, section choice and scoring all exclude the check view.
use super::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

const SIDE: usize = 112;
const STRIDE: isize = SIDE as isize;
const STEPS: [isize; 8] = [
    -STRIDE - 1,
    -STRIDE,
    -STRIDE + 1,
    -1,
    1,
    STRIDE - 1,
    STRIDE,
    STRIDE + 1,
];
const N: u32 = 16;

fn clearance(mask: &[bool]) -> Vec<u32> {
    let mut d: Vec<u32> = mask.iter().map(|&v| if v { 100000 } else { 0 }).collect();
    for reverse in [false, true] {
        for j in SIDE..d.len() - SIDE {
            let i = if reverse { d.len() - 1 - j } else { j };
            if d[i] == 0 {
                continue;
            }
            for &step in &STEPS[..4] {
                let k = i.wrapping_add_signed(if reverse { -step } else { step });
                let cost = if step == -1 || step == -(SIDE as isize) {
                    10
                } else {
                    14
                };
                d[i] = d[i].min(d[k] + cost);
            }
        }
    }
    d
}

// Two passes from the widest point find the extremities. The traversal
// penalizes paths along the boundary to keep the curve on the medial ridge.
fn farthest(d: &[u32], seed: usize) -> Vec<usize> {
    let mut dist = vec![u64::MAX; d.len()];
    let mut prev = vec![seed; d.len()];
    dist[seed] = 0;
    let mut queue = BinaryHeap::from([Reverse((0u64, seed))]);
    let mut end = seed;
    while let Some(Reverse((cost, i))) = queue.pop() {
        if cost != dist[i] {
            continue;
        }
        end = i;
        for step in STEPS {
            let j = i.wrapping_add_signed(step);
            if d[j] == 0 {
                continue;
            }
            let orthogonal = step.unsigned_abs() == 1 || step.unsigned_abs() == SIDE;
            let edge = if orthogonal { 1000. } else { 1414. };
            let next =
                cost + (edge / (f64::from(d[i] + d[j]) * 0.05 + 0.1).powf(1.5)).ceil() as u64;
            if next < dist[j] {
                dist[j] = next;
                prev[j] = i;
                queue.push(Reverse((next, j)));
            }
        }
    }
    let mut path = vec![end];
    while end != seed {
        end = prev[end];
        path.push(end);
    }
    path
}

fn trace(mask: &[bool]) -> Option<Vec<V>> {
    if mask.iter().filter(|&&b| b).count() < 100 {
        return None;
    }
    let d = clearance(mask);
    let seed = (0..d.len()).max_by_key(|&i| d[i])?;
    let path = farthest(&d, farthest(&d, seed)[0]);
    if path.len() < 48 {
        return None;
    }
    let mut samples = path
        .into_iter()
        .map(|i| V::new((i % SIDE) as f64, (i / SIDE) as f64, f64::from(d[i]) * 0.1))
        .collect::<Vec<_>>();
    for _ in 0..2 {
        let n = samples.len();
        let limit = samples[n - 6..].iter().map(|p| p.z).fold(0., f64::max) * 0.85;
        while samples.len() > n - 6 && samples.last()?.z < limit {
            samples.pop();
        }
        samples.reverse();
    }
    let mut curve = Vec::new();
    for i in (0..samples.len()).step_by(3) {
        let range = &samples[i.saturating_sub(3)..(i + 4).min(samples.len())];
        curve.push(range.iter().sum::<V>() / range.len() as f64);
    }
    let n = curve.len();
    let length = curve
        .windows(2)
        .map(|p| (p[1] - p[0]).xy().norm())
        .sum::<f64>();
    let span = (curve[0] - curve[n - 1]).xy().norm();
    let radius = curve.iter().map(|p| p.z).sum::<f64>() / n as f64;
    if length < 12. * radius || span < 3. * radius || length < 1.15 * span {
        return None;
    }
    for _ in 0..4 {
        let raw = curve.clone();
        for i in 1..n - 1 {
            curve[i] = (raw[i - 1] + raw[i] * 2. + raw[i + 1]) * 0.25;
        }
    }
    // The medial ridge stops inside each cap.
    for (i, j) in [(0, 2), (n - 1, n - 3)] {
        let direction = (curve[i] - curve[j]).xy().try_normalize(1e-8)?;
        let radius = curve[i].z;
        curve[i] += direction.push(0.) * radius;
    }
    Some(curve)
}

pub(in crate::room_layout) fn tube(
    curve: &[V],
    origin: V,
    normal: V,
    u: V,
    step: f64,
    flush_ends: bool,
) -> Option<Mesh> {
    let v = normal.cross(&u);
    let mut vertices = vec![];
    let mut faces = vec![];
    for (i, p) in curve.iter().enumerate() {
        let mut dir = curve[(i + 1).min(curve.len() - 1)] - curve[i.saturating_sub(1)];
        // An attached curve meets its support at right angles. Preserve
        // the adjacent ring centers while seating both cap rings flush.
        if flush_ends && (i == 0 || i + 1 == curve.len()) {
            dir.x = 0.;
        }
        let tangent = (u * dir.x + v * dir.y).try_normalize(1e-8)?;
        let side = tangent.cross(&normal);
        let center = origin + (u * p.x + v * p.y) * step;
        for j in 0..N {
            let (s, c) = (std::f64::consts::TAU * f64::from(j) / f64::from(N)).sin_cos();
            vertices.push((center + (normal * c + side * s) * step * p.z).into());
            if i > 0 {
                let a = (i as u32 - 1) * N + j;
                let b = (i as u32 - 1) * N + (j + 1) % N;
                faces.extend([[a, b, b + N], [a, b + N, a + N]]);
            }
        }
    }
    let end = (curve.len() as u32 - 1) * N;
    for j in 1..N - 1 {
        faces.extend([[0, j + 1, j], [end, end + j, end + j + 1]]);
    }
    Some((vertices, faces))
}

pub(super) fn fit(
    views: &[View],
    masks: &[mv::View<'_>],
    checked: &[(&SemanticObservation, &FrameCamera)],
    points: &[[f64; 3]],
    baseline: (&mv::HullMesh, f64),
) -> Option<(mv::HullMesh, f64, f64)> {
    let held = masks.len() / 2;
    let fitting: Vec<_> = (0..views.len()).filter(|&i| i != held).collect();
    if fitting
        .iter()
        .filter(|&&i| {
            let [l, t, r, b] = views[i].bounds;
            let area = checked[i]
                .0
                .mask
                .as_ref()
                .map_or(0, |m| m.counts.iter().skip(1).step_by(2).sum::<u64>());
            (area as f64) < 0.45 * (r - l) * (b - t)
        })
        .count()
        * 3
        < fitting.len() * 2
    {
        return None;
    }
    let mut lo = V::repeat(f64::INFINITY);
    let mut hi = -lo;
    for &p in &baseline.0.vertices {
        lo = lo.inf(&V::from(p));
        hi = hi.sup(&V::from(p));
    }
    let center = (hi + lo) * 0.5;
    let size = hi - lo;
    let step = size.max() / 88.;
    let train = checked
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != held)
        .map(|(_, v)| *v)
        .collect::<Vec<_>>();
    let mut best = None;
    let mut score = 0.;
    for k in 0..3 {
        let n = V::ith(k, 1.);
        let u = V::ith((k + 1) % 3, 1.);
        let v = n.cross(&u);
        if fitting.iter().any(|&i| {
            let ray = views[i].eye - center;
            ray[k].abs() < ray.norm() * 0.55
        }) {
            continue;
        }
        for layer in -4..=4 {
            let mid = center + n * (size[k] * f64::from(layer) / 10.);
            let origin = mid - (u + v) * step * ((SIDE - 1) as f64 * 0.5);
            let mut field = vec![false; SIDE * SIDE];
            for y in 1..SIDE - 1 {
                for x in 1..SIDE - 1 {
                    let p = (origin + (u * x as f64 + v * y as f64) * step).into();
                    field[y * SIDE + x] = fitting.iter().filter(|&&i| masks[i].contains(p)).count()
                        * 2
                        > fitting.len();
                }
            }
            let Some(curve) = trace(&field) else {
                continue;
            };
            let Some((vertices, faces)) = tube(&curve, origin, n, u, step, false) else {
                continue;
            };
            let q = training_iou(masks, &vertices, &faces);
            if q > score && q >= 0.70 {
                let placed = PlacedMesh {
                    rotation: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
                    translation: [0.; 3],
                    scale: 1.,
                    vertices: &vertices,
                    reference_frame: views[0].frame,
                };
                let validation =
                    mv::validate_surface(&placed, &faces, masks, &train, points, points);
                if validation.verdict != PlacementVerdict::Accepted {
                    continue;
                }
                best = Some((vertices, faces));
                score = q;
            }
        }
    }
    let (vertices, faces) = best?;
    // Allow a small silhouette penalty when replacing a broad extrusion
    // with an explicitly inferred round section.
    validate_profile(
        views,
        masks,
        checked,
        points,
        baseline.1 - 0.06,
        vertices,
        faces,
    )
}

// Extend a nearly vertical terminal ring by at most one local diameter
// when the entire ring fits on a recovered horizontal surface.
fn seat(vertices: &mut [[f64; 3]], supports: &[Fit]) -> bool {
    let n = N as usize;
    let low = vertices.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
    for start in [0, vertices.len() - n] {
        let ring = &mut vertices[start..start + n];
        let center = ring.iter().map(|&p| V::from(p)).sum::<V>() / n as f64;
        let r = (V::from(ring[0]) - center).norm();
        if center.z - low > 0.25 * r || ring.iter().any(|p| (p[2] - center.z).abs() > 0.25 * r) {
            continue;
        }
        let top = supports
            .iter()
            .filter(|s| (0..2).all(|k| (s.center[k] - center[k]).abs() + r <= s.size[k] * 0.5))
            .map(|s| s.center.z + s.size.z * 0.5)
            .filter(|&z| z < low && center.z - z <= 2. * r)
            .max_by(f64::total_cmp);
        if let Some(z) = top {
            for p in ring {
                p[2] = z;
            }
            return true;
        }
    }
    false
}

pub(in crate::room_layout) fn attach(
    track: &mut Track,
    surface: &mut Surface,
    supports: &[Fit],
    points: &[[f64; 3]],
    observations: &BTreeMap<usize, &SemanticObservation>,
) {
    let fit = &mut track.free;
    let mut vertices: Vec<[f64; 3]> = surface
        .vertices
        .iter()
        .map(|&p| (fit.center + V::from(p).component_mul(&fit.size)).into())
        .collect();
    if !seat(&mut vertices, supports) {
        return;
    }
    let mut views = track.views.clone();
    views.insert(views.len().div_ceil(2), track.held.clone());
    let cameras: Vec<_> = views.iter().map(View::camera).collect();
    let checked: Vec<_> = cameras
        .iter()
        .map(|cam| (observations[&cam.frame_index], cam))
        .collect();
    let Some(masks) = checked
        .iter()
        .map(|&(obs, cam)| mv::View::new(cam, obs))
        .collect::<Option<Vec<_>>>()
    else {
        return;
    };
    let Some((mesh, score, check)) = validate_profile(
        &views,
        &masks,
        &checked,
        points,
        fit.score - 0.05,
        vertices,
        surface.faces.clone(),
    ) else {
        return;
    };
    let low = mesh
        .vertices
        .iter()
        .map(|p| p[2])
        .fold(f64::INFINITY, f64::min);
    let high = fit.center.z + fit.size.z * 0.5;
    fit.center.z = (low + high) * 0.5;
    fit.size.z = high - low;
    fit.scale = fit.size.max();
    fit.score = score;
    for (p, q) in surface.vertices.iter_mut().zip(mesh.vertices) {
        p[2] = (q[2] - fit.center.z) / fit.size.z;
    }
    surface.check = check;
    surface.profile = Some(Profile::Sweep { attached: true });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn traces_a_bent_handle_as_one_closed_mesh() {
        let mask: Vec<_> = (0..SIDE * SIDE)
            .map(|i| {
                let x = (i % SIDE) as f64 - 56.;
                let y = (i / SIDE) as f64 - 56.;
                (y <= 0. && (x.hypot(y) - 32.).abs() < 5.)
                    || ((0.0..36.).contains(&y) && (x.abs() - 32.).abs() < 5.)
            })
            .collect();
        let curve = trace(&mask).unwrap();
        assert!(curve[0].y > 85. && curve.last().unwrap().y > 85.);
        assert!((curve[0].x - curve.last().unwrap().x).abs() > 58.);
        let (vertices, faces) = tube(&curve, V::zeros(), V::z(), V::x(), 1., false).unwrap();
        let mut edges = std::collections::BTreeSet::new();
        for [a, b, c] in faces {
            for pair in [(a, b), (b, c), (c, a)] {
                assert!(edges.insert(pair));
            }
        }
        assert!(edges.iter().all(|&(a, b)| edges.contains(&(b, a))));
        assert_eq!(vertices.len(), edges.len() / 6 + 2);
    }

    #[test]
    fn does_not_invent_a_curve_for_a_solid_or_straight_strip() {
        for width in [4, 35] {
            let mask: Vec<_> = (0..SIDE * SIDE)
                .map(|i| {
                    (i % SIDE).abs_diff(SIDE / 2) <= width && (i / SIDE).abs_diff(SIDE / 2) < 40
                })
                .collect();
            assert!(trace(&mask).is_none());
        }
    }

    #[test]
    fn contact_needs_an_upright_end_a_nearby_surface_and_a_supported_footprint() {
        let line = [V::new(0., 0., 1.), V::new(0., 5., 1.), V::new(0., 10., 1.)];
        let (mut vertices, _) =
            tube(&line, V::new(0., 0., 1.), -V::y(), V::x(), 1., false).unwrap();
        let support = |x, z| Fit {
            center: V::new(x, 0., z - 1.),
            size: V::new(5., 5., 2.),
            angle: 0,
            scale: 5.,
            score: 1.,
        };
        assert!(!seat(&mut vertices, &[support(2., 0.), support(0., -2.)]));
        assert!(seat(&mut vertices, &[support(0., 0.)]));
        assert!(vertices[..N as usize].iter().all(|p| p[2] == 0.));
        assert!(vertices[N as usize..].iter().all(|p| p[2] >= 6.));
    }
}
