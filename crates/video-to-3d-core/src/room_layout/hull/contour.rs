//! Recover three independent extents from multi-view silhouette tangents.
//! An oblique or clipped view need not reveal the whole face.
use super::{planar::Solid, *};
use nalgebra::{SMatrix, SVector};
type Row = SVector<f64, 6>;

fn constraints(view: &View, mask: &SemanticMask, rows: &mut Vec<(Row, f64)>) {
    // A linear support function reaches its maximum at one of the
    // endpoints of a foreground run. Split runs crossing a row boundary.
    let width = u64::from(mask.width);
    let mut endpoints = vec![];
    let mut offset = 0;
    for (i, &count) in mask.counts.iter().enumerate() {
        let end = offset + count;
        if i % 2 == 1 {
            while offset < end {
                let row = offset / width;
                let next = end.min((row + 1) * width);
                for x in [offset % width, (next - 1) % width] {
                    endpoints.push([x as f64 + 0.5, row as f64 + 0.5]);
                }
                offset = next;
            }
        }
        offset = end;
    }
    for i in 0..32 {
        let (y, x) = (std::f64::consts::TAU * f64::from(i) / 32.).sin_cos();
        let dot = |[u, v]: [f64; 2]| (u - view.size[0] * 0.5) * x + (v - view.size[1] * 0.5) * y;
        let Some(&p) = endpoints
            .iter()
            .max_by(|&&a, &&b| dot(a).total_cmp(&dot(b)))
        else {
            continue;
        };
        if (0..2).any(|k| p[k] < 2. || p[k] > view.size[k] - 2.) {
            continue;
        }
        // The silhouette tangent lifts to a plane through the camera.
        // Its contact with a box satisfies n·center + |n|·size/2 = n·eye.
        let n = view.rotation.transpose() * V::new(x, y, -dot(p) / view.f);
        rows.push((
            Row::new(
                n.x,
                n.y,
                n.z,
                n.x.abs() * 0.5,
                n.y.abs() * 0.5,
                n.z.abs() * 0.5,
            ),
            n.dot(&view.eye),
        ));
    }
}

pub(super) fn estimate(
    fitting: &[&View],
    observations: &[(&SemanticObservation, &FrameCamera)],
    support: &[[f64; 3]],
    span: f64,
    masks: &[mv::View<'_>],
) -> Option<Solid> {
    let mut rows = vec![];
    for v in fitting {
        let obs = observations
            .iter()
            .find(|(_, c)| c.frame_index == v.frame)?
            .0;
        constraints(v, obs.mask.as_ref()?, &mut rows);
    }
    if rows.len() < 12 {
        return None;
    }
    let mut fit = Row::zeros();
    for pass in 0..7 {
        let mut a = SMatrix::<f64, 6, 6>::zeros();
        let mut b = Row::zeros();
        let tolerance = 0.015 * fit[3].max(fit[4]).max(fit[5]).max(span * 0.1);
        for (row, rhs) in &rows {
            let weight = if pass == 0 {
                1.
            } else {
                (tolerance / (row.dot(&fit) - rhs).abs().max(tolerance)).powi(2)
            };
            a += row * row.transpose() * weight;
            b += row * (*rhs * weight);
        }
        fit = a.lu().solve(&b)?;
    }
    let center = V::new(fit[0], fit[1], fit[2]);
    let raw = V::new(fit[3], fit[4], fit[5]);
    if !fit.iter().all(|v| v.is_finite())
        || raw.min() < -0.08 * raw.max()
        || raw.max() > span * 3.
        || raw.max() < span * 0.25
    {
        return None;
    }
    let size = raw.sup(&V::repeat(raw.max() * 0.02));
    let (center, size) = refine(center, size, support, masks);
    let axis = (0..3).min_by(|&i, &j| size[i].total_cmp(&size[j]))?;
    let front_sign = fitting
        .iter()
        .map(|v| v.eye[axis] - center[axis])
        .sum::<f64>()
        .signum();
    let count = support
        .iter()
        .filter(|&&p| {
            let d = (V::from(p) - center).abs() - size * 0.5;
            d.max().abs() <= size.max() * 0.075
        })
        .count();
    if count < 6 {
        return None;
    }
    Some(Solid {
        center,
        size,
        axis,
        front_sign,
        support: count,
        back_support: 0,
        contour: true,
    })
}

// Fit all six sides against the pixel masks at reduced resolution. Bound
// the contribution of landmarks on other objects or seen through glass.
fn refine(mut center: V, mut size: V, support: &[[f64; 3]], masks: &[mv::View<'_>]) -> (V, V) {
    let fitting: Vec<_> = masks
        .iter()
        .enumerate()
        .filter_map(|(i, m)| (i != masks.len() / 2).then_some(m))
        .collect();
    let cameras = fitting
        .iter()
        .copied()
        .map(mv::View::reduced_camera)
        .collect::<Vec<_>>();
    let views = fitting
        .iter()
        .zip(&cameras)
        .map(|(m, c)| m.reduced(c))
        .collect::<Vec<_>>();
    let span = size.max();
    let faces = Solid::triangles();
    let quality = |c: V, d: V| {
        let corners = Solid::box_vertices(c, d);
        let residual = support
            .iter()
            .map(|&p| {
                let offset = (V::from(p) - c).abs() - d * 0.5;
                (offset.max().abs() / span).min(0.20)
            })
            .sum::<f64>()
            / support.len() as f64;
        views
            .iter()
            .map(|view| mv::mask_iou(view, &corners, &faces))
            .sum::<f64>()
            / views.len() as f64
            - 1.2 * residual
    };
    let mut best = quality(center, size);
    for factor in [0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125] {
        for _ in 0..2 {
            for axis in 0..3 {
                for sign in [-1., 1.] {
                    for side in [-1., 1.] {
                        let mut c = center;
                        let mut d = size;
                        let delta = factor * span * sign;
                        c[axis] += side * delta * 0.5;
                        d[axis] += delta;
                        if d[axis] < 0.02 * span || d[axis] > 1.4 * span {
                            continue;
                        }
                        let q = quality(c, d);
                        if q > best {
                            center = c;
                            size = d;
                            best = q;
                        }
                    }
                }
            }
        }
    }
    (center, size)
}
