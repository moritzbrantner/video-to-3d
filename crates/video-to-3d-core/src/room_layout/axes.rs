//! A straight edge back-projects to a plane through the optical center.
//! Parallel edges from different cameras give a common direction in those planes.
use super::{M, V};
use crate::{multi_view::RegisteredCamera, FrameInput};

fn edges(image: &FrameInput, cam: &RegisteredCamera, f: f64, votes: &mut Vec<V>) {
    let (w, h) = (image.width as usize, image.height as usize);
    if w < 13 || h < 13 {
        return;
    }
    let luma = |x: usize, y: usize| {
        let i = 4 * (y * w + x);
        (i32::from(image.rgba[i]) + 2 * i32::from(image.rgba[i + 1]) + i32::from(image.rgba[i + 2]))
            / 4
    };
    // Integrate over a patch to reduce the angular bias of rasterized gradients.
    for y in (6..h - 6).step_by(5) {
        for x in (6..w - 6).step_by(5) {
            let mut dx = 0;
            let mut dy = 0;
            for j in 0..11 {
                dx += luma(x + 5, y + j - 5) - luma(x - 5, y + j - 5);
                dy += luma(x + j - 5, y + 5) - luma(x + j - 5, y - 5);
            }
            if dx * dx + dy * dy < 400 * 400 {
                continue;
            }
            let (a, b) = (dx as f64, dy as f64);
            let d =
                -(a * (x as f64 + 0.5 - w as f64 / 2.) + b * (y as f64 + 0.5 - h as f64 / 2.)) / f;
            votes.push(cam.rotation.transpose() * V::new(a, b, d).normalize());
        }
    }
}

fn refine(votes: &[V], mut axis: V) -> V {
    for tolerance in [0.19, 0.12, 0.08, 0.055, 0.04, 0.03, 0.025] {
        let mut a = M::zeros();
        for n in votes {
            let d = n.dot(&axis) / tolerance;
            if d.abs() < 1. {
                a += n * n.transpose() * (1. - d * d);
            }
        }
        let eig = a.symmetric_eigen();
        let k = eig.eigenvalues.imin();
        let candidate = eig.eigenvectors.column(k).into_owned();
        if candidate.dot(&axis).abs() > 0.96 && eig.eigenvalues.sum() > 10. {
            axis = candidate * candidate.dot(&axis).signum();
        }
    }
    axis
}

pub(super) fn estimate(
    cameras: &[RegisteredCamera],
    frames: &[FrameInput],
    f: f64,
) -> Result<M, String> {
    let mut votes = Vec::new();
    let mut up = V::zeros();
    let mut forward = V::zeros();
    for cam in cameras.iter().step_by(cameras.len().div_ceil(20)) {
        edges(&frames[cam.frame_index], cam, f, &mut votes);
        up -= cam.rotation.row(1).transpose();
        forward += cam.rotation.row(2).transpose();
    }
    if up.norm() < 0.1 || votes.len() < 50 {
        return Err("No consistent upright reference or too few contrast edges".into());
    }
    let z = refine(&votes, up.normalize());
    let right = forward
        .cross(&z)
        .try_normalize(1e-6)
        .ok_or("No horizontal view direction")?;
    let front = z.cross(&right);
    let horiz: Vec<_> = votes
        .into_iter()
        .filter(|n| n.dot(&z).abs() > 0.35)
        .collect();
    // Search a quarter turn. Either horizontal family can vote for the same frame.
    let mut best = 0.;
    let mut x = right;
    for angle in -90..90 {
        let (s, c) = (angle as f64 * std::f64::consts::PI / 360.).sin_cos();
        let a = c * right + s * front;
        let b = z.cross(&a);
        let score = horiz
            .iter()
            .map(|n| (0.035 - n.dot(&a).abs().min(n.dot(&b).abs())).max(0.))
            .sum::<f64>();
        if score > best {
            best = score;
            x = a;
        }
    }
    let y = z.cross(&x);
    Ok(M::from_rows(&[x.transpose(), y.transpose(), z.transpose()]))
}

// An error of two degrees in the upright direction lifts small objects
// clear of a long panel. Only correct shared drift on distinct surfaces.
pub(super) fn consensus(spans: &[(usize, f64, &super::Fit)]) -> Option<(M, f64)> {
    let &(axis, first, a) = spans.first()?;
    if spans.len() < 2
        || !spans.iter().any(|(_, _, b)| {
            (a.center[1 - axis] - b.center[1 - axis]).abs()
                > 0.5 * (a.size[1 - axis] + b.size[1 - axis])
        })
    {
        return None;
    }
    if spans
        .iter()
        .any(|&(k, g, _)| k != axis || (g - first).abs() > 0.02)
    {
        return None;
    }
    // Correct only the drift shared by every surface.
    if spans.iter().any(|(_, g, _)| g.signum() != first.signum()) {
        return None;
    }
    let slope = spans
        .iter()
        .map(|(_, g, _)| *g)
        .min_by(|a, b| a.abs().total_cmp(&b.abs()))?;
    let angle = slope.atan();
    let degrees = angle.to_degrees().abs();
    if !(0.5..=3.).contains(&degrees) {
        return None;
    }
    let (s, c) = angle.sin_cos();
    let mut rotation = M::identity();
    rotation[(axis, axis)] = c;
    rotation[(2, 2)] = c;
    rotation[(axis, 2)] = s;
    rotation[(2, axis)] = -s;
    Some((rotation, degrees))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn leveling_requires_separate_surfaces_with_consistent_slopes() {
        let a = crate::room_layout::Fit {
            center: V::zeros(),
            size: V::new(1., 4., 0.1),
            scale: 4.,
            score: 0.9,
            angle: 0,
        };
        let mut b = a.clone();
        b.center.x = 1.2;
        assert!(consensus(&[(1, 0.03, &a), (1, 0.03, &a)]).is_none());
        assert!(consensus(&[(1, 0.03, &a), (1, -0.03, &b)]).is_none());
        let (r, _) = consensus(&[(1, 0.03, &a), (1, 0.03, &b)]).unwrap();
        assert!((r * V::new(0., 2., 0.06)).z.abs() < 1e-8);
        assert!((r.determinant() - 1.).abs() < 1e-8);
    }
}
