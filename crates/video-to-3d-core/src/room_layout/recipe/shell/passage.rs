//! Look for a dark floor-level recess below a continuous lintel. Require
//! repeated image boundaries and actual geometric features behind the face.
use super::*;

fn aperture(width: f64, height: f64, light: impl Fn(f64, f64) -> Option<f64>) -> Option<[f64; 3]> {
    let n = (width / height * 100.).ceil().clamp(1., 300.) as usize;
    let dx = width / n as f64;
    let x = |i: usize| (i as f64 + 0.5) * dx - width / 2.;
    let mut run = 0;
    let mut best = 0..0;
    for i in 0..n {
        let at = |z: f64| light(x(i), height * z);
        let dark = if let Some(top) = at(0.92) {
            let mut levels = [0.08, 0.2, 0.34, 0.48, 0.6, 0.7]
                .into_iter()
                .filter_map(at)
                .collect::<Vec<_>>();
            levels.sort_by(f64::total_cmp);
            levels.len() >= 5
                && levels[levels.len() - 2] < top * 0.68
                && top - levels[levels.len() / 2] > 30.
        } else {
            false
        };
        run = if dark { run + 1 } else { 0 };
        if run > best.len() {
            best = i + 1 - run..i + 1;
        }
    }
    let span = best.len() as f64 * dx;
    if !(0.24..0.6).contains(&(span / height)) || span > 0.85 * width {
        return None;
    }
    let mut tops = vec![];
    for i in best.clone() {
        let at = |j: i32| light(x(i), height * f64::from(j) / 100.);
        if let Some((j, _)) = (69..90)
            .filter_map(|j| Some((j, at(j + 2)? - at(j - 2)?)))
            .filter(|(_, d)| *d > 32.)
            .max_by(|a, b| a.1.total_cmp(&b.1))
        {
            tops.push(j);
        }
    }
    tops.sort_unstable();
    let high = *tops.get(tops.len() / 2)?;
    if tops.iter().filter(|&&j| (high - j).abs() <= 3).count() * 3 < best.len() * 2 {
        return None;
    }
    Some([
        x(best.start) - dx * 0.5,
        x(best.end - 1) + dx * 0.5,
        height * f64::from(high) / 100.,
    ])
}

pub(super) fn find(
    projection: &wall_patch::Projection,
    angle: i32,
    origin: V,
    width: f64,
    height: f64,
) -> Option<(Value, usize)> {
    let x = right(angle);
    let y = depth(angle);
    let e = projection.evidence;
    let mut fits = vec![];
    for v in &projection.views {
        let q = aperture(width, height, |u, z| {
            let p = origin + x * u + V::z() * z;
            let c = backing::color(v, p, -y, projection.barriers, e.request)?;
            Some(c.into_iter().map(f64::from).sum::<f64>() / 3.)
        });
        if let Some(q) = q {
            fits.push((q, v.eye));
        }
    }
    if fits.len() < 4 {
        return None;
    }
    let mut edges = [0.; 3];
    for k in 0..3 {
        let mut a = fits.iter().map(|(p, _)| p[k]).collect::<Vec<_>>();
        edges[k] = *a.select_nth_unstable_by(fits.len() / 2, f64::total_cmp).1;
    }
    fits.retain(|(p, _)| (0..3).all(|k| (p[k] - edges[k]).abs() < height * 0.045));
    if fits.len() < 4
        || !fits
            .iter()
            .any(|(_, eye)| (eye - fits[0].1).norm() > height * 0.12)
    {
        return None;
    }
    let [a, b, high] = edges;
    let behind = e
        .landmarks
        .iter()
        .filter(|&&p| {
            let p = V::from(p) / e.scale - V::z() * e.floor - origin;
            (a..b).contains(&p.dot(&x))
                && (0.03 * height..high).contains(&p.z)
                && (0.035 * height..0.45 * height).contains(&p.dot(&y))
        })
        .count();
    if behind < 6 {
        return None;
    }
    let border = height * 0.027;
    Some((
        json!([(a + b) / 2., b - a - 2. * border, 0., high - border]),
        fits.len(),
    ))
}

#[test]
fn floor_level_opening_requires_a_clear_lintel_and_bounded_width() {
    for h in [0.7, 3.] {
        let fit = |half: f64, low: f64, high: f64| {
            aperture(h, h, |x, z| {
                Some(if x.abs() < h * half && z >= low * h && z <= high * h {
                    30.
                } else {
                    120.
                })
            })
        };
        let [a, b, z] = fit(0.18, 0., 0.77).unwrap();
        assert!(
            (a / h + 0.18).abs() < 0.02
                && (b / h - 0.18).abs() < 0.02
                && (z / h - 0.77).abs() < 0.04
        );
        assert!(fit(0.1, 0., 0.77).is_none());
        assert!(fit(0.18, 0.3, 0.77).is_none());
        assert!(fit(0.18, 0., 1.).is_none());
    }
}
