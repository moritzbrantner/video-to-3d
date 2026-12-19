//! Find repeated narrow contrast ridges in the coordinate system of a
//! measured face. A line must be brighter than both flanks, not just one.
use super::*;

pub(super) fn response(width: usize, image: &[f32]) -> Vec<u8> {
    let mut blurred = vec![-1.; image.len()];
    for (i, pixel) in blurred
        .iter_mut()
        .enumerate()
        .take(image.len() - width)
        .skip(width)
    {
        if i % width == 0 || i % width == width - 1 {
            continue;
        }
        let mut sum = 0.;
        let mut valid = true;
        for (row, w) in [(i - width, 1.), (i, 4.), (i + width, 1.)] {
            for (p, weight) in [(row - 1, 1.), (row, 4.), (row + 1, 1.)] {
                valid &= image[p] >= 0.;
                sum += w * weight * image[p];
            }
        }
        if valid {
            *pixel = sum / 36.;
        }
    }
    let mut out = vec![0; image.len()];
    for i in width * 5..image.len() - width * 5 {
        if i % width < 5 || i % width >= width - 5 {
            continue;
        }
        for d in [4, 4 * width, 3 * width + 3, 3 * width - 3] {
            let (a, b) = (blurred[i - d], blurred[i + d]);
            if a.min(b) >= 0. {
                out[i] = out[i].max((blurred[i] - a.max(b)).round() as u8);
            }
        }
    }
    out
}

pub(super) struct Ridge {
    pub center: P,
    pub axis: P,
    pub length: f64,
    pub radius: f64,
    pub support: Vec<usize>,
}

impl Ridge {
    fn fit(w: usize, group: &[usize], scores: &[Vec<u8>]) -> Option<Self> {
        if group.len() < 12 {
            return None;
        }
        let support = (0..scores.len())
            .filter(|&j| {
                let row = &scores[j];
                group.iter().any(|&i| row[i] >= 30)
                    && group.iter().filter(|&&i| row[i] >= 10).count() * 2 > group.len()
            })
            .collect::<Vec<_>>();
        if support.len() < 3 {
            return None;
        }
        let positions = group
            .iter()
            .map(|&i| P::new((i % w) as f64 + 0.5, (i / w) as f64 + 0.5))
            .collect::<Vec<_>>();
        let mean = positions.iter().sum::<P>() / positions.len() as f64;
        let mut moments = P::zeros();
        for p in &positions {
            let d = p - mean;
            moments += P::new(d.x * d.x - d.y * d.y, 2. * d.x * d.y);
        }
        let (y, x) = (0.5 * moments.y.atan2(moments.x)).sin_cos();
        let axis = P::new(x, y);
        let range = |n: P| {
            let mut a = f64::INFINITY;
            let mut b = f64::NEG_INFINITY;
            for p in &positions {
                let v = p.dot(&n);
                a = a.min(v);
                b = b.max(v);
            }
            ((a + b) * 0.5, b - a + 1.)
        };
        let side = P::new(-y, x);
        let (along, length) = range(axis);
        let (across, width) = range(side);
        if !(11. ..=90.).contains(&length) || length < 2.8 * width || width > 12. {
            return None;
        }
        Some(Self {
            center: axis * along + side * across,
            axis,
            length,
            radius: (width * 0.36).min(length * 0.09),
            support,
        })
    }

    // Isolated highlights, labels and texture seams are common. Require
    // a separate corresponding element in a row or column on this face.
    pub fn matches(&self, other: &Self) -> bool {
        let d = self.center - other.center;
        let alignment = self.axis.dot(&other.axis);
        let common = (self.axis + other.axis * alignment.signum()) * 0.5;
        let shorter = self.length.min(other.length);
        let longer = self.length.max(other.length);
        // Even a small direction error moves a projected line by several
        // cells across a wide gap. Bound this allowance by both the
        // angular uncertainty of the two strokes and a fraction of the stroke length.
        let slope = (self.radius / self.length + other.radius / other.length).min(0.10);
        let tolerance = (0.20 * shorter + slope * d.norm()).min(0.6 * shorter);
        alignment.abs() > 0.98
            && shorter > 0.6 * longer
            && self.radius.min(other.radius) > 0.5 * self.radius.max(other.radius)
            && ((d.dot(&common).abs() < tolerance
                && d.perp(&common).abs() > 2.0 * (self.radius + other.radius))
                || (d.perp(&common).abs() < tolerance && d.dot(&common).abs() > 1.1 * longer))
    }
}

pub(super) fn detect(w: usize, scores: &[Vec<u8>]) -> Vec<Ridge> {
    if scores.len() < 3 {
        return vec![];
    }
    // Count each camera only once. No consensus pixel can lie on the
    // image border because response() needs samples on both sides.
    let mut votes = vec![0u8; scores[0].len()];
    let mut strong = vec![0u8; votes.len()];
    for row in scores {
        for ((v, core), &s) in votes.iter_mut().zip(&mut strong).zip(row) {
            if s >= 15 {
                *core = core.saturating_add(1);
            }
            if s >= 10 {
                *v = v.saturating_add(1);
            }
        }
    }
    // Retain a one-cell fringe around stronger consensus. Otherwise
    // weak reflections can bridge two separate marks into one long line.
    let mut core = votes.clone();
    for (i, v) in core.iter_mut().enumerate() {
        if *v >= 3
            && !(i - w..=i + w)
                .step_by(w)
                .any(|p| strong[p - 1..=p + 1].iter().any(|&s| s >= 3))
        {
            *v = 0;
        }
    }
    let mut results = vec![];
    for seed in 0..votes.len() {
        if votes[seed] < 3 {
            continue;
        }
        let group = flood(w, &mut votes, seed);
        if group.len() < 12 {
            continue;
        }
        let before = results.len();
        for &i in &group {
            if core[i] >= 3 {
                let peak = flood(w, &mut core, i);
                if let Some(ridge) = Ridge::fit(w, &peak, scores) {
                    results.push(ridge);
                }
            }
        }
        // Small highlights can be discontinuous at higher contrast.
        // Keep the entire stroke only if no peak stood on its own.
        if results.len() == before {
            if let Some(ridge) = Ridge::fit(w, &group, scores) {
                results.push(ridge);
            }
        }
    }
    results
}

fn flood(w: usize, votes: &mut [u8], seed: usize) -> Vec<usize> {
    let mut group = vec![seed];
    votes[seed] = 0;
    let mut i = 0;
    while i < group.len() {
        let p = group[i];
        i += 1;
        for row in [p - w, p, p + w] {
            for j in [row - 1, row, row + 1] {
                if votes[j] >= 3 {
                    votes[j] = 0;
                    group.push(j);
                }
            }
        }
    }
    group
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pair(vertical: bool, both: bool) -> Vec<u8> {
        let mut pixels = vec![40.; 80 * 80];
        for i in [20, 49] {
            for y in 26..54 {
                for x in i..i + 4 {
                    pixels[if vertical { 80 * y + x } else { 80 * x + y }] = 170.;
                }
            }
            if !both {
                break;
            }
        }
        response(80, &pixels)
    }

    #[test]
    fn repeat_requires_independent_views_and_is_rotation_equivariant() {
        for vertical in [true, false] {
            let field = pair(vertical, true);
            assert!(detect(80, &vec![field.clone(); 2]).is_empty());
            let found = detect(80, &vec![field; 3]);
            assert_eq!(found.len(), 2);
            assert!(found[0].matches(&found[1]));
            assert!(found[0].axis[usize::from(vertical)].abs() > 0.99);
            assert!(!found[0].matches(&found[0]));
            let lone = pair(vertical, false);
            assert_eq!(detect(80, &vec![lone; 3]).len(), 1);
        }
    }

    #[test]
    fn small_axis_errors_do_not_break_rows_across_large_gaps() {
        let line = |x, y| Ridge {
            center: P::new(x, y),
            axis: P::new(1., 0.08).normalize(),
            length: 20.,
            radius: 1.6,
            support: vec![0, 1, 2],
        };
        let a = line(20., 20.);
        let b = line(20., 115.);
        assert!(a.matches(&b) && b.matches(&a));
        assert!(a.matches(&line(115., 20.)));
        assert!(!a.matches(&line(55., 115.)));
        assert!(!a.matches(&line(20., 24.)));
    }

    #[test]
    fn weak_bridge_to_a_reflection_does_not_extend_the_fitted_stroke() {
        let mut scores = vec![0; 80 * 80];
        for row in 25..28 {
            scores[row * 80 + 10..row * 80 + 31].fill(55);
            scores[row * 80 + 31..row * 80 + 36].fill(11);
            scores[row * 80 + 36..row * 80 + 50].fill(20);
        }
        let found = detect(80, &vec![scores; 3]);
        assert_eq!(found.len(), 1);
        assert!(found[0].length < 24.);
    }

    #[test]
    fn short_glints_can_support_one_continuous_fainter_line() {
        let mut scores = vec![0; 80 * 80];
        for row in 25..28 {
            scores[row * 80 + 10..row * 80 + 30].fill(11);
            scores[row * 80 + 10..row * 80 + 16].fill(55);
            scores[row * 80 + 24..row * 80 + 30].fill(55);
        }
        let found = detect(80, &vec![scores; 3]);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].length, 20.);
    }

    #[test]
    fn no_ridges_along_a_mask_boundary_or_a_single_edge() {
        let mut im = vec![20.; 70 * 50];
        im[..70 * 12].fill(-1.);
        im[70 * 22..].fill(200.);
        let resp = response(70, &im);
        assert!(resp.iter().all(|&x| x == 0));
    }
}
