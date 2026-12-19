//! Keep one unbounded silhouette from setting the floor under an entire
//! relative-scale scene. Require independent spatial and object support.

pub(super) fn estimate(points: &[[f64; 3]], bases: &[f64]) -> Option<f64> {
    if points.len() < 60 || bases.len() < 3 {
        return None;
    }
    let mut heights = points.iter().map(|p| p[2]).collect::<Vec<_>>();
    heights.sort_unstable_by(f64::total_cmp);
    let n = heights.len();
    let span = heights[n * 95 / 100] - heights[n / 20];
    if span <= 1e-8 {
        return None;
    }
    // Use the densest low horizontal slice, avoiding isolated points
    // below the room and higher surfaces such as tables.
    let mut start = 0;
    let mut best = &heights[..0];
    for end in 0..n / 5 {
        while heights[end] - heights[start] > span * 0.04 {
            start += 1;
        }
        if end + 1 - start > best.len() {
            best = &heights[start..=end];
        }
    }
    if best.len() < 30 || best.len() * 50 < n {
        return None;
    }
    let floor = best[best.len() / 2];
    let near = |z: f64| (z - floor).abs() <= 0.05 * span;
    if bases.iter().filter(|&&z| near(z)).count() < 3 {
        return None;
    }
    for k in 0..2 {
        let mut support = points
            .iter()
            .filter(|p| near(p[2]))
            .map(|p| p[k])
            .collect::<Vec<_>>();
        support.sort_unstable_by(f64::total_cmp);
        let last = support.len() - 1;
        if support[last * 9 / 10] - support[last / 10] < 0.5 * span {
            return None;
        }
    }
    Some(floor)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ground_needs_a_spread_patch_and_several_bases() {
        let mut points = (0..100)
            .map(|i| [(i % 10) as f64, (i / 10) as f64, 0.])
            .collect::<Vec<_>>();
        points.extend((1..=600).map(|i| [1., 2., i as f64 / 200.]));
        points.extend([[-1., 2., -3.]; 6]);
        let bases = [-2., 0.01, 0.07, 0.11, 1.3];
        assert_eq!(estimate(&points, &bases), Some(0.));
        assert_eq!(estimate(&points, &bases[..3]), None);
        for p in &mut points {
            p[0] = 1.;
        }
        assert_eq!(estimate(&points, &bases), None);
    }
}
