//! A foreground detector can claim the visible background around another
//! object. The image boundary then forms a spurious outer contour. Its
//! intersection across cameras can score highly even with no visible sides.
use super::View;

pub(crate) fn unbounded_surround(views: &[View<'_>]) -> bool {
    views.len() >= 4
        && views
            .iter()
            .enumerate()
            .all(|(index, view)| index == views.len() / 2 || surrounds_gap(view))
}

fn surrounds_gap(view: &View<'_>) -> bool {
    if view.area <= view.mask.len() / 2 {
        return false;
    }
    let (w, h) = (view.width, view.height);
    let rows = || view.mask.chunks_exact(w);
    let filled = |row: &[bool]| row.iter().filter(|&&b| b).count();
    let borders = [
        filled(&view.mask[..w]) > w / 10,
        filled(&view.mask[view.mask.len() - w..]) > w / 10,
        rows().filter(|row| row[0]).count() > h / 10,
        rows().filter(|row| row[w - 1]).count() > h / 10,
    ];
    if borders.into_iter().filter(|&b| b).count() < 3 {
        return false;
    }

    // Count missing pixels bracketed by the mask on both axes. Scan the
    // existing bitmap with one span per column, independent of gap location.
    let mut spans = vec![(h, 0); w];
    for (y, row) in rows().enumerate() {
        for (span, &hit) in spans.iter_mut().zip(row) {
            if hit {
                span.0 = span.0.min(y);
                span.1 = y;
            }
        }
    }
    let mut gap = 0;
    for (y, row) in rows().enumerate() {
        if let (Some(left), Some(right)) =
            (row.iter().position(|&b| b), row.iter().rposition(|&b| b))
        {
            gap += (left..right)
                .filter(|&x| !row[x] && spans[x].0 < y && y < spans[x].1)
                .count();
        }
    }
    gap >= view.mask.len().div_ceil(16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multi_view_objects::tests::{camera, sphere_mask};

    #[test]
    fn only_fitting_images_can_establish_an_unbounded_surround() {
        let cam = camera(0., 0);
        let mut obs = sphere_mask(&cam, 0);
        let ordinary = obs.clone();
        let mask = obs.mask.as_mut().unwrap();
        mask.counts.insert(0, 0);
        let views = |i: usize| {
            (0..5)
                .map(|k| View::new(&cam, if i == k { &ordinary } else { &obs }).unwrap())
                .collect::<Vec<_>>()
        };
        assert!(unbounded_surround(&views(2)));
        assert!(!unbounded_surround(&views(1)));
        assert!(!unbounded_surround(&views(2)[..3]));
    }

    #[test]
    fn large_solid_and_bounded_ring_do_not_count_as_background() {
        let cam = camera(0., 0);
        let mut obs = sphere_mask(&cam, 0);
        let mut pixels = vec![true; 96 * 96];
        for (gap, margin, expected) in
            [(0, 0, false), (10, 0, false), (32, 0, true), (32, 4, false)]
        {
            for (i, p) in pixels.iter_mut().enumerate() {
                let (x, y) = (i % 96, i / 96);
                *p = (margin..96 - margin).contains(&x)
                    && (margin..96 - margin).contains(&y)
                    && !((14..14 + gap).contains(&x) && (48..48 + gap).contains(&y));
            }
            obs.mask = Some(crate::clean_plate::encode(96, 96, &pixels));
            assert_eq!(surrounds_gap(&View::new(&cam, &obs).unwrap()), expected);
        }
    }
}
