//! Planar polygon helpers shared by coverage, image ownership, stitching and clipping.

use nalgebra::Vector2;

pub(super) fn cross2(a: Vector2<f64>, b: Vector2<f64>) -> f64 {
    a.x * b.y - a.y * b.x
}

pub(super) fn polygon_area(points: &[Vector2<f64>]) -> f64 {
    if points.len() < 3 {
        return 0.0;
    }
    (0..points.len())
        .map(|index| cross2(points[index], points[(index + 1) % points.len()]))
        .sum::<f64>()
        .abs()
        * 0.5
}

pub(super) fn split_polygon(
    polygon: &[Vector2<f64>],
    a: Vector2<f64>,
    b: Vector2<f64>,
    orientation: f64,
) -> (Vec<Vector2<f64>>, Vec<Vector2<f64>>) {
    let signed = |point: Vector2<f64>| orientation * cross2(b - a, point - a);
    let mut included = Vec::new();
    let mut excluded = Vec::new();
    if polygon.is_empty() {
        return (included, excluded);
    }
    for index in 0..polygon.len() {
        let previous = polygon[(index + polygon.len() - 1) % polygon.len()];
        let current = polygon[index];
        let before = signed(previous);
        let after = signed(current);
        if (before < 0.0 && after > 0.0) || (before > 0.0 && after < 0.0) {
            let intersection = previous + (current - previous) * (before / (before - after));
            included.push(intersection);
            excluded.push(intersection);
        }
        if after >= 0.0 {
            included.push(current);
        }
        if after <= 0.0 {
            excluded.push(current);
        }
    }
    (included, excluded)
}
