//! Recover a translation and a single scale from the support planes of
//! whole pixel footprints. The input mesh supplies all shape and orientation.
use super::*;
use nalgebra::{Matrix4, Vector4};

pub(in crate::room_layout) struct Adjustment {
    pub center: V,
    pub shift: V,
    pub scale: f64,
}

pub(in crate::room_layout) fn estimate<'a>(
    views: impl Iterator<Item = (&'a View, &'a SemanticObservation)>,
    vertices: &[[f64; 3]],
) -> Result<Adjustment, &'static str> {
    let outlines = views
        .filter_map(|(view, obs)| outline_in(view, obs.mask.as_ref()?, obs.bbox))
        .collect::<Vec<_>>();
    let center = vertices.iter().map(|&v| V::from(v)).sum::<V>() / vertices.len() as f64;
    // A single translation and scale are shared by every vertex. Bound
    // triangulation error using all fitting rays, including repeated views.
    let mut information = M::zeros();
    for row in &outlines {
        let ray = (center - row.view.eye)
            .try_normalize(1e-10)
            .ok_or("invalid extent")?;
        information += M::identity() - ray * ray.transpose();
    }
    if outlines.len() < 4
        || information.symmetric_eigen().eigenvalues.min() < outlines.len() as f64 / 8.
    {
        return Err("limited angles");
    }
    let radius = vertices
        .iter()
        .map(|&v| (V::from(v) - center).norm())
        .fold(0., f64::max);
    let dirs = directions();
    let mut equations = Vec::with_capacity(COUNT * outlines.len());
    for row in &outlines {
        let v = row.view;
        let delta = center - v.eye;
        let z = (v.rotation * delta).z;
        if z <= radius || radius <= 0. {
            return Err("invalid extent");
        }
        for (dir, limit) in dirs.iter().zip(row.limits) {
            // A foreground pixel occupies a unit square about its center.
            let edge = limit + 0.5 * (dir.x.abs() + dir.y.abs());
            let g = v.rotation.transpose() * V::new(v.f * dir.x, v.f * dir.y, -edge) / z;
            // Under uniform positive scaling the same support point stays
            // extreme, so the four unknowns enter each plane linearly.
            let h = vertices
                .iter()
                .map(|&p| g.dot(&(V::from(p) - center)))
                .fold(f64::NEG_INFINITY, f64::max);
            equations.push((
                Vector4::new(g.x * radius, g.y * radius, g.z * radius, h),
                -g.dot(&delta) - h,
            ));
        }
    }
    let mut solution = Vector4::zeros();
    for _ in 0..12 {
        let mut lhs = Matrix4::zeros();
        let mut rhs = Vector4::zeros();
        for (g, residual) in &equations {
            // Reduce the influence of a protruding pixel or truncated mask.
            let w = 1. / (1. + (residual - g.dot(&solution)).powi(2)).sqrt();
            lhs += w * g * g.transpose();
            rhs += w * g * *residual;
        }
        let next = lhs.cholesky().ok_or("underdetermined")?.solve(&rhs);
        let change = (next - solution).norm();
        solution = next;
        if change < 1e-6 {
            break;
        }
    }
    if !solution.iter().all(|v| v.is_finite())
        || solution.xyz().norm() > 0.2
        || solution.w.abs() > 0.2
    {
        return Err("large correction");
    }
    Ok(Adjustment {
        center,
        shift: solution.xyz() * radius,
        scale: 1. + solution.w,
    })
}
