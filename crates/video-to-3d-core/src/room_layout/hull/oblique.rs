//! Constrain a bloated visual hull by a directly observed face, even when
//! the face does not follow either of the room's horizontal axes.
use super::*;
mod sides;

#[derive(Clone, Copy, serde::Serialize)]
pub(in crate::room_layout) struct DepthFit {
    #[serde(skip)]
    pub basis: M,
    pub landmarks: usize,
    pub before: f64,
    pub after: f64,
    pub slab: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub side_depth: Option<f64>,
    pub raw_fit: f64,
    pub raw_check: f64,
    pub adjusted_check: f64,
}

// This positive projective map fixes points at the anchor plane and
// retains the angular outline from the mean fitting camera. Depth stays
// monotone along a ray. Do not fold a vertex through the projection pole.
fn compress(
    vertices: &[[f64; 3]],
    eye: V,
    n: V,
    anchor: f64,
    factor: f64,
) -> Option<Vec<[f64; 3]>> {
    if anchor <= 1e-8 || !(0.0..=1.0).contains(&factor) || factor == 0. {
        return None;
    }
    vertices
        .iter()
        .map(|&p| {
            let ray = V::from(p) - eye;
            let depth = -ray.dot(&n);
            if depth <= 0. {
                return None;
            }
            let w = factor + (1. - factor) * depth / anchor;
            Some((eye + ray / w).into())
        })
        .collect()
}

pub(super) fn quantile(mut data: Vec<f64>, percent: usize) -> f64 {
    let n = data.len();
    *data
        .select_nth_unstable_by((n - 1) * percent / 100, f64::total_cmp)
        .1
}

fn basis(samples: &[V], eye: V) -> Option<(M, f64)> {
    if samples.len() < 12 {
        return None;
    }
    // Refit on the closest four fifths to suppress silhouette-edge outliers.
    let mut support = samples.to_vec();
    let mut normal = V::zeros();
    for pass in 0..3 {
        let mean = support.iter().sum::<V>() / support.len() as f64;
        let cov = support.iter().fold(M::zeros(), |a, p| {
            let d = p - mean;
            a + d * d.transpose()
        });
        let eig = cov.symmetric_eigen();
        let k = eig.eigenvalues.imin();
        normal = eig.eigenvectors.column(k).into_owned();
        if pass == 2 {
            let middle = eig.eigenvalues.sum() - eig.eigenvalues.max() - eig.eigenvalues.min();
            if middle <= 1e-10 || eig.eigenvalues[k] > middle * 0.18 {
                return None;
            }
        } else {
            let dev = |p: &V| (p - mean).dot(&normal).abs();
            support.sort_by(|p, q| dev(p).total_cmp(&dev(q)));
            support.truncate((samples.len() * 4).div_ceil(5));
        }
    }
    let mid = quantile(samples.iter().map(|p| normal.dot(p)).collect(), 50);
    let sign = (eye.dot(&normal) - mid).signum();
    let z = normal * sign;
    let x = if z.z.abs() > 0.9 {
        let mean = samples.iter().sum::<V>() / samples.len() as f64;
        let cov = samples.iter().fold(M::zeros(), |a, p| {
            let d = p - mean;
            let u = d - z * d.dot(&z);
            a + u * u.transpose()
        });
        let eig = cov.symmetric_eigen();
        eig.eigenvectors.column(eig.eigenvalues.imax()).into_owned()
    } else {
        V::z().cross(&z).try_normalize(1e-8)?
    };
    let y = z.cross(&x);
    Some((
        M::from_rows(&[x.transpose(), y.transpose(), z.transpose()]),
        mid * sign,
    ))
}

pub(super) fn support(
    views: &[View],
    masks: &[mv::View<'_>],
    points: &[[f64; 3]],
    regions: &[crate::SurfaceEvidenceRegion],
) -> Option<Vec<V>> {
    let mut support = vec![];
    for region in regions
        .iter()
        .filter(|r| r.origin == crate::EvidenceOrigin::GeometricMultiView)
    {
        let start = region.points.start;
        for &p in points.get(start..start.checked_add(region.points.count)?)? {
            let matches = views
                .iter()
                .enumerate()
                .filter(|(i, v)| {
                    *i != views.len() / 2
                        && (region.reference_frame == Some(v.frame)
                            || region.source_frames.contains(&v.frame))
                        && masks[*i].contains(p)
                })
                .take(2)
                .count();
            if matches == 2 {
                support.push(V::from(p));
            }
        }
    }
    Some(support)
}

pub(super) fn fit(
    views: &[View],
    masks: &[mv::View<'_>],
    checked: &[(&SemanticObservation, &FrameCamera)],
    points: &[[f64; 3]],
    regions: &[crate::SurfaceEvidenceRegion],
    baseline: (&mv::HullMesh, f64),
) -> Option<(mv::HullMesh, f64, DepthFit)> {
    if views.len() < 7 || baseline.1 < 0.7 {
        return None;
    }
    let held = views.len() / 2;
    let fitting = || (0..views.len()).filter(|&i| i != held);
    let eye = fitting().map(|i| views[i].eye).sum::<V>() / (views.len() - 1) as f64;
    let samples = support(views, masks, points, regions)?;
    let (basis, z) = basis(&samples, eye)?;
    let footprint = |basis: M, z: f64| {
        let mut bounds = vec![];
        for i in fitting() {
            let mut v = views[i].clone();
            v.eye = basis * v.eye;
            v.rotation *= basis.transpose();
            if v.eye.z <= z {
                return None;
            }
            if let Some(b) = span::bounds(&v, checked[i].0.mask.as_ref()?, z) {
                bounds.push(b);
            }
        }
        if bounds.len() < 5 {
            return None;
        }
        let lo = V::from_fn(|k, _| quantile(bounds.iter().map(|b| b.0[k]).collect(), 20));
        let hi = V::from_fn(|k, _| quantile(bounds.iter().map(|b| b.1[k]).collect(), 80));
        Some((lo, hi))
    };
    let (lo, hi) = footprint(basis, z)?;
    let (basis, z) = if basis[(2, 2)] > 0.9 {
        let (b, z) = sides::balance(&samples, basis, z, lo, hi).unwrap_or((basis, z));
        (sides::heading(&samples, b, lo, hi, z).unwrap_or(b), z)
    } else {
        (basis, z)
    };
    let (lo, hi) = footprint(basis, z)?;
    let size = hi - lo;
    if size.x.min(size.y) < 1e-6 {
        return None;
    }
    let extent = size.x.max(size.y);
    let depth = |p: V| (basis * p).z - z;
    let deviation = quantile(samples.iter().map(|&p| depth(p).abs()).collect(), 75);
    let original = quantile(
        baseline
            .0
            .vertices
            .iter()
            .map(|&p| depth(V::from(p)).abs())
            .collect(),
        80,
    );
    for k in 0..2 {
        let coords = samples.iter().map(|p| (basis * p)[k]).collect::<Vec<_>>();
        if quantile(coords.clone(), 90) - quantile(coords, 10) < 0.20 * size[k] {
            return None;
        }
    }
    if deviation > 0.065 * extent || original < 0.18 * extent || original < 4. * deviation {
        return None;
    }
    let n = basis.row(2).transpose();
    let slab = n.z > 0.9;
    let data = samples
        .into_iter()
        .map(Into::into)
        .collect::<Vec<[f64; 3]>>();
    let mut side_depth = None;
    let (mesh, score, raw_fit, raw_check, adjusted_check) = if slab {
        // Use the exposed face to estimate the footprint. Its unseen
        // underside remains an inference, even with dense top coverage.
        if data.len() < 30 {
            return None;
        }
        let thickness =
            (deviation * 3.).clamp(size.x.min(size.y) * 0.07, size.x.min(size.y) * 0.20);
        let initial = sides::Extent {
            lo: lo - V::z() * thickness,
            hi,
        };
        let refined = sides::refine(initial, basis, &data, views, masks);
        let assess = |bounds: sides::Extent| {
            let vertices = bounds.vertices(basis);
            let triangles = Solid::triangles();
            let mut hidden = BTreeMap::new();
            let mut scores = vec![];
            for (i, &(obs, camera)) in checked.iter().enumerate() {
                let visibility = span::Visibility {
                    view: &views[i],
                    camera,
                    mask: &masks[i],
                    points,
                    regions,
                };
                let depths = masks[i].surface_depth(&vertices, &triangles);
                scores.push(visibility.score(obs.mask.as_ref()?, depths, true, &mut hidden)?);
            }
            let placed = PlacedMesh {
                rotation: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
                translation: [0.; 3],
                scale: 1.,
                vertices: &vertices,
                reference_frame: views[0].frame,
            };
            let validation = mv::validate_visible_surface(
                &placed, &triangles, masks, checked, points, &data, &hidden,
            );
            let mean =
                |k: usize| fitting().map(|i| scores[i][k]).sum::<f64>() / (views.len() - 1) as f64;
            if validation.verdict != PlacementVerdict::Accepted
                || mean(0) < 0.6
                || mean(1) < 0.7
                || mean(2) < 0.90
                || scores[held][0] < 0.60
                || scores[held][1] < 0.60
                || scores[held][2] < 0.90
            {
                return None;
            }
            Some((
                mv::HullMesh {
                    vertices,
                    triangles,
                    validation,
                },
                mean(1),
                mean(0),
                scores[held][0],
                scores[held][1],
            ))
        };
        let refined = refined.and_then(|candidate| assess(candidate).map(|out| (candidate, out)));
        if let Some((candidate, result)) = refined {
            side_depth = Some((candidate.hi.z - candidate.lo.z) / extent);
            result
        } else {
            assess(initial)?
        }
    } else {
        let d = n.dot(&eye) - z;
        let factor = (deviation / original).clamp(0.03, 0.2);
        let anchor = d + 0.5 * deviation;
        let vertices = compress(&baseline.0.vertices, eye, n, anchor, factor)?;
        let faces = baseline.0.triangles.clone();
        let (mesh, quality, check) = validate_profile(
            views,
            masks,
            checked,
            points,
            baseline.1 - 0.08,
            vertices,
            faces,
        )?;
        (mesh, quality, quality, check, check)
    };
    let error = |m: &mv::HullMesh| {
        let mut errors = vec![];
        for i in fitting() {
            masks[i].depth_errors(m, &data, &mut errors);
        }
        if errors.is_empty() {
            return f64::INFINITY;
        }
        quantile(errors, 50) / extent
    };
    let before = error(baseline.0);
    let after = error(&mesh);
    if !before.is_finite()
        || after > 0.5 * before
        || after > 0.10
        || score - after < baseline.1 - before
    {
        return None;
    }
    Some((
        mesh,
        score,
        DepthFit {
            basis,
            landmarks: data.len(),
            before,
            after,
            slab,
            side_depth,
            raw_fit,
            raw_check,
            adjusted_check,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perspective_depth_correction_preserves_outline_and_ray_order() {
        let eye = V::new(1.0, -2.0, 0.3);
        let direction = V::new(0.2, 1.0, -0.15);
        let points = [1., 3., 6.].map(|d| (eye + direction * d).into());
        let result = compress(&points, eye, -V::y(), 3., 0.1).unwrap();
        let rays = result.iter().map(|&p| V::from(p) - eye).collect::<Vec<_>>();
        assert!(rays.iter().all(|ray| ray.cross(&direction).norm() < 1e-10));
        assert!(rays[0].y > 1. && rays[0].y < 3.);
        assert!((rays[1].y - 3.).abs() < 1e-10);
        assert!(rays[2].y > 3. && rays[2].y < 6.);
        assert!(compress(&points, eye, V::y(), 3., 0.1).is_none());
    }

    #[test]
    fn robust_plane_handles_tilt_and_rejects_collinear_evidence() {
        let r = nalgebra::Rotation3::from_euler_angles(0.12, 0., 0.48);
        for normal in [V::z(), V::y()] {
            let up = normal.cross(&V::x());
            let mut points = (0..60)
                .map(|i| r * (V::x() * f64::from(i % 10) + up * f64::from(i / 10) + normal * 2.))
                .collect::<Vec<_>>();
            points.push(points[0] + r * normal * 0.4);
            let (axes, z) = basis(&points, r * normal * 5.).unwrap();
            assert!((axes * (r * normal) - V::z()).norm() < 1e-8);
            assert!((z - 2.).abs() < 1e-8);
            assert!((axes.determinant() - 1.).abs() < 1e-8);
        }
        let line = (0..20).map(|i| V::x() * f64::from(i)).collect::<Vec<_>>();
        assert!(basis(&line, V::z()).is_none());
    }
}
