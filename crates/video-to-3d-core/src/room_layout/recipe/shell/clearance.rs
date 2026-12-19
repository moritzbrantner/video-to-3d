//! A camera observing a registered landmark has an unobstructed ray to it.
//! These rays can rule out a guessed boundary without identifying a wall.
use super::*;

struct Crossing {
    beyond: f64,
    along: f64,
    z: f64,
}

pub(super) struct Clearance {
    pub shift: f64,
    pub fitted: usize,
    pub checked: usize,
    pub cleared: usize,
}

fn estimate(mut fit: Vec<Crossing>, check: &[Crossing], width: f64) -> Option<Clearance> {
    if fit.len() < 12 || check.len() < 4 {
        return None;
    }
    // A compact patch visible through an aperture is not enough to
    // displace a whole boundary. Check spread on the old wall itself.
    let spread = |fit: &mut [Crossing], value: fn(&Crossing) -> f64| {
        fit.sort_unstable_by(|a, b| value(a).total_cmp(&value(b)));
        value(&fit[9 * fit.len() / 10]) - value(&fit[fit.len() / 10])
    };
    if spread(&mut fit, |v| v.along) < 0.18 * width || spread(&mut fit, |v| v.z) < 0.06 * width {
        return None;
    }
    // The furthest triangulations are especially sensitive to baseline
    // error. Use a robust extent and keep the result illustrative.
    fit.sort_unstable_by(|a, b| a.beyond.total_cmp(&b.beyond));
    let shift = fit[4 * fit.len() / 5].beyond;
    let cleared = check.iter().filter(|v| v.beyond <= shift).count();
    if shift > width || cleared * 2 <= check.len() {
        return None;
    }
    Some(Clearance {
        shift,
        fitted: fit.len(),
        checked: check.len(),
        cleared,
    })
}

pub(super) fn find(
    projection: &wall_patch::Projection,
    origin: V,
    angle: i32,
    width: f64,
    height: f64,
) -> Option<Clearance> {
    let e = projection.evidence;
    let outward = depth(angle);
    let tangent = right(angle);
    let mut fit = vec![];
    let mut check = vec![];
    for region in e.regions {
        if region.origin != crate::EvidenceOrigin::GeometricMultiView {
            continue;
        }
        let start = region.points.start;
        let points = e
            .landmarks
            .get(start..start.checked_add(region.points.count)?)?;
        for (i, &point) in points.iter().enumerate() {
            let p = V::from(point) / e.scale - V::z() * e.floor;
            let beyond = (p - origin).dot(&outward);
            if beyond < width * 0.015 {
                continue;
            }
            let mut eyes = vec![];
            let mut center = V::zeros();
            for frame in region.reference_frame.iter().chain(&region.source_frames) {
                let Some(&eye) = projection.eyes.get(frame) else {
                    continue;
                };
                let delta = (p - eye).dot(&outward);
                if delta <= beyond {
                    continue;
                }
                let hit = p - origin + (eye - p) * (beyond / delta);
                if hit.z > 0. && hit.z < height && hit.dot(&tangent).abs() < 0.5 * width {
                    center += hit;
                    eyes.push(eye);
                }
            }
            if crate::multi_view_objects::camera_separation(p, eyes.iter().copied()).is_err() {
                continue;
            }
            center /= eyes.len() as f64;
            // Keep each landmark in just one partition, including every
            // observation of a track that lasted many frames.
            let set = if (start + i) % 4 == 0 {
                &mut check
            } else {
                &mut fit
            };
            set.push(Crossing {
                beyond,
                along: center.dot(&tangent),
                z: center.z,
            });
        }
    }
    estimate(fit, &check, width)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EvidenceOrigin, EvidenceRange, SurfaceEvidenceRegion};

    fn test_scene(
        angle: i32,
        scale: f64,
        origin: EvidenceOrigin,
        baseline: f64,
        spread: f64,
        held_depth: f64,
    ) -> Option<Clearance> {
        let x = right(angle);
        let y = depth(angle);
        let point = |u: f64, d: f64, z: f64| (x * u + y * d + V::z() * z) * scale;
        let points = (0..60)
            .map(|i| {
                let d = if i % 4 == 0 {
                    held_depth
                } else if i == 3 {
                    12.
                } else {
                    2.5
                };
                point(
                    (f64::from(i % 10) - 4.5) * spread,
                    d,
                    0.2 + 0.15 * f64::from(i / 10),
                )
                .into()
            })
            .collect::<Vec<[f64; 3]>>();
        let regions = [SurfaceEvidenceRegion {
            origin,
            reference_frame: Some(0),
            source_frames: vec![1],
            points: EvidenceRange::new(0, points.len()),
        }];
        let request = ReconstructionRequest {
            frames: vec![],
            options: Default::default(),
        };
        let e = backing::Evidence {
            landmarks: &points,
            regions: &regions,
            scale: 1.,
            floor: 0.,
            request: &request,
        };
        let projection = wall_patch::Projection {
            evidence: &e,
            barriers: &[],
            views: vec![],
            eyes: BTreeMap::from([
                (0, point(-baseline, 0., 0.4)),
                (1, point(baseline, 0., 0.4)),
                (2, point(1., 0., 0.4)),
            ]),
        };
        find(
            &projection,
            point(0., 2., 0.),
            angle,
            2. * scale,
            1.5 * scale,
        )
    }

    #[test]
    fn only_observed_crossings_move_an_illustrative_boundary() {
        for (angle, scale) in [(0, 1.), (90, 0.1), (-90, 4.)] {
            let fit = test_scene(
                angle,
                scale,
                EvidenceOrigin::GeometricMultiView,
                0.25,
                0.15,
                2.4,
            )
            .unwrap();
            assert!((fit.shift - 0.5 * scale).abs() < 1e-8);
            assert_eq!((fit.fitted, fit.checked, fit.cleared), (45, 15, 15));
        }
    }

    #[test]
    fn weak_baseline_apertures_and_unsupported_depths_cannot_move_a_wall() {
        let fit = |baseline, spread, d| {
            test_scene(
                0,
                1.,
                EvidenceOrigin::GeometricMultiView,
                baseline,
                spread,
                d,
            )
        };
        assert!(fit(0.001, 0.15, 2.4).is_none());
        assert!(fit(0.25, 0.01, 2.4).is_none());
        assert!(fit(0.25, 0.15, 2.9).is_none());
        assert!(test_scene(
            0,
            1.,
            EvidenceOrigin::RevalidatedCompletion,
            0.25,
            0.15,
            2.4
        )
        .is_none());
    }
}
