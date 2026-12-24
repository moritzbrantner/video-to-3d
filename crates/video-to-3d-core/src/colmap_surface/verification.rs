//! Cross-view verification: a depth sample becomes a surface point only when
//! another registered view measured the same surface at the same depth and color.

use super::report::VerificationFunnel;
use super::Grid;
use crate::multi_view::RegisteredCamera;
use crate::*;
use nalgebra::Vector3;
use std::collections::BTreeMap;

pub(super) struct View<'a> {
    pub(super) grid: &'a Grid,
    pub(super) camera: &'a RegisteredCamera,
    pub(super) image: &'a FrameInput,
}

impl View<'_> {
    fn rgb(&self, x: usize, y: usize) -> [u8; 3] {
        let offset = (y * self.image.width as usize + x) * 4;
        [
            self.image.rgba[offset],
            self.image.rgba[offset + 1],
            self.image.rgba[offset + 2],
        ]
    }
}

pub(super) fn verify_patch(
    reference: &View<'_>,
    source: &View<'_>,
    stride: usize,
    reference_stride: usize,
    focal: f64,
    origin: EvidenceOrigin,
    funnel: &mut VerificationFunnel,
) -> Vec<(Point3, DenseGridSite)> {
    let width = reference.image.width as usize;
    let height = reference.image.height as usize;
    let cols = width.div_ceil(stride);
    let rows = height.div_ceil(stride);
    let cx = width as f64 / 2.0;
    let cy = height as f64 / 2.0;
    let mut points = Vec::new();
    let source_center = source.camera.camera_center();
    let ref_center = reference.camera.camera_center();
    let learned = origin == EvidenceOrigin::LearnedMultiView;
    // The learned preview only needs resolvable image displacement to test
    // consistency. Stereo still needs its stronger triangulation baseline.
    let min_parallax_cos = if learned {
        (1. / focal).atan().cos()
    } else {
        0.5_f64.to_radians().cos()
    };
    for i in 0..reference.grid.depth.len() {
        let x = (i % cols) * stride;
        let y = (i / cols) * stride;
        if !x.is_multiple_of(reference_stride) || !y.is_multiple_of(reference_stride) {
            continue;
        }
        funnel.reference_samples += 1;
        let z = reference.grid.sample(i);
        if z <= 0. {
            funnel.missing_reference_depth += 1;
            continue;
        }
        let ray = Vector3::new(
            (x as f64 + 0.5 - cx) / focal,
            (y as f64 + 0.5 - cy) / focal,
            1.,
        );
        let world = reference.camera.rotation.transpose()
            * (ray * f64::from(z) - reference.camera.translation);
        let direction = world - ref_center;
        let from_source = world - source_center;
        if direction.dot(&from_source) >= min_parallax_cos * direction.norm() * from_source.norm() {
            funnel.insufficient_parallax += 1;
            continue;
        }
        let q = source.camera.rotation * world + source.camera.translation;
        if q.z <= 0. {
            funnel.behind_source += 1;
            continue;
        }
        let u = focal * q.x / q.z + cx - 0.5;
        let v = focal * q.y / q.z + cy - 0.5;
        let col = (u / stride as f64).round() as usize;
        let row = (v / stride as f64).round() as usize;
        if !(0.0..width as f64).contains(&u)
            || !(0.0..height as f64).contains(&v)
            || col >= cols
            || row >= rows
        {
            funnel.outside_source += 1;
            continue;
        }
        let other = f64::from(source.grid.sample(row * cols + col));
        // Require an independent measurement in the source map. A foreground/background
        // transition, an unobserved pixel, or an inconsistent depth cannot create topology.
        if other <= 0. {
            funnel.missing_source_depth += 1;
            continue;
        }
        let disagreement = (other - q.z).abs() / q.z;
        // Estimates share a network, so depth agreement cannot prove geometry.
        // For the separate learned preview, bound the effect of depth error in
        // image space as well. Following the source ray back at its predicted
        // depth must return to the same grid footprint, even at wide baselines.
        let consistent = if learned {
            let at_source_depth = source_center + from_source * (other / q.z);
            let back = reference.camera.rotation * at_source_depth + reference.camera.translation;
            let error = (back.xy() / back.z - ray.xy()).norm() * focal;
            disagreement <= 0.08 && back.z > 0. && error <= reference_stride as f64
        } else {
            disagreement <= 0.02
        };
        if !consistent {
            funnel.depth_disagreement += 1;
            continue;
        }
        let [r, g, b] = reference.rgb(x, y);
        let rgb = source.rgb(
            (u.round() as usize).min(width - 1),
            (v.round() as usize).min(height - 1),
        );
        let color_error = u32::from(r.abs_diff(rgb[0]))
            + u32::from(g.abs_diff(rgb[1]))
            + u32::from(b.abs_diff(rgb[2]));
        if color_error > 105 {
            funnel.color_disagreement += 1;
            continue;
        }
        funnel.accepted += 1;
        // Both depths are model claims, so the weaker one bounds the sample.
        let model = reference
            .grid
            .model_confidence(i)
            .min(source.grid.model_confidence(row * cols + col));
        if model < 0.5 {
            funnel.accepted_low_model_confidence += 1;
        }
        points.push((
            Point3 {
                x: world.x as f32,
                y: world.y as f32,
                z: world.z as f32,
                r,
                g,
                b,
                confidence: if learned {
                    (0.5 * (1. - disagreement / 0.08)) as f32 * model
                } else {
                    (1. - disagreement) as f32
                },
            },
            DenseGridSite {
                x: x as u32,
                y: y as u32,
            },
        ));
    }
    points
}

pub(super) struct VerifiedSample {
    pub(super) point: Point3,
    pub(super) site: DenseGridSite,
    /// Every source camera that independently verified this reference sample.
    pub(super) sources: Vec<usize>,
}

/// Merge the samples each source verified into one reference grid. A sample's position comes
/// from the reference depth alone, so every verifying source agrees on it; meshing the union
/// once keeps one reference view a connected surface instead of source-wise islands (the TUM
/// diagnosis of 2026-11-21 measured 3,586 islands before, 466 after). Confidence keeps the
/// strongest agreement. Output is ordered by grid row, then column.
pub(super) fn verified_union(
    candidates: Vec<(usize, Vec<(Point3, DenseGridSite)>)>,
) -> Vec<VerifiedSample> {
    let mut union = BTreeMap::<(u32, u32), VerifiedSample>::new();
    for (source, patch) in candidates {
        for (point, site) in patch {
            union
                .entry((site.y, site.x))
                .and_modify(|sample| {
                    sample.point.confidence = sample.point.confidence.max(point.confidence);
                    sample.sources.push(source);
                })
                .or_insert(VerifiedSample {
                    point,
                    site,
                    sources: vec![source],
                });
        }
    }
    union
        .into_values()
        .map(|mut sample| {
            sample.sources.sort_unstable();
            sample.sources.dedup();
            sample
        })
        .collect()
}
