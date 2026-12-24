use crate::{multi_view::RegisteredCamera, EvidencePointAttributes, FrameInput, Point3};
use nalgebra::Vector3;
use serde::Serialize;
use std::{cmp::Ordering, collections::BTreeMap};

const MAX_SOURCE_VIEWS: usize = 4;
const DEPTH_HYPOTHESES: usize = 24;
/// Sub-steps per coarse hypothesis step when refining the winning hypothesis.
const DEPTH_REFINEMENT_STEPS: usize = 4;
/// Preferred source baseline as a share of the reference's median landmark depth
/// (about 7° of triangulation angle). Sources are ranked by how close their
/// baseline is to it on a log scale, so a slow pan's dense depth is not limited
/// to the adjacent frames' sub-pixel disparities (#138).
const PREFERRED_SOURCE_BASELINE_RATIO: f64 = 0.12;
const MIN_VISIBLE_SPARSE_POINTS: usize = 8;
const PATCH_RADIUS: i32 = 1;
const MIN_REFERENCE_CONTRAST: f64 = 14.0;
const MAX_PHOTOMETRIC_ERROR: f64 = 18.0;
const MIN_AMBIGUITY_MARGIN: f64 = 1.0;
const MAX_RECIPROCAL_RELATIVE_DEPTH_ERROR: f64 = 0.08;
const MAX_FUSION_RELATIVE_POSITION_ERROR: f64 = 0.08;
const MIN_FUSION_OBSERVATIONS: usize = 2;
const SURFACE_COMPLETION_PASSES: usize = 2;
const MIN_SURFACE_NEIGHBORS: usize = 3;
const MAX_SURFACE_NEIGHBOR_RELATIVE_DEPTH_SPREAD: f64 = 0.06;
const SURFACE_COMPLETION_CONFIDENCE_SCALE: f64 = 0.85;
/// Depth-hypothesis margin (photometric error units) at which a depth is unambiguous.
const DEPTH_MARGIN_SATURATION: f64 = 6.0;

#[derive(Clone, Debug, Default, Serialize)]
pub struct DenseStats {
    pub attempted: bool,
    pub skip_reason: Option<String>,
    pub reference_frame: Option<usize>,
    pub source_views: usize,
    pub source_frames: Vec<usize>,
    pub sampled_pixels: usize,
    pub depth_hypotheses: usize,
    pub accepted_points: usize,
    pub surface_completion_proposals: usize,
    pub surface_completed_points: usize,
    pub surface_completion_rejected_texture: usize,
    pub surface_completion_rejected_cross_view: usize,
    pub surface_completion_rejected_reciprocal: usize,
    pub surface_completion_rejected_fusion: usize,
    pub surface_completion_rejected_footprint: usize,
    pub grid_stride: usize,
    pub grid_border: u32,
    pub reciprocal_checked_points: usize,
    pub reciprocal_rejected_points: usize,
    pub reciprocal_consistent_points: usize,
    pub fusion_input_observations: usize,
    pub fusion_rejected_observations: usize,
    pub fusion_rejected_points: usize,
    pub median_fusion_observations: Option<f32>,
    pub median_supporting_views: Option<f32>,
    pub median_photometric_error: Option<f32>,
    pub search_min_depth: Option<f32>,
    pub search_max_depth: Option<f32>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct DenseGridSite {
    pub x: u32,
    pub y: u32,
}

#[derive(Clone, Debug, Default)]
pub(super) struct DenseAnalysis {
    pub stats: DenseStats,
    pub points: Vec<Point3>,
    pub grid_sites: Vec<DenseGridSite>,
    /// Per-point reciprocal-consistency and depth-margin evidence, parallel to `points`.
    pub point_attributes: Vec<EvidencePointAttributes>,
}

impl DenseAnalysis {
    fn skipped(reason: impl Into<String>) -> Self {
        Self {
            stats: DenseStats {
                skip_reason: Some(reason.into()),
                ..DenseStats::default()
            },
            points: Vec::new(),
            grid_sites: Vec::new(),
            point_attributes: Vec::new(),
        }
    }
}

#[derive(Clone, Copy)]
struct Candidate {
    index: usize,
    depth: f64,
    position: Vector3<f64>,
    support: usize,
    error: f64,
}

#[derive(Clone, Copy, Debug)]
struct FusedDepthObservation {
    position: Vector3<f64>,
    observations: usize,
    rejected_observations: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct SurfaceCompletionStats {
    proposals: usize,
    accepted: usize,
    rejected_texture: usize,
    rejected_cross_view: usize,
    rejected_reciprocal: usize,
    rejected_fusion: usize,
    rejected_footprint: usize,
}

impl SurfaceCompletionStats {
    fn rejected_total(self) -> usize {
        self.rejected_texture
            + self.rejected_cross_view
            + self.rejected_reciprocal
            + self.rejected_fusion
            + self.rejected_footprint
    }

    fn outcomes(self) -> usize {
        self.accepted + self.rejected_total()
    }
}

struct SourceView<'a> {
    camera: &'a RegisteredCamera,
    frame: &'a FrameInput,
    luma: Vec<u8>,
    search_min_depth: f64,
    search_max_depth: f64,
}

#[cfg(test)]
pub(super) fn estimate_depth_points(
    frames: &[FrameInput],
    cameras: &[RegisteredCamera],
    sparse_points: &[Vector3<f64>],
    focal: f64,
) -> DenseAnalysis {
    estimate_depth_points_with_control(
        frames,
        cameras,
        sparse_points,
        focal,
        false,
        &mut crate::ReconstructionControl::new(&mut || false),
    )
}

pub(super) fn estimate_depth_points_with_control(
    frames: &[impl std::borrow::Borrow<FrameInput>],
    cameras: &[RegisteredCamera],
    sparse_points: &[Vector3<f64>],
    focal: f64,
    fine_grid: bool,
    control: &mut crate::ReconstructionControl<'_>,
) -> DenseAnalysis {
    if frames.is_empty() {
        return DenseAnalysis::skipped("no sampled frames are available");
    }
    if cameras.len() < 2 {
        return DenseAnalysis::skipped("fewer than two accepted registered cameras are available");
    }
    if sparse_points.len() < MIN_VISIBLE_SPARSE_POINTS {
        return DenseAnalysis::skipped(format!(
            "fewer than {MIN_VISIBLE_SPARSE_POINTS} accepted sparse landmarks are available"
        ));
    }

    let width = frames[0].borrow().width;
    let height = frames[0].borrow().height;
    if width < 16 || height < 16 {
        return DenseAnalysis::skipped("sampled frames are too small for coarse depth estimation");
    }

    let Some((reference, mut visible_depths)) = cameras
        .iter()
        .filter_map(|camera| {
            let depths = visible_depths(camera, sparse_points, width, height, focal);
            (depths.len() >= MIN_VISIBLE_SPARSE_POINTS).then_some((camera, depths))
        })
        .max_by(|(left_camera, left_depths), (right_camera, right_depths)| {
            left_depths
                .len()
                .cmp(&right_depths.len())
                .then_with(|| right_camera.frame_index.cmp(&left_camera.frame_index))
        })
    else {
        return DenseAnalysis::skipped(format!(
            "no registered camera sees at least {MIN_VISIBLE_SPARSE_POINTS} accepted sparse landmarks inside its image"
        ));
    };

    visible_depths.sort_by(|left, right| left.partial_cmp(right).unwrap_or(Ordering::Equal));
    let lower = quantile(&visible_depths, 0.10);
    let upper = quantile(&visible_depths, 0.90);
    if !lower.is_finite() || !upper.is_finite() || lower <= 0.0 || upper <= 0.0 {
        return DenseAnalysis::skipped(
            "visible sparse landmarks do not provide a finite positive depth-search envelope",
        );
    }
    let search_min_depth = (lower * 0.8).max(1.0e-4);
    let search_max_depth = (upper * 1.25).max(search_min_depth * 1.2);
    let median_depth = quantile(&visible_depths, 0.50);

    let Some(reference_frame) = frames.get(reference.frame_index).map(std::borrow::Borrow::borrow) else {
        return DenseAnalysis::skipped("the selected reference camera has no sampled frame");
    };

    let mut sources: Vec<(&RegisteredCamera, &FrameInput, f64, f64)> = cameras
        .iter()
        .filter(|camera| camera.frame_index != reference.frame_index)
        .filter_map(|camera| {
            let frame = frames.get(camera.frame_index)?.borrow();
            let baseline = (camera.camera_center() - reference.camera_center()).norm();
            if baseline < median_depth * 0.005
                || !projects_reference_center(reference, camera, median_depth, width, height, focal)
            {
                return None;
            }
            let (source_min_depth, source_max_depth) =
                depth_search_bounds(camera, sparse_points, frame.width, frame.height, focal)?;
            Some((camera, frame, source_min_depth, source_max_depth))
        })
        .collect();
    let baseline_preference = |camera: &RegisteredCamera| {
        let ratio = (camera.camera_center() - reference.camera_center()).norm() / median_depth;
        (ratio / PREFERRED_SOURCE_BASELINE_RATIO).ln().abs()
    };
    sources.sort_by(|(left, _, _, _), (right, _, _, _)| {
        baseline_preference(left)
            .partial_cmp(&baseline_preference(right))
            .unwrap_or(Ordering::Equal)
            .then_with(|| {
                left.frame_index
                    .abs_diff(reference.frame_index)
                    .cmp(&right.frame_index.abs_diff(reference.frame_index))
            })
            .then_with(|| left.frame_index.cmp(&right.frame_index))
    });
    sources.truncate(MAX_SOURCE_VIEWS);
    if sources.is_empty() {
        return DenseAnalysis::skipped(format!(
            "no second registered camera has sufficient baseline, overlap, and at least {MIN_VISIBLE_SPARSE_POINTS} visible sparse landmarks for reciprocal depth consistency"
        ));
    }

    let reference_luma = to_luma(reference_frame);
    let source_views: Vec<SourceView<'_>> = sources
        .into_iter()
        .map(
            |(camera, frame, source_min_depth, source_max_depth)| SourceView {
                camera,
                frame,
                luma: to_luma(frame),
                search_min_depth: source_min_depth,
                search_max_depth: source_max_depth,
            },
        )
        .collect();
    let source_frames = source_views
        .iter()
        .map(|source| source.camera.frame_index)
        .collect();

    let stride = super::grid_stride(width, height, fine_grid);
    let border = (PATCH_RADIUS + 2) as u32;
    let mut points = Vec::new();
    let mut grid_sites = Vec::new();
    let mut point_attributes = Vec::new();
    let mut errors = Vec::new();
    let mut supports = Vec::new();
    let mut sampled_pixels = 0usize;
    let mut reciprocal_checked_points = 0usize;
    let mut reciprocal_rejected_points = 0usize;
    let mut reciprocal_consistent_points = 0usize;
    let mut fusion_input_observations = 0usize;
    let mut fusion_rejected_observations = 0usize;
    let mut fusion_rejected_points = 0usize;
    let mut fusion_observation_counts = Vec::new();

    for y in (border..height - border).step_by(stride) {
        if control.is_canceled() {
            return DenseAnalysis::skipped("dense reconstruction canceled");
        }
        for x in (border..width - border).step_by(stride) {
            if patch_contrast(&reference_luma, width, height, x as f64, y as f64)
                < MIN_REFERENCE_CONTRAST
            {
                continue;
            }
            sampled_pixels += 1;

            let score = |depth: f64| -> Option<(usize, f64)> {
                let mut source_errors = Vec::new();
                for source in &source_views {
                    let Some(error) = patch_error(
                        reference,
                        source.camera,
                        &reference_luma,
                        &source.luma,
                        width,
                        height,
                        source.frame.width,
                        source.frame.height,
                        x as f64,
                        y as f64,
                        depth,
                        focal,
                    ) else {
                        continue;
                    };
                    if error <= MAX_PHOTOMETRIC_ERROR {
                        source_errors.push(error);
                    }
                }
                if source_errors.is_empty() {
                    return None;
                }
                source_errors
                    .sort_by(|left, right| left.partial_cmp(right).unwrap_or(Ordering::Equal));
                Some((source_errors.len(), quantile(&source_errors, 0.50)))
            };
            let mut candidates = Vec::with_capacity(DEPTH_HYPOTHESES);
            for hypothesis in 0..DEPTH_HYPOTHESES {
                let depth = 1.0
                    / hypothesis_inverse_depth(
                        search_min_depth,
                        search_max_depth,
                        hypothesis as f64,
                    );
                let Some((support, error)) = score(depth) else {
                    continue;
                };
                candidates.push(Candidate {
                    index: hypothesis,
                    depth,
                    position: unproject(reference, x as f64, y as f64, depth, width, height, focal),
                    support,
                    error,
                });
            }

            candidates.sort_by(|left, right| {
                right
                    .support
                    .cmp(&left.support)
                    .then_with(|| {
                        left.error
                            .partial_cmp(&right.error)
                            .unwrap_or(Ordering::Equal)
                    })
                    .then_with(|| {
                        left.depth
                            .partial_cmp(&right.depth)
                            .unwrap_or(Ordering::Equal)
                    })
            });
            let Some(best) = candidates.first().copied() else {
                continue;
            };
            if best.error > MAX_PHOTOMETRIC_ERROR {
                continue;
            }

            let comparable_second = candidates
                .iter()
                .skip(1)
                .find(|candidate| candidate.support == best.support);
            let ambiguity_margin =
                comparable_second.map_or(f64::INFINITY, |second| second.error - best.error);
            if ambiguity_margin < MIN_AMBIGUITY_MARGIN {
                continue;
            }
            let mut best = best;
            if let Some(depth) =
                refine_hypothesis_depth(search_min_depth, search_max_depth, best.index, |depth| {
                    score(depth)
                        .and_then(|(support, error)| (support >= best.support).then_some(error))
                })
            {
                best.depth = depth;
                best.position =
                    unproject(reference, x as f64, y as f64, depth, width, height, focal);
            }
            reciprocal_checked_points += 1;
            let reciprocal_positions = reciprocal_depth_observations(
                best.position,
                reference,
                reference_frame,
                &reference_luma,
                &source_views,
                focal,
            );
            if reciprocal_positions.is_empty() {
                reciprocal_rejected_points += 1;
                continue;
            }
            reciprocal_consistent_points += 1;
            fusion_input_observations += 1 + reciprocal_positions.len();

            let fused = fuse_depth_observations(best.position, &reciprocal_positions, best.depth);
            fusion_rejected_observations += fused.rejected_observations;
            if fused.observations < MIN_FUSION_OBSERVATIONS {
                fusion_rejected_points += 1;
                continue;
            }
            fusion_observation_counts.push(fused.observations as f64);

            let support_confidence = best.support as f64 / source_views.len() as f64;
            let reciprocal_confidence =
                ((fused.observations - 1) as f64 / source_views.len() as f64).clamp(0.0, 1.0);
            let error_confidence = 1.0 / (1.0 + best.error / 8.0);
            let depth_margin = depth_margin_score(ambiguity_margin);
            let margin_confidence = depth_margin.max(0.2);
            let confidence =
                (support_confidence * reciprocal_confidence * error_confidence * margin_confidence)
                    .clamp(0.05, 1.0) as f32;
            let (r, g, b) = sample_rgb(reference_frame, x, y);
            points.push(Point3 {
                x: fused.position.x as f32,
                y: fused.position.y as f32,
                z: fused.position.z as f32,
                confidence,
                r,
                g,
                b,
            });
            grid_sites.push(DenseGridSite { x, y });
            point_attributes.push(EvidencePointAttributes {
                reciprocal_consistency: reciprocal_confidence as f32,
                depth_margin: depth_margin as f32,
            });
            errors.push(best.error);
            supports.push(best.support as f64);
        }
    }

    let surface_completion = complete_surface_samples_with_control(
        reference,
        reference_frame,
        &reference_luma,
        &source_views,
        &mut points,
        &mut grid_sites,
        &mut point_attributes,
        &mut errors,
        &mut supports,
        width,
        height,
        border,
        stride,
        focal,
        control,
    );

    DenseAnalysis {
        stats: DenseStats {
            attempted: true,
            skip_reason: None,
            reference_frame: Some(reference.frame_index),
            source_views: source_views.len(),
            source_frames,
            sampled_pixels,
            depth_hypotheses: DEPTH_HYPOTHESES,
            accepted_points: points.len(),
            surface_completion_proposals: surface_completion.proposals,
            surface_completed_points: surface_completion.accepted,
            surface_completion_rejected_texture: surface_completion.rejected_texture,
            surface_completion_rejected_cross_view: surface_completion.rejected_cross_view,
            surface_completion_rejected_reciprocal: surface_completion.rejected_reciprocal,
            surface_completion_rejected_fusion: surface_completion.rejected_fusion,
            surface_completion_rejected_footprint: surface_completion.rejected_footprint,
            grid_stride: stride,
            grid_border: border,
            reciprocal_checked_points,
            reciprocal_rejected_points,
            reciprocal_consistent_points,
            fusion_input_observations,
            fusion_rejected_observations,
            fusion_rejected_points,
            median_fusion_observations: median_option(&mut fusion_observation_counts)
                .map(|value| value as f32),
            median_supporting_views: median_option(&mut supports).map(|value| value as f32),
            median_photometric_error: median_option(&mut errors).map(|value| value as f32),
            search_min_depth: Some(search_min_depth as f32),
            search_max_depth: Some(search_max_depth as f32),
        },
        points,
        grid_sites,
        point_attributes,
    }
}

/// Inverse depth of hypothesis `index` on the uniform inverse-depth sweep.
fn hypothesis_inverse_depth(search_min_depth: f64, search_max_depth: f64, index: f64) -> f64 {
    let t = index / (DEPTH_HYPOTHESES - 1) as f64;
    (1.0 / search_min_depth) * (1.0 - t) + (1.0 / search_max_depth) * t
}

/// Refines a winning sweep hypothesis below the coarse hypothesis spacing.
///
/// The coarse sweep spaces hypotheses uniformly in inverse depth; on a small
/// baseline one step can span several centimetres at the reference depth, so
/// the winning hypothesis alone quantizes depth far above the mesh support
/// tolerance. This samples `cost` at `DEPTH_REFINEMENT_STEPS` sub-steps per
/// coarse step within one coarse step either side of the winner, then fits a
/// parabola through the best sub-step and its neighbours. Returns the refined
/// depth, or `None` when no sub-step has a finite cost.
fn refine_hypothesis_depth(
    search_min_depth: f64,
    search_max_depth: f64,
    best_index: usize,
    mut cost: impl FnMut(f64) -> Option<f64>,
) -> Option<f64> {
    let last = (DEPTH_HYPOTHESES - 1) as f64;
    let steps = DEPTH_REFINEMENT_STEPS as isize;
    // Sub-steps beyond the sweep's ends are skipped, so the parabola never
    // extrapolates past the search envelope.
    let samples: Vec<(f64, Option<f64>)> = (-steps..=steps)
        .map(|offset| best_index as f64 + offset as f64 / steps as f64)
        .filter(|index| (0.0..=last).contains(index))
        .map(|index| {
            let inverse_depth = hypothesis_inverse_depth(search_min_depth, search_max_depth, index);
            (inverse_depth, cost(1.0 / inverse_depth))
        })
        .collect();
    let (best, _) = samples
        .iter()
        .enumerate()
        .filter_map(|(position, (_, error))| error.map(|error| (position, error)))
        .min_by(|(_, left), (_, right)| left.partial_cmp(right).unwrap_or(Ordering::Equal))?;
    let mut inverse_depth = samples[best].0;
    if best > 0 && best + 1 < samples.len() {
        if let (Some(left), Some(center), Some(right)) =
            (samples[best - 1].1, samples[best].1, samples[best + 1].1)
        {
            let curvature = left - 2.0 * center + right;
            let half_step = (samples[best + 1].0 - samples[best - 1].0) * 0.5;
            if curvature > 1.0e-9 && half_step.is_finite() {
                let offset = (0.5 * (left - right) / curvature).clamp(-0.5, 0.5);
                inverse_depth += offset * half_step;
            }
        }
    }
    (inverse_depth.is_finite() && inverse_depth > 0.0).then(|| 1.0 / inverse_depth)
}

/// Normalized depth-hypothesis margin: `1` without a comparable rival hypothesis.
fn depth_margin_score(ambiguity_margin: f64) -> f64 {
    if ambiguity_margin.is_finite() {
        (ambiguity_margin / DEPTH_MARGIN_SATURATION).clamp(0.0, 1.0)
    } else {
        1.0
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn complete_surface_samples(
    reference: &RegisteredCamera,
    reference_frame: &FrameInput,
    reference_luma: &[u8],
    source_views: &[SourceView<'_>],
    points: &mut Vec<Point3>,
    grid_sites: &mut Vec<DenseGridSite>,
    point_attributes: &mut Vec<EvidencePointAttributes>,
    errors: &mut Vec<f64>,
    supports: &mut Vec<f64>,
    width: u32,
    height: u32,
    border: u32,
    stride: usize,
    focal: f64,
) -> SurfaceCompletionStats {
    complete_surface_samples_with_control(
        reference,
        reference_frame,
        reference_luma,
        source_views,
        points,
        grid_sites,
        point_attributes,
        errors,
        supports,
        width,
        height,
        border,
        stride,
        focal,
        &mut crate::ReconstructionControl::new(&mut || false),
    )
}

#[allow(clippy::too_many_arguments)]
fn complete_surface_samples_with_control(
    reference: &RegisteredCamera,
    reference_frame: &FrameInput,
    reference_luma: &[u8],
    source_views: &[SourceView<'_>],
    points: &mut Vec<Point3>,
    grid_sites: &mut Vec<DenseGridSite>,
    point_attributes: &mut Vec<EvidencePointAttributes>,
    errors: &mut Vec<f64>,
    supports: &mut Vec<f64>,
    width: u32,
    height: u32,
    border: u32,
    stride: usize,
    focal: f64,
    control: &mut crate::ReconstructionControl<'_>,
) -> SurfaceCompletionStats {
    if stride == 0 || source_views.is_empty() {
        return SurfaceCompletionStats::default();
    }

    let mut stats = SurfaceCompletionStats::default();
    let stride_i64 = stride as i64;
    for _ in 0..SURFACE_COMPLETION_PASSES {
        let occupied: BTreeMap<(u32, u32), usize> = grid_sites
            .iter()
            .enumerate()
            .map(|(index, site)| ((site.x, site.y), index))
            .collect();
        let mut additions = Vec::new();

        for y in (border..height - border).step_by(stride) {
            if control.is_canceled() {
                return stats;
            }
            for x in (border..width - border).step_by(stride) {
                if occupied.contains_key(&(x, y)) {
                    continue;
                }

                let mut neighbor_depths = Vec::with_capacity(8);
                let mut neighbor_confidences = Vec::with_capacity(8);
                let mut neighbor_margins = Vec::with_capacity(8);
                for offset_y in -1i64..=1 {
                    for offset_x in -1i64..=1 {
                        if offset_x == 0 && offset_y == 0 {
                            continue;
                        }
                        let neighbor_x = i64::from(x) + offset_x * stride_i64;
                        let neighbor_y = i64::from(y) + offset_y * stride_i64;
                        if neighbor_x < 0 || neighbor_y < 0 {
                            continue;
                        }
                        let Ok(neighbor_x) = u32::try_from(neighbor_x) else {
                            continue;
                        };
                        let Ok(neighbor_y) = u32::try_from(neighbor_y) else {
                            continue;
                        };
                        let Some(&point_index) = occupied.get(&(neighbor_x, neighbor_y)) else {
                            continue;
                        };
                        let Some(point) = points.get(point_index) else {
                            continue;
                        };
                        let position = Vector3::new(point.x as f64, point.y as f64, point.z as f64);
                        let Some((_, _, depth)) =
                            project(reference, position, width, height, focal)
                        else {
                            continue;
                        };
                        neighbor_depths.push(depth);
                        neighbor_confidences.push(point.confidence as f64);
                        // A completed depth is predicted from its neighbors, so it inherits
                        // their depth-hypothesis ambiguity.
                        neighbor_margins.push(
                            point_attributes
                                .get(point_index)
                                .map_or(0.0, |attribute| attribute.depth_margin as f64),
                        );
                    }
                }

                let Some(predicted_depth) = surface_depth_prediction(&mut neighbor_depths) else {
                    continue;
                };
                stats.proposals += 1;
                if patch_contrast(reference_luma, width, height, x as f64, y as f64)
                    < MIN_REFERENCE_CONTRAST
                {
                    stats.rejected_texture += 1;
                    continue;
                }

                let predicted_position = unproject(
                    reference,
                    x as f64,
                    y as f64,
                    predicted_depth,
                    width,
                    height,
                    focal,
                );
                let mut direct_errors = Vec::new();
                for source in source_views {
                    let Some(error) = patch_error(
                        reference,
                        source.camera,
                        reference_luma,
                        &source.luma,
                        width,
                        height,
                        source.frame.width,
                        source.frame.height,
                        x as f64,
                        y as f64,
                        predicted_depth,
                        focal,
                    ) else {
                        continue;
                    };
                    if error <= MAX_PHOTOMETRIC_ERROR {
                        direct_errors.push(error);
                    }
                }
                if direct_errors.is_empty() {
                    stats.rejected_cross_view += 1;
                    continue;
                }
                direct_errors
                    .sort_by(|left, right| left.partial_cmp(right).unwrap_or(Ordering::Equal));
                let direct_error = quantile(&direct_errors, 0.50);

                let reciprocal_positions = reciprocal_depth_observations(
                    predicted_position,
                    reference,
                    reference_frame,
                    reference_luma,
                    source_views,
                    focal,
                );
                if reciprocal_positions.is_empty() {
                    stats.rejected_reciprocal += 1;
                    continue;
                }
                let fused = fuse_depth_observations(
                    predicted_position,
                    &reciprocal_positions,
                    predicted_depth,
                );
                if fused.observations < MIN_FUSION_OBSERVATIONS {
                    stats.rejected_fusion += 1;
                    continue;
                }
                let Some((projected_x, projected_y, _)) =
                    project(reference, fused.position, width, height, focal)
                else {
                    stats.rejected_footprint += 1;
                    continue;
                };
                let grid_limit = stride as f64 * 0.5;
                if (projected_x - x as f64).abs() >= grid_limit
                    || (projected_y - y as f64).abs() >= grid_limit
                {
                    stats.rejected_footprint += 1;
                    continue;
                }

                let neighbor_confidence =
                    neighbor_confidences.iter().sum::<f64>() / neighbor_confidences.len() as f64;
                let support_confidence = direct_errors.len() as f64 / source_views.len() as f64;
                let reciprocal_confidence =
                    ((fused.observations - 1) as f64 / source_views.len() as f64).clamp(0.0, 1.0);
                let error_confidence = 1.0 / (1.0 + direct_error / 8.0);
                let confidence = (neighbor_confidence
                    * support_confidence
                    * reciprocal_confidence
                    * error_confidence
                    * SURFACE_COMPLETION_CONFIDENCE_SCALE)
                    .clamp(0.05, 0.9) as f32;
                let depth_margin =
                    neighbor_margins.iter().sum::<f64>() / neighbor_margins.len() as f64;
                let (r, g, b) = sample_rgb(reference_frame, x, y);
                additions.push((
                    Point3 {
                        x: fused.position.x as f32,
                        y: fused.position.y as f32,
                        z: fused.position.z as f32,
                        confidence,
                        r,
                        g,
                        b,
                    },
                    DenseGridSite { x, y },
                    EvidencePointAttributes {
                        reciprocal_consistency: reciprocal_confidence as f32,
                        depth_margin: depth_margin.clamp(0.0, 1.0) as f32,
                    },
                    direct_error,
                    direct_errors.len() as f64,
                ));
            }
        }

        if additions.is_empty() {
            break;
        }
        stats.accepted += additions.len();
        for (point, site, attributes, error, support) in additions {
            points.push(point);
            grid_sites.push(site);
            point_attributes.push(attributes);
            errors.push(error);
            supports.push(support);
        }
    }
    debug_assert_eq!(stats.proposals, stats.outcomes());
    stats
}

fn surface_depth_prediction(depths: &mut [f64]) -> Option<f64> {
    if depths.len() < MIN_SURFACE_NEIGHBORS {
        return None;
    }
    depths.sort_by(|left, right| left.partial_cmp(right).unwrap_or(Ordering::Equal));
    let minimum = depths[0];
    let maximum = depths[depths.len() - 1];
    if !minimum.is_finite() || !maximum.is_finite() || minimum <= 0.0 || maximum <= 0.0 {
        return None;
    }
    if (maximum - minimum) / maximum > MAX_SURFACE_NEIGHBOR_RELATIVE_DEPTH_SPREAD {
        return None;
    }
    Some(quantile(depths, 0.50))
}

fn depth_search_bounds(
    camera: &RegisteredCamera,
    sparse_points: &[Vector3<f64>],
    width: u32,
    height: u32,
    focal: f64,
) -> Option<(f64, f64)> {
    let mut depths = visible_depths(camera, sparse_points, width, height, focal);
    if depths.len() < MIN_VISIBLE_SPARSE_POINTS {
        return None;
    }
    depths.sort_by(|left, right| left.partial_cmp(right).unwrap_or(Ordering::Equal));
    let lower = quantile(&depths, 0.10);
    let upper = quantile(&depths, 0.90);
    if !lower.is_finite() || !upper.is_finite() || lower <= 0.0 || upper <= 0.0 {
        return None;
    }
    let minimum = (lower * 0.8).max(1.0e-4);
    let maximum = (upper * 1.25).max(minimum * 1.2);
    Some((minimum, maximum))
}

fn reciprocal_depth_observations(
    position: Vector3<f64>,
    reference_camera: &RegisteredCamera,
    reference_frame: &FrameInput,
    reference_luma: &[u8],
    sources: &[SourceView<'_>],
    focal: f64,
) -> Vec<Vector3<f64>> {
    let Some((reference_x, reference_y, reference_depth)) = project(
        reference_camera,
        position,
        reference_frame.width,
        reference_frame.height,
        focal,
    ) else {
        return Vec::new();
    };

    sources
        .iter()
        .filter_map(|source| {
            let direct_error = patch_error(
                reference_camera,
                source.camera,
                reference_luma,
                &source.luma,
                reference_frame.width,
                reference_frame.height,
                source.frame.width,
                source.frame.height,
                reference_x,
                reference_y,
                reference_depth,
                focal,
            )?;
            if direct_error > MAX_PHOTOMETRIC_ERROR {
                return None;
            }

            let (source_x, source_y, expected_source_depth) = project(
                source.camera,
                position,
                source.frame.width,
                source.frame.height,
                focal,
            )?;
            let reciprocal_depth = estimate_single_view_depth(
                source.camera,
                reference_camera,
                &source.luma,
                reference_luma,
                source.frame.width,
                source.frame.height,
                reference_frame.width,
                reference_frame.height,
                source_x,
                source_y,
                source.search_min_depth,
                source.search_max_depth,
                focal,
            )?;
            if !reciprocal_depth_agrees(expected_source_depth, reciprocal_depth) {
                return None;
            }

            let reciprocal_position = unproject(
                source.camera,
                source_x,
                source_y,
                reciprocal_depth,
                source.frame.width,
                source.frame.height,
                focal,
            );
            reciprocal_position
                .iter()
                .all(|value| value.is_finite())
                .then_some(reciprocal_position)
        })
        .collect()
}

fn fuse_depth_observations(
    primary: Vector3<f64>,
    reciprocal: &[Vector3<f64>],
    reference_depth: f64,
) -> FusedDepthObservation {
    let radius = (reference_depth.abs() * MAX_FUSION_RELATIVE_POSITION_ERROR).max(1.0e-4);
    let mut sum = primary;
    let mut observations = 1usize;
    let mut rejected_observations = 0usize;

    for position in reciprocal {
        if !position.iter().all(|value| value.is_finite()) || (*position - primary).norm() > radius
        {
            rejected_observations += 1;
            continue;
        }
        sum += position;
        observations += 1;
    }

    FusedDepthObservation {
        position: sum / observations as f64,
        observations,
        rejected_observations,
    }
}

#[allow(clippy::too_many_arguments)]
fn estimate_single_view_depth(
    reference_camera: &RegisteredCamera,
    source_camera: &RegisteredCamera,
    reference_luma: &[u8],
    source_luma: &[u8],
    reference_width: u32,
    reference_height: u32,
    source_width: u32,
    source_height: u32,
    x: f64,
    y: f64,
    search_min_depth: f64,
    search_max_depth: f64,
    focal: f64,
) -> Option<f64> {
    if patch_contrast(reference_luma, reference_width, reference_height, x, y)
        < MIN_REFERENCE_CONTRAST
    {
        return None;
    }

    let error_at = |depth: f64| {
        patch_error(
            reference_camera,
            source_camera,
            reference_luma,
            source_luma,
            reference_width,
            reference_height,
            source_width,
            source_height,
            x,
            y,
            depth,
            focal,
        )
        .filter(|error| *error <= MAX_PHOTOMETRIC_ERROR)
    };
    let mut candidates = Vec::with_capacity(DEPTH_HYPOTHESES);
    for hypothesis in 0..DEPTH_HYPOTHESES {
        let depth =
            1.0 / hypothesis_inverse_depth(search_min_depth, search_max_depth, hypothesis as f64);
        if let Some(error) = error_at(depth) {
            candidates.push((hypothesis, depth, error));
        }
    }

    candidates.sort_by(|(_, left_depth, left_error), (_, right_depth, right_error)| {
        left_error
            .partial_cmp(right_error)
            .unwrap_or(Ordering::Equal)
            .then_with(|| {
                left_depth
                    .partial_cmp(right_depth)
                    .unwrap_or(Ordering::Equal)
            })
    });
    let &(index, depth, _) = candidates.first()?;
    Some(
        refine_hypothesis_depth(search_min_depth, search_max_depth, index, error_at)
            .unwrap_or(depth),
    )
}

fn reciprocal_depth_agrees(expected: f64, estimated: f64) -> bool {
    if !expected.is_finite() || !estimated.is_finite() || expected <= 0.0 || estimated <= 0.0 {
        return false;
    }
    let scale = expected.max(estimated).max(1.0e-9);
    (expected - estimated).abs() / scale <= MAX_RECIPROCAL_RELATIVE_DEPTH_ERROR
}

fn visible_depths(
    camera: &RegisteredCamera,
    sparse_points: &[Vector3<f64>],
    width: u32,
    height: u32,
    focal: f64,
) -> Vec<f64> {
    sparse_points
        .iter()
        .filter_map(|point| {
            let (x, y, depth) = project(camera, *point, width, height, focal)?;
            in_image_bounds(x, y, width, height).then_some(depth)
        })
        .collect()
}

fn projects_reference_center(
    reference: &RegisteredCamera,
    source: &RegisteredCamera,
    depth: f64,
    width: u32,
    height: u32,
    focal: f64,
) -> bool {
    let point = unproject(
        reference,
        width as f64 * 0.5,
        height as f64 * 0.5,
        depth,
        width,
        height,
        focal,
    );
    project(source, point, width, height, focal)
        .is_some_and(|(x, y, _)| in_patch_bounds(x, y, width, height))
}

fn unproject(
    camera: &RegisteredCamera,
    x: f64,
    y: f64,
    depth: f64,
    width: u32,
    height: u32,
    focal: f64,
) -> Vector3<f64> {
    let camera_point = Vector3::new(
        (x - width as f64 * 0.5) / focal * depth,
        (y - height as f64 * 0.5) / focal * depth,
        depth,
    );
    camera.rotation.transpose() * (camera_point - camera.translation)
}

pub(super) fn project(
    camera: &RegisteredCamera,
    point: Vector3<f64>,
    width: u32,
    height: u32,
    focal: f64,
) -> Option<(f64, f64, f64)> {
    let camera_point = camera.rotation * point + camera.translation;
    if !camera_point.iter().all(|value| value.is_finite()) || camera_point.z <= 1.0e-4 {
        return None;
    }
    Some((
        focal * camera_point.x / camera_point.z + width as f64 * 0.5,
        focal * camera_point.y / camera_point.z + height as f64 * 0.5,
        camera_point.z,
    ))
}

#[allow(clippy::too_many_arguments)]
fn patch_error(
    reference_camera: &RegisteredCamera,
    source_camera: &RegisteredCamera,
    reference_luma: &[u8],
    source_luma: &[u8],
    reference_width: u32,
    reference_height: u32,
    source_width: u32,
    source_height: u32,
    x: f64,
    y: f64,
    depth: f64,
    focal: f64,
) -> Option<f64> {
    let mut reference_values = Vec::with_capacity(9);
    let mut source_values = Vec::with_capacity(9);
    for dy in -PATCH_RADIUS..=PATCH_RADIUS {
        for dx in -PATCH_RADIUS..=PATCH_RADIUS {
            let reference_x = x + dx as f64;
            let reference_y = y + dy as f64;
            let world = unproject(
                reference_camera,
                reference_x,
                reference_y,
                depth,
                reference_width,
                reference_height,
                focal,
            );
            let (source_x, source_y, _) =
                project(source_camera, world, source_width, source_height, focal)?;
            if !in_bilinear_bounds(source_x, source_y, source_width, source_height) {
                return None;
            }
            reference_values.push(sample_bilinear(
                reference_luma,
                reference_width,
                reference_height,
                reference_x,
                reference_y,
            )?);
            source_values.push(sample_bilinear(
                source_luma,
                source_width,
                source_height,
                source_x,
                source_y,
            )?);
        }
    }

    let reference_mean = reference_values.iter().sum::<f64>() / reference_values.len() as f64;
    let source_mean = source_values.iter().sum::<f64>() / source_values.len() as f64;
    Some(
        reference_values
            .iter()
            .zip(&source_values)
            .map(|(reference, source)| {
                ((reference - reference_mean) - (source - source_mean)).abs()
            })
            .sum::<f64>()
            / reference_values.len() as f64,
    )
}

fn patch_contrast(luma: &[u8], width: u32, height: u32, x: f64, y: f64) -> f64 {
    let mut minimum = f64::INFINITY;
    let mut maximum = f64::NEG_INFINITY;
    for dy in -PATCH_RADIUS..=PATCH_RADIUS {
        for dx in -PATCH_RADIUS..=PATCH_RADIUS {
            let Some(value) = sample_bilinear(luma, width, height, x + dx as f64, y + dy as f64)
            else {
                return 0.0;
            };
            minimum = minimum.min(value);
            maximum = maximum.max(value);
        }
    }
    maximum - minimum
}

fn sample_bilinear(luma: &[u8], width: u32, height: u32, x: f64, y: f64) -> Option<f64> {
    if !in_bilinear_bounds(x, y, width, height) {
        return None;
    }
    let x0 = x.floor() as u32;
    let y0 = y.floor() as u32;
    let x1 = x0 + 1;
    let y1 = y0 + 1;
    let tx = x - x0 as f64;
    let ty = y - y0 as f64;
    let value = |px: u32, py: u32| luma[py as usize * width as usize + px as usize] as f64;
    let top = value(x0, y0) * (1.0 - tx) + value(x1, y0) * tx;
    let bottom = value(x0, y1) * (1.0 - tx) + value(x1, y1) * tx;
    Some(top * (1.0 - ty) + bottom * ty)
}

fn in_image_bounds(x: f64, y: f64, width: u32, height: u32) -> bool {
    x.is_finite() && y.is_finite() && x >= 0.0 && y >= 0.0 && x < width as f64 && y < height as f64
}

fn in_bilinear_bounds(x: f64, y: f64, width: u32, height: u32) -> bool {
    x.is_finite()
        && y.is_finite()
        && x >= 0.0
        && y >= 0.0
        && x < width.saturating_sub(1) as f64
        && y < height.saturating_sub(1) as f64
}

fn in_patch_bounds(x: f64, y: f64, width: u32, height: u32) -> bool {
    let margin = (PATCH_RADIUS + 1) as f64;
    x >= margin && y >= margin && x < width as f64 - margin && y < height as f64 - margin
}

fn to_luma(frame: &FrameInput) -> Vec<u8> {
    frame
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .map(|pixel| {
            ((77 * pixel[0] as u16 + 150 * pixel[1] as u16 + 29 * pixel[2] as u16) >> 8) as u8
        })
        .collect()
}

fn sample_rgb(frame: &FrameInput, x: u32, y: u32) -> (u8, u8, u8) {
    let index = (y as usize * frame.width as usize + x as usize) * 4;
    (
        frame.rgba[index],
        frame.rgba[index + 1],
        frame.rgba[index + 2],
    )
}

fn quantile(values: &[f64], quantile: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let index = ((values.len() - 1) as f64 * quantile.clamp(0.0, 1.0)).round() as usize;
    values[index]
}

fn median_option(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|left, right| left.partial_cmp(right).unwrap_or(Ordering::Equal));
    Some(quantile(values, 0.50))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Matrix3;

    fn camera(frame_index: usize, center_x: f64) -> RegisteredCamera {
        RegisteredCamera {
            frame_index,
            rotation: Matrix3::identity(),
            translation: Vector3::new(-center_x, 0.0, 0.0),
        }
    }

    fn texture(world_x: f64, world_y: f64) -> u8 {
        let value = 128.0
            + 55.0 * (world_x * 15.0 + world_y * 2.7).sin()
            + 40.0 * (world_y * 17.0 - world_x * 3.1).cos()
            + 25.0 * ((world_x + world_y) * 11.0).sin();
        value.round().clamp(0.0, 255.0) as u8
    }

    fn plane_frame(width: u32, height: u32, focal: f64, center_x: f64, depth: f64) -> FrameInput {
        let mut rgba = vec![0u8; width as usize * height as usize * 4];
        for y in 0..height {
            for x in 0..width {
                let world_x = center_x + (x as f64 - width as f64 * 0.5) / focal * depth;
                let world_y = (y as f64 - height as f64 * 0.5) / focal * depth;
                let value = texture(world_x, world_y);
                let index = (y as usize * width as usize + x as usize) * 4;
                rgba[index] = value;
                rgba[index + 1] = value;
                rgba[index + 2] = value;
                rgba[index + 3] = 255;
            }
        }
        FrameInput {
            width,
            height,
            rgba,
        }
    }

    fn plane_sparse_points(width: u32, height: u32, focal: f64, depth: f64) -> Vec<Vector3<f64>> {
        let mut points = Vec::new();
        for y in [10u32, 18, 26, 34] {
            for x in [12u32, 24, 36, 48, 56] {
                points.push(Vector3::new(
                    (x as f64 - width as f64 * 0.5) / focal * depth,
                    (y as f64 - height as f64 * 0.5) / focal * depth,
                    depth,
                ));
            }
        }
        points
    }

    fn point_at_pixel(
        camera: &RegisteredCamera,
        x: f64,
        y: f64,
        depth: f64,
        width: u32,
        height: u32,
        focal: f64,
    ) -> Point3 {
        let position = unproject(camera, x, y, depth, width, height, focal);
        Point3 {
            x: position.x as f32,
            y: position.y as f32,
            z: position.z as f32,
            confidence: 0.8,
            r: 120,
            g: 120,
            b: 120,
        }
    }

    #[test]
    fn estimates_coarse_depth_on_textured_plane() {
        let width = 68;
        let height = 48;
        let focal = 60.0;
        let depth = 4.0;
        let frames = vec![
            plane_frame(width, height, focal, 0.0, depth),
            plane_frame(width, height, focal, 0.18, depth),
            plane_frame(width, height, focal, -0.16, depth),
        ];
        let cameras = vec![camera(0, 0.0), camera(1, 0.18), camera(2, -0.16)];
        let sparse = plane_sparse_points(width, height, focal, depth);

        let result = estimate_depth_points(&frames, &cameras, &sparse, focal);

        assert!(result.stats.attempted);
        assert!(result.stats.skip_reason.is_none());
        assert_eq!(result.stats.reference_frame, Some(0));
        assert_eq!(result.stats.source_views, 2);
        assert_eq!(result.stats.source_frames, vec![1, 2]);
        assert_eq!(
            result.stats.reciprocal_checked_points,
            result.stats.reciprocal_consistent_points + result.stats.reciprocal_rejected_points
        );
        assert_eq!(
            result.stats.reciprocal_consistent_points + result.stats.surface_completed_points,
            result.stats.accepted_points + result.stats.fusion_rejected_points
        );
        assert_eq!(
            result.stats.surface_completion_proposals,
            result.stats.surface_completed_points
                + result.stats.surface_completion_rejected_texture
                + result.stats.surface_completion_rejected_cross_view
                + result.stats.surface_completion_rejected_reciprocal
                + result.stats.surface_completion_rejected_fusion
                + result.stats.surface_completion_rejected_footprint
        );
        assert!(
            result.stats.fusion_input_observations
                >= result.stats.reciprocal_consistent_points * MIN_FUSION_OBSERVATIONS
        );
        assert!(
            result
                .stats
                .median_fusion_observations
                .is_some_and(|observations| observations >= MIN_FUSION_OBSERVATIONS as f32)
        );
        assert!(
            result.points.len() >= 12,
            "accepted only {} reciprocal-consistent dense samples",
            result.points.len()
        );
        let mut depths: Vec<f64> = result.points.iter().map(|point| point.z as f64).collect();
        depths.sort_by(|left, right| left.partial_cmp(right).unwrap_or(Ordering::Equal));
        let median_depth = quantile(&depths, 0.50);
        assert!(
            (median_depth - depth).abs() < 0.55,
            "median dense depth was {median_depth}"
        );
    }

    #[test]
    fn surface_completion_reports_texture_rejections() {
        let width = 68;
        let height = 48;
        let focal = 60.0;
        let frame = FrameInput {
            width,
            height,
            rgba: vec![120; width as usize * height as usize * 4],
        };
        let cameras = [camera(0, 0.0), camera(1, 0.2)];
        let reference_luma = to_luma(&frame);
        let source_views = [SourceView {
            camera: &cameras[1],
            frame: &frame,
            luma: reference_luma.clone(),
            search_min_depth: 3.2,
            search_max_depth: 5.0,
        }];
        let mut points = vec![
            point_at_pixel(&cameras[0], 3.0, 3.0, 4.0, width, height, focal),
            point_at_pixel(&cameras[0], 7.0, 3.0, 4.0, width, height, focal),
            point_at_pixel(&cameras[0], 3.0, 7.0, 4.0, width, height, focal),
        ];
        let mut grid_sites = vec![
            DenseGridSite { x: 3, y: 3 },
            DenseGridSite { x: 7, y: 3 },
            DenseGridSite { x: 3, y: 7 },
        ];
        let mut point_attributes = vec![EvidencePointAttributes::default(); 3];
        let mut errors = Vec::new();
        let mut supports = Vec::new();

        let stats = complete_surface_samples(
            &cameras[0],
            &frame,
            &reference_luma,
            &source_views,
            &mut points,
            &mut grid_sites,
            &mut point_attributes,
            &mut errors,
            &mut supports,
            width,
            height,
            3,
            4,
            focal,
        );

        assert!(stats.proposals > 0);
        assert_eq!(stats.accepted, 0);
        assert_eq!(stats.rejected_texture, stats.proposals);
        assert_eq!(stats.proposals, stats.outcomes());
    }

    #[test]
    fn surface_depth_prediction_requires_consistent_neighbors() {
        let mut smooth = [4.0, 4.03, 3.98, 4.01];
        let predicted = surface_depth_prediction(&mut smooth).expect("smooth surface prediction");
        assert!((predicted - 4.01).abs() < 0.05);

        let mut discontinuous = [4.0, 4.02, 5.2];
        assert!(surface_depth_prediction(&mut discontinuous).is_none());

        let mut underconstrained = [4.0, 4.01];
        assert!(surface_depth_prediction(&mut underconstrained).is_none());
    }

    #[test]
    fn refinement_resolves_depth_between_coarse_hypotheses() {
        let (minimum, maximum) = (4.0, 8.0);
        // A true inverse depth a third of the way between hypotheses 9 and 10.
        let truth_inverse = hypothesis_inverse_depth(minimum, maximum, 9.0 + 1.0 / 3.0);
        let cost = |depth: f64| Some(1.0e4 * (1.0 / depth - truth_inverse).powi(2));
        let coarse = 1.0 / hypothesis_inverse_depth(minimum, maximum, 9.0);
        let refined = refine_hypothesis_depth(minimum, maximum, 9, cost).expect("refined depth");
        let truth = 1.0 / truth_inverse;
        assert!((coarse - truth).abs() > 0.02, "coarse {coarse} vs {truth}");
        assert!((refined - truth).abs() < 1.0e-6, "refined {refined} vs {truth}");
    }

    #[test]
    fn refinement_stays_inside_the_sweep_and_needs_a_finite_cost() {
        let (minimum, maximum) = (4.0, 8.0);
        let last = DEPTH_HYPOTHESES - 1;
        // The cost keeps falling beyond the far end: the refinement clamps to it.
        let refined = refine_hypothesis_depth(minimum, maximum, last, |depth| Some(-depth))
            .expect("refined depth");
        assert!((refined - maximum).abs() < 1.0e-9, "refined {refined}");
        assert_eq!(refine_hypothesis_depth(minimum, maximum, 3, |_| None), None);
    }

    #[test]
    fn reciprocal_depth_search_recovers_source_view_depth() {
        let width = 68;
        let height = 48;
        let focal = 60.0;
        let depth = 4.0;
        let frames = [
            plane_frame(width, height, focal, 0.0, depth),
            plane_frame(width, height, focal, 0.18, depth),
        ];
        let cameras = [camera(0, 0.0), camera(1, 0.18)];
        let sparse = plane_sparse_points(width, height, focal, depth);
        let (minimum, maximum) =
            depth_search_bounds(&cameras[1], &sparse, width, height, focal).expect("depth bounds");
        let world = Vector3::new(0.0, 0.0, depth);
        let (x, y, expected_depth) =
            project(&cameras[1], world, width, height, focal).expect("visible source point");
        let source_luma = to_luma(&frames[1]);
        let reference_luma = to_luma(&frames[0]);

        let estimated_depth = estimate_single_view_depth(
            &cameras[1],
            &cameras[0],
            &source_luma,
            &reference_luma,
            width,
            height,
            width,
            height,
            x,
            y,
            minimum,
            maximum,
            focal,
        )
        .expect("reciprocal source depth");

        assert!(
            reciprocal_depth_agrees(expected_depth, estimated_depth),
            "expected source depth {expected_depth}, got {estimated_depth}"
        );
    }

    #[test]
    fn fusion_rejects_spatially_inconsistent_reciprocal_observations() {
        let primary = Vector3::new(0.0, 0.0, 4.0);
        let reciprocal = [
            Vector3::new(0.02, -0.01, 4.04),
            Vector3::new(0.9, 0.0, 4.0),
        ];

        let fused = fuse_depth_observations(primary, &reciprocal, 4.0);

        assert_eq!(fused.observations, 2);
        assert_eq!(fused.rejected_observations, 1);
        assert!((fused.position.z - 4.02).abs() < 1.0e-9);
        assert!(fused.position.x.abs() < 0.02);
    }

    #[test]
    fn reciprocal_consistency_rejects_wrong_depth() {
        assert!(reciprocal_depth_agrees(4.0, 4.2));
        assert!(!reciprocal_depth_agrees(4.0, 5.0));
    }

    #[test]
    fn rejects_textureless_depth_hypotheses() {
        let width = 68;
        let height = 48;
        let focal = 60.0;
        let frame = FrameInput {
            width,
            height,
            rgba: vec![120; width as usize * height as usize * 4],
        };
        let cameras = vec![camera(0, 0.0), camera(1, 0.2)];
        let sparse = plane_sparse_points(width, height, focal, 4.0);

        let result = estimate_depth_points(&[frame.clone(), frame], &cameras, &sparse, focal);

        assert!(result.stats.attempted);
        assert!(result.stats.skip_reason.is_none());
        assert!(result.points.is_empty());
        assert_eq!(result.stats.accepted_points, 0);
        assert_eq!(result.stats.surface_completed_points, 0);
        assert_eq!(result.stats.surface_completion_proposals, 0);
    }

    #[test]
    fn does_not_attempt_dense_depth_without_registered_baseline() {
        let width = 68;
        let height = 48;
        let focal = 60.0;
        let frame = plane_frame(width, height, focal, 0.0, 4.0);
        let sparse = plane_sparse_points(width, height, focal, 4.0);

        let result = estimate_depth_points(&[frame], &[camera(0, 0.0)], &sparse, focal);

        assert!(!result.stats.attempted);
        assert!(result
            .stats
            .skip_reason
            .as_deref()
            .is_some_and(|reason| reason.contains("two accepted registered cameras")));
        assert!(result.points.is_empty());
    }

    #[test]
    fn visible_depths_ignore_offscreen_landmarks() {
        let width = 68;
        let height = 48;
        let focal = 60.0;
        let camera = camera(0, 0.0);
        let sparse = vec![
            Vector3::new(0.0, 0.0, 4.0),
            Vector3::new(100.0, 0.0, 4.0),
            Vector3::new(0.0, -100.0, 4.0),
        ];

        let depths = visible_depths(&camera, &sparse, width, height, focal);

        assert_eq!(depths, vec![4.0]);
    }
}
