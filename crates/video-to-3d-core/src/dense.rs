use crate::ReconstructionControl;
use crate::{multi_view::RegisteredCamera, EvidencePointAttributes, FrameInput, Point3};
use nalgebra::Vector3;
use serde::Serialize;
use std::collections::BTreeSet;
use std::mem::size_of;

const MAX_REFERENCE_VIEWS: usize = 3;
const MAX_REFERENCE_ATTEMPTS: usize = 6;
const MIN_REFERENCE_PATCH_POINTS: usize = 3;
const MAX_SOURCE_VIEWS_PER_REFERENCE: usize = 4;
const DENSE_GRID_BORDER: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, serde::Deserialize)]
pub struct DenseWorkingSetEstimate {
    pub frame_bytes: usize,
    pub retry_frame_bytes: usize,
    pub remapped_frame_bytes: usize,
    pub luminance_bytes: usize,
    pub sparse_pipeline_bytes: usize,
    pub dense_sample_bytes: usize,
    pub topology_bytes: usize,
    pub mesh_builder_bytes: usize,
    /// Peak of surface fusion and the connected-surface merge that follows it.
    pub surface_fusion_bytes: usize,
    pub retained_candidate_bytes: usize,
    pub packed_output_bytes: usize,
    pub total_bytes: usize,
}

mod legacy {
    pub(super) fn minimum_visible_sparse_points() -> usize {
        MIN_VISIBLE_SPARSE_POINTS
    }

    pub(super) fn visible_sparse_points_for_reference(
        camera: &RegisteredCamera,
        sparse_points: &[Vector3<f64>],
        width: u32,
        height: u32,
        focal: f64,
    ) -> Vec<Vector3<f64>> {
        sparse_points
            .iter()
            .copied()
            .filter(|point| {
                project(camera, *point, width, height, focal)
                    .is_some_and(|(x, y, _)| in_image_bounds(x, y, width, height))
            })
            .collect()
    }

    include!("dense_legacy.rs");
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, serde::Deserialize)]
pub struct DenseGridSite {
    pub x: u32,
    pub y: u32,
}

#[derive(Clone, Debug, PartialEq, Default, Serialize, serde::Deserialize)]
pub struct DenseReferenceAttemptStats {
    pub reference_frame: usize,
    pub attempted: bool,
    pub accepted: bool,
    pub skip_reason: Option<String>,
    pub sampled_pixels: usize,
    pub accepted_points: usize,
    pub reciprocal_checked_points: usize,
    pub reciprocal_rejected_points: usize,
    pub reciprocal_consistent_points: usize,
    pub surface_completion_proposals: usize,
    pub surface_completed_points: usize,
    pub surface_completion_rejected_texture: usize,
    pub surface_completion_rejected_cross_view: usize,
    pub surface_completion_rejected_reciprocal: usize,
    pub surface_completion_rejected_fusion: usize,
    pub surface_completion_rejected_footprint: usize,
}

#[derive(Clone, Debug, PartialEq, Default, Serialize, serde::Deserialize)]
pub struct DenseReferencePatchStats {
    pub reference_frame: usize,
    pub source_frames: Vec<usize>,
    pub primary_start: usize,
    pub primary_points: usize,
    pub completion_start: usize,
    pub completed_points: usize,
    pub sampled_pixels: usize,
    pub accepted_points: usize,
    pub reciprocal_consistent_points: usize,
    pub grid_stride: usize,
    pub grid_border: u32,
    pub search_min_depth: Option<f32>,
    pub search_max_depth: Option<f32>,
}

#[derive(Clone, Debug, PartialEq, Default, Serialize, serde::Deserialize)]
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
    pub reference_frames: Vec<usize>,
    pub reference_attempts: Vec<DenseReferenceAttemptStats>,
    pub reference_patches: Vec<DenseReferencePatchStats>,
    /// The working set of the dense plan that ran (or would have run).
    pub working_set_estimate: DenseWorkingSetEstimate,
    pub working_set_budget_bytes: usize,
    /// The whole input's working set with every reference view allowed.
    pub full_working_set_bytes: usize,
    /// Reference views the budget allowed when the whole input did not fit; `None` when it did.
    pub reference_view_limit: Option<usize>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct DenseAnalysis {
    pub stats: DenseStats,
    pub points: Vec<Point3>,
    pub grid_sites: Vec<DenseGridSite>,
    /// Per-point reciprocal-consistency and depth-margin evidence, parallel to `points`.
    pub point_attributes: Vec<EvidencePointAttributes>,
}

struct AcceptedPatch {
    reference_frame: usize,
    stats: legacy::DenseStats,
    primary_points: Vec<Point3>,
    primary_sites: Vec<DenseGridSite>,
    primary_attributes: Vec<EvidencePointAttributes>,
    completion_points: Vec<Point3>,
    completion_sites: Vec<DenseGridSite>,
    completion_attributes: Vec<EvidencePointAttributes>,
}

/// Use a finer sweep grid only when the sparse map spans at least half the tiles
/// in a majority of registered views. A single unusually close view cannot raise
/// the resolution of every reference patch.
/// Two landmarks per tile keep a single isolated observation from counting as coverage.
fn has_distributed_landmarks(
    frames: &[FrameInput],
    cameras: &[RegisteredCamera],
    sparse_points: &[Vector3<f64>],
    focal: f64,
    control: &mut ReconstructionControl<'_>,
) -> bool {
    let majority = cameras.len() / 2 + 1;
    let mut covered_views = 0;
    for camera in cameras {
        let Some(frame) = frames.get(camera.frame_index) else {
            continue;
        };
        let mut tiles = [[0u8; 4]; 4];
        let mut supported = 0;
        'points: for chunk in sparse_points.chunks(256) {
            if control.is_canceled() {
                return false;
            }
            for point in chunk {
                let Some((x, y, _)) =
                    legacy::project(camera, *point, frame.width, frame.height, focal)
                else {
                    continue;
                };
                if !(0.0..f64::from(frame.width)).contains(&x)
                    || !(0.0..f64::from(frame.height)).contains(&y)
                {
                    continue;
                }
                let col = (4.0 * x / f64::from(frame.width)) as usize;
                let row = (4.0 * y / f64::from(frame.height)) as usize;
                let tile = &mut tiles[row][col];
                *tile = tile.saturating_add(1);
                if *tile == 2 {
                    supported += 1;
                    if supported >= 8 {
                        covered_views += 1;
                        if covered_views == majority {
                            return true;
                        }
                        break 'points;
                    }
                }
            }
        }
    }
    false
}

fn grid_stride(width: u32, height: u32, fine_grid: bool) -> usize {
    let rows = if fine_grid { 64 } else { 48 };
    (width.min(height) / rows).clamp(4, 12) as usize
}

/// The unlimited dense run; production enters through the budgeted plan.
#[cfg(test)]
pub(super) fn estimate_depth_points(
    frames: &[FrameInput],
    cameras: &[RegisteredCamera],
    sparse_points: &[Vector3<f64>],
    focal: f64,
) -> DenseAnalysis {
    estimate_depth_points_limited(
        frames,
        cameras,
        sparse_points,
        focal,
        MAX_REFERENCE_VIEWS,
        has_distributed_landmarks(
            frames,
            cameras,
            sparse_points,
            focal,
            &mut ReconstructionControl::new(&mut || false),
        ),
        &mut ReconstructionControl::new(&mut || false),
    )
    .0
}

/// Like [`estimate_depth_points`], keeping at most `reference_views` accepted patches. Each
/// reference is reconstructed and accepted from its own inputs in the same deterministic
/// order, so a limited run keeps exactly the leading patches of the unlimited one. The flag
/// is true when the limit stopped the run while further reference candidates remained.
fn estimate_depth_points_limited(
    frames: &[FrameInput],
    cameras: &[RegisteredCamera],
    sparse_points: &[Vector3<f64>],
    focal: f64,
    reference_views: usize,
    fine_grid: bool,
    control: &mut ReconstructionControl<'_>,
) -> (DenseAnalysis, bool) {
    let reference_order = reference_candidate_order(frames, cameras, sparse_points, focal);
    if reference_order.is_empty() {
        let legacy = from_legacy(legacy::estimate_depth_points_with_control(
            frames,
            cameras,
            sparse_points,
            focal,
            fine_grid,
            control,
        ));
        return (legacy, false);
    }

    let mut patches = Vec::new();
    let mut attempts = Vec::new();
    let mut omitted_references = false;
    let mut candidates = reference_order
        .into_iter()
        .take(MAX_REFERENCE_ATTEMPTS)
        .peekable();
    while let Some(camera_index) = candidates.next() {
        if control.is_canceled() {
            return (DenseAnalysis::default(), false);
        }
        let Some(analysis) = reconstruct_reference_patch(
            frames,
            cameras,
            sparse_points,
            focal,
            camera_index,
            fine_grid,
            control,
        ) else {
            continue;
        };

        let reference_frame = cameras[camera_index].frame_index;
        let accepted =
            analysis.stats.attempted && analysis.points.len() >= MIN_REFERENCE_PATCH_POINTS;
        attempts.push(reference_attempt_stats(
            reference_frame,
            &analysis.stats,
            analysis.points.len(),
            accepted,
        ));
        if !accepted {
            continue;
        }

        patches.push(split_patch(reference_frame, analysis));
        if patches.len() >= reference_views {
            omitted_references = candidates.peek().is_some();
            break;
        }
    }

    if patches.is_empty() {
        let mut fallback = from_legacy(legacy::estimate_depth_points_with_control(
            frames,
            cameras,
            sparse_points,
            focal,
            fine_grid,
            control,
        ));
        let fallback_attempts = std::mem::take(&mut fallback.stats.reference_attempts);
        fallback.stats.reference_attempts = merge_fallback_attempts(attempts, fallback_attempts);
        return (fallback, false);
    }

    (combine_patches(patches, attempts), omitted_references)
}

#[cfg(test)]
pub(super) fn estimate_depth_points_with_budget(
    frames: &[FrameInput],
    cameras: &[RegisteredCamera],
    sparse_points: &[Vector3<f64>],
    focal: f64,
    working_set_budget_bytes: usize,
    max_features: usize,
    descriptor_radius: u32,
) -> DenseAnalysis {
    estimate_depth_points_with_budget_and_control(
        frames,
        cameras,
        sparse_points,
        focal,
        working_set_budget_bytes,
        max_features,
        descriptor_radius,
        &mut ReconstructionControl::new(&mut || false),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn estimate_depth_points_with_budget_and_control(
    frames: &[FrameInput],
    cameras: &[RegisteredCamera],
    sparse_points: &[Vector3<f64>],
    focal: f64,
    working_set_budget_bytes: usize,
    max_features: usize,
    descriptor_radius: u32,
    control: &mut ReconstructionControl<'_>,
) -> DenseAnalysis {
    let estimate =
        |views, fine| estimate_working_set(frames, max_features, descriptor_radius, views, fine);
    // Preserve the full set of reference views before spending memory on a finer grid.
    let finer_spacing_available = frames.first().is_some_and(|frame| {
        grid_stride(frame.width, frame.height, true) < grid_stride(frame.width, frame.height, false)
    });
    let fine_estimate = (finer_spacing_available
        && has_distributed_landmarks(frames, cameras, sparse_points, focal, control))
    .then(|| estimate(MAX_REFERENCE_VIEWS, true))
    .filter(|full| full.total_bytes <= working_set_budget_bytes);
    let fine_grid = fine_estimate.is_some();
    let full = fine_estimate.unwrap_or_else(|| estimate(MAX_REFERENCE_VIEWS, false));
    let plan = if full.total_bytes <= working_set_budget_bytes {
        Some((MAX_REFERENCE_VIEWS, full))
    } else {
        (1..MAX_REFERENCE_VIEWS).rev().find_map(|views| {
            let limited = estimate(views, false);
            (limited.total_bytes <= working_set_budget_bytes).then_some((views, limited))
        })
    };
    let Some((reference_views, working_set_estimate)) = plan else {
        let single = estimate(1, false);
        return DenseAnalysis {
            stats: DenseStats {
                skip_reason: Some(format!(
                    "estimated dense working set of {} bytes exceeds the configured {} byte budget even for one reference view",
                    single.total_bytes, working_set_budget_bytes
                )),
                working_set_estimate: single,
                working_set_budget_bytes,
                full_working_set_bytes: full.total_bytes,
                ..DenseStats::default()
            },
            points: Vec::new(),
            grid_sites: Vec::new(),
            point_attributes: Vec::new(),
        };
    };

    let (mut analysis, omitted_references) = estimate_depth_points_limited(
        frames,
        cameras,
        sparse_points,
        focal,
        reference_views,
        fine_grid,
        control,
    );
    analysis.stats.working_set_estimate = working_set_estimate;
    analysis.stats.working_set_budget_bytes = working_set_budget_bytes;
    analysis.stats.full_working_set_bytes = full.total_bytes;
    // Report the limit only when it actually left a reference candidate unreconstructed.
    analysis.stats.reference_view_limit =
        (reference_views < MAX_REFERENCE_VIEWS && omitted_references).then_some(reference_views);
    analysis
}

/// The dense working set with at most `reference_views` accepted reference patches.
fn estimate_working_set(
    frames: &[FrameInput],
    max_features: usize,
    descriptor_radius: u32,
    reference_views: usize,
    fine_grid: bool,
) -> DenseWorkingSetEstimate {
    let frame_bytes = frames
        .iter()
        .map(|frame| frame.rgba.len())
        .fold(0usize, usize::saturating_add);
    let luminance_pixels = frames
        .iter()
        .map(|frame| (frame.width as usize).saturating_mul(frame.height as usize))
        .fold(0usize, usize::saturating_add);
    let largest_frame_pixels = frames
        .iter()
        .map(|frame| (frame.width as usize).saturating_mul(frame.height as usize))
        .max()
        .unwrap_or_default();

    let grid_samples_per_reference = frames
        .first()
        .map(|frame| {
            let stride = grid_stride(frame.width, frame.height, fine_grid);
            grid_axis_samples(frame.width as usize, stride)
                .saturating_mul(grid_axis_samples(frame.height as usize, stride))
        })
        .unwrap_or_default();
    let max_grid_samples = grid_samples_per_reference.saturating_mul(reference_views);
    // Ordinary cells contribute two triangles, while bounded horizontal/vertical gap bridges can
    // add more candidates. Eight candidates per retained sample is a conservative upper bound for
    // all current mesh passes.
    let max_mesh_triangles = max_grid_samples.saturating_mul(8);

    // Recovery copies only the options. Reference-first order borrows the same RGBA
    // buffers and allocates a pointer, camera pose and ordering indices per view.
    let retry_frame_bytes = 0;
    let remapped_frame_bytes = frames.len().saturating_mul(
        size_of::<&FrameInput>() + size_of::<RegisteredCamera>() + 2 * size_of::<usize>(),
    );
    // Sparse feature extraction keeps one luminance copy per frame. A dense reference attempt
    // adds one reference plus up to four source luminance buffers at peak.
    let luminance_bytes = luminance_pixels
        .saturating_add(largest_frame_pixels.saturating_mul(1 + MAX_SOURCE_VIEWS_PER_REFERENCE));
    // Feature descriptors, adjacent matches, track membership, and sparse/two-view points remain
    // live while dense reconstruction runs. Bound them from the request options rather than from
    // observed counts so feature-heavy configurations cannot bypass the pre-dense budget gate.
    let descriptor_side = (descriptor_radius as usize)
        .saturating_mul(2)
        .saturating_add(1);
    let descriptor_bytes = descriptor_side
        .saturating_mul(descriptor_side)
        .saturating_mul(size_of::<i16>());
    let feature_count = frames.len().saturating_mul(max_features);
    let adjacent_match_count = frames.len().saturating_sub(1).saturating_mul(max_features);
    let observation_count = adjacent_match_count.saturating_mul(2);
    let feature_record_bytes = 3 * size_of::<u32>() + size_of::<Vec<i16>>();
    let sparse_pipeline_bytes = feature_count
        .saturating_mul(feature_record_bytes.saturating_add(descriptor_bytes))
        // FeatureMatch plus adjacent match-vector capacity.
        .saturating_add(adjacent_match_count.saturating_mul(3 * size_of::<usize>()))
        // FeatureTrack vector headers and their observation storage.
        .saturating_add(adjacent_match_count.saturating_mul(size_of::<Vec<(usize, usize)>>()))
        .saturating_add(observation_count.saturating_mul(2 * size_of::<usize>()))
        // Observation -> track membership hash entries, including control/capacity overhead.
        .saturating_add(observation_count.saturating_mul(hash_entry_bytes(3 * size_of::<usize>())))
        // Sparse display points, two-view triangulated points, and registration correspondence
        // buffers can overlap; charge a full conservative record for each possible match.
        .saturating_add(adjacent_match_count.saturating_mul(
            size_of::<Point3>()
                + size_of::<usize>()
                + size_of::<f32>()
                + size_of::<Vector3<f64>>()
                + 2 * size_of::<f64>()
                + 4 * size_of::<usize>(),
        ));
    // Multi-reference processing temporarily retains both patch-local and combined point/site
    // storage, plus error/support vectors and the occupied-grid index used by completion.
    let retained_sample_bytes = size_of::<Point3>()
        + size_of::<DenseGridSite>()
        + size_of::<EvidencePointAttributes>()
        + 2 * size_of::<f64>()
        + 3 * size_of::<usize>();
    let dense_sample_bytes = max_grid_samples
        .saturating_mul(retained_sample_bytes)
        .saturating_mul(2);
    let topology_bytes = max_mesh_triangles.saturating_mul(size_of::<crate::mesh::MeshTriangle>());
    // The mesh builder retains a grid map, expanded cell-origin set, candidate-key set, and
    // accepted-triangle vector together. BTree entries include a deliberately generous node/link
    // allowance so this remains conservative on both native and wasm32 layouts.
    let mesh_builder_bytes = max_grid_samples
        .saturating_mul(btree_entry_bytes(
            2 * size_of::<i32>() + size_of::<usize>() + 6 * size_of::<f64>() + size_of::<f32>(),
        ))
        .saturating_add(
            max_grid_samples
                .saturating_mul(4)
                .saturating_mul(btree_entry_bytes(2 * size_of::<i32>())),
        )
        .saturating_add(
            max_mesh_triangles.saturating_mul(btree_entry_bytes(3 * size_of::<usize>())),
        )
        .saturating_add(max_mesh_triangles.saturating_mul(size_of::<crate::mesh::MeshTriangle>()));
    // Surface fusion retains per-vertex normal/scale/incident evidence, spatial hash buckets,
    // mutual-nearest state, proposed moves, and topology-validation arrays at the same time as
    // the accepted dense points and mesh. Charge every major container at full conservative
    // capacity, including three incident indices and three edge lengths per triangle.
    let per_vertex_fusion_bytes = size_of::<Option<usize>>()
        + size_of::<Vector3<f64>>()
        + size_of::<f64>()
        + size_of::<usize>()
        + size_of::<Vec<usize>>()
        + size_of::<Option<Vector3<f64>>>()
        + size_of::<Option<f64>>()
        + size_of::<Option<(usize, f64)>>()
        + size_of::<Option<usize>>()
        + 2 * size_of::<bool>()
        // Worst case: one spatial bucket allocation per eligible vertex.
        + 3 * size_of::<i64>()
        + size_of::<Vec<usize>>()
        + 4 * size_of::<usize>()
        + size_of::<usize>()
        // At most one proposed FusionMove for every two vertices; charging one per vertex is safe.
        + 2 * size_of::<usize>()
        + size_of::<Vector3<f64>>();
    let per_triangle_fusion_bytes =
        6 * size_of::<usize>() + 3 * size_of::<f64>() + size_of::<bool>() + size_of::<usize>();
    // The connected-surface merge runs after fusion has released its state,
    // so the larger of the two passes is the peak; charge it.
    let surface_fusion_bytes = max_grid_samples
        .saturating_mul(per_vertex_fusion_bytes)
        .saturating_add(max_mesh_triangles.saturating_mul(per_triangle_fusion_bytes))
        .max(crate::surface_merge::working_set_bytes(
            max_grid_samples,
            max_mesh_triangles,
        ));
    // Recovery retains the previous best result while reconstructing a retry. Charge its final
    // dense point/site and mesh buffers even on the initial attempt so the same budget applies to
    // every candidate and remains fail-closed when recovery is needed. The retained result may
    // come from an earlier plan that kept more reference views than this one (a recovery retry
    // with more features fits fewer views), so charge it at the largest plan, not this one.
    let retained_grid_samples = grid_samples_per_reference.saturating_mul(MAX_REFERENCE_VIEWS);
    let retained_candidate_bytes = retained_grid_samples
        .saturating_mul(
            size_of::<Point3>() + size_of::<DenseGridSite>() + size_of::<EvidencePointAttributes>(),
        )
        .saturating_add(
            retained_grid_samples
                .saturating_mul(8)
                .saturating_mul(size_of::<crate::mesh::MeshTriangle>()),
        );
    // Packed WASM output: xyzw, RGB, original grid site, reciprocal/depth-margin attributes,
    // triangle indices and confidence.
    let packed_output_bytes = max_grid_samples
        .saturating_mul(6 * size_of::<f32>() + 3 * size_of::<u8>() + 2 * size_of::<u32>())
        .saturating_add(max_mesh_triangles.saturating_mul(4 * size_of::<u32>()));
    let total_bytes = frame_bytes
        .saturating_add(retry_frame_bytes)
        .saturating_add(remapped_frame_bytes)
        .saturating_add(luminance_bytes)
        .saturating_add(sparse_pipeline_bytes)
        .saturating_add(dense_sample_bytes)
        .saturating_add(topology_bytes)
        .saturating_add(mesh_builder_bytes)
        .saturating_add(surface_fusion_bytes)
        .saturating_add(retained_candidate_bytes)
        .saturating_add(packed_output_bytes);

    DenseWorkingSetEstimate {
        frame_bytes,
        retry_frame_bytes,
        remapped_frame_bytes,
        luminance_bytes,
        sparse_pipeline_bytes,
        dense_sample_bytes,
        topology_bytes,
        mesh_builder_bytes,
        surface_fusion_bytes,
        retained_candidate_bytes,
        packed_output_bytes,
        total_bytes,
    }
}

const fn btree_entry_bytes(payload_bytes: usize) -> usize {
    payload_bytes + 4 * size_of::<usize>() + 32
}

const fn hash_entry_bytes(payload_bytes: usize) -> usize {
    payload_bytes + 4 * size_of::<usize>() + 32
}

fn grid_axis_samples(extent: usize, stride: usize) -> usize {
    let usable = extent.saturating_sub(DENSE_GRID_BORDER.saturating_mul(2));
    usable.saturating_add(stride.saturating_sub(1)) / stride
}

fn reference_candidate_order(
    frames: &[FrameInput],
    cameras: &[RegisteredCamera],
    sparse_points: &[Vector3<f64>],
    focal: f64,
) -> Vec<usize> {
    let minimum_visible = legacy::minimum_visible_sparse_points();
    let mut candidates = cameras
        .iter()
        .enumerate()
        .filter_map(|(camera_index, camera)| {
            let frame = frames.get(camera.frame_index)?;
            let visible = legacy::visible_sparse_points_for_reference(
                camera,
                sparse_points,
                frame.width,
                frame.height,
                focal,
            )
            .len();
            (visible >= minimum_visible).then_some((camera_index, visible))
        })
        .collect::<Vec<_>>();

    candidates.sort_by(|(left_index, left_visible), (right_index, right_visible)| {
        right_visible.cmp(left_visible).then_with(|| {
            cameras[*left_index]
                .frame_index
                .cmp(&cameras[*right_index].frame_index)
        })
    });
    let Some(&(primary_index, _)) = candidates.first() else {
        return Vec::new();
    };
    let primary_center = cameras[primary_index].camera_center();
    candidates[1..].sort_by(|(left_index, left_visible), (right_index, right_visible)| {
        let left_distance = (cameras[*left_index].camera_center() - primary_center).norm_squared();
        let right_distance =
            (cameras[*right_index].camera_center() - primary_center).norm_squared();
        right_distance
            .total_cmp(&left_distance)
            .then_with(|| right_visible.cmp(left_visible))
            .then_with(|| {
                cameras[*left_index]
                    .frame_index
                    .cmp(&cameras[*right_index].frame_index)
            })
    });
    candidates
        .into_iter()
        .map(|(camera_index, _)| camera_index)
        .collect()
}

fn reconstruct_reference_patch(
    frames: &[FrameInput],
    cameras: &[RegisteredCamera],
    sparse_points: &[Vector3<f64>],
    focal: f64,
    reference_camera_index: usize,
    fine_grid: bool,
    control: &mut ReconstructionControl<'_>,
) -> Option<legacy::DenseAnalysis> {
    let reference_camera = cameras.get(reference_camera_index)?;
    let reference_frame = frames.get(reference_camera.frame_index)?;
    let visible_sparse = legacy::visible_sparse_points_for_reference(
        reference_camera,
        sparse_points,
        reference_frame.width,
        reference_frame.height,
        focal,
    );
    if visible_sparse.len() < legacy::minimum_visible_sparse_points() {
        return None;
    }

    let mut source_indices = (0..cameras.len())
        .filter(|camera_index| *camera_index != reference_camera_index)
        .filter(|camera_index| frames.get(cameras[*camera_index].frame_index).is_some())
        .collect::<Vec<_>>();
    source_indices.sort_by_key(|camera_index| {
        (
            cameras[*camera_index]
                .frame_index
                .abs_diff(reference_camera.frame_index),
            cameras[*camera_index].frame_index,
        )
    });

    let mut camera_order = Vec::with_capacity(1 + source_indices.len());
    camera_order.push(reference_camera_index);
    camera_order.extend(source_indices);

    let mut remapped_frames = Vec::with_capacity(camera_order.len());
    let mut remapped_cameras = Vec::with_capacity(camera_order.len());
    for (remapped_index, camera_index) in camera_order.iter().copied().enumerate() {
        if control.is_canceled() {
            return None;
        }
        let camera = cameras.get(camera_index)?;
        remapped_frames.push(frames.get(camera.frame_index)?);
        let mut remapped_camera = camera.clone();
        remapped_camera.frame_index = remapped_index;
        remapped_cameras.push(remapped_camera);
    }

    let mut analysis = legacy::estimate_depth_points_with_control(
        &remapped_frames,
        &remapped_cameras,
        &visible_sparse,
        focal,
        fine_grid,
        control,
    );
    analysis.stats.reference_frame = Some(reference_camera.frame_index);
    analysis.stats.source_frames = analysis
        .stats
        .source_frames
        .iter()
        .filter_map(|remapped_index| {
            camera_order
                .get(*remapped_index)
                .and_then(|camera_index| cameras.get(*camera_index))
                .map(|camera| camera.frame_index)
        })
        .collect();
    Some(analysis)
}

fn reference_attempt_stats(
    reference_frame: usize,
    stats: &legacy::DenseStats,
    accepted_points: usize,
    accepted: bool,
) -> DenseReferenceAttemptStats {
    let skip_reason = if accepted {
        None
    } else if let Some(reason) = &stats.skip_reason {
        Some(reason.clone())
    } else if !stats.attempted {
        Some("dense estimation did not run for this reference".into())
    } else {
        Some(format!(
            "reference produced {accepted_points} accepted dense points; at least {MIN_REFERENCE_PATCH_POINTS} are required for a surface patch"
        ))
    };

    DenseReferenceAttemptStats {
        reference_frame,
        attempted: stats.attempted,
        accepted,
        skip_reason,
        sampled_pixels: stats.sampled_pixels,
        accepted_points,
        reciprocal_checked_points: stats.reciprocal_checked_points,
        reciprocal_rejected_points: stats.reciprocal_rejected_points,
        reciprocal_consistent_points: stats.reciprocal_consistent_points,
        surface_completion_proposals: stats.surface_completion_proposals,
        surface_completed_points: stats.surface_completed_points,
        surface_completion_rejected_texture: stats.surface_completion_rejected_texture,
        surface_completion_rejected_cross_view: stats.surface_completion_rejected_cross_view,
        surface_completion_rejected_reciprocal: stats.surface_completion_rejected_reciprocal,
        surface_completion_rejected_fusion: stats.surface_completion_rejected_fusion,
        surface_completion_rejected_footprint: stats.surface_completion_rejected_footprint,
    }
}

fn merge_fallback_attempts(
    mut attempts: Vec<DenseReferenceAttemptStats>,
    fallback_attempts: Vec<DenseReferenceAttemptStats>,
) -> Vec<DenseReferenceAttemptStats> {
    for fallback_attempt in fallback_attempts {
        if let Some(existing) = attempts
            .iter_mut()
            .find(|attempt| attempt.reference_frame == fallback_attempt.reference_frame)
        {
            if fallback_attempt.accepted && !existing.accepted {
                *existing = fallback_attempt;
            }
        } else {
            attempts.push(fallback_attempt);
        }
    }
    attempts
}

fn convert_grid_sites(sites: Vec<legacy::DenseGridSite>) -> Vec<DenseGridSite> {
    sites
        .into_iter()
        .map(|site| DenseGridSite {
            x: site.x,
            y: site.y,
        })
        .collect()
}

fn split_patch(reference_frame: usize, analysis: legacy::DenseAnalysis) -> AcceptedPatch {
    let legacy::DenseAnalysis {
        stats,
        mut points,
        grid_sites,
        mut point_attributes,
    } = analysis;
    let mut grid_sites = convert_grid_sites(grid_sites);
    let completion_count = stats.surface_completed_points.min(points.len());
    let primary_count = points.len() - completion_count;
    let completion_points = points.split_off(primary_count);
    let completion_sites = grid_sites.split_off(primary_count);
    let completion_attributes = point_attributes.split_off(primary_count);

    AcceptedPatch {
        reference_frame,
        stats,
        primary_points: points,
        primary_sites: grid_sites,
        primary_attributes: point_attributes,
        completion_points,
        completion_sites,
        completion_attributes,
    }
}

fn combine_patches(
    patches: Vec<AcceptedPatch>,
    reference_attempts: Vec<DenseReferenceAttemptStats>,
) -> DenseAnalysis {
    let total_primary = patches
        .iter()
        .map(|patch| patch.primary_points.len())
        .sum::<usize>();
    let total_completion = patches
        .iter()
        .map(|patch| patch.completion_points.len())
        .sum::<usize>();
    let mut points = Vec::with_capacity(total_primary + total_completion);
    let mut grid_sites = Vec::with_capacity(total_primary + total_completion);
    let mut point_attributes = Vec::with_capacity(total_primary + total_completion);
    let mut primary_starts = Vec::with_capacity(patches.len());
    for patch in &patches {
        primary_starts.push(points.len());
        points.extend_from_slice(&patch.primary_points);
        grid_sites.extend_from_slice(&patch.primary_sites);
        point_attributes.extend_from_slice(&patch.primary_attributes);
    }
    let mut completion_starts = Vec::with_capacity(patches.len());
    for patch in &patches {
        completion_starts.push(points.len());
        points.extend_from_slice(&patch.completion_points);
        grid_sites.extend_from_slice(&patch.completion_sites);
        point_attributes.extend_from_slice(&patch.completion_attributes);
    }

    let reference_frames = patches
        .iter()
        .map(|patch| patch.reference_frame)
        .collect::<Vec<_>>();
    let primary_reference = reference_frames[0];
    let mut dense_participating_frames = BTreeSet::new();
    for patch in &patches {
        dense_participating_frames.insert(patch.reference_frame);
        dense_participating_frames.extend(patch.stats.source_frames.iter().copied());
    }
    dense_participating_frames.remove(&primary_reference);
    let source_frames = dense_participating_frames.into_iter().collect::<Vec<_>>();

    let reference_patches = patches
        .iter()
        .enumerate()
        .map(|(index, patch)| DenseReferencePatchStats {
            reference_frame: patch.reference_frame,
            source_frames: patch.stats.source_frames.clone(),
            primary_start: primary_starts[index],
            primary_points: patch.primary_points.len(),
            completion_start: completion_starts[index],
            completed_points: patch.completion_points.len(),
            sampled_pixels: patch.stats.sampled_pixels,
            accepted_points: patch.primary_points.len() + patch.completion_points.len(),
            reciprocal_consistent_points: patch.stats.reciprocal_consistent_points,
            grid_stride: patch.stats.grid_stride,
            grid_border: patch.stats.grid_border,
            search_min_depth: patch.stats.search_min_depth,
            search_max_depth: patch.stats.search_max_depth,
        })
        .collect::<Vec<_>>();

    let first = &patches[0].stats;
    let single_reference = patches.len() == 1;
    DenseAnalysis {
        stats: DenseStats {
            attempted: true,
            skip_reason: None,
            reference_frame: Some(primary_reference),
            source_views: source_frames.len(),
            source_frames,
            sampled_pixels: patches.iter().map(|patch| patch.stats.sampled_pixels).sum(),
            depth_hypotheses: patches
                .iter()
                .map(|patch| patch.stats.depth_hypotheses)
                .max()
                .unwrap_or_default(),
            accepted_points: points.len(),
            surface_completion_proposals: patches
                .iter()
                .map(|patch| patch.stats.surface_completion_proposals)
                .sum(),
            surface_completed_points: total_completion,
            surface_completion_rejected_texture: patches
                .iter()
                .map(|patch| patch.stats.surface_completion_rejected_texture)
                .sum(),
            surface_completion_rejected_cross_view: patches
                .iter()
                .map(|patch| patch.stats.surface_completion_rejected_cross_view)
                .sum(),
            surface_completion_rejected_reciprocal: patches
                .iter()
                .map(|patch| patch.stats.surface_completion_rejected_reciprocal)
                .sum(),
            surface_completion_rejected_fusion: patches
                .iter()
                .map(|patch| patch.stats.surface_completion_rejected_fusion)
                .sum(),
            surface_completion_rejected_footprint: patches
                .iter()
                .map(|patch| patch.stats.surface_completion_rejected_footprint)
                .sum(),
            grid_stride: first.grid_stride,
            grid_border: first.grid_border,
            reciprocal_checked_points: patches
                .iter()
                .map(|patch| patch.stats.reciprocal_checked_points)
                .sum(),
            reciprocal_rejected_points: patches
                .iter()
                .map(|patch| patch.stats.reciprocal_rejected_points)
                .sum(),
            reciprocal_consistent_points: patches
                .iter()
                .map(|patch| patch.stats.reciprocal_consistent_points)
                .sum(),
            fusion_input_observations: patches
                .iter()
                .map(|patch| patch.stats.fusion_input_observations)
                .sum(),
            fusion_rejected_observations: patches
                .iter()
                .map(|patch| patch.stats.fusion_rejected_observations)
                .sum(),
            fusion_rejected_points: patches
                .iter()
                .map(|patch| patch.stats.fusion_rejected_points)
                .sum(),
            median_fusion_observations: single_reference
                .then_some(first.median_fusion_observations)
                .flatten(),
            median_supporting_views: single_reference
                .then_some(first.median_supporting_views)
                .flatten(),
            median_photometric_error: single_reference
                .then_some(first.median_photometric_error)
                .flatten(),
            search_min_depth: single_reference.then_some(first.search_min_depth).flatten(),
            search_max_depth: single_reference.then_some(first.search_max_depth).flatten(),
            reference_frames,
            reference_attempts,
            reference_patches,
            working_set_estimate: DenseWorkingSetEstimate::default(),
            working_set_budget_bytes: 0,
            full_working_set_bytes: 0,
            reference_view_limit: None,
        },
        points,
        grid_sites,
        point_attributes,
    }
}

fn from_legacy(analysis: legacy::DenseAnalysis) -> DenseAnalysis {
    let legacy::DenseAnalysis {
        stats,
        points,
        grid_sites,
        point_attributes,
    } = analysis;
    let completion_count = stats.surface_completed_points.min(points.len());
    let primary_count = points.len() - completion_count;
    let reference_frames = stats.reference_frame.into_iter().collect::<Vec<_>>();
    let reference_attempts = stats
        .reference_frame
        .map(|reference_frame| {
            vec![reference_attempt_stats(
                reference_frame,
                &stats,
                points.len(),
                stats.attempted && points.len() >= MIN_REFERENCE_PATCH_POINTS,
            )]
        })
        .unwrap_or_default();
    let reference_patches = stats
        .reference_frame
        .filter(|_| stats.attempted)
        .map(|reference_frame| {
            vec![DenseReferencePatchStats {
                reference_frame,
                source_frames: stats.source_frames.clone(),
                primary_start: 0,
                primary_points: primary_count,
                completion_start: primary_count,
                completed_points: completion_count,
                sampled_pixels: stats.sampled_pixels,
                accepted_points: points.len(),
                reciprocal_consistent_points: stats.reciprocal_consistent_points,
                grid_stride: stats.grid_stride,
                grid_border: stats.grid_border,
                search_min_depth: stats.search_min_depth,
                search_max_depth: stats.search_max_depth,
            }]
        })
        .unwrap_or_default();

    DenseAnalysis {
        stats: DenseStats {
            attempted: stats.attempted,
            skip_reason: stats.skip_reason,
            reference_frame: stats.reference_frame,
            source_views: stats.source_views,
            source_frames: stats.source_frames,
            sampled_pixels: stats.sampled_pixels,
            depth_hypotheses: stats.depth_hypotheses,
            accepted_points: stats.accepted_points,
            surface_completion_proposals: stats.surface_completion_proposals,
            surface_completed_points: stats.surface_completed_points,
            surface_completion_rejected_texture: stats.surface_completion_rejected_texture,
            surface_completion_rejected_cross_view: stats.surface_completion_rejected_cross_view,
            surface_completion_rejected_reciprocal: stats.surface_completion_rejected_reciprocal,
            surface_completion_rejected_fusion: stats.surface_completion_rejected_fusion,
            surface_completion_rejected_footprint: stats.surface_completion_rejected_footprint,
            grid_stride: stats.grid_stride,
            grid_border: stats.grid_border,
            reciprocal_checked_points: stats.reciprocal_checked_points,
            reciprocal_rejected_points: stats.reciprocal_rejected_points,
            reciprocal_consistent_points: stats.reciprocal_consistent_points,
            fusion_input_observations: stats.fusion_input_observations,
            fusion_rejected_observations: stats.fusion_rejected_observations,
            fusion_rejected_points: stats.fusion_rejected_points,
            median_fusion_observations: stats.median_fusion_observations,
            median_supporting_views: stats.median_supporting_views,
            median_photometric_error: stats.median_photometric_error,
            search_min_depth: stats.search_min_depth,
            search_max_depth: stats.search_max_depth,
            reference_frames,
            reference_attempts,
            reference_patches,
            working_set_estimate: DenseWorkingSetEstimate::default(),
            working_set_budget_bytes: 0,
            full_working_set_bytes: 0,
            reference_view_limit: None,
        },
        points,
        grid_sites: convert_grid_sites(grid_sites),
        point_attributes,
    }
}

#[cfg(test)]
mod multi_reference_tests {
    use super::*;
    use nalgebra::Matrix3;

    #[test]
    fn clustered_landmark_scan_can_be_canceled_within_one_camera() {
        let frame = FrameInput {
            width: 240,
            height: 240,
            rgba: Vec::new(),
        };
        let points = vec![Vector3::new(0.0, 0.0, 4.0); 4096];
        let mut polls = 0;
        let mut cancel = || {
            polls += 1;
            polls == 3
        };
        let mut control = ReconstructionControl::new(&mut cancel);
        assert!(!has_distributed_landmarks(
            &[frame],
            &[camera(0, 0.0)],
            &points,
            200.0,
            &mut control
        ));
        assert!(control.is_canceled());
        assert_eq!(polls, 3);
    }

    #[test]
    fn finer_dense_grid_requires_distributed_landmarks_and_room_for_all_views() {
        let (width, height, focal) = (240, 240, 200.0);
        let frame = FrameInput {
            width,
            height,
            rgba: vec![128; (width * height * 4) as usize],
        };
        let frames = [frame.clone(), frame];
        let cameras = [camera(0, 0.0), camera(1, 0.2)];
        let world = |x: f64, y: f64| {
            Vector3::new((x - 120.0) / focal * 4.0, (y - 120.0) / focal * 4.0, 4.0)
        };
        let mut distributed = Vec::new();
        for y in [30.0, 90.0, 150.0, 210.0] {
            for x in [30.0, 90.0, 150.0, 210.0] {
                distributed.push(world(x, y));
                distributed.push(world(x + 2.0, y));
            }
        }
        let concentrated: Vec<_> = (0..distributed.len())
            .map(|i| world(90.0 + i as f64, 90.0))
            .collect();
        let fine = estimate_working_set(&frames, 320, 3, MAX_REFERENCE_VIEWS, true);
        let coarse = estimate_working_set(&frames, 320, 3, MAX_REFERENCE_VIEWS, false);
        assert!(fine.total_bytes > coarse.total_bytes);
        for (sparse, budget, expected_stride, expected_bytes) in [
            (&distributed, fine.total_bytes, 4, fine.total_bytes),
            (&concentrated, fine.total_bytes, 5, coarse.total_bytes),
            (&distributed, coarse.total_bytes, 5, coarse.total_bytes),
        ] {
            let result =
                estimate_depth_points_with_budget(&frames, &cameras, sparse, focal, budget, 320, 3);
            assert_eq!(result.stats.grid_stride, expected_stride);
            assert_eq!(
                result.stats.working_set_estimate.total_bytes,
                expected_bytes
            );
            assert!(
                result.points.is_empty(),
                "flat images carry no depth evidence at either spacing"
            );
        }
    }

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

    fn sparse_plane(width: u32, height: u32, focal: f64, depth: f64) -> Vec<Vector3<f64>> {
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

    #[test]
    fn reconstructs_multiple_reference_patches_without_relaxing_dense_gates() {
        let width = 68;
        let height = 48;
        let focal = 60.0;
        let depth = 4.0;
        let frames = vec![
            plane_frame(width, height, focal, 0.0, depth),
            plane_frame(width, height, focal, 0.24, depth),
            plane_frame(width, height, focal, -0.22, depth),
        ];
        let cameras = vec![camera(0, 0.0), camera(1, 0.24), camera(2, -0.22)];
        let sparse = sparse_plane(width, height, focal, depth);

        let result = estimate_depth_points(&frames, &cameras, &sparse, focal);

        assert!(result.stats.attempted);
        assert!(result.stats.reference_frames.len() >= 2);
        assert_eq!(
            result.stats.reference_frames.len(),
            result.stats.reference_patches.len()
        );
        assert_eq!(
            result.stats.reference_patches.len(),
            result
                .stats
                .reference_attempts
                .iter()
                .filter(|attempt| attempt.accepted)
                .count()
        );
        assert!(result
            .stats
            .reference_attempts
            .iter()
            .all(|attempt| attempt.accepted || attempt.skip_reason.is_some()));
        assert_eq!(result.points.len(), result.grid_sites.len());
        assert_eq!(result.points.len(), result.point_attributes.len());
        assert!(result.point_attributes.iter().all(|attribute| {
            (0.0..=1.0).contains(&attribute.reciprocal_consistency)
                && (0.0..=1.0).contains(&attribute.depth_margin)
        }));
        assert_eq!(result.points.len(), result.stats.accepted_points);
        assert_eq!(
            result.stats.surface_completion_proposals,
            result.stats.surface_completed_points
                + result.stats.surface_completion_rejected_texture
                + result.stats.surface_completion_rejected_cross_view
                + result.stats.surface_completion_rejected_reciprocal
                + result.stats.surface_completion_rejected_fusion
                + result.stats.surface_completion_rejected_footprint
        );
        assert_eq!(result.stats.source_frames.len(), result.stats.source_views);
        assert!(!result
            .stats
            .source_frames
            .contains(&result.stats.reference_frame.expect("primary reference")));
    }

    #[test]
    fn budget_below_estimate_suppresses_only_dense_geometry() {
        let width = 68;
        let height = 48;
        let focal = 60.0;
        let depth = 4.0;
        let frames = vec![
            plane_frame(width, height, focal, 0.0, depth),
            plane_frame(width, height, focal, 0.24, depth),
        ];
        let cameras = vec![camera(0, 0.0), camera(1, 0.24)];
        let sparse = sparse_plane(width, height, focal, depth);

        let result =
            estimate_depth_points_with_budget(&frames, &cameras, &sparse, focal, 1, 320, 3);

        assert!(!result.stats.attempted);
        assert!(result.points.is_empty());
        assert!(result.grid_sites.is_empty());
        assert!(result.stats.working_set_estimate.total_bytes > 1);
        assert_eq!(result.stats.working_set_budget_bytes, 1);
        assert!(result
            .stats
            .skip_reason
            .as_deref()
            .is_some_and(|reason| reason.contains("exceeds the configured")));
    }

    #[test]
    fn a_tight_budget_keeps_the_leading_reference_patches_of_the_full_run() {
        let width = 68;
        let height = 48;
        let focal = 60.0;
        let depth = 4.0;
        let frames = vec![
            plane_frame(width, height, focal, 0.0, depth),
            plane_frame(width, height, focal, 0.24, depth),
            plane_frame(width, height, focal, -0.22, depth),
        ];
        let cameras = vec![camera(0, 0.0), camera(1, 0.24), camera(2, -0.22)];
        let sparse = sparse_plane(width, height, focal, depth);
        let full = estimate_depth_points(&frames, &cameras, &sparse, focal);
        assert!(
            full.stats.reference_patches.len() >= 2,
            "the fixture needs several patches"
        );
        let one_view = estimate_working_set(&frames, 320, 3, 1, false).total_bytes;
        let all_views =
            estimate_working_set(&frames, 320, 3, MAX_REFERENCE_VIEWS, false).total_bytes;
        assert!(one_view < all_views);

        let limited =
            estimate_depth_points_with_budget(&frames, &cameras, &sparse, focal, one_view, 320, 3);

        // Bounded progress instead of no dense output, accounted against the plan that ran.
        assert!(limited.stats.attempted);
        assert_eq!(limited.stats.reference_view_limit, Some(1));
        assert_eq!(limited.stats.working_set_estimate.total_bytes, one_view);
        assert_eq!(limited.stats.full_working_set_bytes, all_views);
        assert_eq!(limited.stats.reference_patches.len(), 1);
        // Acceptance is per reference: the kept patch is the full run's first, point for point.
        let kept = &limited.stats.reference_patches[0];
        let leading = &full.stats.reference_patches[0];
        assert_eq!(kept.reference_frame, leading.reference_frame);
        let expected: Vec<_> = full.points[leading.primary_start..][..leading.primary_points]
            .iter()
            .chain(&full.points[leading.completion_start..][..leading.completed_points])
            .collect();
        assert_eq!(limited.points.len(), expected.len());
        for (left, right) in expected.iter().zip(&limited.points) {
            assert_eq!(
                (left.x.to_bits(), left.y.to_bits(), left.z.to_bits()),
                (right.x.to_bits(), right.y.to_bits(), right.z.to_bits())
            );
            assert_eq!(left.confidence.to_bits(), right.confidence.to_bits());
        }

        // Two views fit between one and three: the limit follows the budget deterministically.
        let two_views = estimate_working_set(&frames, 320, 3, 2, false).total_bytes;
        let wider =
            estimate_depth_points_with_budget(&frames, &cameras, &sparse, focal, two_views, 320, 3);
        assert_eq!(wider.stats.reference_view_limit, Some(2));
        assert_eq!(
            wider.stats.reference_patches.len(),
            full.stats.reference_patches.len().min(2)
        );
        let unlimited =
            estimate_depth_points_with_budget(&frames, &cameras, &sparse, focal, all_views, 320, 3);
        assert_eq!(unlimited.stats.reference_view_limit, None);
    }

    #[test]
    fn budget_above_estimate_preserves_dense_output() {
        let width = 68;
        let height = 48;
        let focal = 60.0;
        let depth = 4.0;
        let frames = vec![
            plane_frame(width, height, focal, 0.0, depth),
            plane_frame(width, height, focal, 0.24, depth),
            plane_frame(width, height, focal, -0.22, depth),
        ];
        let cameras = vec![camera(0, 0.0), camera(1, 0.24), camera(2, -0.22)];
        let sparse = sparse_plane(width, height, focal, depth);

        let baseline = estimate_depth_points(&frames, &cameras, &sparse, focal);
        let budgeted = estimate_depth_points_with_budget(
            &frames,
            &cameras,
            &sparse,
            focal,
            usize::MAX,
            320,
            3,
        );

        assert_eq!(baseline.points.len(), budgeted.points.len());
        assert_eq!(baseline.grid_sites.len(), budgeted.grid_sites.len());
        for (left, right) in baseline.points.iter().zip(&budgeted.points) {
            assert_eq!(left.x.to_bits(), right.x.to_bits());
            assert_eq!(left.y.to_bits(), right.y.to_bits());
            assert_eq!(left.z.to_bits(), right.z.to_bits());
            assert_eq!(left.confidence.to_bits(), right.confidence.to_bits());
            assert_eq!((left.r, left.g, left.b), (right.r, right.g, right.b));
        }
        for (left, right) in baseline.grid_sites.iter().zip(&budgeted.grid_sites) {
            assert_eq!((left.x, left.y), (right.x, right.y));
        }
        assert_eq!(baseline.point_attributes, budgeted.point_attributes);
        assert_eq!(
            budgeted.stats.working_set_estimate.total_bytes,
            budgeted
                .stats
                .working_set_estimate
                .frame_bytes
                .saturating_add(budgeted.stats.working_set_estimate.retry_frame_bytes)
                .saturating_add(budgeted.stats.working_set_estimate.remapped_frame_bytes)
                .saturating_add(budgeted.stats.working_set_estimate.luminance_bytes)
                .saturating_add(budgeted.stats.working_set_estimate.sparse_pipeline_bytes)
                .saturating_add(budgeted.stats.working_set_estimate.dense_sample_bytes)
                .saturating_add(budgeted.stats.working_set_estimate.topology_bytes)
                .saturating_add(budgeted.stats.working_set_estimate.mesh_builder_bytes)
                .saturating_add(budgeted.stats.working_set_estimate.surface_fusion_bytes)
                .saturating_add(budgeted.stats.working_set_estimate.retained_candidate_bytes,)
                .saturating_add(budgeted.stats.working_set_estimate.packed_output_bytes)
        );
        let estimate = &budgeted.stats.working_set_estimate;
        assert_eq!(estimate.retry_frame_bytes, 0);
        assert!(estimate.remapped_frame_bytes > 0);
        assert!(estimate.remapped_frame_bytes < estimate.frame_bytes);
        assert!(budgeted.stats.working_set_estimate.retained_candidate_bytes > 0);
        assert!(budgeted.stats.working_set_estimate.mesh_builder_bytes > 0);
        assert!(budgeted.stats.working_set_estimate.surface_fusion_bytes > 0);
        assert!(budgeted.stats.working_set_estimate.sparse_pipeline_bytes > 0);
    }

    #[test]
    fn portrait_video_fits_one_reference_without_duplicate_pixel_buffers() {
        let frames = vec![
            FrameInput {
                width: 360,
                height: 640,
                rgba: vec![0; 360 * 640 * 4]
            };
            87
        ];
        let estimate = estimate_working_set(&frames, 640, 3, 1, false);
        assert_eq!(estimate.frame_bytes, 87 * 360 * 640 * 4);
        assert!(estimate.total_bytes <= 256 * 1024 * 1024, "{estimate:?}");
    }

    #[test]
    fn the_retained_candidate_is_charged_at_the_largest_prior_plan() {
        let frames = vec![
            plane_frame(68, 48, 60.0, 0.0, 4.0),
            plane_frame(68, 48, 60.0, 0.24, 4.0),
            plane_frame(68, 48, 60.0, -0.22, 4.0),
        ];
        // The ordinary run may keep every reference view; a registration retry with more
        // features may fit only one. The retry must still charge the larger retained result.
        let ordinary = estimate_working_set(&frames, 320, 3, MAX_REFERENCE_VIEWS, false);
        let retry = estimate_working_set(&frames, 1200, 3, 1, false);

        assert!(retry.sparse_pipeline_bytes > ordinary.sparse_pipeline_bytes);
        assert!(retry.dense_sample_bytes < ordinary.dense_sample_bytes);
        assert_eq!(
            retry.retained_candidate_bytes,
            ordinary.retained_candidate_bytes
        );
        // The allowance covers the full plan's final point/site and mesh buffers.
        assert!(ordinary.retained_candidate_bytes >= ordinary.topology_bytes);
    }

    #[test]
    fn a_limit_that_omits_no_reference_is_not_reported() {
        let width = 68;
        let height = 48;
        let focal = 60.0;
        let depth = 4.0;
        // Two registered views: at most two reference candidates, so a two-view limit
        // leaves nothing out even though the three-view plan does not fit.
        let frames = vec![
            plane_frame(width, height, focal, 0.0, depth),
            plane_frame(width, height, focal, 0.24, depth),
        ];
        let cameras = vec![camera(0, 0.0), camera(1, 0.24)];
        let sparse = sparse_plane(width, height, focal, depth);
        let two_views = estimate_working_set(&frames, 320, 3, 2, false).total_bytes;

        let limited =
            estimate_depth_points_with_budget(&frames, &cameras, &sparse, focal, two_views, 320, 3);

        assert!(limited.stats.full_working_set_bytes > two_views);
        assert_eq!(limited.stats.reference_view_limit, None);
    }

    #[test]
    fn feature_options_increase_the_retained_sparse_estimate() {
        let frames = vec![
            plane_frame(68, 48, 60.0, 0.0, 4.0),
            plane_frame(68, 48, 60.0, 0.24, 4.0),
            plane_frame(68, 48, 60.0, -0.22, 4.0),
        ];

        let ordinary = estimate_working_set(&frames, 320, 3, MAX_REFERENCE_VIEWS, false);
        let feature_heavy = estimate_working_set(&frames, 640, 7, MAX_REFERENCE_VIEWS, false);

        assert!(feature_heavy.sparse_pipeline_bytes > ordinary.sparse_pipeline_bytes);
        assert!(feature_heavy.total_bytes > ordinary.total_bytes);
    }

    #[test]
    fn rejected_reference_attempt_keeps_its_diagnostics() {
        let stats = legacy::DenseStats {
            attempted: true,
            sampled_pixels: 41,
            reciprocal_checked_points: 2,
            reciprocal_rejected_points: 1,
            reciprocal_consistent_points: 1,
            surface_completion_proposals: 3,
            surface_completed_points: 1,
            surface_completion_rejected_cross_view: 2,
            ..legacy::DenseStats::default()
        };

        let attempt = reference_attempt_stats(7, &stats, 2, false);

        assert!(attempt.attempted);
        assert!(!attempt.accepted);
        assert_eq!(attempt.reference_frame, 7);
        assert_eq!(attempt.sampled_pixels, 41);
        assert_eq!(attempt.accepted_points, 2);
        assert_eq!(attempt.reciprocal_checked_points, 2);
        assert_eq!(attempt.reciprocal_rejected_points, 1);
        assert_eq!(attempt.reciprocal_consistent_points, 1);
        assert_eq!(attempt.surface_completion_proposals, 3);
        assert_eq!(attempt.surface_completed_points, 1);
        assert_eq!(attempt.surface_completion_rejected_cross_view, 2);
        assert!(attempt
            .skip_reason
            .as_deref()
            .is_some_and(|reason| reason.contains("at least 3")));
    }

    #[test]
    fn successful_fallback_evidence_replaces_rejected_attempt_for_same_reference() {
        let rejected = DenseReferenceAttemptStats {
            reference_frame: 3,
            attempted: true,
            accepted: false,
            skip_reason: Some("remapped reference rejected".into()),
            accepted_points: 1,
            ..DenseReferenceAttemptStats::default()
        };
        let other_rejected = DenseReferenceAttemptStats {
            reference_frame: 5,
            attempted: true,
            accepted: false,
            skip_reason: Some("another reference rejected".into()),
            ..DenseReferenceAttemptStats::default()
        };
        let fallback_accepted = DenseReferenceAttemptStats {
            reference_frame: 3,
            attempted: true,
            accepted: true,
            skip_reason: None,
            accepted_points: 9,
            ..DenseReferenceAttemptStats::default()
        };

        let merged =
            merge_fallback_attempts(vec![rejected, other_rejected], vec![fallback_accepted]);

        assert_eq!(merged.len(), 2);
        let accepted = merged
            .iter()
            .find(|attempt| attempt.reference_frame == 3)
            .expect("fallback reference evidence");
        assert!(accepted.accepted);
        assert_eq!(accepted.accepted_points, 9);
        assert!(accepted.skip_reason.is_none());
        assert!(merged
            .iter()
            .any(|attempt| attempt.reference_frame == 5 && !attempt.accepted));
    }
}
