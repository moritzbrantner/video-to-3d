//! What a dense plan needs in memory, bounded before it runs.

use super::single_reference::MAX_SOURCE_VIEWS;
use super::{grid_stride, DenseGridSite, GRID_BORDER, MAX_REFERENCE_VIEWS};
use crate::{multi_view::RegisteredCamera, EvidencePointAttributes, FrameInput, Point3};
use nalgebra::Vector3;
use serde::Serialize;
use std::mem::size_of;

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

/// The dense working set with at most `reference_views` accepted reference patches.
pub(super) fn estimate_working_set(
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
    let luminance_bytes =
        luminance_pixels.saturating_add(largest_frame_pixels.saturating_mul(1 + MAX_SOURCE_VIEWS));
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

pub(super) const fn btree_entry_bytes(payload_bytes: usize) -> usize {
    payload_bytes + 4 * size_of::<usize>() + 32
}

pub(super) const fn hash_entry_bytes(payload_bytes: usize) -> usize {
    payload_bytes + 4 * size_of::<usize>() + 32
}

pub(super) fn grid_axis_samples(extent: usize, stride: usize) -> usize {
    let usable = extent.saturating_sub((GRID_BORDER as usize).saturating_mul(2));
    usable.saturating_add(stride.saturating_sub(1)) / stride
}
