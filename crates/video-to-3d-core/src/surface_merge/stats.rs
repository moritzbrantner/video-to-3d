//! Counts of one merge and the diagnostic the reconstruction reports.

use super::{coverage::MAX_UNCOVERED_PIECES, level_grid::MAX_POSTINGS_PER_QUERY};

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct MergeStats {
    pub fused_pairs: usize,
    pub shared_vertices: usize,
    pub cross_reference_triangles: usize,
    /// Lower-priority triangles dropped because a kept patch already meshes
    /// that surface.
    pub removed_duplicate_triangles: usize,
    /// Partially covered lower-priority triangles kept to preserve accepted surface.
    pub remaining_overlap_triangles: usize,
    /// Fusion pairs whose endpoints carry different evidence origins: they
    /// link the patches but keep separate vertices, so no corner's
    /// provenance is relabelled.
    pub provenance_separated_pairs: usize,
    /// Removed seam triangles that a higher-priority reference owned only in
    /// part (at least `MIN_IMAGE_OWNERSHIP_SHARE`).
    pub trimmed_seam_triangles: usize,
    /// Unowned surface area of the trimmed seam triangles (measured on each
    /// triangle's plane, not in the image), as a share of the accepted mesh
    /// area before the merge.
    pub trimmed_seam_area_share: f64,
    /// Cross-reference triangles over existing vertices that close the gap a
    /// trimmed seam left between the owner patch's boundary and the remaining
    /// lower-priority boundary, appended after the retained triangles (see
    /// `stitch.rs`). They also count as cross-reference
    /// triangles.
    pub stitched_seam_triangles: usize,
    /// Linked (owner, candidate) patch pairs with fewer than
    /// `MIN_SCALE_SAMPLES` anchored overlap samples, compared without
    /// removing a relative depth scale.
    pub uncalibrated_patch_pairs: Vec<(usize, usize)>,
    /// Retained triangles per support group (the patch each triangle was
    /// triangulated in), indexed like `membership`'s groups.
    pub retained_by_group: Vec<usize>,
    /// Connected components of the patch graph (patches joined by
    /// cross-reference triangles); `0` without meshed patches.
    pub patch_components: usize,
    pub meshed_patches: usize,
    /// The most grid postings any single candidate lookup processed (image
    /// ownership, scale samples and the 3D test alike); at most
    /// [`MAX_POSTINGS_PER_QUERY`].
    pub max_postings_per_query: usize,
    /// Candidate lookups that needed more than [`MAX_POSTINGS_PER_QUERY`]
    /// postings and were cut off. A cut-off ownership or 3D lookup keeps its
    /// candidate; a cut-off scale lookup contributes no samples.
    pub posting_bound_hits: usize,
    /// Candidate triangles whose subtraction needed more than
    /// `MAX_UNCOVERED_PIECES` uncovered fragments. They are retained and
    /// counted here, not in `remaining_overlap_triangles`.
    pub clipping_budget_exhausted: usize,
    /// Retained, partially owned overlap triangles clipped against their
    /// owner (owned merges only; see `clip.rs`).
    pub clipped_overlap_triangles: usize,
    /// Trimmed seam triangles whose unowned area no stitch covered, clipped
    /// against their owner instead of removed (hybrid clip, owned merges
    /// only). They count neither as removed nor as trimmed.
    pub hybrid_clipped_seam_triangles: usize,
    /// Trimmed seam triangles a hybrid clip could not verify; they stay
    /// removed (and trimmed).
    pub hybrid_clip_failures: usize,
    /// Remainder triangles all clips left, appended after the stitches.
    pub clip_pieces: usize,
    /// Vertices derived on owner edges by the clips, appended after every
    /// observed point with source-triangle and barycentric lineage.
    pub derived_vertices: usize,
    /// Partially owned overlap triangles a clip could not verify; kept whole.
    pub unclipped_overlap_triangles: usize,
    /// Triangles split at vertices the clips placed inside their edges.
    pub conformed_triangles: usize,
    /// Triangles that needed such a split but could not be split; an owned
    /// merge with any is rejected rather than published with T-junctions.
    pub conformance_failures: usize,
    /// Conformed triangles whose boundary pinched at one derived vertex that
    /// neighbouring clips recorded inside two of their edges; the corner the
    /// pinch enclosed is left to the neighbours that share its edges.
    pub pinched_conformed_triangles: usize,
    /// Retained triangles that canonicalization re-indexed, with the corners they were
    /// triangulated over, sorted by their index in the merged triangle buffer.
    pub triangle_sources: Vec<crate::TriangleSourceCorners>,
}

impl MergeStats {
    pub fn diagnostic(&self, support_groups: usize) -> String {
        let Self {
            fused_pairs,
            shared_vertices,
            cross_reference_triangles,
            provenance_separated_pairs,
            removed_duplicate_triangles,
            trimmed_seam_triangles,
            stitched_seam_triangles,
            remaining_overlap_triangles,
            posting_bound_hits,
            max_postings_per_query,
            clipping_budget_exhausted,
            meshed_patches,
            patch_components,
            clipped_overlap_triangles,
            hybrid_clipped_seam_triangles,
            clip_pieces,
            derived_vertices,
            conformed_triangles,
            pinched_conformed_triangles,
            unclipped_overlap_triangles,
            hybrid_clip_failures,
            ..
        } = self;
        let uncalibrated_pairs = self.uncalibrated_patch_pairs.len();
        let trimmed_percent = self.trimmed_seam_area_share * 100.0;
        format!(
            "Overlapping reference patches: {fused_pairs} fused seam pair(s) became shared \
             vertices ({shared_vertices} shared vertices, {cross_reference_triangles} \
             cross-reference triangles) and {provenance_separated_pairs} kept separate vertices \
             because their endpoints carry different evidence origins; \
             {removed_duplicate_triangles} duplicated overlap triangle(s) were dropped in favour \
             of the patch already meshing that surface, {trimmed_seam_triangles} of them seam \
             triangles owned only in part, trimming {trimmed_percent:.2}% of the accepted mesh \
             area; \
             {stitched_seam_triangles} seam stitch triangle(s) over existing vertices closed the \
             gaps trimmed seams left, only where the removed triangles observed the surface at \
             the owner's depth; \
             and {remaining_overlap_triangles} partially overlapping triangle(s) were retained \
             to preserve supported geometry. \
             {uncalibrated_pairs} linked patch pair(s) had too few anchored overlap samples to \
             calibrate their relative depth scale and were compared uncalibrated. \
             {posting_bound_hits} candidate lookup(s) hit the posting bound of \
             {MAX_POSTINGS_PER_QUERY} owner triangles (at most {max_postings_per_query} \
             processed by one lookup) and {clipping_budget_exhausted} triangle(s) exhausted the \
             clipping budget of {MAX_UNCOVERED_PIECES} fragments; \
             both were retained unjudged. \
             {meshed_patches} of {support_groups} camera-support group(s) carry triangles, \
             forming {patch_components} connected patch component(s). \
             {clipped_overlap_triangles} partially owned overlap triangle(s) and \
             {hybrid_clipped_seam_triangles} trimmed seam triangle(s) whose unowned area no \
             stitch covered (hybrid clips) were clipped against their owner at the same depth \
             into {clip_pieces} remainder triangle(s), deriving {derived_vertices} vertex(es) on \
             owner edges with source-triangle and barycentric lineage (derived geometry, not new \
             observations) and splitting {conformed_triangles} triangle(s) at them so no vertex \
             lies inside another edge ({pinched_conformed_triangles} of them pinched at a vertex \
             recorded inside two of their edges); \
             {unclipped_overlap_triangles} overlap triangle(s) could not be clipped verifiably \
             and were kept whole, and {hybrid_clip_failures} hybrid clip(s) could not be \
             verified and stayed removed. \
             Only fusion-accepted pairs were merged; \
             no observed vertex was created or moved, and gaps no patch observed stay open."
        )
    }
}
