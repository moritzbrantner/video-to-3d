//! Connected surface across overlapping reference patches.
//!
//! Every reference patch is triangulated on its own reference grid, so a slow pan
//! over one surface yields overlapping per-reference sheets. Surface fusion
//! (`surface_fusion.rs`) aligns mutually nearest seam vertices of different
//! camera-support groups to one position but never changes topology. This pass
//! turns that accepted alignment into topology, fail-closed:
//!
//! - **Shared vertices.** Each fused pair becomes one vertex: triangles of the
//!   lower-priority patch are re-indexed onto the higher-priority patch's
//!   vertex. Only pairs fusion accepted are merged; both points stay in the
//!   point buffer with their own provenance, and no vertex is created or moved.
//! - **No duplicated overlap.** Ownership is decided in the image of the
//!   higher-priority patch's reference camera, where that patch's grid
//!   triangles tile its footprint without overlap: a lower-priority triangle is
//!   projected into that image and the share of its area lying on kept
//!   triangles at the same depth is measured: within a relative bound, after
//!   removing the two patches' relative depth scale (per-reference depth scale
//!   differs by about a percent). Only patches with a fusion-accepted seam pair
//!   between them may own each other's overlap. A triangle at least
//!   [`MIN_IMAGE_OWNERSHIP_SHARE`] owned by one higher-priority reference is
//!   removed. The part of a removed seam triangle that was not owned is
//!   reported as trimmed seam area, so the bounded loss stays observable.
//!   Triangles at another depth (separate surfaces, occluders) are never owned,
//!   and a gap no patch covered stays a gap.
//! - **3D fallback.** Without a reference camera, a lower-priority triangle is
//!   removed only if its entire area is covered by higher-priority, aligned,
//!   depth-consistent triangles from a patch with a fusion-accepted link.
//! - **Cross-reference topology.** Triangles referencing accepted shared
//!   vertices retain cross-patch connections wherever they extend coverage.
//! - **Seam stitching.** The gap a trimmed seam leaves between the owner
//!   patch's boundary and the remaining lower-priority boundary is closed
//!   with cross-reference triangles over existing retained boundary vertices
//!   of fusion-linked components (`surface_merge_stitch.rs`). A stitch must
//!   lie, in the owner camera's image, on the removed seam triangles at their
//!   depth (after removing the pair's relative depth scale), overlap no
//!   retained triangle or other stitch, and keep the orientation of the
//!   triangle across its boundary edge. A gap no removed triangle observed is
//!   never bridged, and a seam whose lower side still overlaps the owner (an
//!   overlap seam, not a gap) stays disconnected.
//! - **Hybrid clip (#213).** In an owned merge, a trimmed seam triangle that
//!   no accepted stitch covers any part of is clipped against its owner
//!   instead of removed (`surface_merge_clip.rs`), so its unowned remainder
//!   is kept and zippered onto the owner's boundary with derived,
//!   lineage-carrying vertices. A clip that cannot be verified leaves the
//!   seam removed. A seam a stitch covers in part stays removed: its
//!   remainder would overlap the stitch. The clip subtracts the owner only
//!   within its own, tighter depth bound (#137), so the remainder also keeps
//!   area whose depth differs by more than that bound but by less than
//!   ownership's; the fixtures' duplicated-coverage gate limits that area.
//!
//! Patch priority is deterministic: more accepted triangles first, then the
//! lower support-group index.

use crate::{MeshTriangle, Point3};
use clip::{ClipInputs, ClipJob, ClipState};
use nalgebra::{Matrix3, Vector2, Vector3};
use std::collections::{BTreeSet, HashMap};
use stitch::{stitch_trimmed_seams, ImageRemoval, SeamInputs};

#[path = "surface_merge_stitch.rs"]
mod stitch;

#[path = "surface_merge_clip.rs"]
mod clip;

const GEOMETRIC_EPSILON: f64 = 1.0e-9;
/// Largest distance along the kept triangle's normal, as a fraction of the
/// median accepted edge length, at which a triangle counts as the same surface.
const MAX_OVERLAP_DISTANCE_FRACTION: f64 = 0.9;
/// Most 3D grid cells one candidate's query may visit on one grid level
/// before it checks the exact list of kept triangles instead.
const MAX_GRID_CELLS: usize = 1728;
/// Fail closed rather than processing a pathological number of clipping fragments.
const MAX_UNCOVERED_PIECES: usize = 128;
/// Most grid postings (owner triangles taken from [`LevelGrid`] buckets or
/// the exact list of kept triangles) one candidate lookup may process. A
/// lookup that needs more is cut off at the bound and its candidate is kept
/// (fail-closed): two strip-like triangulations crossing in one coarse bucket
/// would otherwise make ownership clipping quadratic. Ordinary grid meshes
/// need a few dozen postings per lookup; the bound stays at least twice the
/// clipping budget, so a fragment-heavy seam is still judged by it.
pub(crate) const MAX_POSTINGS_PER_QUERY: usize = 512;
const _: () =
    assert!(MAX_POSTINGS_PER_QUERY >= 2 * MAX_UNCOVERED_PIECES && MAX_POSTINGS_PER_QUERY <= 1024);
const MIN_NORMAL_ALIGNMENT: f64 = 0.94;
/// Share of a lower-priority triangle's projected area that one higher-priority
/// reference must own (kept triangles at the same depth) for it to be removed.
/// Below full ownership the triangle sits on the seam; at most the remaining
/// share of one triangle is trimmed there, and it is reported.
pub(crate) const MIN_IMAGE_OWNERSHIP_SHARE: f64 = 0.8;
/// Largest depth disagreement, as a share of the owner's depth, at which two
/// references see the same surface, checked at every corner of the overlap
/// after removing the two patches' relative depth scale. Single grid triangles
/// tilt with per-point depth noise of about a percent, so their corners spread
/// by up to about 3 %; a layer nearer to the surface than this is below the
/// dense depth's resolution. A separate layer in front of the surface (a
/// railing 0.2 m before a wall 5 m away is 4 %) differs by more.
const MAX_RELATIVE_DEPTH_DISAGREEMENT: f64 = 0.035;
/// Overlaps used to estimate two patches' relative depth scale must agree to
/// this share before the scale is removed; per-reference scale bias is a few
/// percent at most.
const MAX_RELATIVE_SCALE_SAMPLE: f64 = 0.1;
/// Anchored overlap samples needed before a relative depth scale is removed.
const MIN_SCALE_SAMPLES: usize = 5;
/// Most anchored overlap samples collected per patch pair, in deterministic
/// triangle order: two triangulations can overlap in quadratically many
/// pieces, and a median over this many samples is already stable.
const MAX_SCALE_SAMPLES: usize = 4096;

/// World-to-camera pose of a reference view: `x_cam = rotation * x + translation`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ReferenceCamera {
    pub rotation: Matrix3<f64>,
    pub translation: Vector3<f64>,
}

impl ReferenceCamera {
    /// Normalized image coordinates and depth; `None` behind the camera.
    fn project(&self, point: Vector3<f64>) -> Option<(Vector2<f64>, f64)> {
        let camera = self.rotation * point + self.translation;
        (camera.z > GEOMETRIC_EPSILON && camera.iter().all(|value| value.is_finite())).then(|| {
            (
                Vector2::new(camera.x / camera.z, camera.y / camera.z),
                camera.z,
            )
        })
    }

    /// The plane through `corners` in camera coordinates, as `(n, d)` with
    /// `n · x = d`.
    fn plane(&self, corners: &[Vector3<f64>; 3]) -> Option<(Vector3<f64>, f64)> {
        let [a, b, c] = corners.map(|corner| self.rotation * corner + self.translation);
        let normal = (b - a).cross(&(c - a));
        (normal.norm() > GEOMETRIC_EPSILON).then(|| (normal, normal.dot(&a)))
    }

    fn project_triangle(&self, corners: &[Vector3<f64>; 3]) -> Option<[(Vector2<f64>, f64); 3]> {
        let [a, b, c] = corners.map(|corner| self.project(corner));
        Some([a?, b?, c?])
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct MergeStats {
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
    /// `surface_merge_stitch.rs`). They also count as cross-reference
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
    /// owner (owned merges only; see `surface_merge_clip.rs`).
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
        format!(
            "Overlapping reference patches: {} fused seam pair(s) became shared vertices ({} shared vertices, {} cross-reference triangles) and {} kept separate vertices because their endpoints carry different evidence origins; {} duplicated overlap triangle(s) were dropped in favour of the patch already meshing that surface, {} of them seam triangles owned only in part, trimming {:.2}% of the accepted mesh area; {} seam stitch triangle(s) over existing vertices closed the gaps trimmed seams left, only where the removed triangles observed the surface at the owner's depth; and {} partially overlapping triangle(s) were retained to preserve supported geometry. {} linked patch pair(s) had too few anchored overlap samples to calibrate their relative depth scale and were compared uncalibrated. {} candidate lookup(s) hit the posting bound of {} owner triangles (at most {} processed by one lookup) and {} triangle(s) exhausted the clipping budget of {} fragments; both were retained unjudged. {} of {} camera-support group(s) carry triangles, forming {} connected patch component(s). {} partially owned overlap triangle(s) and {} trimmed seam triangle(s) whose unowned area no stitch covered (hybrid clips) were clipped against their owner at the same depth into {} remainder triangle(s), deriving {} vertex(es) on owner edges with source-triangle and barycentric lineage (derived geometry, not new observations) and splitting {} triangle(s) at them so no vertex lies inside another edge ({} of them pinched at a vertex recorded inside two of their edges); {} overlap triangle(s) could not be clipped verifiably and were kept whole, and {} hybrid clip(s) could not be verified and stayed removed. Only fusion-accepted pairs were merged; no observed vertex was created or moved, and gaps no patch observed stay open.",
            self.fused_pairs,
            self.shared_vertices,
            self.cross_reference_triangles,
            self.provenance_separated_pairs,
            self.removed_duplicate_triangles,
            self.trimmed_seam_triangles,
            self.trimmed_seam_area_share * 100.0,
            self.stitched_seam_triangles,
            self.remaining_overlap_triangles,
            self.uncalibrated_patch_pairs.len(),
            self.posting_bound_hits,
            MAX_POSTINGS_PER_QUERY,
            self.max_postings_per_query,
            self.clipping_budget_exhausted,
            MAX_UNCOVERED_PIECES,
            self.meshed_patches,
            support_groups,
            self.patch_components,
            self.clipped_overlap_triangles,
            self.hybrid_clipped_seam_triangles,
            self.clip_pieces,
            self.derived_vertices,
            self.conformed_triangles,
            self.pinched_conformed_triangles,
            self.unclipped_overlap_triangles,
            self.hybrid_clip_failures,
        )
    }
}

#[cfg(test)]
pub(super) fn merge_fused_patches(
    points: &[Point3],
    triangles: &mut Vec<MeshTriangle>,
    membership: &[Option<usize>],
    pairs: &[(usize, usize)],
    reference_cameras: &[Option<ReferenceCamera>],
    point_origins: &[Option<crate::EvidenceOrigin>],
) -> MergeStats {
    merge_fused_patches_with_control(
        points,
        triangles,
        membership,
        pairs,
        reference_cameras,
        point_origins,
        &mut crate::ReconstructionControl::new(&mut || false),
    )
}

#[cfg(any(test, not(target_arch = "wasm32")))]
pub(super) fn merge_fused_patches_with_control(
    points: &[Point3],
    triangles: &mut Vec<MeshTriangle>,
    membership: &[Option<usize>],
    pairs: &[(usize, usize)],
    reference_cameras: &[Option<ReferenceCamera>],
    point_origins: &[Option<crate::EvidenceOrigin>],
    control: &mut crate::ReconstructionControl<'_>,
) -> MergeStats {
    merge_impl(
        points,
        triangles,
        membership,
        pairs,
        reference_cameras,
        point_origins,
        control,
        false,
    )
    .0
}

/// The merge over owned buffers: [`merge_fused_patches_with_control`], then
/// retained overlap seams clipped against their owner with derived,
/// lineage-carrying vertices appended to `points` (in its existing capacity
/// where available). See `surface_merge_clip.rs`.
pub(crate) struct OwnedMerge {
    pub points: Vec<Point3>,
    pub triangles: Vec<MeshTriangle>,
    /// One record per appended point, in point order.
    pub derived_vertices: Vec<crate::DerivedVertexSource>,
    pub stats: MergeStats,
}

#[cfg(test)]
pub(super) fn merge_fused_patches_owned(
    points: Vec<Point3>,
    triangles: Vec<MeshTriangle>,
    membership: &[Option<usize>],
    pairs: &[(usize, usize)],
    reference_cameras: &[Option<ReferenceCamera>],
    point_origins: &[Option<crate::EvidenceOrigin>],
) -> Result<OwnedMerge, String> {
    merge_fused_patches_owned_with_control(
        points,
        triangles,
        membership,
        pairs,
        reference_cameras,
        point_origins,
        &mut crate::ReconstructionControl::new(&mut || false),
    )
}

/// [`OwnedMerge`] with cooperative cancellation: a canceled merge returns an
/// error and no partial geometry.
pub(crate) fn merge_fused_patches_owned_with_control(
    mut points: Vec<Point3>,
    mut triangles: Vec<MeshTriangle>,
    membership: &[Option<usize>],
    pairs: &[(usize, usize)],
    reference_cameras: &[Option<ReferenceCamera>],
    point_origins: &[Option<crate::EvidenceOrigin>],
    control: &mut crate::ReconstructionControl<'_>,
) -> Result<OwnedMerge, String> {
    control.check()?;
    let (stats, derived) = merge_impl(
        &points,
        &mut triangles,
        membership,
        pairs,
        reference_cameras,
        point_origins,
        control,
        true,
    );
    control.check()?;
    if stats.conformance_failures > 0 {
        return Err(format!(
            "surface merge could not split {} triangle(s) at clipped seam vertices; the merge is rejected rather than published with T-junctions",
            stats.conformance_failures
        ));
    }
    points.reserve(derived.len());
    let mut derived_vertices = Vec::with_capacity(derived.len());
    for entry in derived {
        debug_assert_eq!(entry.source.point_index, points.len());
        points.push(entry.point);
        derived_vertices.push(entry.source);
    }
    Ok(OwnedMerge {
        points,
        triangles,
        derived_vertices,
        stats,
    })
}

#[allow(clippy::too_many_arguments)]
fn merge_impl(
    points: &[Point3],
    triangles: &mut Vec<MeshTriangle>,
    membership: &[Option<usize>],
    pairs: &[(usize, usize)],
    reference_cameras: &[Option<ReferenceCamera>],
    point_origins: &[Option<crate::EvidenceOrigin>],
    control: &mut crate::ReconstructionControl<'_>,
    clip_overlaps: bool,
) -> (MergeStats, Vec<clip::DerivedPoint>) {
    let group_of = |vertex: usize| membership.get(vertex).copied().flatten();
    let valid = |triangle: &MeshTriangle| {
        [triangle.a, triangle.b, triangle.c]
            .iter()
            .all(|vertex| *vertex < points.len())
    };
    if points.len() != membership.len() || !triangles.iter().all(valid) {
        return Default::default();
    }

    // Components are built from ORIGINAL patch topology, before remapping any
    // accepted seam vertices. One accepted correspondence does not authorize
    // deleting an unrelated disconnected island from the same two cameras.
    let mut component_parent: Vec<usize> = (0..points.len()).collect();
    for triangle in triangles.iter() {
        if control.is_canceled() {
            return Default::default();
        }
        if group_of(triangle.a).is_none()
            || group_of(triangle.a) != group_of(triangle.b)
            || group_of(triangle.a) != group_of(triangle.c)
        {
            continue;
        }
        let representative = find(&mut component_parent, triangle.a);
        for vertex in [triangle.b, triangle.c] {
            let root = find(&mut component_parent, vertex);
            component_parent[root] = representative;
        }
    }
    let component_by_vertex: Vec<usize> = (0..points.len())
        .map(|vertex| find(&mut component_parent, vertex))
        .collect();
    let component_by_triangle: Vec<usize> = triangles
        .iter()
        .map(|triangle| component_by_vertex[triangle.a])
        .collect();

    // Each triangle belongs to the patch of its own vertices (patches are
    // triangulated independently, so all three agree).
    let patch_of: Vec<Option<usize>> = triangles.iter().map(|t| group_of(t.a)).collect();
    let mut triangle_counts: HashMap<usize, usize> = HashMap::new();
    for patch in patch_of.iter().flatten() {
        *triangle_counts.entry(*patch).or_default() += 1;
    }
    let mut order: Vec<usize> = triangle_counts.keys().copied().collect();
    order.sort_by(|a, b| triangle_counts[b].cmp(&triangle_counts[a]).then(a.cmp(b)));
    let rank: HashMap<usize, usize> = order
        .iter()
        .enumerate()
        .map(|(rank, patch)| (*patch, rank))
        .collect();
    let rank_of = |vertex: usize| {
        group_of(vertex)
            .and_then(|group| rank.get(&group).copied())
            .unwrap_or(usize::MAX)
    };

    // Shared vertices: the lower-priority side of each fused pair maps onto the
    // higher-priority side.
    // A pair whose endpoints carry different evidence origins (geometric
    // versus revalidated completion) still proves the patches meet there, but
    // its vertices stay separate: sharing one index would relabel the dropped
    // corner's provenance.
    let mut canonical: Vec<usize> = (0..points.len()).collect();
    let mut claimed = vec![false; points.len()];
    let mut accepted_pairs = Vec::new();
    let mut fused_pairs = 0;
    let mut provenance_separated_pairs = 0;
    for &(first, second) in pairs {
        if control.is_canceled() {
            return Default::default();
        }
        if first >= points.len()
            || second >= points.len()
            || group_of(first).is_none()
            || group_of(first) == group_of(second)
            || claimed[first]
            || claimed[second]
        {
            continue;
        }
        claimed[first] = true;
        claimed[second] = true;
        accepted_pairs.push((first, second));
        if point_origins.get(first) != point_origins.get(second) {
            provenance_separated_pairs += 1;
            continue;
        }
        let (keep, drop) = if (rank_of(first), first) <= (rank_of(second), second) {
            (first, second)
        } else {
            (second, first)
        };
        canonical[drop] = keep;
        fused_pairs += 1;
    }
    // Only ORIGINAL mesh components containing a fusion-accepted pair may
    // deduplicate each other. The same cameras can contain unrelated islands.
    let linked_components: BTreeSet<(usize, usize)> = accepted_pairs
        .iter()
        .filter_map(|&(a, b)| {
            let (Some(a_group), Some(b_group)) = (group_of(a), group_of(b)) else {
                return None;
            };
            if a_group == b_group {
                return None;
            }
            let (a, b) = (component_by_vertex[a], component_by_vertex[b]);
            Some((a.min(b), a.max(b)))
        })
        .collect();
    // Patches with at least one fusion-accepted pair: only these may own each
    // other's overlap in the image test.
    let linked_patches: BTreeSet<(usize, usize)> = accepted_pairs
        .iter()
        .filter_map(|&(a, b)| match (group_of(a), group_of(b)) {
            (Some(left), Some(right)) if left != right => Some((left.min(right), left.max(right))),
            _ => None,
        })
        .collect();
    // Re-indexed triangles keep their original corners (indexed by the triangle's
    // position before removal), so their reference support stays observable.
    let mut reindexed: Vec<(usize, [usize; 3])> = Vec::new();
    for (index, triangle) in triangles.iter_mut().enumerate() {
        if control.is_canceled() {
            return Default::default();
        }
        let original = [triangle.a, triangle.b, triangle.c];
        let mapped = original.map(|vertex| canonical[vertex]);
        // Never replace valid topology with a degenerate triangle.
        if mapped != original
            && mapped[0] != mapped[1]
            && mapped[1] != mapped[2]
            && mapped[0] != mapped[2]
        {
            [triangle.a, triangle.b, triangle.c] = mapped;
            reindexed.push((index, original));
        }
    }

    // Reject only faces whose ENTIRE projected area is supported by the union
    // of higher-priority patch triangles. A centroid test silently discards
    // valid corners and holes. Use a bounded triangle-AABB index (including
    // interiors of large triangles), and an exact planar polygon subtraction.
    let position = |vertex: usize| {
        let point = points[vertex];
        Vector3::new(f64::from(point.x), f64::from(point.y), f64::from(point.z))
    };
    let geometry: Vec<Option<TriangleGeometry>> = triangles
        .iter()
        .map(|triangle| TriangleGeometry::new([triangle.a, triangle.b, triangle.c].map(position)))
        .collect();
    let mut edges: Vec<f64> = geometry
        .iter()
        .flatten()
        .flat_map(|geometry| geometry.edges)
        .collect();
    edges.sort_by(f64::total_cmp);
    let Some(&median_edge) = edges.get(edges.len() / 2) else {
        return Default::default();
    };
    drop(edges);
    // Reference-scale drift can exceed half an edge, but only a confirmed
    // fused patch pair can use this bounded normal-distance allowance.
    let tolerance = median_edge * MAX_OVERLAP_DISTANCE_FRACTION;
    let cell = (median_edge * 2.0).max(GEOMETRIC_EPSILON);
    let mut keep = vec![true; triangles.len()];
    // Kept triangles of processed patches, one posting per triangle.
    let mut kept_grid = LevelGrid::<3>::new(cell);
    let mut all_kept = Vec::new();
    let mut removed_duplicate_triangles = 0;
    let mut remaining_overlap_triangles = 0;
    let mut clipping_budget_exhausted = 0;
    let mut tally = PostingTally::default();
    let mut uncalibrated_patch_pairs = Vec::new();
    // Triangles removed because one owner's image owned them, in removal order.
    let mut image_removals: Vec<ImageRemoval> = Vec::new();
    // Retained, partially owned triangles to clip (owned merges only).
    let mut clip_jobs: Vec<ClipJob> = Vec::new();
    let total_area: f64 = geometry.iter().flatten().map(TriangleGeometry::area).sum();
    // Kept triangles of each processed patch with a reference camera,
    // projected into that camera and indexed on a grid over its image.
    let mut footprints: Vec<Footprint> = Vec::new();
    // Scale anchors per patch pair: both sides of every accepted fusion pair
    // between exactly those two patches (after remapping, triangles may refer
    // to the kept side).
    let mut scale_anchors: HashMap<(usize, usize), BTreeSet<usize>> = HashMap::new();
    for &(a, b) in &accepted_pairs {
        if let (Some(left), Some(right)) = (group_of(a), group_of(b)) {
            scale_anchors
                .entry((left.min(right), left.max(right)))
                .or_default()
                .extend([a, b]);
        }
    }
    // Only original components joined by a fusion-accepted pair may own each
    // other, in the image as in the 3D test: one seam pair between two
    // patches does not authorize deleting an unrelated island.
    let mut cluster_parent: HashMap<usize, usize> = HashMap::new();
    fn cluster_root(parent: &mut HashMap<usize, usize>, node: usize) -> usize {
        let mut root = node;
        while let Some(&next) = parent.get(&root).filter(|&&next| next != root) {
            root = next;
        }
        parent.insert(node, root);
        root
    }
    for &(left, right) in &linked_components {
        let (left, right) = (
            cluster_root(&mut cluster_parent, left),
            cluster_root(&mut cluster_parent, right),
        );
        cluster_parent.insert(left, right);
    }
    let cluster_of: HashMap<usize, usize> = cluster_parent
        .keys()
        .copied()
        .collect::<Vec<_>>()
        .into_iter()
        .map(|node| (node, cluster_root(&mut cluster_parent, node)))
        .collect();
    let components_linked = |candidate: usize, component: usize| {
        let own = component_by_triangle[candidate];
        own != component
            && cluster_of
                .get(&own)
                .is_some_and(|cluster| cluster_of.get(&component) == Some(cluster))
    };

    for (patch_rank, patch) in order.iter().enumerate() {
        if control.is_canceled() {
            return Default::default();
        }
        let members: Vec<usize> = patch_of
            .iter()
            .enumerate()
            .filter_map(|(index, owner)| (*owner == Some(*patch)).then_some(index))
            .collect();
        if patch_rank > 0 {
            // Fusion-linked owners, each with this patch's depth scale relative
            // to it: the median over loosely agreeing overlaps of triangles at
            // fusion-accepted seam vertices, so the scale is anchored to the
            // surface fusion proved shared and not to whatever layer has the
            // most overlap. Too few anchored samples leave the scale at 1.
            let owners: Vec<(usize, &Footprint, f64)> = footprints
                .iter()
                .enumerate()
                .filter(|(_, footprint)| {
                    linked_patches
                        .contains(&(footprint.patch.min(*patch), footprint.patch.max(*patch)))
                })
                .map(|(slot, footprint)| {
                    let anchors = scale_anchors
                        .get(&(footprint.patch.min(*patch), footprint.patch.max(*patch)));
                    // Both sides of every sample touch an accepted seam pair
                    // of exactly these two patches, so an attached layer of
                    // either patch cannot set the scale.
                    let anchored = |vertices: &[usize; 3]| {
                        vertices
                            .iter()
                            .any(|vertex| anchors.is_some_and(|set| set.contains(vertex)))
                    };
                    let mut ratios: Vec<f64> = Vec::new();
                    for &index in &members {
                        if ratios.len() >= MAX_SCALE_SAMPLES {
                            break;
                        }
                        let triangle = &triangles[index];
                        let Some(candidate) = geometry[index].as_ref() else {
                            continue;
                        };
                        if anchored(&[triangle.a, triangle.b, triangle.c]) {
                            ratios.extend(footprint.depth_ratios_tallied(
                                &candidate.corners,
                                &|component| components_linked(index, component),
                                &anchored,
                                MAX_SCALE_SAMPLES - ratios.len(),
                                &mut tally,
                            ));
                        }
                    }
                    ratios.sort_by(f64::total_cmp);
                    let scale = if ratios.len() >= MIN_SCALE_SAMPLES {
                        ratios[ratios.len() / 2]
                    } else {
                        uncalibrated_patch_pairs.push((footprint.patch, *patch));
                        1.0
                    };
                    (slot, footprint, scale)
                })
                .collect();
            // A linked, already processed patch without a footprint (no
            // reference camera) can only be judged by the 3D test.
            let imageless_owner = order[..patch_rank].iter().any(|owner| {
                linked_patches.contains(&((*owner).min(*patch), (*owner).max(*patch)))
                    && !footprints.iter().any(|footprint| footprint.patch == *owner)
            });
            for &index in &members {
                if control.is_canceled() {
                    return Default::default();
                }
                let Some(candidate) = &geometry[index] else {
                    continue;
                };
                let linked = |component: usize| components_linked(index, component);
                // `None` from an owner means its image could not judge the
                // triangle at all (behind the camera, degenerate, or too large
                // for the bounded query); components it could not project are
                // left unjudged individually.
                let mut judged_patches = BTreeSet::new();
                let mut unjudged_triangles: HashMap<usize, Vec<usize>> = HashMap::new();
                // Each judged ownership with the owner's footprint and scale.
                let mut judged: Vec<(Ownership, usize, f64)> = Vec::new();
                let mut cut_off = false;
                for &(slot, footprint, scale) in &owners {
                    match footprint.ownership_tallied(
                        &candidate.corners,
                        scale,
                        &linked,
                        &mut tally,
                    ) {
                        Ok((ownership, unjudged)) => {
                            if unjudged.is_empty() {
                                judged_patches.insert(footprint.patch);
                            } else {
                                unjudged_triangles.insert(footprint.patch, unjudged);
                            }
                            judged.push((ownership, slot, scale));
                        }
                        // Fail closed: a lookup cut off at the posting bound
                        // could under-estimate ownership in this image and
                        // the 3D test would face the same dense overlap, so
                        // the candidate is kept unjudged.
                        Err(Unjudged::PostingBound) => {
                            cut_off = true;
                            break;
                        }
                        Err(Unjudged::Unprojectable | Unjudged::TooManyCells) => {}
                    }
                }
                if cut_off {
                    continue;
                }
                let (owned, owner_slot, owner_scale) = judged.iter().copied().fold(
                    (Ownership::default(), usize::MAX, 1.0),
                    |best, next| {
                        if next.0.image_share > best.0.image_share {
                            next
                        } else {
                            best
                        }
                    },
                );
                if owned.image_share >= MIN_IMAGE_OWNERSHIP_SHARE {
                    keep[index] = false;
                    removed_duplicate_triangles += 1;
                    image_removals.push(ImageRemoval {
                        triangle: index,
                        footprint: owner_slot,
                        scale: owner_scale,
                        unowned_area: (owned.image_share < 1.0 - OWNERSHIP_EPSILON)
                            .then(|| (candidate.area() - owned.surface_area).max(0.0)),
                    });
                    continue;
                }
                // A linked owner that judged this triangle in its image keeps
                // its depth rejection: the looser 3D test only considers
                // owners whose image could not judge (or that have none).
                if judged_patches.len() == owners.len() && !imageless_owner {
                    if owned.image_share > OWNERSHIP_EPSILON {
                        remaining_overlap_triangles += 1;
                        if clip_overlaps {
                            clip_jobs.push(ClipJob {
                                triangle: index,
                                footprint: owner_slot,
                                scale: owner_scale,
                            });
                        }
                    }
                    continue;
                }
                let mut nearby = BTreeSet::<usize>::new();
                let (low, high) = candidate.aabb(0.0);
                let mut budget = PostingBudget::per_query();
                let found = match kept_grid.query_bounded(
                    low,
                    high,
                    MAX_GRID_CELLS,
                    &mut budget,
                    &mut nearby,
                ) {
                    // The exact list of kept triangles counts against the
                    // same posting bound.
                    Err(QueryLimit::Cells) => budget.take_into(&all_kept, &mut nearby),
                    found => found,
                };
                tally.record(&budget, &found);
                if found.is_err() {
                    // Fail closed: cut off at the posting bound, keep it.
                    continue;
                }
                let candidates = nearby
                    .into_iter()
                    .filter(|&other| {
                        // The same (transitive) link the image test uses.
                        components_linked(index, component_by_triangle[other])
                            && match patch_of[other] {
                                Some(owner) if judged_patches.contains(&owner) => false,
                                Some(owner) => unjudged_triangles
                                    .get(&owner)
                                    .is_none_or(|unjudged| unjudged.contains(&other)),
                                None => true,
                            }
                    })
                    .filter_map(|other| geometry[other].as_ref());
                match candidate.coverage(candidates, tolerance) {
                    Coverage::Full => {
                        keep[index] = false;
                        removed_duplicate_triangles += 1;
                    }
                    // Kept, and reported apart from ordinary partial overlap:
                    // the bounded subtraction stopped before it could decide.
                    Coverage::BudgetExhausted { .. } => clipping_budget_exhausted += 1,
                    // In the absence of proven full coverage keep the original
                    // face: it may be the only evidence at a hole or boundary.
                    Coverage::Partial => remaining_overlap_triangles += 1,
                    Coverage::Uncovered if owned.image_share > OWNERSHIP_EPSILON => {
                        remaining_overlap_triangles += 1;
                    }
                    Coverage::Uncovered => {}
                }
            }
        }
        // Do not index this patch until it has been processed: triangles of a
        // single camera patch cannot erase each other.
        if let Some(camera) = reference_cameras.get(*patch).copied().flatten() {
            let kept: Vec<KeptTriangle> = members
                .iter()
                .filter(|&&index| keep[index])
                .filter_map(|&index| {
                    let triangle = &triangles[index];
                    geometry[index].as_ref().map(|surface| {
                        (
                            surface.corners,
                            component_by_triangle[index],
                            [triangle.a, triangle.b, triangle.c],
                            index,
                        )
                    })
                })
                .collect();
            if let Some(footprint) = Footprint::new(*patch, camera, &kept) {
                footprints.push(footprint);
            }
        }
        for &index in &members {
            if !keep[index] {
                continue;
            }
            let Some(surface) = &geometry[index] else {
                continue;
            };
            all_kept.push(index);
            let (low, high) = surface.aabb(tolerance);
            kept_grid.insert(index, low, high);
        }
    }
    // Close the gaps trimmed seams left, over existing vertices only.
    let stitches = stitch_trimmed_seams(
        &SeamInputs {
            vertices: points.len(),
            triangles,
            keep: &keep,
            geometry: &geometry,
            membership,
            patch_of: &patch_of,
            footprints: &footprints,
            removals: &image_removals,
            kept_grid: &kept_grid,
            all_kept: &all_kept,
            tolerance,
            cell,
        },
        &position,
        &|triangle, component| components_linked(triangle, component),
        &mut tally,
    );
    // Hybrid clip: a trimmed seam whose unowned area no accepted stitch
    // covers would leave that area as a gap, so it is clipped against its
    // owner instead of removed (owned merges only). One a stitch covers stays
    // removed: its remainder would overlap the stitch.
    let hybrid_jobs: Vec<(usize, ClipJob)> = if clip_overlaps {
        image_removals
            .iter()
            .zip(&stitches.covered)
            .enumerate()
            .filter(|(_, (removal, covered))| removal.unowned_area.is_some() && !**covered)
            .map(|(slot, (removal, _))| {
                (
                    slot,
                    ClipJob {
                        triangle: removal.triangle,
                        footprint: removal.footprint,
                        scale: removal.scale,
                    },
                )
            })
            .collect()
    } else {
        Vec::new()
    };
    // Clip the retained overlap seams, then the hybrid seams.
    let mut clip_state = ClipState::new(points.len());
    let mut clipped: Vec<(usize, clip::Pieces)> = Vec::new();
    let mut clip_failures = 0;
    let mut hybrid_clipped = vec![false; image_removals.len()];
    let mut hybrid_clip_failures = 0;
    if !clip_jobs.is_empty() || !hybrid_jobs.is_empty() {
        let source_corners = |mesh_index: usize| {
            reindexed
                .binary_search_by_key(&mesh_index, |(index, _)| *index)
                .map(|slot| reindexed[slot].1)
                .unwrap_or_else(|_| {
                    let t = &triangles[mesh_index];
                    [t.a, t.b, t.c]
                })
        };
        let corners = |index: usize| geometry[index].as_ref().map(|g| g.corners);
        let inputs = ClipInputs {
            points,
            triangles,
            corners: &corners,
            footprints: &footprints,
            point_origins,
            group_of: &group_of,
            source_corners: &source_corners,
            linked: &|triangle, component| components_linked(triangle, component),
        };
        for job in &clip_jobs {
            if control.is_canceled() {
                return Default::default();
            }
            match clip::clip_overlap(&inputs, &mut clip_state, job, &mut tally) {
                Ok(pieces) => clipped.push((job.triangle, pieces)),
                Err(_) => clip_failures += 1,
            }
        }
        // A hybrid clip that fails leaves the seam removed, as before.
        for (slot, job) in &hybrid_jobs {
            if control.is_canceled() {
                return Default::default();
            }
            match clip::clip_overlap(&inputs, &mut clip_state, job, &mut tally) {
                Ok(pieces) => {
                    clipped.push((job.triangle, pieces));
                    hybrid_clipped[*slot] = true;
                }
                Err(_) => hybrid_clip_failures += 1,
            }
        }
    }
    drop((clip_jobs, hybrid_jobs));
    let hybrid_clipped_seam_triangles = hybrid_clipped.iter().filter(|&&done| done).count();
    removed_duplicate_triangles -= hybrid_clipped_seam_triangles;
    let mut trimmed_seam_triangles = 0;
    let mut trimmed_seam_area = 0.0;
    for (removal, hybrid) in image_removals.iter().zip(&hybrid_clipped) {
        if let (Some(area), false) = (removal.unowned_area, hybrid) {
            trimmed_seam_triangles += 1;
            trimmed_seam_area += area;
        }
    }
    drop((footprints, kept_grid, all_kept, image_removals));
    for (index, _) in &clipped {
        keep[*index] = false;
    }
    let stitches = stitches.triangles;
    let stitched_seam_triangles = stitches.len();
    let group_count = membership
        .iter()
        .flatten()
        .max()
        .map_or(0, |group| group + 1);
    let mut retained_by_group = vec![0; group_count];
    for (index, owner) in patch_of.iter().enumerate() {
        if let (true, Some(group)) = (keep[index], owner) {
            retained_by_group[*group] += 1;
        }
    }
    for (index, pieces) in &clipped {
        if let Some(group) = patch_of[*index] {
            retained_by_group[group] += pieces.len();
        }
    }
    // A vertex is shared when retained triangles of at least two original
    // patches reference it.
    let mut vertex_owner: HashMap<usize, (Option<usize>, bool)> = HashMap::new();
    for (index, triangle) in triangles.iter().enumerate() {
        if !keep[index] {
            continue;
        }
        for vertex in [triangle.a, triangle.b, triangle.c] {
            let entry = vertex_owner
                .entry(vertex)
                .or_insert((patch_of[index], false));
            if entry.0 != patch_of[index] {
                entry.1 = true;
            }
        }
    }
    let shared_vertices = vertex_owner.values().filter(|(_, shared)| *shared).count();
    drop(vertex_owner);
    let original_confidence: HashMap<usize, f32> = clipped
        .iter()
        .map(|(index, _)| (*index, triangles[*index].confidence))
        .collect();
    let mut index = 0;
    triangles.retain(|_| {
        index += 1;
        keep[index - 1]
    });
    let mut retained_before = 0;
    let mut next_reindexed = reindexed.iter().peekable();
    let mut triangle_sources = Vec::new();
    for (original, kept) in keep.iter().enumerate() {
        if let Some((_, corners)) = next_reindexed.next_if(|(index, _)| *index == original) {
            if *kept {
                triangle_sources.push(crate::TriangleSourceCorners {
                    triangle: retained_before,
                    corners: *corners,
                });
            }
        }
        retained_before += usize::from(*kept);
    }
    drop(reindexed);
    // Stitches are new triangles over existing vertices, appended after every
    // retained one: they carry no source corners.
    triangles.extend(stitches);
    // Clipped remainders follow, also without source corners.
    let clipped_overlap_triangles = clipped.len() - hybrid_clipped_seam_triangles;
    let mut clip_pieces = 0;
    for (index, pieces) in clipped {
        let confidence = original_confidence[&index];
        clip_pieces += pieces.len();
        triangles.extend(pieces.into_iter().map(|[a, b, c]| MeshTriangle {
            a,
            b,
            c,
            confidence,
        }));
    }
    // Zipper: split every edge a clip placed a vertex inside.
    let mut conformed_triangles = 0;
    let mut conformance_failures = 0;
    let mut pinched_conformed_triangles = 0;
    if clip_state.has_records() {
        let derived_position = |vertex: usize| {
            if vertex < points.len() {
                position(vertex)
            } else {
                let p = clip_state.derived[vertex - points.len()].point;
                Vector3::new(f64::from(p.x), f64::from(p.y), f64::from(p.z))
            }
        };
        let Some(conformance) =
            clip::conform_edges(&clip_state, triangles, &derived_position, control)
        else {
            return Default::default();
        };
        conformance_failures = conformance.failures;
        conformed_triangles = conformance.split.len();
        pinched_conformed_triangles = conformance.pinched;
        let split: BTreeSet<usize> = conformance.split.into_iter().collect();
        triangle_sources.retain(|source| !split.contains(&source.triangle));
    }
    let derived_groups: Vec<Option<usize>> =
        clip_state.derived.iter().map(|entry| entry.group).collect();
    let group_of = |vertex: usize| {
        if vertex < points.len() {
            group_of(vertex)
        } else {
            derived_groups.get(vertex - points.len()).copied().flatten()
        }
    };

    // Topology after the merge.
    let mut patches: BTreeSet<usize> = BTreeSet::new();
    let mut cross_reference_triangles = 0;
    let mut links = Vec::new();
    for triangle in triangles.iter() {
        if control.is_canceled() {
            return Default::default();
        }
        let groups: Vec<Option<usize>> = [triangle.a, triangle.b, triangle.c]
            .iter()
            .map(|vertex| group_of(*vertex))
            .collect();
        patches.extend(groups.iter().flatten());
        if groups.iter().any(|group| *group != groups[0]) {
            cross_reference_triangles += 1;
            let present: Vec<usize> = groups.iter().flatten().copied().collect();
            for pair in present.windows(2) {
                links.push((pair[0], pair[1]));
            }
        }
    }
    let patch_list: Vec<usize> = patches.iter().copied().collect();
    let mut parent: Vec<usize> = (0..patch_list.len()).collect();
    let slot = |group: usize| patch_list.binary_search(&group).ok();
    for (left, right) in links {
        if let (Some(left), Some(right)) = (slot(left), slot(right)) {
            let (left, right) = (find(&mut parent, left), find(&mut parent, right));
            parent[left] = right;
        }
    }
    let patch_components = (0..patch_list.len())
        .filter(|index| find(&mut parent, *index) == *index)
        .count();

    let stats = MergeStats {
        clipped_overlap_triangles,
        clip_pieces,
        derived_vertices: clip_state.derived.len(),
        unclipped_overlap_triangles: clip_failures,
        hybrid_clipped_seam_triangles,
        hybrid_clip_failures,
        conformed_triangles,
        conformance_failures,
        pinched_conformed_triangles,
        fused_pairs,
        shared_vertices,
        cross_reference_triangles,
        removed_duplicate_triangles,
        remaining_overlap_triangles,
        provenance_separated_pairs,
        trimmed_seam_triangles,
        trimmed_seam_area_share: if total_area > 0.0 {
            trimmed_seam_area / total_area
        } else {
            0.0
        },
        stitched_seam_triangles,
        uncalibrated_patch_pairs,
        retained_by_group,
        patch_components,
        meshed_patches: patch_list.len(),
        max_postings_per_query: tally.max_postings,
        posting_bound_hits: tally.bound_hits,
        clipping_budget_exhausted,
        triangle_sources,
    };
    (stats, clip_state.derived)
}

/// Conservative peak bytes [`merge_fused_patches`] allocates for a mesh of
/// `vertices` points and `triangles` triangles, on top of its inputs. Both
/// spatial indexes hold one posting per triangle (see
/// [`MAX_ANCHOR_CELL_SPAN`]) and every hash map is charged one bucket per
/// entry, so the bound is linear in the mesh size. The seam-stitch pass runs
/// after the ownership loop has released its transient state (sorted edge
/// lengths, footprint inputs, per-query candidate sets and scale samples), so
/// the larger of the two is charged. Stitches are appended in place of
/// removed triangles (at most one per removal), so the triangle buffer never
/// grows beyond its input capacity.
pub(crate) fn working_set_bytes(vertices: usize, triangles: usize) -> usize {
    use std::mem::size_of;
    const fn hash_entry(payload: usize) -> usize {
        payload + 4 * size_of::<usize>() + 32
    }
    const fn btree_entry(payload: usize) -> usize {
        payload + 4 * size_of::<usize>() + 32
    }
    let per_vertex = 3 * size_of::<usize>() // component parent/by vertex, canonical
        + size_of::<bool>() // claimed
        + size_of::<Option<crate::EvidenceOrigin>>() // point origins
        + 2 * size_of::<(usize, usize)>() // accepted pairs (at most one per vertex)
        + hash_entry(size_of::<(usize, usize)>()) // scale anchors (BTree, charged as hash)
        + 2 * hash_entry(2 * size_of::<usize>()) // component clusters
        + hash_entry(size_of::<usize>() + size_of::<(Option<usize>, bool)>()); // shared stats
    let per_triangle = size_of::<usize>() // component by triangle
        + size_of::<Option<usize>>() // patch of
        + size_of::<bool>() // keep
        + size_of::<Option<TriangleGeometry>>()
        + 2 * size_of::<usize>() // all kept, patch members
        + size_of::<ImageRemoval>() // image removals, kept for the stitch pass
        + size_of::<(usize, ClipJob)>() + size_of::<bool>() // hybrid clip jobs and outcomes
        + size_of::<ProjectedTriangle>() + size_of::<usize>() + size_of::<[usize; 3]>() // footprint
        + 2 * size_of::<usize>() // image posting or exact-list entry, 3D likewise
        + hash_entry(size_of::<(i32, [i64; 2])>() + size_of::<Vec<usize>>()) // image bucket
        + hash_entry(size_of::<(i32, [i64; 3])>() + size_of::<Vec<usize>>()) // 3D bucket
        + hash_entry(2 * size_of::<usize>()) // per-patch triangle counts and ranks
        + size_of::<(usize, [usize; 3])>() // re-indexed corners
        + size_of::<crate::TriangleSourceCorners>(); // retained triangle sources
    let ownership_transients = triangles
        .saturating_mul(
            3 * size_of::<f64>() // sorted edge lengths
            + size_of::<KeptTriangle>() // footprint input
            // Per-query scratch: the candidate set of the widest query.
            + btree_entry(size_of::<usize>()),
        )
        // Scale samples of one patch pair at a time.
        .saturating_add(MAX_SCALE_SAMPLES * size_of::<f64>());
    vertices
        .saturating_mul(per_vertex)
        .saturating_add(triangles.saturating_mul(per_triangle))
        .saturating_add(ownership_transients.max(stitch::working_set_bytes(vertices, triangles)))
}

fn find(parent: &mut [usize], index: usize) -> usize {
    let mut root = index;
    while parent[root] != root {
        root = parent[root];
    }
    let mut node = index;
    while parent[node] != root {
        let next = parent[node];
        parent[node] = root;
        node = next;
    }
    root
}

struct TriangleGeometry {
    corners: [Vector3<f64>; 3],
    normal: Vector3<f64>,
    edges: [f64; 3],
}

impl TriangleGeometry {
    fn new(corners: [Vector3<f64>; 3]) -> Option<Self> {
        if corners
            .iter()
            .any(|corner| !corner.iter().all(|v| v.is_finite()))
        {
            return None;
        }
        let normal = (corners[1] - corners[0]).cross(&(corners[2] - corners[0]));
        let length = normal.norm();
        if !length.is_finite() || length <= GEOMETRIC_EPSILON {
            return None;
        }
        Some(Self {
            corners,
            normal: normal / length,
            edges: [
                (corners[1] - corners[0]).norm(),
                (corners[2] - corners[1]).norm(),
                (corners[0] - corners[2]).norm(),
            ],
        })
    }

    fn area(&self) -> f64 {
        (self.corners[1] - self.corners[0])
            .cross(&(self.corners[2] - self.corners[0]))
            .norm()
            * 0.5
    }

    fn aabb(&self, padding: f64) -> ([f64; 3], [f64; 3]) {
        let low = std::array::from_fn(|axis| {
            self.corners
                .iter()
                .map(|point| point[axis])
                .fold(f64::INFINITY, f64::min)
                - padding
        });
        let high = std::array::from_fn(|axis| {
            self.corners
                .iter()
                .map(|point| point[axis])
                .fold(f64::NEG_INFINITY, f64::max)
                + padding
        });
        (low, high)
    }

    /// Subtract supported higher-priority triangles from the candidate's area.
    /// Each subtraction is a planar polygon clipping operation, but the removed
    /// region must also agree in normal and depth at EVERY polygon corner.
    /// No output geometry is generated: partial coverage always keeps the face.
    /// `(covered, partially covered)`; tests only.
    #[cfg(test)]
    fn covered_by<'a>(
        &self,
        surfaces: impl Iterator<Item = &'a TriangleGeometry>,
        tolerance: f64,
    ) -> (bool, bool) {
        match self.coverage(surfaces, tolerance) {
            Coverage::Full => (true, true),
            Coverage::Partial => (false, true),
            Coverage::Uncovered => (false, false),
            Coverage::BudgetExhausted { partially_covered } => (false, partially_covered),
        }
    }

    /// [`Self::covered_by`], telling a subtraction stopped at
    /// `MAX_UNCOVERED_PIECES` fragments apart from an ordinary partial overlap.
    fn coverage<'a>(
        &self,
        surfaces: impl Iterator<Item = &'a TriangleGeometry>,
        tolerance: f64,
    ) -> Coverage {
        let origin = self.corners[0];
        let u = (self.corners[1] - origin).normalize();
        let v = self.normal.cross(&u);
        let project = |point: Vector3<f64>| {
            let relative = point - origin;
            Vector2::new(relative.dot(&u), relative.dot(&v))
        };
        let area_epsilon = self.edges.iter().copied().fold(1.0e-12, f64::max)
            * self.edges.iter().copied().fold(1.0e-12, f64::max)
            * 1.0e-10;
        let mut remaining = vec![self.corners.map(&project).to_vec()];
        let mut partially_covered = false;
        for surface in surfaces {
            if self.normal.dot(&surface.normal).abs() < MIN_NORMAL_ALIGNMENT {
                continue;
            }
            let projected = surface.corners.map(&project);
            let winding = cross2(projected[1] - projected[0], projected[2] - projected[0]);
            if winding.abs() <= area_epsilon {
                continue;
            }
            let orientation = winding.signum();
            let mut next = Vec::new();
            for polygon in remaining {
                let mut inside = polygon;
                let mut outside = Vec::new();
                for edge in 0..3 {
                    let (included, excluded) = split_polygon(
                        &inside,
                        projected[edge],
                        projected[(edge + 1) % 3],
                        orientation,
                    );
                    if polygon_area(&excluded) > area_epsilon {
                        outside.push(excluded);
                    }
                    inside = included;
                    if inside.is_empty() {
                        break;
                    }
                }
                if polygon_area(&inside) > area_epsilon {
                    // Project back onto the candidate's plane and compare
                    // signed distances to the kept surface. Endpoint checks
                    // bound the entire linear distance over this convex piece.
                    let supported = inside.iter().all(|p| {
                        let point = origin + u * p.x + v * p.y;
                        (point - surface.corners[0]).dot(&surface.normal).abs() <= tolerance
                    });
                    if supported {
                        partially_covered = true;
                    } else {
                        outside.push(inside);
                    }
                }
                next.extend(outside);
                if next.len() > MAX_UNCOVERED_PIECES {
                    return Coverage::BudgetExhausted { partially_covered };
                }
            }
            remaining = next;
            if remaining.is_empty() {
                return Coverage::Full;
            }
        }
        if partially_covered {
            Coverage::Partial
        } else {
            Coverage::Uncovered
        }
    }
}

/// How much of a candidate the kept surfaces cover in the 3D test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Coverage {
    Full,
    Partial,
    Uncovered,
    /// The subtraction needed more than `MAX_UNCOVERED_PIECES` fragments and
    /// stopped before it could decide.
    BudgetExhausted {
        partially_covered: bool,
    },
}

const OWNERSHIP_EPSILON: f64 = 1.0e-9;
/// Most image grid cells one projected candidate's query may visit on one
/// grid level before the image cannot judge it (the 3D path still does).
const MAX_IMAGE_GRID_CELLS: usize = 4096;
/// Indexed triangles span at most this many cells beyond their anchor cell
/// on every axis of their [`LevelGrid`] level, so both grids hold one
/// posting per triangle.
const MAX_ANCHOR_CELL_SPAN: i64 = 3;

/// A kept triangle handed to a [`Footprint`]: world corners, original mesh
/// component, (remapped) vertex indices and its index in the mesh.
type KeptTriangle = ([Vector3<f64>; 3], usize, [usize; 3], usize);

/// The kept triangles of one reference patch in its own reference image.
/// Grid triangles of one patch tile its footprint without overlap, so owned
/// areas of different kept triangles add up.
struct Footprint {
    /// Support group of the patch.
    patch: usize,
    camera: ReferenceCamera,
    triangles: Vec<[(Vector2<f64>, f64); 3]>,
    /// Original mesh component of each kept triangle.
    components: Vec<usize>,
    /// Vertex indices of each kept triangle.
    vertices: Vec<[usize; 3]>,
    /// Index of each kept triangle in the merge input.
    mesh_indices: Vec<usize>,
    /// One posting per kept triangle.
    grid: LevelGrid<2>,
    /// Kept triangles that could not be projected (behind the camera or
    /// degenerate in the image), as (original component, mesh index). The
    /// image cannot rule out that they own a linked candidate.
    omitted: Vec<(usize, usize)>,
}

impl Footprint {
    fn new(patch: usize, camera: ReferenceCamera, kept: &[KeptTriangle]) -> Option<Self> {
        let mut triangles: Vec<ProjectedTriangle> = Vec::new();
        let mut components = Vec::new();
        let mut vertices = Vec::new();
        let mut mesh_indices = Vec::new();
        let mut omitted = Vec::new();
        for (corners, component, indices, mesh_index) in kept {
            match camera.project_triangle(corners) {
                Some(projected)
                    if image_area(&projected) > GEOMETRIC_EPSILON * GEOMETRIC_EPSILON =>
                {
                    triangles.push(projected);
                    components.push(*component);
                    vertices.push(*indices);
                    mesh_indices.push(*mesh_index);
                }
                _ => omitted.push((*component, *mesh_index)),
            }
        }
        let mut edges: Vec<f64> = triangles
            .iter()
            .flat_map(|t| (0..3).map(move |i| (t[(i + 1) % 3].0 - t[i].0).norm()))
            .collect();
        edges.sort_by(f64::total_cmp);
        let cell = (edges.get(edges.len() / 2)? * 2.0).max(GEOMETRIC_EPSILON);
        let mut grid = LevelGrid::<2>::new(cell);
        for (index, triangle) in triangles.iter().enumerate() {
            let (low, high) = image_aabb(triangle);
            grid.insert(index, low, high);
        }
        Some(Self {
            patch,
            camera,
            triangles,
            components,
            vertices,
            mesh_indices,
            grid,
            omitted,
        })
    }

    /// Every overlap of the candidate's projection with a kept triangle: the
    /// overlap polygon (normalized image coordinates) and that kept triangle.
    fn overlaps(
        &self,
        corners: &[Vector3<f64>; 3],
        linked: &dyn Fn(usize) -> bool,
        tally: &mut PostingTally,
    ) -> Result<(ProjectedTriangle, Vec<Overlap>), Unjudged> {
        let candidate = self
            .project_candidate(corners)
            .ok_or(Unjudged::Unprojectable)?;
        let mut overlaps = Vec::new();
        self.visit_overlaps(
            &candidate,
            &|index| linked(self.components[index]),
            &mut |polygon, index| {
                overlaps.push((polygon, index));
                true
            },
            tally,
        )?;
        Ok((candidate, overlaps))
    }

    fn project_candidate(&self, corners: &[Vector3<f64>; 3]) -> Option<ProjectedTriangle> {
        let candidate = self.camera.project_triangle(corners)?;
        (image_area(&candidate) > GEOMETRIC_EPSILON * GEOMETRIC_EPSILON).then_some(candidate)
    }

    /// Clip the candidate against every nearby kept triangle accepted by
    /// `include`, handing each non-empty overlap to `visit` until it returns
    /// `false`. Fails when the candidate is too large for the bounded query
    /// or needs more than [`MAX_POSTINGS_PER_QUERY`] postings; then nothing is
    /// visited.
    fn visit_overlaps(
        &self,
        candidate: &ProjectedTriangle,
        include: &dyn Fn(usize) -> bool,
        visit: &mut dyn FnMut(Vec<Vector2<f64>>, usize) -> bool,
        tally: &mut PostingTally,
    ) -> Result<(), QueryLimit> {
        let mut nearby = BTreeSet::new();
        let (low, high) = image_aabb(candidate);
        let mut budget = PostingBudget::per_query();
        let found =
            self.grid
                .query_bounded(low, high, MAX_IMAGE_GRID_CELLS, &mut budget, &mut nearby);
        tally.record(&budget, &found);
        found?;
        let polygon: Vec<Vector2<f64>> = candidate.iter().map(|corner| corner.0).collect();
        for index in nearby {
            if !include(index) {
                continue;
            }
            let kept = &self.triangles[index];
            let winding = cross2(kept[1].0 - kept[0].0, kept[2].0 - kept[0].0);
            let mut inside = polygon.clone();
            for edge in 0..3 {
                inside = split_polygon(
                    &inside,
                    kept[edge].0,
                    kept[(edge + 1) % 3].0,
                    winding.signum(),
                )
                .0;
                if inside.is_empty() {
                    break;
                }
            }
            if polygon_area(&inside) > 0.0 && !visit(inside, index) {
                break;
            }
        }
        Ok(())
    }

    /// Candidate-to-owner depth ratios at the centroids of overlaps with kept
    /// triangles whose vertices satisfy `anchored`, that agree within
    /// `MAX_RELATIVE_SCALE_SAMPLE`; at most `limit`, and no overlap beyond the
    /// last one needed is clipped.
    #[cfg(test)]
    fn depth_ratios(
        &self,
        corners: &[Vector3<f64>; 3],
        linked: &dyn Fn(usize) -> bool,
        anchored: &dyn Fn(&[usize; 3]) -> bool,
        limit: usize,
    ) -> Vec<f64> {
        self.depth_ratios_tallied(
            corners,
            linked,
            anchored,
            limit,
            &mut PostingTally::default(),
        )
    }

    /// [`Self::depth_ratios`], recording the lookup's postings in `tally`; a
    /// lookup cut off at the posting bound contributes no samples.
    fn depth_ratios_tallied(
        &self,
        corners: &[Vector3<f64>; 3],
        linked: &dyn Fn(usize) -> bool,
        anchored: &dyn Fn(&[usize; 3]) -> bool,
        limit: usize,
        tally: &mut PostingTally,
    ) -> Vec<f64> {
        let mut ratios = Vec::new();
        let Some(candidate) = self.project_candidate(corners) else {
            return ratios;
        };
        if limit == 0 {
            return ratios;
        }
        let _ = self.visit_overlaps(
            &candidate,
            &|index| linked(self.components[index]) && anchored(&self.vertices[index]),
            &mut |polygon, index| {
                let kept = &self.triangles[index];
                let centroid = polygon.iter().sum::<Vector2<f64>>() / polygon.len() as f64;
                if let (Some(owner), Some(own)) = (
                    inverse_depth(kept, centroid),
                    inverse_depth(&candidate, centroid),
                ) {
                    let ratio = owner / own;
                    if (ratio - 1.0).abs() <= MAX_RELATIVE_SCALE_SAMPLE {
                        ratios.push(ratio);
                    }
                }
                ratios.len() < limit
            },
            tally,
        );
        ratios
    }

    /// The share of the candidate's projected area lying on kept triangles at
    /// the same depth once the candidate's relative depth `scale` is removed,
    /// and the surface area of those owned parts on the candidate's plane;
    /// with the mesh indices of linked owner triangles this image could not
    /// judge (unprojectable), when the share is below the removal threshold.
    #[cfg(test)]
    fn ownership(
        &self,
        corners: &[Vector3<f64>; 3],
        scale: f64,
        linked: &dyn Fn(usize) -> bool,
    ) -> Option<(Ownership, Vec<usize>)> {
        self.ownership_tallied(corners, scale, linked, &mut PostingTally::default())
            .ok()
    }

    /// [`Self::ownership`], recording the lookup's postings in `tally`, and
    /// saying why the image could not judge the candidate.
    fn ownership_tallied(
        &self,
        corners: &[Vector3<f64>; 3],
        scale: f64,
        linked: &dyn Fn(usize) -> bool,
        tally: &mut PostingTally,
    ) -> Result<(Ownership, Vec<usize>), Unjudged> {
        let (candidate, overlaps) = self.overlaps(corners, linked, tally)?;
        let total = image_area(&candidate);
        let plane = self.camera.plane(corners);
        let (mut image, mut surface) = (0.0, 0.0);
        for (polygon, index) in &overlaps {
            let kept = &self.triangles[*index];
            // Inverse depth is affine in normalized image coordinates, so
            // checking every corner of the convex overlap bounds the
            // disagreement inside it.
            let agrees = polygon.iter().all(|point| {
                match (
                    inverse_depth(&candidate, *point),
                    inverse_depth(kept, *point),
                ) {
                    (Some(candidate), Some(kept)) => {
                        let (candidate, kept) = (1.0 / candidate, scale / kept);
                        (candidate - kept).abs() <= MAX_RELATIVE_DEPTH_DISAGREEMENT * kept
                    }
                    _ => false,
                }
            });
            if agrees {
                image += polygon_area(polygon);
                surface += plane.map_or(0.0, |plane| back_projected_area(polygon, plane));
            }
        }
        let image_share = (image / total).min(1.0);
        // Below the removal threshold, an unprojectable linked component
        // could still cover the rest: the image cannot judge it, so the 3D
        // test must (for those components only).
        let unjudged = if image_share < MIN_IMAGE_OWNERSHIP_SHARE {
            self.omitted
                .iter()
                .filter(|(component, _)| linked(*component))
                .map(|&(_, mesh_index)| mesh_index)
                .collect()
        } else {
            Vec::new()
        };
        Ok((
            Ownership {
                image_share,
                surface_area: surface,
            },
            unjudged,
        ))
    }
}

/// Why an owner's image could not judge a candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unjudged {
    /// Behind the camera or degenerate in the image.
    Unprojectable,
    /// Too large for the bounded cell query.
    TooManyCells,
    /// Overlaps more than [`MAX_POSTINGS_PER_QUERY`] postings.
    PostingBound,
}

impl From<QueryLimit> for Unjudged {
    fn from(limit: QueryLimit) -> Self {
        match limit {
            QueryLimit::Cells => Self::TooManyCells,
            QueryLimit::Postings => Self::PostingBound,
        }
    }
}

/// A triangle in normalized image coordinates, with each corner's depth.
type ProjectedTriangle = [(Vector2<f64>, f64); 3];
/// An overlap polygon (normalized image coordinates) and the index of the kept
/// triangle it lies on.
type Overlap = (Vec<Vector2<f64>>, usize);

/// How much of a candidate triangle one reference owns.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Ownership {
    /// Share of the candidate's projected area.
    image_share: f64,
    /// Owned area on the candidate's plane, in world units.
    surface_area: f64,
}

/// Area of an image polygon lifted onto a camera-space plane `n · x = d`.
fn back_projected_area(polygon: &[Vector2<f64>], (normal, offset): (Vector3<f64>, f64)) -> f64 {
    let lifted: Option<Vec<Vector3<f64>>> = polygon
        .iter()
        .map(|point| {
            let ray = Vector3::new(point.x, point.y, 1.0);
            let along = normal.dot(&ray);
            (along.abs() > GEOMETRIC_EPSILON).then(|| ray * (offset / along))
        })
        .collect();
    let Some(lifted) = lifted else {
        return 0.0;
    };
    (0..lifted.len())
        .map(|index| lifted[index].cross(&lifted[(index + 1) % lifted.len()]))
        .sum::<Vector3<f64>>()
        .norm()
        * 0.5
}

fn image_area(triangle: &[(Vector2<f64>, f64); 3]) -> f64 {
    cross2(triangle[1].0 - triangle[0].0, triangle[2].0 - triangle[0].0).abs() * 0.5
}

/// Inverse depth of the triangle's plane through `point` (barycentric
/// interpolation, valid also slightly outside the triangle).
fn inverse_depth(triangle: &[(Vector2<f64>, f64); 3], point: Vector2<f64>) -> Option<f64> {
    let [(a, za), (b, zb), (c, zc)] = *triangle;
    let determinant = cross2(b - a, c - a);
    if determinant.abs() <= GEOMETRIC_EPSILON * GEOMETRIC_EPSILON {
        return None;
    }
    let wb = cross2(point - a, c - a) / determinant;
    let wc = cross2(b - a, point - a) / determinant;
    let inverse = (1.0 - wb - wc) / za + wb / zb + wc / zc;
    (inverse.is_finite() && inverse > 0.0).then_some(inverse)
}

fn image_aabb(triangle: &ProjectedTriangle) -> ([f64; 2], [f64; 2]) {
    let mut low = [f64::INFINITY; 2];
    let mut high = [f64::NEG_INFINITY; 2];
    for (corner, _) in triangle {
        for axis in 0..2 {
            low[axis] = low[axis].min(corner[axis]);
            high[axis] = high[axis].max(corner[axis]);
        }
    }
    (low, high)
}

/// Most levels of a [`LevelGrid`]; level `l` has cells `2^l` times the base.
const MAX_GRID_LEVELS: i32 = 48;

/// A multi-level uniform grid holding exactly one posting per item: an item
/// is stored at the finest level where its AABB spans at most
/// [`MAX_ANCHOR_CELL_SPAN`] cells beyond its anchor (lowest) cell on every
/// axis. A query visits, per used level, the cells its own AABB covers
/// widened downwards by that span, so large items cost no global scan.
struct LevelGrid<const D: usize> {
    cell: f64,
    cells: HashMap<(i32, [i64; D]), Vec<usize>>,
    /// One past the coarsest level in use.
    levels: i32,
    /// Items whose bounds are not finite; every query returns them.
    unindexed: Vec<usize>,
}

impl<const D: usize> LevelGrid<D> {
    fn new(cell: f64) -> Self {
        Self {
            cell,
            cells: HashMap::new(),
            levels: 0,
            unindexed: Vec::new(),
        }
    }

    fn range(&self, low: [f64; D], high: [f64; D], level: i32) -> Option<[(i64, i64); D]> {
        let size = self.cell * 2.0_f64.powi(level);
        let mut range = [(0, 0); D];
        for axis in 0..D {
            let (first, last) = ((low[axis] / size).floor(), (high[axis] / size).floor());
            if !first.is_finite() || !last.is_finite() || first > last {
                return None;
            }
            range[axis] = (first as i64, last as i64);
        }
        Some(range)
    }

    fn insert(&mut self, item: usize, low: [f64; D], high: [f64; D]) {
        for level in 0..MAX_GRID_LEVELS {
            let Some(range) = self.range(low, high, level) else {
                break;
            };
            if range
                .iter()
                .all(|&(first, last)| last.saturating_sub(first) <= MAX_ANCHOR_CELL_SPAN)
            {
                self.cells
                    .entry((level, range.map(|(first, _)| first)))
                    .or_default()
                    .push(item);
                self.levels = self.levels.max(level + 1);
                return;
            }
        }
        self.unindexed.push(item);
    }

    /// Add every item whose cells may overlap the box to `out`; `false` when
    /// one level would need more than `max_cells` cells (the caller then
    /// needs its exact fallback). Unbounded postings: tests only.
    #[cfg(test)]
    fn query(
        &self,
        low: [f64; D],
        high: [f64; D],
        max_cells: usize,
        out: &mut BTreeSet<usize>,
    ) -> bool {
        let mut budget = PostingBudget::new(usize::MAX);
        self.query_bounded(low, high, max_cells, &mut budget, out)
            .is_ok()
    }

    /// Add every item whose cells may overlap the box to `out`, taking each
    /// posting from `budget`. Fails with [`QueryLimit::Cells`] before any
    /// posting is taken when one level would need more than `max_cells`
    /// cells (the caller then needs its exact fallback), and with
    /// [`QueryLimit::Postings`] once the budget is spent: the bucket that
    /// does not fit is taken only up to the budget, never copied whole.
    fn query_bounded(
        &self,
        low: [f64; D],
        high: [f64; D],
        max_cells: usize,
        budget: &mut PostingBudget,
        out: &mut BTreeSet<usize>,
    ) -> Result<(), QueryLimit> {
        let mut ranges = Vec::with_capacity(usize::try_from(self.levels).unwrap_or(0));
        for level in 0..self.levels {
            let range = self.range(low, high, level).ok_or(QueryLimit::Cells)?;
            let range =
                range.map(|(first, last)| (first.saturating_sub(MAX_ANCHOR_CELL_SPAN), last));
            let mut count = 1_usize;
            for &(first, last) in &range {
                let span = last
                    .checked_sub(first)
                    .and_then(|span| usize::try_from(span).ok())
                    .and_then(|span| span.checked_add(1))
                    .ok_or(QueryLimit::Cells)?;
                count = count.saturating_mul(span);
            }
            if count > max_cells {
                return Err(QueryLimit::Cells);
            }
            ranges.push((level, range));
        }
        budget.take_into(&self.unindexed, out)?;
        for (level, range) in ranges {
            let mut key = range.map(|(first, _)| first);
            loop {
                if let Some(items) = self.cells.get(&(level, key)) {
                    budget.take_into(items, out)?;
                }
                // Odometer over the D axes.
                let mut axis = 0;
                loop {
                    if axis == D {
                        break;
                    }
                    if key[axis] < range[axis].1 {
                        key[axis] += 1;
                        break;
                    }
                    key[axis] = range[axis].0;
                    axis += 1;
                }
                if axis == D {
                    break;
                }
            }
        }
        Ok(())
    }
}

/// Why a bounded lookup stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueryLimit {
    /// Too many grid cells on one level; no posting was taken.
    Cells,
    /// More postings than the lookup's budget.
    Postings,
}

/// Postings one candidate lookup may still process.
struct PostingBudget {
    limit: usize,
    used: usize,
}

impl PostingBudget {
    fn new(limit: usize) -> Self {
        Self { limit, used: 0 }
    }

    fn per_query() -> Self {
        Self::new(MAX_POSTINGS_PER_QUERY)
    }

    /// Add `items` to `out`, or only the prefix the budget still allows and
    /// fail with [`QueryLimit::Postings`].
    fn take_into(&mut self, items: &[usize], out: &mut BTreeSet<usize>) -> Result<(), QueryLimit> {
        let room = self.limit - self.used;
        if items.len() <= room {
            self.used += items.len();
            out.extend(items);
            Ok(())
        } else {
            self.used = self.limit;
            out.extend(&items[..room]);
            Err(QueryLimit::Postings)
        }
    }
}

/// Posting work of all lookups of one merge.
#[derive(Default)]
struct PostingTally {
    max_postings: usize,
    bound_hits: usize,
}

impl PostingTally {
    fn record<T>(&mut self, budget: &PostingBudget, result: &Result<T, QueryLimit>) {
        self.max_postings = self.max_postings.max(budget.used);
        if matches!(result, Err(QueryLimit::Postings)) {
            self.bound_hits += 1;
        }
    }
}

fn cross2(a: Vector2<f64>, b: Vector2<f64>) -> f64 {
    a.x * b.y - a.y * b.x
}

fn polygon_area(points: &[Vector2<f64>]) -> f64 {
    if points.len() < 3 {
        return 0.0;
    }
    (0..points.len())
        .map(|index| cross2(points[index], points[(index + 1) % points.len()]))
        .sum::<f64>()
        .abs()
        * 0.5
}

fn split_polygon(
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

#[cfg(test)]
#[path = "surface_merge_tests.rs"]
mod tests;
