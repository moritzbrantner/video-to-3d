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
//!   of fusion-linked components (`surface_merge/stitch.rs`). A stitch must
//!   lie, in the owner camera's image, on the removed seam triangles at their
//!   depth (after removing the pair's relative depth scale), overlap no
//!   retained triangle or other stitch, and keep the orientation of the
//!   triangle across its boundary edge. A gap no removed triangle observed is
//!   never bridged, and a seam whose lower side still overlaps the owner (an
//!   overlap seam, not a gap) stays disconnected.
//! - **Hybrid clip (#213).** In an owned merge, a trimmed seam triangle that
//!   no accepted stitch covers any part of is clipped against its owner
//!   instead of removed (`surface_merge/clip.rs`), so its unowned remainder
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
use coverage::{Coverage, TriangleGeometry};
use image_ownership::{
    Footprint, KeptTriangle, Ownership, ProjectedTriangle, Unjudged, MIN_IMAGE_OWNERSHIP_SHARE,
    OWNERSHIP_EPSILON,
};
use level_grid::{LevelGrid, PostingBudget, PostingTally, QueryLimit};
use nalgebra::Vector3;
use std::collections::{BTreeSet, HashMap};
use stitch::{stitch_trimmed_seams, ImageRemoval, SeamInputs};

mod clip;
mod coverage;
mod image_ownership;
mod level_grid;
mod polygon;
mod stats;
mod stitch;

pub(crate) use image_ownership::ReferenceCamera;
pub(crate) use stats::MergeStats;

const GEOMETRIC_EPSILON: f64 = 1.0e-9;
/// Largest distance along the kept triangle's normal, as a fraction of the
/// median accepted edge length, at which a triangle counts as the same surface.
const MAX_OVERLAP_DISTANCE_FRACTION: f64 = 0.9;
/// Most 3D grid cells one candidate's query may visit on one grid level
/// before it checks the exact list of kept triangles instead.
const MAX_GRID_CELLS: usize = 1728;
/// Anchored overlap samples needed before a relative depth scale is removed.
const MIN_SCALE_SAMPLES: usize = 5;
/// Most anchored overlap samples collected per patch pair, in deterministic
/// triangle order: two triangulations can overlap in quadratically many
/// pieces, and a median over this many samples is already stable.
const MAX_SCALE_SAMPLES: usize = 4096;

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
/// where available). See `surface_merge/clip.rs`.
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

#[cfg(test)]
mod tests;
