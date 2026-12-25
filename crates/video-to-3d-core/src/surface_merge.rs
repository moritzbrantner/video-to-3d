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
use coverage::TriangleGeometry;
use duplicates::{Duplicates, OverlappingMesh};
use image_ownership::{KeptTriangle, ProjectedTriangle};
use level_grid::PostingTally;
use nalgebra::Vector3;
use patches::{PatchConnectivity, PatchLinks, PatchTopology, SharedVertices};
use std::collections::{BTreeSet, HashMap};
use stitch::{stitch_trimmed_seams, ImageRemoval, SeamInputs};

mod clip;
mod coverage;
mod duplicates;
mod image_ownership;
mod level_grid;
mod patches;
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
    .unwrap_or_default()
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
    )
    .unwrap_or_default();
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

/// The merge itself, over triangles it edits in place and points it only reads;
/// `clip_overlaps` also clips seams, whose derived vertices the caller appends.
/// `None` when canceled, or when there is nothing to merge; the triangles are
/// then unspecified.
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
) -> Option<(MergeStats, Vec<clip::DerivedPoint>)> {
    let valid = |triangle: &MeshTriangle| {
        [triangle.a, triangle.b, triangle.c]
            .iter()
            .all(|vertex| *vertex < points.len())
    };
    if points.len() != membership.len() || !triangles.iter().all(valid) {
        return None;
    }
    let topology = PatchTopology::new(triangles, membership, control)?;
    let shared = SharedVertices::accept(pairs, &topology, point_origins, control)?;
    let links = PatchLinks::new(&topology, &shared);
    let reindexed = shared.reindex(triangles, control)?;

    let position = |vertex: usize| world(points[vertex]);
    let geometry: Vec<Option<TriangleGeometry>> = triangles
        .iter()
        .map(|triangle| TriangleGeometry::new([triangle.a, triangle.b, triangle.c].map(position)))
        .collect();
    let median_edge = median_edge(&geometry)?;
    let total_area: f64 = geometry.iter().flatten().map(TriangleGeometry::area).sum();
    let mesh = OverlappingMesh {
        triangles,
        geometry: &geometry,
        topology: &topology,
        links: &links,
        reference_cameras,
        // Reference-scale drift can exceed half an edge, but only a confirmed
        // fused patch pair can use this bounded normal-distance allowance.
        tolerance: median_edge * MAX_OVERLAP_DISTANCE_FRACTION,
        cell: (median_edge * 2.0).max(GEOMETRIC_EPSILON),
    };
    let mut tally = PostingTally::default();
    let mut duplicates = Duplicates::find(&mesh, &mut tally, control)?;
    // Close the gaps trimmed seams left, over existing vertices only.
    let stitches = stitch_trimmed_seams(
        &SeamInputs {
            vertices: points.len(),
            triangles: mesh.triangles,
            keep: &duplicates.keep,
            geometry: &geometry,
            membership,
            patch_of: &topology.patch_of,
            footprints: &duplicates.footprints,
            removals: &duplicates.image_removals,
            kept_grid: &duplicates.kept_grid,
            all_kept: &duplicates.all_kept,
            tolerance: mesh.tolerance,
            cell: mesh.cell,
        },
        &position,
        &|triangle, component| mesh.linked(triangle, component),
        &mut tally,
    );
    let clips = if clip_overlaps {
        SeamClips::of(
            &mesh,
            &duplicates,
            &stitches.covered,
            points,
            point_origins,
            &reindexed,
            &mut tally,
            control,
        )?
    } else {
        SeamClips::none(points.len(), &duplicates)
    };
    let hybrid_clipped = clips.hybrid_clipped.iter().filter(|&&done| done).count();
    let mut trimmed_seam_triangles = 0;
    let mut trimmed_seam_area = 0.0;
    for (removal, hybrid) in duplicates.image_removals.iter().zip(&clips.hybrid_clipped) {
        if let (Some(area), false) = (removal.unowned_area, hybrid) {
            trimmed_seam_triangles += 1;
            trimmed_seam_area += area;
        }
    }
    let mut stats = MergeStats {
        clipped_overlap_triangles: clips.clipped.len() - hybrid_clipped,
        unclipped_overlap_triangles: clips.failures,
        hybrid_clipped_seam_triangles: hybrid_clipped,
        hybrid_clip_failures: clips.hybrid_failures,
        clip_pieces: clips.clipped.iter().map(|(_, pieces)| pieces.len()).sum(),
        derived_vertices: clips.state.derived.len(),
        fused_pairs: shared.fused_pairs,
        provenance_separated_pairs: shared.provenance_separated_pairs,
        removed_duplicate_triangles: duplicates.removed - hybrid_clipped,
        remaining_overlap_triangles: duplicates.remaining_overlaps,
        clipping_budget_exhausted: duplicates.clipping_budget_exhausted,
        uncalibrated_patch_pairs: std::mem::take(&mut duplicates.uncalibrated_patch_pairs),
        trimmed_seam_triangles,
        trimmed_seam_area_share: if total_area > 0.0 {
            trimmed_seam_area / total_area
        } else {
            0.0
        },
        stitched_seam_triangles: stitches.triangles.len(),
        max_postings_per_query: tally.max_postings,
        posting_bound_hits: tally.bound_hits,
        ..MergeStats::default()
    };
    // Only the kept flags outlive this point: release the spatial indexes.
    let mut keep = duplicates.keep;
    drop((
        duplicates.footprints,
        duplicates.kept_grid,
        duplicates.all_kept,
        duplicates.image_removals,
        duplicates.partly_owned,
    ));
    for (index, _) in &clips.clipped {
        keep[*index] = false;
    }
    stats.retained_by_group = retained_by_group(&topology, &keep, &clips.clipped);
    stats.shared_vertices = shared_vertices(triangles, &topology, &keep);
    let original_confidence: Vec<f32> = clips
        .clipped
        .iter()
        .map(|(index, _)| triangles[*index].confidence)
        .collect();
    let mut index = 0;
    triangles.retain(|_| {
        index += 1;
        keep[index - 1]
    });
    stats.triangle_sources = retained_sources(&keep, reindexed);
    // Stitches are new triangles over existing vertices, appended after every
    // retained one; clipped remainders follow. Neither has source corners.
    triangles.extend(stitches.triangles);
    for ((_, pieces), confidence) in clips.clipped.into_iter().zip(original_confidence) {
        triangles.extend(pieces.into_iter().map(|[a, b, c]| MeshTriangle {
            a,
            b,
            c,
            confidence,
        }));
    }
    let state = clips.state;
    // Zipper: split every edge a clip placed a vertex inside.
    if state.has_records() {
        let derived_position = |vertex: usize| match vertex.checked_sub(points.len()) {
            None => position(vertex),
            Some(derived) => world(state.derived[derived].point),
        };
        let conformance = clip::conform_edges(&state, triangles, &derived_position, control)?;
        stats.conformance_failures = conformance.failures;
        stats.conformed_triangles = conformance.split.len();
        stats.pinched_conformed_triangles = conformance.pinched;
        let split: BTreeSet<usize> = conformance.split.into_iter().collect();
        stats
            .triangle_sources
            .retain(|source| !split.contains(&source.triangle));
    }
    let group_of = |vertex: usize| match vertex.checked_sub(points.len()) {
        None => topology.group_of(vertex),
        Some(derived) => state.derived.get(derived).and_then(|entry| entry.group),
    };
    let connectivity = PatchConnectivity::of(triangles, &group_of, control)?;
    stats.cross_reference_triangles = connectivity.cross_reference_triangles;
    stats.patch_components = connectivity.components;
    stats.meshed_patches = connectivity.meshed_patches;
    Some((stats, state.derived))
}

fn world(point: Point3) -> Vector3<f64> {
    Vector3::new(f64::from(point.x), f64::from(point.y), f64::from(point.z))
}

/// Median accepted edge length; `None` without a judgeable triangle.
fn median_edge(geometry: &[Option<TriangleGeometry>]) -> Option<f64> {
    let mut edges: Vec<f64> = geometry
        .iter()
        .flatten()
        .flat_map(|geometry| geometry.edges)
        .collect();
    edges.sort_by(f64::total_cmp);
    edges.get(edges.len() / 2).copied()
}

/// The clips of one owned merge.
struct SeamClips {
    state: ClipState,
    /// Every clipped triangle with what remains of it.
    clipped: Vec<(usize, clip::Pieces)>,
    /// Retained overlaps that could not be clipped; they stay whole.
    failures: usize,
    /// Per image removal: whether it was clipped instead of removed.
    hybrid_clipped: Vec<bool>,
    /// Hybrid clips that failed; their seams stay removed.
    hybrid_failures: usize,
}

impl SeamClips {
    fn none(points: usize, duplicates: &Duplicates) -> Self {
        Self {
            state: ClipState::new(points),
            clipped: Vec::new(),
            failures: 0,
            hybrid_clipped: vec![false; duplicates.image_removals.len()],
            hybrid_failures: 0,
        }
    }

    /// Clip the retained overlap seams, then the hybrid seams: a trimmed seam
    /// whose unowned area no accepted stitch covers (`covered`) would leave that
    /// area as a gap, so it is clipped against its owner instead of removed. One
    /// a stitch covers stays removed: its remainder would overlap the stitch.
    /// `None` when canceled.
    #[allow(clippy::too_many_arguments)]
    fn of(
        mesh: &OverlappingMesh<'_>,
        duplicates: &Duplicates,
        covered: &[bool],
        points: &[Point3],
        point_origins: &[Option<crate::EvidenceOrigin>],
        reindexed: &[(usize, [usize; 3])],
        tally: &mut PostingTally,
        control: &mut crate::ReconstructionControl<'_>,
    ) -> Option<Self> {
        let source_corners = |mesh_index: usize| {
            reindexed
                .binary_search_by_key(&mesh_index, |(index, _)| *index)
                .map(|slot| reindexed[slot].1)
                .unwrap_or_else(|_| {
                    let t = &mesh.triangles[mesh_index];
                    [t.a, t.b, t.c]
                })
        };
        let inputs = ClipInputs {
            points,
            triangles: mesh.triangles,
            corners: &|index| mesh.geometry[index].as_ref().map(|g| g.corners),
            footprints: &duplicates.footprints,
            point_origins,
            group_of: &|vertex| mesh.topology.group_of(vertex),
            source_corners: &source_corners,
            linked: &|triangle, component| mesh.linked(triangle, component),
        };
        let mut clips = Self::none(points.len(), duplicates);
        for job in &duplicates.partly_owned {
            if control.is_canceled() {
                return None;
            }
            match clip::clip_overlap(&inputs, &mut clips.state, job, tally) {
                Ok(pieces) => clips.clipped.push((job.triangle, pieces)),
                Err(_) => clips.failures += 1,
            }
        }
        for (slot, removal) in duplicates.image_removals.iter().enumerate() {
            if removal.unowned_area.is_none() || covered[slot] {
                continue;
            }
            if control.is_canceled() {
                return None;
            }
            let job = ClipJob {
                triangle: removal.triangle,
                footprint: removal.footprint,
                scale: removal.scale,
            };
            match clip::clip_overlap(&inputs, &mut clips.state, &job, tally) {
                Ok(pieces) => {
                    clips.clipped.push((job.triangle, pieces));
                    clips.hybrid_clipped[slot] = true;
                }
                Err(_) => clips.hybrid_failures += 1,
            }
        }
        Some(clips)
    }
}

/// Retained triangles and clip remainders per support group.
fn retained_by_group(
    topology: &PatchTopology<'_>,
    keep: &[bool],
    clipped: &[(usize, clip::Pieces)],
) -> Vec<usize> {
    let mut retained = vec![0; topology.group_count()];
    for (kept, owner) in keep.iter().zip(&topology.patch_of) {
        if let (true, Some(group)) = (kept, owner) {
            retained[*group] += 1;
        }
    }
    for (index, pieces) in clipped {
        if let Some(group) = topology.patch_of[*index] {
            retained[group] += pieces.len();
        }
    }
    retained
}

/// Vertices that retained triangles of at least two original patches reference.
fn shared_vertices(
    triangles: &[MeshTriangle],
    topology: &PatchTopology<'_>,
    keep: &[bool],
) -> usize {
    let mut owners: HashMap<usize, (Option<usize>, bool)> = HashMap::new();
    for (index, triangle) in triangles.iter().enumerate() {
        if !keep[index] {
            continue;
        }
        let patch = topology.patch_of[index];
        for vertex in [triangle.a, triangle.b, triangle.c] {
            let entry = owners.entry(vertex).or_insert((patch, false));
            entry.1 |= entry.0 != patch;
        }
    }
    owners.values().filter(|(_, shared)| *shared).count()
}

/// The original corners of the re-indexed triangles that were kept, by their
/// index among the retained triangles.
fn retained_sources(
    keep: &[bool],
    reindexed: Vec<(usize, [usize; 3])>,
) -> Vec<crate::TriangleSourceCorners> {
    let mut retained_before = 0;
    let mut reindexed = reindexed.into_iter().peekable();
    let mut sources = Vec::new();
    for (original, kept) in keep.iter().enumerate() {
        if let Some((_, corners)) = reindexed.next_if(|(index, _)| *index == original) {
            if *kept {
                sources.push(crate::TriangleSourceCorners {
                    triangle: retained_before,
                    corners,
                });
            }
        }
        retained_before += usize::from(*kept);
    }
    sources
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

#[cfg(test)]
mod tests;
