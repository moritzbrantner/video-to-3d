//! Which triangles of overlapping patches are dropped, kept, or left to clip.
//!
//! Patches are processed by priority. A triangle is judged against the kept
//! triangles of every processed, linked patch: in the owner's reference image
//! where it has one, else by the 3D coverage test. Unproven duplicates stay.

use super::clip::ClipJob;
use super::coverage::{Coverage, TriangleGeometry};
use super::image_ownership::{
    Footprint, KeptTriangle, Ownership, ReferenceCamera, Unjudged, MIN_IMAGE_OWNERSHIP_SHARE,
    OWNERSHIP_EPSILON,
};
use super::level_grid::{LevelGrid, PostingBudget, PostingTally, QueryLimit};
use super::patches::{PatchLinks, PatchTopology};
use super::stitch::ImageRemoval;
use super::{MAX_GRID_CELLS, MAX_SCALE_SAMPLES, MIN_SCALE_SAMPLES};
use crate::{MeshTriangle, ReconstructionControl};
use std::collections::{BTreeSet, HashMap};

/// The re-indexed mesh the duplicates are looked for in.
pub(super) struct OverlappingMesh<'a> {
    pub triangles: &'a [MeshTriangle],
    /// `None` for degenerate triangles, which are never judged.
    pub geometry: &'a [Option<TriangleGeometry>],
    pub topology: &'a PatchTopology<'a>,
    pub links: &'a PatchLinks,
    pub reference_cameras: &'a [Option<ReferenceCamera>],
    /// Largest distance along a kept triangle's normal that is the same surface.
    pub tolerance: f64,
    /// Base cell of the 3D index.
    pub cell: f64,
}

impl OverlappingMesh<'_> {
    pub(super) fn linked(&self, triangle: usize, component: usize) -> bool {
        self.links
            .components(self.topology.component_by_triangle[triangle], component)
    }
}

pub(super) struct Duplicates {
    pub keep: Vec<bool>,
    /// Kept triangles of each processed patch with a reference camera,
    /// projected into that camera and indexed on a grid over its image.
    pub footprints: Vec<Footprint>,
    /// Kept triangles of processed patches, one posting per triangle.
    pub kept_grid: LevelGrid<3>,
    pub all_kept: Vec<usize>,
    /// Triangles removed because one owner's image owned them, in removal order.
    pub image_removals: Vec<ImageRemoval>,
    /// Retained, partially owned triangles.
    pub partly_owned: Vec<ClipJob>,
    pub removed: usize,
    pub remaining_overlaps: usize,
    pub clipping_budget_exhausted: usize,
    pub uncalibrated_patch_pairs: Vec<(usize, usize)>,
}

/// A linked, processed patch that may own the current patch's triangles.
#[derive(Clone, Copy)]
struct Owner {
    footprint: usize,
    /// The current patch's depth scale relative to this owner.
    scale: f64,
}

/// What the owners' images say about one triangle.
struct ImageVerdict {
    /// The largest ownership any owner has, and that owner.
    best: Option<(Ownership, Owner)>,
    /// Patches whose image judged the triangle against all their triangles.
    judged_patches: BTreeSet<usize>,
    /// Owner triangles the image could not judge, by patch.
    unjudged_triangles: HashMap<usize, Vec<usize>>,
}

impl Duplicates {
    /// `None` when canceled.
    pub(super) fn find(
        mesh: &OverlappingMesh<'_>,
        tally: &mut PostingTally,
        control: &mut ReconstructionControl<'_>,
    ) -> Option<Self> {
        let mut found = Self {
            keep: vec![true; mesh.triangles.len()],
            footprints: Vec::new(),
            kept_grid: LevelGrid::new(mesh.cell),
            all_kept: Vec::new(),
            image_removals: Vec::new(),
            partly_owned: Vec::new(),
            removed: 0,
            remaining_overlaps: 0,
            clipping_budget_exhausted: 0,
            uncalibrated_patch_pairs: Vec::new(),
        };
        let order = &mesh.topology.order;
        for (rank, &patch) in order.iter().enumerate() {
            if control.is_canceled() {
                return None;
            }
            let members: Vec<usize> = mesh
                .topology
                .patch_of
                .iter()
                .enumerate()
                .filter_map(|(index, owner)| (*owner == Some(patch)).then_some(index))
                .collect();
            if rank > 0 {
                let owners = found.owners(mesh, patch, &members, tally);
                // A linked, already processed patch without a footprint (no
                // reference camera) can only be judged by the 3D test.
                let imageless_owner = order[..rank].iter().any(|&owner| {
                    mesh.links.seam(owner, patch).is_some()
                        && !found.footprints.iter().any(|f| f.patch == owner)
                });
                for &index in &members {
                    if control.is_canceled() {
                        return None;
                    }
                    found.judge(mesh, index, &owners, imageless_owner, tally);
                }
            }
            // Do not index this patch until it has been processed: triangles of a
            // single camera patch cannot erase each other.
            found.index_patch(mesh, patch, &members);
        }
        Some(found)
    }

    /// Fusion-linked owners, each with this patch's depth scale relative to it:
    /// the median over loosely agreeing overlaps of triangles at fusion-accepted
    /// seam vertices, so the scale is anchored to the surface fusion proved
    /// shared and not to whatever layer has the most overlap. Too few anchored
    /// samples leave the scale at 1.
    fn owners(
        &mut self,
        mesh: &OverlappingMesh<'_>,
        patch: usize,
        members: &[usize],
        tally: &mut PostingTally,
    ) -> Vec<Owner> {
        let mut owners = Vec::new();
        for (slot, footprint) in self.footprints.iter().enumerate() {
            let Some(seam) = mesh.links.seam(footprint.patch, patch) else {
                continue;
            };
            // Both sides of every sample touch an accepted seam pair of exactly
            // these two patches, so an attached layer of either patch cannot set
            // the scale.
            let anchored = |vertices: &[usize; 3]| vertices.iter().any(|v| seam.contains(v));
            let mut ratios: Vec<f64> = Vec::new();
            for &index in members {
                if ratios.len() >= MAX_SCALE_SAMPLES {
                    break;
                }
                let triangle = &mesh.triangles[index];
                let Some(candidate) = mesh.geometry[index].as_ref() else {
                    continue;
                };
                if anchored(&[triangle.a, triangle.b, triangle.c]) {
                    ratios.extend(footprint.depth_ratios_tallied(
                        &candidate.corners,
                        &|component| mesh.linked(index, component),
                        &anchored,
                        MAX_SCALE_SAMPLES - ratios.len(),
                        tally,
                    ));
                }
            }
            ratios.sort_by(f64::total_cmp);
            let scale = if ratios.len() >= MIN_SCALE_SAMPLES {
                ratios[ratios.len() / 2]
            } else {
                self.uncalibrated_patch_pairs.push((footprint.patch, patch));
                1.0
            };
            owners.push(Owner {
                footprint: slot,
                scale,
            });
        }
        owners
    }

    fn judge(
        &mut self,
        mesh: &OverlappingMesh<'_>,
        index: usize,
        owners: &[Owner],
        imageless_owner: bool,
        tally: &mut PostingTally,
    ) {
        let Some(candidate) = &mesh.geometry[index] else {
            return;
        };
        let Some(image) = self.image_verdict(mesh, index, candidate, owners, tally) else {
            return;
        };
        if let Some((owned, owner)) = image
            .best
            .filter(|(owned, _)| owned.image_share >= MIN_IMAGE_OWNERSHIP_SHARE)
        {
            self.keep[index] = false;
            self.removed += 1;
            self.image_removals.push(ImageRemoval {
                triangle: index,
                footprint: owner.footprint,
                scale: owner.scale,
                unowned_area: (owned.image_share < 1.0 - OWNERSHIP_EPSILON)
                    .then(|| (candidate.area() - owned.surface_area).max(0.0)),
            });
            return;
        }
        let partly_owned = image
            .best
            .filter(|(owned, _)| owned.image_share > OWNERSHIP_EPSILON);
        // A linked owner that judged this triangle in its image keeps its depth
        // rejection: the looser 3D test only considers owners whose image could
        // not judge (or that have none).
        if image.judged_patches.len() == owners.len() && !imageless_owner {
            if let Some((_, owner)) = partly_owned {
                self.remaining_overlaps += 1;
                self.partly_owned.push(ClipJob {
                    triangle: index,
                    footprint: owner.footprint,
                    scale: owner.scale,
                });
            }
            return;
        }
        match self.coverage(mesh, index, candidate, &image, tally) {
            Some(Coverage::Full) => {
                self.keep[index] = false;
                self.removed += 1;
            }
            // Kept, and reported apart from ordinary partial overlap: the bounded
            // subtraction stopped before it could decide.
            Some(Coverage::BudgetExhausted { .. }) => self.clipping_budget_exhausted += 1,
            // In the absence of proven full coverage keep the original face: it
            // may be the only evidence at a hole or boundary.
            Some(Coverage::Partial) => self.remaining_overlaps += 1,
            Some(Coverage::Uncovered) if partly_owned.is_some() => self.remaining_overlaps += 1,
            Some(Coverage::Uncovered) | None => {}
        }
    }

    /// `None` when a lookup was cut off at the posting bound. Fail closed: it
    /// could under-estimate ownership in this image and the 3D test would face
    /// the same dense overlap, so the candidate is kept unjudged.
    fn image_verdict(
        &self,
        mesh: &OverlappingMesh<'_>,
        index: usize,
        candidate: &TriangleGeometry,
        owners: &[Owner],
        tally: &mut PostingTally,
    ) -> Option<ImageVerdict> {
        let mut verdict = ImageVerdict {
            best: None,
            judged_patches: BTreeSet::new(),
            unjudged_triangles: HashMap::new(),
        };
        for &owner in owners {
            let footprint = &self.footprints[owner.footprint];
            match footprint.ownership_tallied(
                &candidate.corners,
                owner.scale,
                &|component| mesh.linked(index, component),
                tally,
            ) {
                Ok((owned, unjudged)) => {
                    if unjudged.is_empty() {
                        verdict.judged_patches.insert(footprint.patch);
                    } else {
                        // Components the owner's image could not project are left
                        // unjudged individually.
                        verdict.unjudged_triangles.insert(footprint.patch, unjudged);
                    }
                    let share = verdict.best.map_or(0.0, |(best, _)| best.image_share);
                    if owned.image_share > share {
                        verdict.best = Some((owned, owner));
                    }
                }
                Err(Unjudged::PostingBound) => return None,
                // The image could not judge the triangle at all: behind the
                // camera, degenerate, or too large for the bounded query.
                Err(Unjudged::Unprojectable | Unjudged::TooManyCells) => {}
            }
        }
        Some(verdict)
    }

    /// The 3D test against the kept triangles no image judged; `None` when the
    /// lookup was cut off at the posting bound (the candidate is kept).
    fn coverage(
        &self,
        mesh: &OverlappingMesh<'_>,
        index: usize,
        candidate: &TriangleGeometry,
        image: &ImageVerdict,
        tally: &mut PostingTally,
    ) -> Option<Coverage> {
        let mut nearby = BTreeSet::<usize>::new();
        let (low, high) = candidate.aabb(0.0);
        let mut budget = PostingBudget::per_query();
        let found =
            match self
                .kept_grid
                .query_bounded(low, high, MAX_GRID_CELLS, &mut budget, &mut nearby)
            {
                // The exact list of kept triangles counts against the same
                // posting bound.
                Err(QueryLimit::Cells) => budget.take_into(&self.all_kept, &mut nearby),
                found => found,
            };
        tally.record(&budget, &found);
        found.ok()?;
        let candidates = nearby
            .into_iter()
            .filter(|&other| {
                // The same (transitive) link the image test uses.
                mesh.linked(index, mesh.topology.component_by_triangle[other])
                    && match mesh.topology.patch_of[other] {
                        Some(owner) if image.judged_patches.contains(&owner) => false,
                        Some(owner) => image
                            .unjudged_triangles
                            .get(&owner)
                            .is_none_or(|unjudged| unjudged.contains(&other)),
                        None => true,
                    }
            })
            .filter_map(|other| mesh.geometry[other].as_ref());
        Some(candidate.coverage(candidates, mesh.tolerance))
    }

    /// Make the kept triangles of a processed patch owners of later ones.
    fn index_patch(&mut self, mesh: &OverlappingMesh<'_>, patch: usize, members: &[usize]) {
        if let Some(camera) = mesh.reference_cameras.get(patch).copied().flatten() {
            let kept: Vec<KeptTriangle> = members
                .iter()
                .filter(|&&index| self.keep[index])
                .filter_map(|&index| {
                    let triangle = &mesh.triangles[index];
                    mesh.geometry[index].as_ref().map(|surface| {
                        (
                            surface.corners,
                            mesh.topology.component_by_triangle[index],
                            [triangle.a, triangle.b, triangle.c],
                            index,
                        )
                    })
                })
                .collect();
            self.footprints.extend(Footprint::new(patch, camera, &kept));
        }
        for &index in members {
            if !self.keep[index] {
                continue;
            }
            let Some(surface) = &mesh.geometry[index] else {
                continue;
            };
            self.all_kept.push(index);
            let (low, high) = surface.aabb(mesh.tolerance);
            self.kept_grid.insert(index, low, high);
        }
    }
}
