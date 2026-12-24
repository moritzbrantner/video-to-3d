//! The image test: how much of a triangle one reference patch owns in its own
//! reference camera's image.

use super::level_grid::{LevelGrid, PostingBudget, PostingTally, QueryLimit};
use super::polygon::{cross2, polygon_area, split_polygon};
use super::GEOMETRIC_EPSILON;
use nalgebra::{Matrix3, Vector2, Vector3};
use std::collections::BTreeSet;

/// Share of a lower-priority triangle's projected area that one higher-priority
/// reference must own (kept triangles at the same depth) for it to be removed.
/// Below full ownership the triangle sits on the seam; at most the remaining
/// share of one triangle is trimmed there, and it is reported.
pub(super) const MIN_IMAGE_OWNERSHIP_SHARE: f64 = 0.8;
pub(super) const OWNERSHIP_EPSILON: f64 = 1.0e-9;
/// Largest depth disagreement, as a share of the owner's depth, at which two
/// references see the same surface, checked at every corner of the overlap
/// after removing the two patches' relative depth scale. Single grid triangles
/// tilt with per-point depth noise of about a percent, so their corners spread
/// by up to about 3 %; a layer nearer to the surface than this is below the
/// dense depth's resolution. A separate layer in front of the surface (a
/// railing 0.2 m before a wall 5 m away is 4 %) differs by more.
pub(super) const MAX_RELATIVE_DEPTH_DISAGREEMENT: f64 = 0.035;
/// Overlaps used to estimate two patches' relative depth scale must agree to
/// this share before the scale is removed; per-reference scale bias is a few
/// percent at most.
pub(super) const MAX_RELATIVE_SCALE_SAMPLE: f64 = 0.1;
/// Most image grid cells one projected candidate's query may visit on one
/// grid level before the image cannot judge it (the 3D path still does).
pub(super) const MAX_IMAGE_GRID_CELLS: usize = 4096;
/// World-to-camera pose of a reference view: `x_cam = rotation * x + translation`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ReferenceCamera {
    pub rotation: Matrix3<f64>,
    pub translation: Vector3<f64>,
}

impl ReferenceCamera {
    /// Normalized image coordinates and depth; `None` behind the camera.
    pub(super) fn project(&self, point: Vector3<f64>) -> Option<(Vector2<f64>, f64)> {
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

    pub(super) fn project_triangle(
        &self,
        corners: &[Vector3<f64>; 3],
    ) -> Option<[(Vector2<f64>, f64); 3]> {
        let [a, b, c] = corners.map(|corner| self.project(corner));
        Some([a?, b?, c?])
    }
}

/// A kept triangle handed to a [`Footprint`]: world corners, original mesh
/// component, (remapped) vertex indices and its index in the mesh.
pub(super) type KeptTriangle = ([Vector3<f64>; 3], usize, [usize; 3], usize);
/// The kept triangles of one reference patch in its own reference image.
/// Grid triangles of one patch tile its footprint without overlap, so owned
/// areas of different kept triangles add up.
pub(super) struct Footprint {
    /// Support group of the patch.
    pub(super) patch: usize,
    pub(super) camera: ReferenceCamera,
    pub(super) triangles: Vec<[(Vector2<f64>, f64); 3]>,
    /// Original mesh component of each kept triangle.
    pub(super) components: Vec<usize>,
    /// Vertex indices of each kept triangle.
    pub(super) vertices: Vec<[usize; 3]>,
    /// Index of each kept triangle in the merge input.
    pub(super) mesh_indices: Vec<usize>,
    /// One posting per kept triangle.
    pub(super) grid: LevelGrid<2>,
    /// Kept triangles that could not be projected (behind the camera or
    /// degenerate in the image), as (original component, mesh index). The
    /// image cannot rule out that they own a linked candidate.
    pub(super) omitted: Vec<(usize, usize)>,
}

impl Footprint {
    pub(super) fn new(
        patch: usize,
        camera: ReferenceCamera,
        kept: &[KeptTriangle],
    ) -> Option<Self> {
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
    pub(super) fn overlaps(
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

    pub(super) fn project_candidate(
        &self,
        corners: &[Vector3<f64>; 3],
    ) -> Option<ProjectedTriangle> {
        let candidate = self.camera.project_triangle(corners)?;
        (image_area(&candidate) > GEOMETRIC_EPSILON * GEOMETRIC_EPSILON).then_some(candidate)
    }

    /// Clip the candidate against every nearby kept triangle accepted by
    /// `include`, handing each non-empty overlap to `visit` until it returns
    /// `false`. Fails when the candidate is too large for the bounded query
    /// or needs more than [`MAX_POSTINGS_PER_QUERY`] postings; then nothing is
    /// visited.
    pub(super) fn visit_overlaps(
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
    pub(super) fn depth_ratios(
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
    pub(super) fn depth_ratios_tallied(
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
    pub(super) fn ownership(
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
    pub(super) fn ownership_tallied(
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
pub(super) enum Unjudged {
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
pub(super) type ProjectedTriangle = [(Vector2<f64>, f64); 3];
/// An overlap polygon (normalized image coordinates) and the index of the kept
/// triangle it lies on.
pub(super) type Overlap = (Vec<Vector2<f64>>, usize);
/// How much of a candidate triangle one reference owns.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Ownership {
    /// Share of the candidate's projected area.
    pub(super) image_share: f64,
    /// Owned area on the candidate's plane, in world units.
    pub(super) surface_area: f64,
}

/// Area of an image polygon lifted onto a camera-space plane `n · x = d`.
pub(super) fn back_projected_area(
    polygon: &[Vector2<f64>],
    (normal, offset): (Vector3<f64>, f64),
) -> f64 {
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

pub(super) fn image_area(triangle: &[(Vector2<f64>, f64); 3]) -> f64 {
    cross2(triangle[1].0 - triangle[0].0, triangle[2].0 - triangle[0].0).abs() * 0.5
}

/// Inverse depth of the triangle's plane through `point` (barycentric
/// interpolation, valid also slightly outside the triangle).
pub(super) fn inverse_depth(
    triangle: &[(Vector2<f64>, f64); 3],
    point: Vector2<f64>,
) -> Option<f64> {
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

pub(super) fn image_aabb(triangle: &ProjectedTriangle) -> ([f64; 2], [f64; 2]) {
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
