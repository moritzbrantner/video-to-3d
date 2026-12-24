use super::coverage::MAX_UNCOVERED_PIECES;
use super::image_ownership::{Footprint, MAX_IMAGE_GRID_CELLS};
use super::level_grid::{LevelGrid, MAX_POSTINGS_PER_QUERY};
use super::patches::find;
use super::*;
use nalgebra::{Matrix3, Vector2};

fn point(x: f32, y: f32, z: f32) -> Point3 {
    Point3 {
        x,
        y,
        z,
        confidence: 1.0,
        r: 40,
        g: 80,
        b: 120,
    }
}

fn triangle(a: usize, b: usize, c: usize) -> MeshTriangle {
    MeshTriangle {
        a,
        b,
        c,
        confidence: 0.9,
    }
}

fn geometry(corners: [(f64, f64, f64); 3]) -> TriangleGeometry {
    TriangleGeometry::new(corners.map(|(x, y, z)| Vector3::new(x, y, z))).unwrap()
}

fn signature(triangles: &[MeshTriangle]) -> Vec<(usize, usize, usize)> {
    triangles.iter().map(|t| (t.a, t.b, t.c)).collect()
}

#[test]
fn union_coverage_handles_a_different_diagonal_and_large_triangles() {
    let left = geometry([(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0)]);
    let right = geometry([(2.0, 0.0, 0.0), (2.0, 2.0, 0.0), (0.0, 2.0, 0.0)]);
    // The whole triangle is inside the square, but neither kept triangle
    // contains its centroid plus all corners. One triangle may be much larger
    // than the spatial cell, which must not hide its interior.
    let inner = geometry([(0.2, 0.2, 0.05), (1.8, 0.3, 0.05), (1.4, 1.7, 0.05)]);
    assert_eq!(
        inner.covered_by([&left, &right].into_iter(), 0.1),
        (true, true)
    );
}

#[test]
fn never_discards_an_unsupported_hole_or_partial_boundary() {
    let left = geometry([(0.0, 0.0, 0.0), (0.9, 0.0, 0.0), (0.0, 1.0, 0.0)]);
    let right = geometry([(1.1, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 1.0, 0.0)]);
    let spanning = geometry([(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (1.0, 0.8, 0.0)]);
    assert!(!spanning.covered_by([&left, &right].into_iter(), 0.1).0);
    let accepted = geometry([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]);
    let outside = geometry([(0.7, 0.1, 0.0), (1.4, 0.1, 0.0), (1.1, 0.8, 0.0)]);
    assert!(!outside.covered_by([&accepted].into_iter(), 0.1).0);
}

#[test]
fn normal_and_depth_disagreement_are_not_coverage() {
    let kept = geometry([(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0)]);
    let distant = geometry([(0.1, 0.1, 1.0), (1.0, 0.1, 1.0), (0.1, 1.0, 1.0)]);
    assert_eq!(distant.covered_by([&kept].into_iter(), 0.1), (false, false));
    let orthogonal = geometry([(0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)]);
    assert_eq!(
        orthogonal.covered_by([&kept].into_iter(), 0.1),
        (false, false)
    );
}

#[test]
fn no_accepted_fusion_pair_means_no_dedup_even_for_coincident_sheets() {
    let points = vec![
        point(0.0, 0.0, 0.0),
        point(1.0, 0.0, 0.0),
        point(0.0, 1.0, 0.0),
        point(0.0, 0.0, 0.0),
        point(1.0, 0.0, 0.0),
        point(0.0, 1.0, 0.0),
    ];
    let original = vec![triangle(0, 1, 2), triangle(3, 4, 5)];
    let mut triangles = original.clone();
    let stats = merge_fused_patches(
        &points,
        &mut triangles,
        &[Some(0); 3]
            .into_iter()
            .chain([Some(1); 3])
            .collect::<Vec<_>>(),
        &[],
        &[],
        &[],
    );
    assert_eq!(stats.removed_duplicate_triangles, 0);
    assert_eq!(stats.cross_reference_triangles, 0);
    assert_eq!(stats.patch_components, 2);
    assert_eq!(signature(&triangles), signature(&original));
}

#[test]
fn a_fusion_link_does_not_erase_an_unrelated_island_of_the_same_camera_pair() {
    let points = vec![
        point(0.0, 0.0, 0.0),
        point(1.0, 0.0, 0.0),
        point(0.0, 1.0, 0.0),
        point(10.0, 0.0, 0.0),
        point(11.0, 0.0, 0.0),
        point(10.0, 1.0, 0.0),
        point(0.0, 0.0, 0.0),
        point(1.0, 0.0, 0.0),
        point(0.0, 1.0, 0.0),
        point(10.0, 0.0, 0.0),
        point(11.0, 0.0, 0.0),
        point(10.0, 1.0, 0.0),
    ];
    let mut triangles = vec![
        triangle(0, 1, 2),
        triangle(3, 4, 5),
        triangle(6, 7, 8),
        triangle(9, 10, 11),
    ];
    let membership = [vec![Some(0); 6], vec![Some(1); 6]].concat();

    let stats = merge_fused_patches(&points, &mut triangles, &membership, &[(0, 6)], &[], &[]);

    assert_eq!(stats.fused_pairs, 1);
    assert_eq!(stats.removed_duplicate_triangles, 1);
    assert!(signature(&triangles).contains(&(9, 10, 11)));
    assert!(signature(&triangles).contains(&(3, 4, 5)));
}

/// Two adjacent camera grids: A covers x=0..2, B x=1..3, fused at x=2.
fn adjacent_grids_fixture() -> (Vec<Point3>, Vec<MeshTriangle>, Vec<Option<usize>>) {
    let mut points = Vec::new();
    let mut membership = Vec::new();
    for (start, z, patch) in [(0.0_f32, 0.0_f32, 0), (1.0_f32, 0.06_f32, 1)] {
        for y in 0..=1 {
            for x in 0..=2 {
                let shared = patch == 1 && x == 1;
                points.push(point(
                    start + x as f32,
                    y as f32,
                    if shared { 0.0 } else { z },
                ));
                membership.push(Some(patch));
            }
        }
    }
    let mut triangles = Vec::new();
    for offset in [0, 6] {
        for x in 0..2 {
            let start = offset + x;
            triangles.push(triangle(start, start + 1, start + 3));
            triangles.push(triangle(start + 1, start + 4, start + 3));
        }
    }
    (points, triangles, membership)
}

#[test]
fn a_confirmed_seam_deduplicates_overlap_but_keeps_the_uncovered_extension() {
    // Two adjacent camera grids: A covers x=0..2, B x=1..3.
    // The last column of B joins A at x=2; x=1..2 is the redundant sheet,
    // but x=2..3 is real, uniquely supported surface that must stay.
    let (points, mut triangles, membership) = adjacent_grids_fixture();
    let original_points = points
        .iter()
        .map(|p| (p.x, p.y, p.z, p.r, p.g, p.b))
        .collect::<Vec<_>>();
    let original = triangles.clone();
    let stats = merge_fused_patches(
        &points,
        &mut triangles,
        &membership,
        &[(2, 7), (5, 10)],
        &[],
        &[],
    );
    assert_eq!(stats.fused_pairs, 2);
    assert_eq!(stats.patch_components, 1);
    assert!(stats.cross_reference_triangles > 0);
    assert_eq!(stats.removed_duplicate_triangles, 2);
    assert_eq!(triangles.len(), original.len() - 2);
    assert_eq!(
        points
            .iter()
            .map(|p| (p.x, p.y, p.z, p.r, p.g, p.b))
            .collect::<Vec<_>>(),
        original_points
    );
    assert!(triangles.iter().any(|t| [t.a, t.b, t.c].contains(&8)));
    let first = signature(&triangles);
    let again = merge_fused_patches(
        &points,
        &mut original.clone(),
        &membership,
        &[(2, 7), (5, 10)],
        &[],
        &[],
    );
    assert_eq!(stats, again);
    let mut replay = original;
    merge_fused_patches(
        &points,
        &mut replay,
        &membership,
        &[(2, 7), (5, 10)],
        &[],
        &[],
    );
    assert_eq!(first, signature(&replay));
}

#[test]
fn large_triangles_are_indexed_across_their_interior() {
    let surface = geometry([(0.0, 0.0, 0.0), (60.0, 0.0, 0.0), (0.0, 60.0, 0.0)]);
    // A large triangle is indexed once, at a coarse level, and found by a
    // small query inside it.
    let mut grid = LevelGrid::<3>::new(1.0);
    let (low, high) = surface.aabb(0.0);
    grid.insert(7, low, high);
    assert_eq!(grid.cells.len(), 1);
    assert!(grid.cells.keys().all(|(level, _)| *level > 0));
    let mut found = BTreeSet::new();
    assert!(grid.query([4.0, 4.0, 0.0], [5.0, 5.0, 0.0], MAX_GRID_CELLS, &mut found));
    assert!(found.contains(&7));
    let small = geometry([(4.0, 4.0, 0.0), (5.0, 4.0, 0.0), (4.0, 5.0, 0.0)]);
    assert!(small.covered_by([&surface].into_iter(), 0.1).0);
}

fn identity_camera(x: f64) -> ReferenceCamera {
    ReferenceCamera {
        rotation: Matrix3::identity(),
        translation: Vector3::new(-x, 0.0, 0.0),
    }
}

fn corners(values: [(f64, f64, f64); 3]) -> [Vector3<f64>; 3] {
    values.map(|(x, y, z)| Vector3::new(x, y, z))
}

/// A 2 × 2 square at depth 5 split into two kept triangles.
fn square_footprint(camera: ReferenceCamera) -> Footprint {
    Footprint::new(
        0,
        camera,
        &[
            (
                corners([(-1.0, -1.0, 5.0), (1.0, -1.0, 5.0), (1.0, 1.0, 5.0)]),
                0,
                [0, 1, 2],
                101,
            ),
            (
                corners([(-1.0, -1.0, 5.0), (1.0, 1.0, 5.0), (-1.0, 1.0, 5.0)]),
                0,
                [0, 2, 3],
                102,
            ),
        ],
    )
    .unwrap()
}

#[test]
fn image_ownership_tolerates_reference_scale_but_not_another_surface() {
    let footprint = square_footprint(identity_camera(0.0));
    // Inside both kept triangles, 1 % farther: the same surface.
    let same = corners([(-0.5, -0.5, 5.05), (0.6, -0.4, 5.05), (0.1, 0.7, 5.05)]);
    assert!(
        (footprint
            .ownership(&same, 1.0, &|_| true)
            .map(|(owned, _)| owned)
            .unwrap_or_default()
            .image_share
            - 1.0)
            .abs()
            < 1.0e-9
    );
    // A layer 4 % in front (0.2 m before a wall 5 m away) is a separate surface.
    let layer = corners([(-0.5, -0.5, 4.8), (0.6, -0.4, 4.8), (0.1, 0.7, 4.8)]);
    assert_eq!(
        footprint
            .ownership(&layer, 1.0, &|_| true)
            .map(|(owned, _)| owned)
            .unwrap_or_default()
            .image_share,
        0.0
    );
    // Unless the whole patch is 4 % nearer: a relative depth scale, removed
    // before the bound applies.
    let ratios = footprint.depth_ratios(&layer, &|_| true, &|_| true, usize::MAX);
    assert!(!ratios.is_empty());
    assert!(ratios.iter().all(|ratio| (ratio - 0.96).abs() < 1.0e-9));
    assert!(
        (footprint
            .ownership(&layer, 0.96, &|_| true)
            .map(|(owned, _)| owned)
            .unwrap_or_default()
            .image_share
            - 1.0)
            .abs()
            < 1.0e-9
    );
    // 12 % farther: a separate surface, never owned.
    let behind = corners([(-0.5, -0.5, 5.6), (0.6, -0.4, 5.6), (0.1, 0.7, 5.6)]);
    assert_eq!(
        footprint
            .ownership(&behind, 1.0, &|_| true)
            .map(|(owned, _)| owned)
            .unwrap_or_default()
            .image_share,
        0.0
    );
    // Behind the camera the image cannot judge it at all.
    let flipped = corners([(-0.5, -0.5, -5.0), (0.6, -0.4, -5.0), (0.1, 0.7, -5.0)]);
    assert_eq!(
        footprint
            .ownership(&flipped, 1.0, &|_| true)
            .map(|(owned, _)| owned),
        None
    );
}

#[test]
fn image_ownership_measures_the_share_on_the_footprint() {
    let footprint = square_footprint(identity_camera(0.0));
    // Half of this triangle's projected area lies beyond x = 1.
    let seam = corners([(0.0, -0.5, 5.0), (2.0, -0.5, 5.0), (1.0, 0.5, 5.0)]);
    let owned = footprint
        .ownership(&seam, 1.0, &|_| true)
        .map(|(owned, _)| owned)
        .unwrap();
    assert!((owned.image_share - 0.5).abs() < 1.0e-9);
    // Fronto-parallel, so the owned surface area is half of the 3D area too.
    assert!((owned.surface_area - 0.5).abs() < 1.0e-9);
    // Tilted in depth, the image share and the surface share differ; the
    // surface area is measured on the triangle's own plane.
    let tilted = corners([(0.0, -0.5, 4.9), (2.0, -0.5, 5.1), (1.0, 0.5, 5.0)]);
    let owned = footprint
        .ownership(&tilted, 1.0, &|_| true)
        .map(|(owned, _)| owned)
        .unwrap();
    let full = (tilted[1] - tilted[0])
        .cross(&(tilted[2] - tilted[0]))
        .norm()
        * 0.5;
    assert!(owned.image_share > 0.4 && owned.image_share < 0.6);
    assert!(owned.surface_area > 0.0 && owned.surface_area < full);
    let outside = corners([(1.5, -0.5, 5.0), (2.5, -0.5, 5.0), (2.0, 0.5, 5.0)]);
    assert_eq!(
        footprint
            .ownership(&outside, 1.0, &|_| true)
            .map(|(owned, _)| owned)
            .unwrap_or_default()
            .image_share,
        0.0
    );
}

/// Points, membership, triangles, fused link and cameras of
/// [`owned_overlap_is_removed_and_unique_surface_is_kept`].
type OwnedOverlapFixture = (
    Vec<Point3>,
    Vec<Option<usize>>,
    Vec<MeshTriangle>,
    [(usize, usize); 1],
    [Option<ReferenceCamera>; 2],
);

fn owned_overlap_fixture() -> OwnedOverlapFixture {
    // Patch 0 (four triangles, higher priority): the square at depth 5, one
    // triangle elsewhere, and a triangle carrying the seam vertex 12.
    // Patch 1: component X, linked to the square by the fused pair (12, 7),
    // holds a triangle inside the square at 1 % depth disagreement and one
    // reaching far beyond it; island Y lies inside the square at the same
    // depth but no accepted correspondence links it.
    let points = vec![
        point(-1.0, -1.0, 5.0),
        point(1.0, -1.0, 5.0),
        point(1.0, 1.0, 5.0),
        point(-1.0, 1.0, 5.0),
        point(-4.0, -1.0, 5.0),
        point(-3.0, -1.0, 5.0),
        point(-3.5, 0.0, 5.0),
        point(-0.5, -0.5, 5.05),
        point(0.6, -0.4, 5.05),
        point(0.1, 0.7, 5.05),
        point(3.0, -0.5, 5.0),
        point(3.5, 0.5, 5.0),
        point(-0.5, -0.5, 5.05),
        point(-0.6, 0.2, 5.0),
        point(-0.2, 0.2, 5.0),
        point(-0.4, 0.6, 5.0),
    ];
    let membership: Vec<Option<usize>> = (0..points.len())
        .map(|index| Some(usize::from((7..12).contains(&index) || index >= 13)))
        .collect();
    let original = vec![
        triangle(0, 1, 2),
        triangle(0, 2, 3),
        triangle(4, 5, 6),
        triangle(0, 1, 12),
        triangle(7, 8, 9),
        triangle(8, 10, 11),
        triangle(13, 14, 15),
    ];
    let link = [(12, 7)];
    let cameras = [Some(identity_camera(0.0)), Some(identity_camera(0.4))];
    (points, membership, original, link, cameras)
}

#[test]
fn owned_overlap_is_removed_and_unique_surface_is_kept() {
    let (points, membership, original, link, cameras) = owned_overlap_fixture();
    let mut triangles = original.clone();
    let stats = merge_fused_patches(&points, &mut triangles, &membership, &link, &cameras, &[]);
    // Only the linked inner triangle is owned; the far-reaching one and the
    // unlinked island stay, and nothing of patch 0 is touched.
    assert_eq!(stats.removed_duplicate_triangles, 1);
    assert_eq!(stats.retained_by_group, vec![4, 2]);
    assert!(triangles.iter().any(|t| (t.a, t.b, t.c) == (13, 14, 15)));
    assert!(triangles.iter().any(|t| (t.b, t.c) == (10, 11)));
    assert!(!triangles.iter().any(|t| (t.b, t.c) == (8, 9)));

    // Without a fusion-accepted pair nothing is owned, with or without
    // reference cameras (the fail-closed 3D path is used without them).
    for cameras in [&cameras[..], &[]] {
        let mut triangles = original.clone();
        let stats = merge_fused_patches(&points, &mut triangles, &membership, &[], cameras, &[]);
        assert_eq!(stats.removed_duplicate_triangles, 0);
        assert_eq!(triangles.len(), original.len());
    }
}

#[test]
fn a_depth_rejection_in_the_image_is_not_overturned_by_the_3d_test() {
    // Patch 1 sees the square wall (three triangles, which fix its depth
    // scale) and, linked as well, a parallel layer 4 % in front of it. The
    // image gate rejects the layer as another surface; the 3D test (tolerance
    // ~0.9 edge, here about 1.8) must not delete it anyway.
    let points = vec![
        point(-1.0, -1.0, 5.0),
        point(1.0, -1.0, 5.0),
        point(1.0, 1.0, 5.0),
        point(-1.0, 1.0, 5.0),
        point(-4.0, -1.0, 5.0),
        point(-3.0, -1.0, 5.0),
        point(-3.5, 0.0, 5.0),
        // Seam vertices of patch 0, coincident with patch-1 vertices.
        point(-0.5, -0.5, 4.8),
        point(0.9, -0.9, 5.0),
        // Patch 1: the layer, then a strip on the wall.
        point(-0.5, -0.5, 4.8),
        point(0.0, -0.4, 4.8),
        point(-0.3, 0.0, 4.8),
        point(0.9, -0.9, 5.0),
        point(0.9, 0.9, 5.0),
        point(0.2, -0.9, 5.0),
        point(0.2, 0.9, 5.0),
        point(0.5, 0.0, 5.0),
    ];
    let membership: Vec<Option<usize>> = (0..points.len())
        .map(|index| Some(usize::from(index >= 9)))
        .collect();
    let original = vec![
        triangle(0, 1, 2),
        triangle(0, 2, 3),
        triangle(4, 5, 6),
        triangle(0, 1, 7),
        triangle(1, 2, 8),
        triangle(9, 10, 11),
        triangle(12, 13, 16),
        triangle(12, 16, 14),
        triangle(13, 15, 16),
    ];
    let cameras = [Some(identity_camera(0.0)), Some(identity_camera(0.4))];
    let mut triangles = original.clone();
    let stats = merge_fused_patches(
        &points,
        &mut triangles,
        &membership,
        &[(7, 9), (8, 12)],
        &cameras,
        &[],
    );
    // The wall strip is owned; the layer stays.
    assert_eq!(stats.removed_duplicate_triangles, 3, "{stats:?}");
    assert!(triangles.iter().any(|t| (t.b, t.c) == (10, 11)));
}

#[test]
fn the_relative_scale_is_anchored_at_fusion_accepted_seam_vertices() {
    // One patch-1 component: two wall triangles at depth 5 (one carries the
    // fused seam vertex), joined by a connector to a densely tessellated
    // layer at 4.8 that supplies most overlap samples. An unanchored median
    // would take the layer's 0.96 as the patch scale and delete the layer.
    let mut points = vec![
        point(-1.0, -1.0, 5.0),
        point(1.0, -1.0, 5.0),
        point(1.0, 1.0, 5.0),
        point(-1.0, 1.0, 5.0),
        point(-4.0, -1.0, 5.0),
        point(-3.0, -1.0, 5.0),
        point(-3.5, 0.0, 5.0),
        // 7: patch-0 seam vertex, coincident with 8.
        point(0.9, -0.9, 5.0),
        // Patch 1 wall: 8..=11.
        point(0.9, -0.9, 5.0),
        point(0.9, -0.2, 5.0),
        point(0.4, -0.9, 5.0),
        point(0.4, -0.2, 5.0),
    ];
    // Layer grid 12..=20 (3 × 3 vertices) at 4.8 over x, y ∈ [-0.9, 0.1].
    for row in 0..3 {
        for column in 0..3 {
            points.push(point(
                -0.9 + column as f32 * 0.5,
                -0.9 + row as f32 * 0.5,
                4.8,
            ));
        }
    }
    let mut membership: Vec<Option<usize>> = (0..points.len())
        .map(|index| Some(usize::from(index >= 8)))
        .collect();
    let grid = |row: usize, column: usize| 12 + row * 3 + column;
    let mut original = vec![
        triangle(0, 1, 2),
        triangle(0, 2, 3),
        triangle(4, 5, 6),
        triangle(1, 2, 7),
        triangle(8, 9, 10),
        triangle(9, 11, 10),
        // Connector from the wall to the layer.
        triangle(11, 9, grid(2, 2)),
    ];
    // Patch 0 keeps priority: more triangles, far from the square.
    original.extend((0..12).map(|_| triangle(4, 5, 6)));
    for row in 0..2 {
        for column in 0..2 {
            original.push(triangle(
                grid(row, column),
                grid(row, column + 1),
                grid(row + 1, column + 1),
            ));
            original.push(triangle(
                grid(row, column),
                grid(row + 1, column + 1),
                grid(row + 1, column),
            ));
        }
    }
    let cameras = [Some(identity_camera(0.0)), Some(identity_camera(0.4))];
    let mut triangles = original.clone();
    let stats = merge_fused_patches(
        &points,
        &mut triangles,
        &membership,
        &[(7, 8)],
        &cameras,
        &[],
    );
    let layer_kept = |triangles: &[MeshTriangle]| {
        triangles
            .iter()
            .filter(|t| {
                [t.a, t.b, t.c]
                    .iter()
                    .all(|vertex| (12..21).contains(vertex))
            })
            .count()
    };
    assert_eq!(layer_kept(&triangles), 8, "{stats:?}");
    // Too few anchored samples: the pair is compared uncalibrated, and the
    // diagnostic says so.
    assert_eq!(stats.uncalibrated_patch_pairs, vec![(0, 1)]);
    assert!(stats
        .diagnostic(2)
        .contains("1 linked patch pair(s) had too few anchored overlap samples"));

    // A third patch fused to the layer: its seam vertices must not calibrate
    // patch 1 against patch 0.
    let third = points.len();
    let mut pairs = vec![(7, 8)];
    for row in 0..3 {
        for column in 0..3 {
            pairs.push((grid(row, column), points.len()));
            points.push(point(
                -0.9 + column as f32 * 0.5,
                -0.9 + row as f32 * 0.5,
                4.8,
            ));
            membership.push(Some(2));
        }
    }
    points.push(point(-6.0, 3.0, 4.8));
    membership.push(Some(2));
    original.push(triangle(third, third + 1, points.len() - 1));
    let cameras = [
        Some(identity_camera(0.0)),
        Some(identity_camera(0.4)),
        Some(identity_camera(0.8)),
    ];
    let mut triangles = original.clone();
    let stats = merge_fused_patches(&points, &mut triangles, &membership, &pairs, &cameras, &[]);
    assert_eq!(layer_kept(&triangles), 8, "{stats:?}");
}

#[test]
fn pairs_across_evidence_origins_link_patches_but_keep_their_vertices() {
    use crate::EvidenceOrigin::{GeometricMultiView, RevalidatedCompletion};
    // The square (patch 0, geometric) and a patch-1 triangle inside it whose
    // seam vertex 7 is revalidated completion, paired with patch-0 vertex 12.
    let points = vec![
        point(-1.0, -1.0, 5.0),
        point(1.0, -1.0, 5.0),
        point(1.0, 1.0, 5.0),
        point(-1.0, 1.0, 5.0),
        point(-4.0, -1.0, 5.0),
        point(-3.0, -1.0, 5.0),
        point(-3.5, 0.0, 5.0),
        point(-0.5, -0.5, 5.0),
        point(0.6, -0.4, 5.0),
        point(0.1, 0.7, 5.0),
        point(-3.0, 1.0, 5.0),
        point(-2.0, 1.0, 5.0),
        point(-0.5, -0.5, 5.0),
    ];
    let membership: Vec<Option<usize>> = (0..points.len())
        .map(|index| Some(usize::from((7..10).contains(&index))))
        .collect();
    let mut origins = vec![Some(GeometricMultiView); points.len()];
    origins[7] = Some(RevalidatedCompletion);
    let original = vec![
        triangle(0, 1, 2),
        triangle(0, 2, 3),
        triangle(4, 5, 6),
        triangle(4, 10, 11),
        triangle(0, 1, 12),
        triangle(7, 8, 9),
    ];
    let cameras = [Some(identity_camera(0.0)), Some(identity_camera(0.4))];
    let mut triangles = original.clone();
    let stats = merge_fused_patches(
        &points,
        &mut triangles,
        &membership,
        &[(12, 7)],
        &cameras,
        &origins,
    );
    assert_eq!(stats.fused_pairs, 0);
    assert_eq!(stats.provenance_separated_pairs, 1);
    assert_eq!(stats.shared_vertices, 0);
    // The pair still links the patches, so the owned triangle is removed
    // without any corner having been relabelled.
    assert_eq!(stats.removed_duplicate_triangles, 1, "{stats:?}");
    assert!(triangles.iter().all(|t| (t.b, t.c) != (8, 9)));

    // With equal origins the same pair becomes a shared vertex.
    let same = vec![Some(GeometricMultiView); points.len()];
    let mut triangles = original.clone();
    let stats = merge_fused_patches(
        &points,
        &mut triangles,
        &membership,
        &[(12, 7)],
        &cameras,
        &same,
    );
    assert_eq!(stats.fused_pairs, 1);
    assert_eq!(stats.provenance_separated_pairs, 0);
}

#[test]
fn only_vertices_referenced_by_two_patches_count_as_shared() {
    let points = vec![
        point(0.0, 0.0, 0.0),
        point(1.0, 0.0, 0.0),
        point(0.0, 1.0, 0.0),
        point(0.0, 1.0, 0.0),
        point(-1.0, 2.0, 0.0),
        point(-1.0, 1.0, 0.0),
    ];
    let mut triangles = vec![triangle(0, 1, 2), triangle(3, 4, 5)];
    let membership: Vec<Option<usize>> = [Some(0); 3].into_iter().chain([Some(1); 3]).collect();
    let stats = merge_fused_patches(&points, &mut triangles, &membership, &[(2, 3)], &[], &[]);
    assert_eq!(stats.fused_pairs, 1);
    assert_eq!(stats.cross_reference_triangles, 1);
    // Only the fused seam corner is referenced by both patches.
    assert_eq!(stats.shared_vertices, 1);
}

#[test]
fn oversized_owner_triangles_are_checked_exactly() {
    // One kept triangle far larger than the rest of the footprint's grid.
    let mut kept = vec![(
        corners([(-1.0, -1.0, 5.0), (1.0, -1.0, 5.0), (1.0, 1.0, 5.0)]),
        0,
        [0, 1, 2],
        103,
    )];
    for step in 0..4 {
        let x = 3.0 + f64::from(step) * 0.02;
        kept.push((
            corners([(x, 3.0, 5.0), (x + 0.01, 3.0, 5.0), (x, 3.01, 5.0)]),
            0,
            [3 + step as usize, 9, 10],
            104,
        ));
    }
    let footprint = Footprint::new(0, identity_camera(0.0), &kept).unwrap();
    // The large triangle sits on a coarser grid level than the small ones.
    assert!(
        footprint.grid.levels > 1,
        "levels={}",
        footprint.grid.levels
    );
    let inside = corners([(0.5, -0.8, 5.0), (0.8, -0.8, 5.0), (0.8, -0.5, 5.0)]);
    let owned = footprint
        .ownership(&inside, 1.0, &|_| true)
        .map(|(owned, _)| owned)
        .unwrap();
    assert!((owned.image_share - 1.0).abs() < 1.0e-9, "{owned:?}");
}

#[test]
fn scale_samples_need_an_anchored_owner_triangle() {
    let footprint = square_footprint(identity_camera(0.0));
    let layer = corners([(-0.5, -0.5, 4.8), (0.6, -0.4, 4.8), (0.1, 0.7, 4.8)]);
    // No owner triangle touches an anchor: no sample.
    assert!(footprint
        .depth_ratios(
            &layer,
            &|_| true,
            &|vertices| vertices.contains(&99),
            usize::MAX
        )
        .is_empty());
    // Only the owner triangle with vertex 1 is anchored: one sample.
    assert_eq!(
        footprint
            .depth_ratios(
                &layer,
                &|_| true,
                &|vertices| vertices.contains(&1),
                usize::MAX
            )
            .len(),
        1
    );
}

#[test]
fn unprojectable_linked_owners_leave_the_image_unable_to_judge() {
    let mut kept = vec![
        (
            corners([(-1.0, -1.0, 5.0), (1.0, -1.0, 5.0), (1.0, 1.0, 5.0)]),
            0,
            [0, 1, 2],
            105,
        ),
        (
            corners([(-1.0, -1.0, 5.0), (1.0, 1.0, 5.0), (-1.0, 1.0, 5.0)]),
            0,
            [0, 2, 3],
            106,
        ),
    ];
    // Behind the reference camera: absent from the image.
    kept.push((
        corners([(3.0, 3.0, -1.0), (4.0, 3.0, -1.0), (3.0, 4.0, -1.0)]),
        1,
        [4, 5, 6],
        107,
    ));
    let footprint = Footprint::new(0, identity_camera(0.0), &kept).unwrap();
    let outside = corners([(2.0, 2.0, 5.0), (2.5, 2.0, 5.0), (2.0, 2.5, 5.0)]);
    // The image judges the projected component and leaves the omitted one
    // to the 3D test.
    let (judged, unjudged) = footprint.ownership(&outside, 1.0, &|_| true).unwrap();
    assert_eq!(judged.image_share, 0.0);
    // The omitted triangle is reported by its mesh index.
    assert_eq!(unjudged.len(), 1);
    // Without a link to the omitted component nothing is left unjudged.
    let (_, unjudged) = footprint
        .ownership(&outside, 1.0, &|component| component == 0)
        .unwrap();
    assert!(unjudged.is_empty());
}

#[test]
fn scale_samples_stop_at_the_limit() {
    let footprint = square_footprint(identity_camera(0.0));
    let layer = corners([(-0.5, -0.5, 4.8), (0.6, -0.4, 4.8), (0.1, 0.7, 4.8)]);
    assert_eq!(
        footprint
            .depth_ratios(&layer, &|_| true, &|_| true, usize::MAX)
            .len(),
        2
    );
    assert_eq!(
        footprint
            .depth_ratios(&layer, &|_| true, &|_| true, 1)
            .len(),
        1
    );
    assert!(footprint
        .depth_ratios(&layer, &|_| true, &|_| true, 0)
        .is_empty());
}

#[test]
fn an_owner_without_an_image_judgement_still_gets_the_3d_test() {
    use crate::EvidenceOrigin::{GeometricMultiView, RevalidatedCompletion};
    let points = vec![
        // Patch 0 (no reference camera): a square at depth 5 ...
        point(-1.0, -1.0, 5.0),
        point(1.0, -1.0, 5.0),
        point(1.0, 1.0, 5.0),
        point(-1.0, 1.0, 5.0),
        // ... and filler for priority.
        point(-9.0, -9.0, 5.0),
        point(-8.0, -9.0, 5.0),
        point(-9.0, -8.0, 5.0),
        // Patch 1 (with a camera), elsewhere: it judges the candidate unowned.
        point(10.0, 0.0, 5.0),
        point(11.0, 0.0, 5.0),
        point(10.0, 1.0, 5.0),
        // Patch 2: a candidate lying on patch 0's square.
        point(-1.0, -1.0, 5.0),
        point(0.0, -1.0, 5.0),
        point(-1.0, 0.0, 5.0),
    ];
    let membership: Vec<Option<usize>> = (0..points.len())
        .map(|index| {
            Some(if index < 7 {
                0
            } else if index < 10 {
                1
            } else {
                2
            })
        })
        .collect();
    let mut origins = vec![Some(GeometricMultiView); points.len()];
    // The patch-1 link keeps separate vertices, so the candidate stays put.
    origins[7] = Some(RevalidatedCompletion);
    let mut triangles = vec![triangle(0, 1, 2), triangle(0, 2, 3)];
    triangles.extend((0..12).map(|_| triangle(4, 5, 6)));
    triangles.extend([triangle(7, 8, 9), triangle(7, 8, 9)]);
    triangles.push(triangle(10, 11, 12));
    let cameras = [None, Some(identity_camera(0.0)), None];
    let stats = merge_fused_patches(
        &points,
        &mut triangles,
        &membership,
        &[(0, 10), (7, 11)],
        &cameras,
        &origins,
    );
    assert!(
        !triangles.iter().any(|t| [t.a, t.b, t.c]
            .iter()
            .any(|vertex| (11..13).contains(vertex))),
        "the duplicate candidate survived: {stats:?}"
    );
}

#[test]
fn large_items_far_away_are_not_scanned_by_small_queries() {
    let mut grid = LevelGrid::<2>::new(1.0);
    for item in 0..100 {
        // Long strips, all far from the origin.
        let y = 1000.0 + f64::from(item) * 50.0;
        grid.insert(item as usize, [0.0, y], [500.0, y + 1.0]);
    }
    grid.insert(500, [0.2, 0.2], [0.8, 0.8]);
    let mut found = BTreeSet::new();
    assert!(grid.query([0.0, 0.0], [1.0, 1.0], MAX_IMAGE_GRID_CELLS, &mut found));
    assert_eq!(found, BTreeSet::from([500]));
}

// ---------------------------------------------------------------------------
// Acceptance for #145: bounded grid postings and observable clipping-budget
// exhaustion. Written by an independent acceptance agent before the
// implementation; the observable API below is chosen here and is not yet
// implemented on the baseline.
//
// API choices (kept minimal):
// - `MAX_POSTINGS_PER_QUERY: usize` (module constant in `level_grid.rs`):
//   the most grid postings (owner triangles retrieved from `LevelGrid`
//   buckets, including the exact-list fallback) one candidate lookup may
//   process. It must stay at least `2 * MAX_UNCOVERED_PIECES`, so the posting
//   bound never makes the clipping budget unreachable, and at most 1024, so
//   these fixtures (sized from the bound) stay fast.
// - `MergeStats::max_postings_per_query: usize`: the most postings any single
//   candidate lookup of this merge processed (image ownership, scale samples
//   and the 3D test alike). It makes per-query work observable without timing.
// - `MergeStats::posting_bound_hits: usize`: candidate lookups that needed more
//   than `MAX_POSTINGS_PER_QUERY` postings and were cut off (fail-closed: such
//   a lookup may only under-estimate ownership, never invent it).
// - `MergeStats::clipping_budget_exhausted: usize`: candidate triangles whose
//   subtraction needed more than `MAX_UNCOVERED_PIECES` uncovered fragments.
//   They are retained (fail-closed) but counted here and NOT in
//   `remaining_overlap_triangles`.
// - `MergeStats::diagnostic` mentions both counters with the phrases
//   "{posting_bound_hits} candidate lookup(s) hit the posting bound" and
//   "{clipping_budget_exhausted} triangle(s) exhausted the clipping budget".
// ---------------------------------------------------------------------------

fn bound_hits_phrase(stats: &MergeStats) -> String {
    format!(
        "{} candidate lookup(s) hit the posting bound",
        stats.posting_bound_hits
    )
}

fn clipping_budget_phrase(stats: &MergeStats) -> String {
    format!(
        "{} triangle(s) exhausted the clipping budget",
        stats.clipping_budget_exhausted
    )
}

#[test]
#[allow(clippy::assertions_on_constants)]
fn the_posting_bound_leaves_the_clipping_budget_reachable() {
    assert!(
        MAX_POSTINGS_PER_QUERY >= 2 * MAX_UNCOVERED_PIECES,
        "MAX_POSTINGS_PER_QUERY={MAX_POSTINGS_PER_QUERY}"
    );
    assert!(
        MAX_POSTINGS_PER_QUERY <= 1024,
        "MAX_POSTINGS_PER_QUERY={MAX_POSTINGS_PER_QUERY}"
    );
}

/// Two crossing strip-like triangulations at depth 5: patch 0 is a comb of
/// `2 * bound + 4` tall, thin columns over x ∈ [-1, 1], y ∈ [-1, 1] (two
/// rows); patch 1 a thin horizontal strip over x ∈ [-1.5, 1.5], y ∈ [0, 0.05]
/// with segment breaks at x = -1, 0, 1. Every comb triangle lands in one of
/// four coarse buckets (its long edges set the cell size), and each inner
/// strip triangle genuinely overlaps more than `bound` comb triangles. The
/// patches are fused at the coincident vertex (-1, 0, 5). Returns the fixture
/// and the strip's two outer end vertices.
#[allow(clippy::type_complexity)]
fn crossing_strips(
    bound: usize,
) -> (
    Vec<Point3>,
    Vec<Option<usize>>,
    Vec<MeshTriangle>,
    Vec<(usize, usize)>,
    [usize; 2],
) {
    let columns = 2 * bound + 4;
    let comb = |row: usize, column: usize| row * (columns + 1) + column;
    let mut points = Vec::new();
    for row in 0..3 {
        for column in 0..=columns {
            points.push(point(
                -1.0 + 2.0 * column as f32 / columns as f32,
                row as f32 - 1.0,
                5.0,
            ));
        }
    }
    let mut triangles = Vec::new();
    for row in 0..2 {
        for column in 0..columns {
            triangles.push(triangle(
                comb(row, column),
                comb(row, column + 1),
                comb(row + 1, column + 1),
            ));
            triangles.push(triangle(
                comb(row, column),
                comb(row + 1, column + 1),
                comb(row + 1, column),
            ));
        }
    }
    let base = points.len();
    let xs = [-1.5_f32, -1.0, 0.0, 1.0, 1.5];
    for y in [0.0_f32, 0.05] {
        for x in xs {
            points.push(point(x, y, 5.0));
        }
    }
    let (bottom, top) = (|k: usize| base + k, |k: usize| base + xs.len() + k);
    for k in 0..xs.len() - 1 {
        triangles.push(triangle(bottom(k), bottom(k + 1), top(k + 1)));
        triangles.push(triangle(bottom(k), top(k + 1), top(k)));
    }
    let membership = (0..points.len())
        .map(|index| Some(usize::from(index >= base)))
        .collect();
    // Comb vertex (-1, 0) and strip vertex (-1, 0) coincide.
    let pairs = vec![(comb(1, 0), bottom(1))];
    (
        points,
        membership,
        triangles,
        pairs,
        [bottom(0), top(xs.len() - 1)],
    )
}

#[test]
fn crossing_strip_triangulations_keep_per_query_postings_bounded() {
    let (points, membership, original, pairs, [left_end, right_end]) =
        crossing_strips(MAX_POSTINGS_PER_QUERY);
    let with_cameras = [Some(identity_camera(0.0)), Some(identity_camera(0.0))];
    // The image ownership path and the 3D fallback (no reference cameras).
    for cameras in [&with_cameras[..], &[]] {
        let mut triangles = original.clone();
        let stats = merge_fused_patches(&points, &mut triangles, &membership, &pairs, cameras, &[]);
        assert_eq!(stats.fused_pairs, 1, "{stats:?}");
        // Work is counted, and no single lookup exceeds the stated bound,
        // although one dense bucket holds about 2 * bound comb triangles.
        assert!(stats.max_postings_per_query > 0, "{stats:?}");
        assert!(
            stats.max_postings_per_query <= MAX_POSTINGS_PER_QUERY,
            "max_postings_per_query={} > {MAX_POSTINGS_PER_QUERY}",
            stats.max_postings_per_query
        );
        // Each inner strip triangle overlaps more than `bound` owner
        // triangles, so its lookup must hit the bound, and that is recorded.
        assert!(stats.posting_bound_hits > 0, "{stats:?}");
        assert!(
            stats.diagnostic(2).contains(&bound_hits_phrase(&stats)),
            "{}",
            stats.diagnostic(2)
        );
        // Fail-closed: strip surface beyond the comb is never removed.
        let ends = triangles
            .iter()
            .filter(|t| {
                [t.a, t.b, t.c]
                    .iter()
                    .any(|v| *v == left_end || *v == right_end)
            })
            .count();
        assert_eq!(ends, 4, "{stats:?}");
        // The comb (higher priority) is untouched.
        assert_eq!(stats.retained_by_group[0], original.len() - 8);
    }
}

/// Patch 0: `slivers` thin triangles fanning out from a hub far below,
/// each crossing patch 1's single candidate triangle (-2,0)-(2,0)-(0,2) on
/// the plane z = 0 as a narrow, near-vertical band, with gaps between them;
/// plus one triangle at the hub touching the candidate only at its corner
/// (-2, 0), whose vertex is fused with that corner. Every crossing sliver
/// splits one uncovered fragment in two, so the candidate's 3D subtraction
/// needs `slivers + 1` fragments and never covers it fully.
fn sliver_fan(slivers: usize) -> (Vec<Point3>, Vec<Option<usize>>, Vec<MeshTriangle>, usize) {
    let mut points = vec![
        point(0.0, -100.0, 0.0),
        point(-2.0, 0.0, 0.0),
        point(-2.0, -1.0, 0.0),
    ];
    let mut triangles = vec![triangle(0, 1, 2)];
    for sliver in 0..slivers {
        let x = -2.0 + 4.0 * (sliver as f32 + 0.5) / slivers as f32;
        let index = points.len();
        points.push(point(x, 100.0, 0.0));
        points.push(point(x + 0.01, 100.0, 0.0));
        triangles.push(triangle(0, index, index + 1));
    }
    let candidate = points.len();
    points.extend([
        point(-2.0, 0.0, 0.0),
        point(2.0, 0.0, 0.0),
        point(0.0, 2.0, 0.0),
    ]);
    triangles.push(triangle(candidate, candidate + 1, candidate + 2));
    let membership = (0..points.len())
        .map(|index| Some(usize::from(index >= candidate)))
        .collect();
    (points, membership, triangles, candidate)
}

#[test]
fn a_seam_beyond_the_fragment_budget_is_reported_as_budget_exhausted() {
    let slivers = MAX_UNCOVERED_PIECES + 32;
    let (points, membership, mut triangles, candidate) = sliver_fan(slivers);
    let stats = merge_fused_patches(
        &points,
        &mut triangles,
        &membership,
        &[(1, candidate)],
        &[],
        &[],
    );
    assert_eq!(stats.fused_pairs, 1, "{stats:?}");
    // The postings fit the bound, so only the clipping budget stops it.
    assert_eq!(stats.posting_bound_hits, 0, "{stats:?}");
    // Fail-closed: the gaps between slivers are real surface, so the
    // candidate stays ...
    assert_eq!(stats.removed_duplicate_triangles, 0, "{stats:?}");
    assert_eq!(stats.retained_by_group, vec![slivers + 1, 1]);
    // ... but it is reported as budget-exhausted, not as an ordinary partial
    // overlap, and the diagnostic says the bounded algorithm stopped early.
    assert_eq!(stats.clipping_budget_exhausted, 1, "{stats:?}");
    assert_eq!(stats.remaining_overlap_triangles, 0, "{stats:?}");
    let diagnostic = stats.diagnostic(2);
    assert!(
        diagnostic.contains(&clipping_budget_phrase(&stats)),
        "{diagnostic}"
    );
}

#[test]
fn ordinary_overlaps_report_no_bound_hits_and_keep_their_results() {
    // A seam within the fragment budget stays an ordinary partial overlap.
    let (points, membership, mut triangles, candidate) = sliver_fan(8);
    let stats = merge_fused_patches(
        &points,
        &mut triangles,
        &membership,
        &[(1, candidate)],
        &[],
        &[],
    );
    assert_eq!(stats.removed_duplicate_triangles, 0, "{stats:?}");
    assert_eq!(stats.remaining_overlap_triangles, 1, "{stats:?}");
    assert_eq!(stats.clipping_budget_exhausted, 0, "{stats:?}");
    assert_eq!(stats.posting_bound_hits, 0, "{stats:?}");
    assert!(stats.max_postings_per_query > 0, "{stats:?}");
    assert!(stats
        .diagnostic(2)
        .contains(&clipping_budget_phrase(&stats)));

    // The image-ownership fixture keeps its result and hits neither bound.
    let (points, membership, original, link, cameras) = owned_overlap_fixture();
    let mut triangles = original.clone();
    let stats = merge_fused_patches(&points, &mut triangles, &membership, &link, &cameras, &[]);
    assert_eq!(stats.removed_duplicate_triangles, 1, "{stats:?}");
    assert_eq!(stats.retained_by_group, vec![4, 2]);
    assert_eq!(stats.posting_bound_hits, 0, "{stats:?}");
    assert_eq!(stats.clipping_budget_exhausted, 0, "{stats:?}");
    assert!(stats.max_postings_per_query > 0, "{stats:?}");
    assert!(stats.max_postings_per_query <= original.len(), "{stats:?}");

    // The 3D seam fixture likewise.
    let (points, mut triangles, membership) = adjacent_grids_fixture();
    let total = triangles.len();
    let stats = merge_fused_patches(
        &points,
        &mut triangles,
        &membership,
        &[(2, 7), (5, 10)],
        &[],
        &[],
    );
    assert_eq!(stats.removed_duplicate_triangles, 2, "{stats:?}");
    assert_eq!(triangles.len(), total - 2);
    assert_eq!(stats.posting_bound_hits, 0, "{stats:?}");
    assert_eq!(stats.clipping_budget_exhausted, 0, "{stats:?}");
    assert!(stats.max_postings_per_query > 0, "{stats:?}");
    assert!(stats.max_postings_per_query <= total, "{stats:?}");
    assert!(stats.diagnostic(2).contains(&bound_hits_phrase(&stats)));
}

// Acceptance contract of #137: re-stitching trimmed overlap seams.
//
// Every fixture is a plane (or planes) in front of an identity reference camera
// at the origin, so a point (x, y, z) projects to (x / z, y / z) in the owner's
// image. Patch 0 owns x ∈ [-1.84, 0]; the seam column of patch 1 spans
// x ∈ [-0.46, 0.04], so both of its triangles per row are owned at least 80 %
// (0.9936 and 0.8464) and trimmed, which leaves a gap x ∈ (0, 0.04) between
// the owner's boundary and patch 1's remaining boundary that the removed
// triangles observed.

const OWNER_XS: [f32; 5] = [-1.84, -1.38, -0.92, -0.46, 0.0];
const SEAM_ROWS: [f32; 3] = [-1.0, 0.0, 1.0];

/// Appends a planar grid (`xs` × `ys` at depth `z`) of `group` and returns
/// its vertex indices as `grid[row][column]`. Each cell is split into
/// (p00, p10, p01) and (p10, p11, p01), counter-clockwise in the owner image.
fn push_grid(
    fixture: &mut SeamFixture,
    xs: &[f32],
    ys: &[f32],
    z: f32,
    group: usize,
) -> Vec<Vec<usize>> {
    let grid: Vec<Vec<usize>> = ys
        .iter()
        .map(|&y| {
            xs.iter()
                .map(|&x| {
                    fixture.points.push(point(x, y, z));
                    fixture.membership.push(Some(group));
                    fixture
                        .origins
                        .push(Some(crate::EvidenceOrigin::GeometricMultiView));
                    fixture.points.len() - 1
                })
                .collect()
        })
        .collect();
    for row in 0..ys.len() - 1 {
        for column in 0..xs.len() - 1 {
            let (p00, p10) = (grid[row][column], grid[row][column + 1]);
            let (p01, p11) = (grid[row + 1][column], grid[row + 1][column + 1]);
            fixture.triangles.push(triangle(p00, p10, p01));
            fixture.triangles.push(triangle(p10, p11, p01));
        }
    }
    grid
}

#[derive(Default)]
struct SeamFixture {
    points: Vec<Point3>,
    membership: Vec<Option<usize>>,
    triangles: Vec<MeshTriangle>,
    pairs: Vec<(usize, usize)>,
    cameras: Vec<Option<ReferenceCamera>>,
    origins: Vec<Option<crate::EvidenceOrigin>>,
}

impl SeamFixture {
    fn merge(&self) -> (Vec<MeshTriangle>, MergeStats) {
        let mut triangles = self.triangles.clone();
        let stats = merge_fused_patches(
            &self.points,
            &mut triangles,
            &self.membership,
            &self.pairs,
            &self.cameras,
            &self.origins,
        );
        (triangles, stats)
    }

    fn group(&self, vertex: usize) -> Option<usize> {
        self.membership[vertex]
    }

    /// Output triangles that are neither an input triangle nor an input
    /// triangle re-indexed through an accepted pair (in either direction).
    fn new_triangles(&self, output: &[MeshTriangle]) -> Vec<MeshTriangle> {
        let key = |corners: [usize; 3]| {
            let mut corners = corners;
            corners.sort_unstable();
            corners
        };
        let mut known = BTreeSet::new();
        for t in &self.triangles {
            let corners = [t.a, t.b, t.c];
            known.insert(key(corners));
            for &(first, second) in &self.pairs {
                let swap = |from: usize, to: usize| {
                    corners.map(|vertex| if vertex == from { to } else { vertex })
                };
                known.insert(key(swap(first, second)));
                known.insert(key(swap(second, first)));
            }
        }
        output
            .iter()
            .filter(|t| !known.contains(&key([t.a, t.b, t.c])))
            .cloned()
            .collect()
    }

    /// The triangle's corners in the owner's (patch 0) image.
    fn projected(&self, t: &MeshTriangle) -> [Vector2<f64>; 3] {
        let camera = self.cameras[0].expect("owner camera");
        [t.a, t.b, t.c].map(|vertex| {
            let p = self.points[vertex];
            camera
                .project(Vector3::new(f64::from(p.x), f64::from(p.y), f64::from(p.z)))
                .expect("in front of the owner camera")
                .0
        })
    }
}

/// The owner grid (patch 0, 16 triangles) and patch 1 (12 triangles) whose
/// seam column overlaps it; patch 1's seam-column vertices at x = -0.46 are
/// fused onto the owner's (coincident) boundary-column vertices there.
fn trimmed_seam_fixture() -> (SeamFixture, Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let mut fixture = SeamFixture::default();
    let owner = push_grid(&mut fixture, &OWNER_XS, &SEAM_ROWS, 5.0, 0);
    let lower = push_grid(&mut fixture, &[-0.46, 0.04, 0.54, 1.04], &SEAM_ROWS, 5.0, 1);
    fixture.pairs = (0..SEAM_ROWS.len())
        .map(|row| (owner[row][3], lower[row][0]))
        .collect();
    fixture.cameras = vec![Some(identity_camera(0.0)), Some(identity_camera(0.4))];
    (fixture, owner, lower)
}

/// Connected components of the vertices the triangles reference (vertex
/// connectivity over triangles).
fn vertex_components(triangles: &[MeshTriangle], vertices: usize) -> (usize, Vec<usize>) {
    let mut parent: Vec<usize> = (0..vertices).collect();
    let mut used = vec![false; vertices];
    for t in triangles {
        for vertex in [t.a, t.b, t.c] {
            used[vertex] = true;
        }
        let root = find(&mut parent, t.a);
        for vertex in [t.b, t.c] {
            let other = find(&mut parent, vertex);
            parent[other] = root;
        }
    }
    let roots: Vec<usize> = (0..vertices)
        .map(|vertex| find(&mut parent, vertex))
        .collect();
    let count = (0..vertices)
        .filter(|&vertex| used[vertex] && roots[vertex] == vertex)
        .count();
    (count, roots)
}

fn signed_area_2d(corners: &[Vector2<f64>]) -> f64 {
    (0..corners.len())
        .map(|index| corners[index].perp(&corners[(index + 1) % corners.len()]))
        .sum::<f64>()
        * 0.5
}

/// Area of the intersection of two image triangles (convex clipping).
fn intersection_area(subject: [Vector2<f64>; 3], clip: [Vector2<f64>; 3]) -> f64 {
    let orientation = signed_area_2d(&clip).signum();
    let mut polygon = subject.to_vec();
    for index in 0..3 {
        let (a, b) = (clip[index], clip[(index + 1) % 3]);
        let side = |p: &Vector2<f64>| orientation * (b - a).perp(&(p - a));
        let mut next = Vec::new();
        for current in 0..polygon.len() {
            let (p, q) = (polygon[current], polygon[(current + 1) % polygon.len()]);
            let (sp, sq) = (side(&p), side(&q));
            if sp >= 0.0 {
                next.push(p);
            }
            if (sp >= 0.0) != (sq >= 0.0) {
                next.push(p + (q - p) * (sp / (sp - sq)));
            }
        }
        polygon = next;
        if polygon.len() < 3 {
            return 0.0;
        }
    }
    signed_area_2d(&polygon).abs()
}

#[test]
fn a_trimmed_seam_is_stitched_into_one_connected_surface() {
    let (fixture, owner, lower) = trimmed_seam_fixture();
    let (triangles, stats) = fixture.merge();
    // Precondition (current behaviour): the seam column is owned and trimmed.
    assert_eq!(stats.removed_duplicate_triangles, 4, "{stats:?}");
    assert_eq!(stats.trimmed_seam_triangles, 4, "{stats:?}");

    // No new points: every index addresses the existing point buffer.
    assert!(triangles
        .iter()
        .all(|t| [t.a, t.b, t.c].iter().all(|&v| v < fixture.points.len())));
    // The gap is closed: one connected surface, one patch component.
    let (components, _) = vertex_components(&triangles, fixture.points.len());
    assert_eq!(components, 1, "{stats:?}");
    assert_eq!(stats.patch_components, 1, "{stats:?}");

    // Stitch triangles join the owner's boundary to patch 1's remaining
    // boundary, and are counted and reported.
    let stitches = fixture.new_triangles(&triangles);
    assert!(!stitches.is_empty());
    assert!(stats.stitched_seam_triangles > 0, "{stats:?}");
    assert_eq!(stats.stitched_seam_triangles, stitches.len(), "{stats:?}");
    for t in &stitches {
        let groups: BTreeSet<_> = [t.a, t.b, t.c].iter().map(|&v| fixture.group(v)).collect();
        assert_eq!(groups, BTreeSet::from([Some(0), Some(1)]), "{t:?}");
    }
    assert!(
        stats.diagnostic(2).contains(&format!(
            "{} seam stitch triangle(s)",
            stats.stitched_seam_triangles
        )),
        "{}",
        stats.diagnostic(2)
    );

    let [left, right] = [owner[0][0], lower[0][3]].map(|v| f64::from(fixture.points[v].x));
    assert_tiles_owner_image(&fixture, &triangles, left, right);
}

/// In the owner's image: every triangle keeps the neighbours' orientation, no
/// two triangles cover the same area, and together they tile the observed
/// rectangle x ∈ [left, right], y ∈ [-1, 1] at depth 5, without a gap.
fn assert_tiles_owner_image(
    fixture: &SeamFixture,
    triangles: &[MeshTriangle],
    left: f64,
    right: f64,
) {
    assert_tiles_owner_image_over(fixture, &fixture.points, triangles, left, right);
}

/// [`assert_tiles_owner_image`] evaluated over an explicit (e.g. owned merge
/// output) point buffer, projected into the owner's (patch 0) image.
fn assert_tiles_owner_image_over(
    fixture: &SeamFixture,
    points: &[Point3],
    triangles: &[MeshTriangle],
    left: f64,
    right: f64,
) {
    let camera = fixture.cameras[0].expect("owner camera");
    let projected: Vec<[Vector2<f64>; 3]> = triangles
        .iter()
        .map(|t| {
            [t.a, t.b, t.c].map(|vertex| {
                let p = points[vertex];
                camera
                    .project(Vector3::new(f64::from(p.x), f64::from(p.y), f64::from(p.z)))
                    .expect("in front of the owner camera")
                    .0
            })
        })
        .collect();
    for (t, corners) in triangles.iter().zip(&projected) {
        assert!(signed_area_2d(corners) > 0.0, "{t:?} is flipped");
    }
    for first in 0..projected.len() {
        for second in first + 1..projected.len() {
            let overlap = intersection_area(projected[first], projected[second]);
            assert!(
                overlap < 1.0e-9,
                "{:?} and {:?} overlap by {overlap}",
                triangles[first],
                triangles[second]
            );
        }
    }
    let rectangle = (right - left) / 5.0 * (2.0 / 5.0);
    let total: f64 = projected.iter().map(|c| signed_area_2d(c)).sum();
    assert!(
        (total - rectangle).abs() < 1.0e-6 * rectangle,
        "covered {total}, observed {rectangle}"
    );
}

#[test]
fn the_seam_contract_is_satisfiable_by_a_strip_over_existing_vertices() {
    // Checks the oracle, not the merge: the expected retained set (every input
    // triangle except patch 1's trimmed seam column, the cells touching its
    // x = -0.46 vertices) plus a hand-made strip between the owner's boundary
    // (x = 0) and patch 1's remaining boundary (x = 0.04) meets every
    // geometric condition of the stitching contract.
    let (fixture, owner, lower) = trimmed_seam_fixture();
    let seam_column: BTreeSet<usize> = lower.iter().map(|row| row[0]).collect();
    let mut triangles: Vec<MeshTriangle> = fixture
        .triangles
        .iter()
        .filter(|t| [t.a, t.b, t.c].iter().all(|v| !seam_column.contains(v)))
        .cloned()
        .collect();
    assert_eq!(triangles.len(), fixture.triangles.len() - 4);
    assert_eq!(vertex_components(&triangles, fixture.points.len()).0, 2);
    for row in 0..SEAM_ROWS.len() - 1 {
        triangles.push(triangle(owner[row][4], lower[row][1], owner[row + 1][4]));
        triangles.push(triangle(
            lower[row][1],
            lower[row + 1][1],
            owner[row + 1][4],
        ));
    }
    assert_eq!(vertex_components(&triangles, fixture.points.len()).0, 1);
    assert_eq!(fixture.new_triangles(&triangles).len(), 4);
    let [left, right] = [owner[0][0], lower[0][3]].map(|v| f64::from(fixture.points[v].x));
    assert_tiles_owner_image(&fixture, &triangles, left, right);
}

#[test]
fn seam_stitching_is_deterministic() {
    let (fixture, _, _) = trimmed_seam_fixture();
    let (first, first_stats) = fixture.merge();
    let (second, second_stats) = fixture.merge();
    assert_eq!(signature(&first), signature(&second));
    assert_eq!(first_stats, second_stats);
}

#[test]
fn an_unobserved_gap_between_linked_patches_is_never_bridged() {
    // Patch 1 starts at x = 0.3: nothing overlaps, nothing is trimmed, and no
    // patch observed x ∈ (0, 0.3). The patches are linked by a fusion pair
    // across evidence origins (so no vertex is shared).
    let mut fixture = SeamFixture::default();
    let owner = push_grid(&mut fixture, &OWNER_XS, &SEAM_ROWS, 5.0, 0);
    let lower = push_grid(&mut fixture, &[0.3, 0.8, 1.3], &SEAM_ROWS, 5.0, 1);
    fixture.origins[lower[1][0]] = Some(crate::EvidenceOrigin::RevalidatedCompletion);
    fixture.pairs = vec![(owner[1][4], lower[1][0])];
    fixture.cameras = vec![Some(identity_camera(0.0)), Some(identity_camera(0.4))];
    let (triangles, stats) = fixture.merge();
    assert_eq!(stats.provenance_separated_pairs, 1, "{stats:?}");
    assert_eq!(stats.removed_duplicate_triangles, 0, "{stats:?}");
    assert_eq!(stats.stitched_seam_triangles, 0, "{stats:?}");
    assert!(fixture.new_triangles(&triangles).is_empty());
    assert_eq!(signature(&triangles), signature(&fixture.triangles));
    assert_eq!(vertex_components(&triangles, fixture.points.len()).0, 2);
}

#[test]
fn a_trimmed_seam_is_not_stitched_to_a_surface_at_another_depth() {
    // Patch 1's seam column lies on the owner's plane and is trimmed; the
    // rest of patch 1 is a separate component 8 % farther (beyond the 3.5 %
    // relative depth bound), right next to the owner's boundary in its image.
    // Even with a fusion link to it, it is never stitched to the owner.
    let mut fixture = SeamFixture::default();
    let owner = push_grid(&mut fixture, &OWNER_XS, &SEAM_ROWS, 5.0, 0);
    let seam = push_grid(&mut fixture, &[-0.46, 0.04], &SEAM_ROWS, 5.0, 1);
    let far = push_grid(&mut fixture, &[0.04, 0.54, 1.04], &SEAM_ROWS, 5.4, 1);
    fixture.origins[far[1][0]] = Some(crate::EvidenceOrigin::RevalidatedCompletion);
    fixture.pairs = (0..SEAM_ROWS.len())
        .map(|row| (owner[row][3], seam[row][0]))
        .chain([(owner[1][4], far[1][0])])
        .collect();
    fixture.cameras = vec![Some(identity_camera(0.0)), Some(identity_camera(0.4))];
    let far_vertices: BTreeSet<usize> = far.iter().flatten().copied().collect();
    let owner_vertices: BTreeSet<usize> = owner.iter().flatten().copied().collect();

    let (triangles, stats) = fixture.merge();
    // Precondition: the seam column was trimmed, the far surface kept.
    assert_eq!(stats.trimmed_seam_triangles, 4, "{stats:?}");
    let far_kept = triangles
        .iter()
        .filter(|t| [t.a, t.b, t.c].iter().all(|v| far_vertices.contains(v)))
        .count();
    assert_eq!(far_kept, 8, "{stats:?}");

    assert!(
        triangles.iter().all(|t| {
            let corners = [t.a, t.b, t.c];
            !(corners.iter().any(|v| owner_vertices.contains(v))
                && corners.iter().any(|v| far_vertices.contains(v)))
        }),
        "a triangle bridges the depth discontinuity"
    );
    let (_, roots) = vertex_components(&triangles, fixture.points.len());
    assert_ne!(roots[owner[1][4]], roots[far[1][0]]);
    assert_eq!(stats.stitched_seam_triangles, 0, "{stats:?}");
}

#[test]
fn patches_without_a_fusion_link_are_never_stitched() {
    let (mut fixture, _, _) = trimmed_seam_fixture();
    fixture.pairs.clear();
    let (triangles, stats) = fixture.merge();
    assert_eq!(stats.removed_duplicate_triangles, 0, "{stats:?}");
    assert_eq!(stats.stitched_seam_triangles, 0, "{stats:?}");
    assert!(fixture.new_triangles(&triangles).is_empty());
    assert_eq!(signature(&triangles), signature(&fixture.triangles));
    assert_eq!(vertex_components(&triangles, fixture.points.len()).0, 2);
}

#[test]
fn only_the_linked_patch_of_three_is_stitched() {
    // The trimmed seam fixture plus patch 2, overlapping the owner's left
    // columns at the same depth but without any fusion link: patches 0 and 1
    // become one surface, patch 2 stays apart and untouched.
    let (mut fixture, owner, lower) = trimmed_seam_fixture();
    let third = push_grid(&mut fixture, &[-2.3, -1.8, -1.3], &SEAM_ROWS, 5.0, 2);
    fixture.cameras.push(Some(identity_camera(-1.5)));
    let third_vertices: BTreeSet<usize> = third.iter().flatten().copied().collect();

    let (triangles, stats) = fixture.merge();
    assert_eq!(stats.trimmed_seam_triangles, 4, "{stats:?}");
    assert_eq!(stats.retained_by_group[2], 8, "{stats:?}");
    let (components, roots) = vertex_components(&triangles, fixture.points.len());
    assert_eq!(components, 2, "{stats:?}");
    assert_eq!(roots[owner[1][4]], roots[lower[1][1]]);
    assert_ne!(roots[owner[1][0]], roots[third[1][0]]);
    let stitches = fixture.new_triangles(&triangles);
    assert!(!stitches.is_empty());
    assert_eq!(stats.stitched_seam_triangles, stitches.len(), "{stats:?}");
    assert!(stitches
        .iter()
        .all(|t| { [t.a, t.b, t.c].iter().all(|v| !third_vertices.contains(v)) }));
}

/// Unlike the retained-vertex gap fixture above, the lower patch's remaining
/// column crosses the owner boundary. Its intersection lies inside source
/// edges/triangles, so keeping whole triangles duplicates observed coverage.
#[test]
fn a_partial_overlap_seam_preserves_the_union_without_double_coverage() {
    let mut fixture = SeamFixture::default();
    let owner = push_grid(&mut fixture, &OWNER_XS, &SEAM_ROWS, 5.0, 0);
    let lower = push_grid(
        &mut fixture,
        &[-0.46, -0.04, 0.46, 0.96],
        &SEAM_ROWS,
        5.0,
        1,
    );
    fixture.pairs = (0..SEAM_ROWS.len())
        .map(|row| (owner[row][3], lower[row][0]))
        .collect();
    fixture.cameras = vec![Some(identity_camera(0.0)), Some(identity_camera(0.4))];
    let original_positions: Vec<_> = fixture.points.iter().map(|p| (p.x, p.y, p.z)).collect();
    // Translated to the owned seam (owner decision 2026-10-17): the merge may
    // append lineage-carrying derived vertices, so the geometric oracle is
    // evaluated over the OUTPUT point buffer.
    let output = merge_fused_patches_owned(
        fixture.points.clone(),
        fixture.triangles.clone(),
        &fixture.membership,
        &fixture.pairs,
        &fixture.cameras,
        &fixture.origins,
    )
    .expect("supported linked observed overlap");
    let stats = &output.stats;
    assert!(
        stats.fused_pairs > 0,
        "requires a real accepted overlap link"
    );
    assert!(output.points.len() >= original_positions.len());
    assert_eq!(
        output.points[..original_positions.len()]
            .iter()
            .map(|p| (p.x, p.y, p.z))
            .collect::<Vec<_>>(),
        original_positions,
        "the oracle's immutable pre-clip geometry must not be rewritten"
    );
    assert_eq!(
        output.derived_vertices.len(),
        output.points.len() - original_positions.len(),
        "every appended point carries lineage"
    );
    assert!(output
        .triangles
        .iter()
        .all(|t| [t.a, t.b, t.c].iter().all(|&v| v < output.points.len())));
    // This independent positive-area oracle fails the old implementation on
    // actual remaining owner/lower overlap, rather than accepting connectivity.
    assert_tiles_owner_image_over(&fixture, &output.points, &output.triangles, -1.84, 0.96);
    assert_eq!(
        vertex_components(&output.triangles, output.points.len()).0,
        1
    );
}

/// Rows of an owner finer than the lower patch: each trimmed seam triangle
/// then offers more owner boundary vertices than a stitch may use
/// (`MAX_SEAM_VERTICES`), so stitches cannot close the gap.
const FINE_ROWS: [f32; 11] = [-1.0, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0];

/// [`trimmed_seam_fixture`] with a finer owner: the seam column of patch 1
/// (x ∈ [-0.46, 0.04]) is still at least 80 % owned and trimmed, but no
/// stitch covers it.
fn unstitchable_seam_fixture() -> (SeamFixture, Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let mut fixture = SeamFixture::default();
    let owner = push_grid(&mut fixture, &OWNER_XS, &FINE_ROWS, 5.0, 0);
    let lower = push_grid(&mut fixture, &[-0.46, 0.04, 0.54, 1.04], &SEAM_ROWS, 5.0, 1);
    fixture.pairs = (0..SEAM_ROWS.len())
        .map(|row| (owner[5 * row][3], lower[row][0]))
        .collect();
    fixture.cameras = vec![Some(identity_camera(0.0)), Some(identity_camera(0.4))];
    (fixture, owner, lower)
}

fn owned_merge(fixture: &SeamFixture) -> OwnedMerge {
    merge_fused_patches_owned(
        fixture.points.clone(),
        fixture.triangles.clone(),
        &fixture.membership,
        &fixture.pairs,
        &fixture.cameras,
        &fixture.origins,
    )
    .expect("verifiable owned merge")
}

#[test]
fn hybrid_clip_connects_a_trimmed_seam_no_stitch_covers() {
    let (fixture, owner, lower) = unstitchable_seam_fixture();
    // Precondition: the borrowed merge (remove and stitch only) trims the
    // seam column and leaves the gap open.
    let (removed, stats) = fixture.merge();
    assert_eq!(stats.trimmed_seam_triangles, 4, "{stats:?}");
    assert_eq!(stats.hybrid_clipped_seam_triangles, 0, "{stats:?}");
    assert_eq!(
        vertex_components(&removed, fixture.points.len()).0,
        2,
        "{stats:?}"
    );

    let output = owned_merge(&fixture);
    let stats = &output.stats;
    assert!(stats.hybrid_clipped_seam_triangles > 0, "{stats:?}");
    assert_eq!(stats.hybrid_clip_failures, 0, "{stats:?}");
    assert_eq!(
        stats.trimmed_seam_triangles,
        4 - stats.hybrid_clipped_seam_triangles,
        "{stats:?}"
    );
    assert_eq!(stats.conformance_failures, 0, "{stats:?}");
    // Observed points are immutable; appended ones carry lineage.
    assert_eq!(&output.points[..fixture.points.len()], &fixture.points[..]);
    assert_eq!(
        output.derived_vertices.len(),
        output.points.len() - fixture.points.len()
    );
    // One connected surface that tiles the observed rectangle exactly once.
    assert_eq!(
        vertex_components(&output.triangles, output.points.len()).0,
        1,
        "{stats:?}"
    );
    let [left, right] = [owner[0][0], lower[0][3]].map(|v| f64::from(fixture.points[v].x));
    assert_tiles_owner_image_over(&fixture, &output.points, &output.triangles, left, right);
    let diagnostic = stats.diagnostic(2);
    assert!(
        diagnostic.contains(&format!(
            "{} trimmed seam triangle(s) whose unowned area no stitch covered (hybrid clips)",
            stats.hybrid_clipped_seam_triangles
        )),
        "{diagnostic}"
    );
}

#[test]
fn hybrid_clipping_is_deterministic() {
    let (fixture, _, _) = unstitchable_seam_fixture();
    let (first, second) = (owned_merge(&fixture), owned_merge(&fixture));
    assert_eq!(signature(&first.triangles), signature(&second.triangles));
    assert_eq!(first.points, second.points);
    assert_eq!(first.derived_vertices, second.derived_vertices);
    assert_eq!(first.stats, second.stats);
}

#[test]
fn a_stitched_seam_is_not_hybrid_clipped_and_creates_no_points() {
    // Stitches cover the trimmed seam of the coarse fixture, so the owned
    // merge keeps remove-and-stitch: no clip, no derived point.
    let (fixture, owner, lower) = trimmed_seam_fixture();
    let output = owned_merge(&fixture);
    let stats = &output.stats;
    assert_eq!(stats.hybrid_clipped_seam_triangles, 0, "{stats:?}");
    assert_eq!(stats.trimmed_seam_triangles, 4, "{stats:?}");
    assert!(stats.stitched_seam_triangles > 0, "{stats:?}");
    assert_eq!(output.points.len(), fixture.points.len());
    assert!(output.derived_vertices.is_empty());
    assert_eq!(
        vertex_components(&output.triangles, output.points.len()).0,
        1
    );
    let [left, right] = [owner[0][0], lower[0][3]].map(|v| f64::from(fixture.points[v].x));
    assert_tiles_owner_image(&fixture, &output.triangles, left, right);
}

#[test]
fn a_hybrid_clip_that_would_mix_evidence_origins_leaves_the_seam_removed() {
    // The owner's boundary column alternates evidence origins, so every
    // crossing a hybrid clip would derive on an owner edge joins corners of
    // different origins. Those clips fail closed: the seam stays removed
    // (and trimmed), no point is derived, and the merge is still published.
    let (mut fixture, owner, _) = unstitchable_seam_fixture();
    for row in owner.iter().skip(1).step_by(2) {
        fixture.origins[row[4]] = Some(crate::EvidenceOrigin::RevalidatedCompletion);
    }
    let output = owned_merge(&fixture);
    let stats = &output.stats;
    assert!(stats.hybrid_clip_failures > 0, "{stats:?}");
    assert_eq!(
        stats.hybrid_clipped_seam_triangles + stats.hybrid_clip_failures,
        4,
        "{stats:?}"
    );
    assert_eq!(
        stats.trimmed_seam_triangles, stats.hybrid_clip_failures,
        "{stats:?}"
    );
    for derived in &output.derived_vertices {
        let mut origins: Vec<_> = derived
            .source_corners
            .iter()
            .zip(derived.barycentric)
            .filter(|(_, weight)| *weight > 0.0)
            .map(|(&corner, _)| fixture.origins[corner])
            .collect();
        origins.dedup();
        assert_eq!(origins.len(), 1, "{derived:?}");
    }
}

mod derived_vertices;

#[test]
fn the_diagnostic_reports_every_count_beside_its_own_text() {
    let stats = MergeStats {
        fused_pairs: 1,
        shared_vertices: 2,
        cross_reference_triangles: 3,
        removed_duplicate_triangles: 4,
        remaining_overlap_triangles: 5,
        provenance_separated_pairs: 6,
        trimmed_seam_triangles: 7,
        trimmed_seam_area_share: 0.0812,
        stitched_seam_triangles: 9,
        uncalibrated_patch_pairs: vec![(0, 1); 10],
        retained_by_group: vec![11],
        patch_components: 12,
        meshed_patches: 13,
        max_postings_per_query: 14,
        posting_bound_hits: 15,
        clipping_budget_exhausted: 16,
        clipped_overlap_triangles: 17,
        hybrid_clipped_seam_triangles: 18,
        hybrid_clip_failures: 19,
        clip_pieces: 20,
        derived_vertices: 21,
        unclipped_overlap_triangles: 22,
        conformed_triangles: 23,
        conformance_failures: 24,
        pinched_conformed_triangles: 25,
        triangle_sources: Vec::new(),
    };
    assert_eq!(stats.diagnostic(26), "Overlapping reference patches: 1 fused seam pair(s) became shared vertices (2 shared vertices, 3 cross-reference triangles) and 6 kept separate vertices because their endpoints carry different evidence origins; 4 duplicated overlap triangle(s) were dropped in favour of the patch already meshing that surface, 7 of them seam triangles owned only in part, trimming 8.12% of the accepted mesh area; 9 seam stitch triangle(s) over existing vertices closed the gaps trimmed seams left, only where the removed triangles observed the surface at the owner's depth; and 5 partially overlapping triangle(s) were retained to preserve supported geometry. 10 linked patch pair(s) had too few anchored overlap samples to calibrate their relative depth scale and were compared uncalibrated. 15 candidate lookup(s) hit the posting bound of 512 owner triangles (at most 14 processed by one lookup) and 16 triangle(s) exhausted the clipping budget of 128 fragments; both were retained unjudged. 13 of 26 camera-support group(s) carry triangles, forming 12 connected patch component(s). 17 partially owned overlap triangle(s) and 18 trimmed seam triangle(s) whose unowned area no stitch covered (hybrid clips) were clipped against their owner at the same depth into 20 remainder triangle(s), deriving 21 vertex(es) on owner edges with source-triangle and barycentric lineage (derived geometry, not new observations) and splitting 23 triangle(s) at them so no vertex lies inside another edge (25 of them pinched at a vertex recorded inside two of their edges); 22 overlap triangle(s) could not be clipped verifiably and were kept whole, and 19 hybrid clip(s) could not be verified and stayed removed. Only fusion-accepted pairs were merged; no observed vertex was created or moved, and gaps no patch observed stay open.");
}
