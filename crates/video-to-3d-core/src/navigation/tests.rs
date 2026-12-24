use super::*;
use crate::coarse_collision::{CoarseColliderOptions, ColliderExclusions};

fn b(min: [f32; 3], max: [f32; 3]) -> ColliderBox {
    ColliderBox { min, max }
}

fn body(
    id: &str,
    role: AssetRole,
    source: ColliderSource,
    provenance: SceneProvenance,
    boxes: Vec<ColliderBox>,
) -> PhysicsBody {
    PhysicsBody {
        asset_id: id.into(),
        role,
        source,
        provenance: BTreeSet::from([provenance]),
        visual_bounds: bounds_of(&boxes),
        boxes,
        surface_tolerance: 0.0,
    }
}

fn object(id: &str, collider: ColliderBox) -> PhysicsBody {
    body(
        id,
        AssetRole::EditableObject,
        ColliderSource::LocalDerived,
        SceneProvenance::GeometricMultiView,
        vec![collider],
    )
}

/// Two observed rooms joined by a doorway, with a crate in the doorway, a
/// floating chair, two interpenetrating boxes, a lamp whose collider is offset
/// from its visual, and an unobserved floor patch.
fn room(with_crate: bool) -> Vec<PhysicsBody> {
    let shell = body(
        "room-shell",
        AssetRole::Environment,
        ColliderSource::LocalDerived,
        SceneProvenance::GeometricMultiView,
        vec![
            b([0.0, -0.1, 0.0], [8.0, 0.0, 3.0]),
            b([0.0, -0.1, 3.0], [6.0, 0.0, 4.0]),
            b([7.0, -0.1, 3.0], [8.0, 0.0, 4.0]),
            b([4.0, -0.1, 0.0], [4.2, 2.5, 1.5]),
            b([4.0, -0.1, 2.5], [4.2, 2.5, 4.0]),
        ],
    );
    let mut lamp = object("lamp", b([6.5, 0.0, 1.5], [6.8, 1.5, 1.8]));
    lamp.visual_bounds = Some(b([6.0, 0.0, 1.0], [6.3, 1.5, 1.3]));
    let mut bodies = vec![
        shell,
        object("chair", b([1.0, 0.3, 1.0], [1.5, 1.2, 1.5])),
        object("table", b([1.0, 0.0, 2.5], [2.5, 0.75, 3.5])),
        object("box-a", b([2.8, 0.0, 0.5], [3.4, 0.5, 1.1])),
        object("box-b", b([3.1, 0.0, 0.8], [3.7, 0.5, 1.4])),
        lamp,
    ];
    if with_crate {
        bodies.push(object("crate", b([3.9, 0.0, 1.5], [4.3, 0.6, 2.5])));
    }
    bodies
}

/// An observed courtyard with an unobserved fountain area, ringed by
/// generated-world ground, with an observed corner building and a bench.
fn courtyard() -> Vec<PhysicsBody> {
    let ground = body(
        "courtyard-ground",
        AssetRole::Environment,
        ColliderSource::LocalDerived,
        SceneProvenance::GeometricMultiView,
        vec![
            b([0.0, -0.1, 0.0], [10.0, 0.0, 4.0]),
            b([0.0, -0.1, 6.0], [10.0, 0.0, 10.0]),
            b([0.0, -0.1, 4.0], [4.0, 0.0, 6.0]),
            b([6.0, -0.1, 4.0], [10.0, 0.0, 6.0]),
        ],
    );
    let generated = body(
        "generated-surroundings",
        AssetRole::Environment,
        ColliderSource::GeneratedWorld,
        SceneProvenance::GenerativeCompletion,
        vec![
            b([-4.0, -0.1, -4.0], [14.0, 0.0, 0.0]),
            b([-4.0, -0.1, 10.0], [14.0, 0.0, 14.0]),
            b([-4.0, -0.1, 0.0], [0.0, 0.0, 10.0]),
            b([10.0, -0.1, 0.0], [14.0, 0.0, 10.0]),
        ],
    );
    let building = body(
        "building",
        AssetRole::Environment,
        ColliderSource::LocalDerived,
        SceneProvenance::RevalidatedCompletion,
        vec![b([7.0, -0.1, 7.0], [10.0, 6.0, 10.0])],
    );
    vec![
        ground,
        generated,
        building,
        object("bench", b([2.0, 0.0, 2.0], [3.5, 0.45, 2.5])),
    ]
}

fn room_report(with_crate: bool) -> NavigationReport {
    NavigationReport::build(
        &room(with_crate),
        SceneUnit::Meters,
        NavigationOptions::metric(),
    )
    .unwrap()
}

fn courtyard_report() -> NavigationReport {
    let options = NavigationOptions {
        cell_size: 0.25,
        ..NavigationOptions::metric()
    };
    NavigationReport::build(&courtyard(), SceneUnit::Meters, options).unwrap()
}

fn floor_regions(report: &NavigationReport) -> Vec<&WalkableRegion> {
    report
        .regions
        .iter()
        .filter(|region| region.bounds.max[1].abs() < 1e-6 && region.cells > 10)
        .collect()
}

fn span_at(report: &NavigationReport, x: f32, z: f32) -> Vec<&NavigationSpan> {
    let cell = report.cell_size.unwrap();
    let origin = report.grid_origin.unwrap();
    let column = [
        ((x - origin[0]) / cell).floor() as u32,
        ((z - origin[1]) / cell).floor() as u32,
    ];
    report
        .spans
        .iter()
        .filter(|span| span.column == column)
        .collect()
}

#[test]
fn room_diagnostics_name_the_objects_and_regions() {
    let report = room_report(true);
    let floors = floor_regions(&report);
    assert_eq!(
        floors.len(),
        2,
        "the crate splits the two rooms: {floors:?}"
    );
    let ids: Vec<usize> = floors.iter().map(|region| region.id).collect();

    let mut kinds = Vec::new();
    for diagnostic in &report.diagnostics {
        match diagnostic {
            PlausibilityDiagnostic::FloatingObject {
                asset, gap, below, ..
            } => {
                assert_eq!(asset, "chair");
                assert!((gap.unwrap() - 0.3).abs() < 1e-5);
                assert_eq!(below.as_deref(), Some("room-shell"));
                kinds.push("floating");
            }
            PlausibilityDiagnostic::ColliderMismatch { asset, iou, .. } => {
                assert_eq!(asset, "lamp");
                assert!(*iou < 0.01);
                kinds.push("mismatch");
            }
            PlausibilityDiagnostic::BlockedNavigation {
                asset,
                separated_regions,
                region,
                ..
            } => {
                assert_eq!(asset, "crate");
                assert!(ids.iter().all(|id| separated_regions.contains(id)));
                assert!(region.min[2] >= 1.5 - 1e-4 && region.max[2] <= 2.5 + 1e-4);
                kinds.push("blocked");
            }
            PlausibilityDiagnostic::ImpossibleIntersection { assets, depth, .. } => {
                assert_eq!(assets, &["box-a".to_owned(), "box-b".to_owned()]);
                assert!((depth - 0.3).abs() < 1e-5);
                kinds.push("intersection");
            }
        }
    }
    kinds.sort();
    assert_eq!(kinds, ["blocked", "floating", "intersection", "mismatch"]);
    let text = report.diagnostic();
    assert!(text.contains("blocking navigation: crate"), "{text}");
    assert!(text.contains("floating: chair"), "{text}");
}

#[test]
fn removing_the_crate_reconnects_the_rooms() {
    let report = room_report(false);
    assert_eq!(floor_regions(&report).len(), 1);
    assert!(!report
        .diagnostics
        .iter()
        .any(|d| matches!(d, PlausibilityDiagnostic::BlockedNavigation { .. })));
}

#[test]
fn unobserved_floor_and_obstructed_cells_are_never_walkable() {
    let report = room_report(true);
    // The floor hole has no support at all, so no span is invented there.
    assert!(span_at(&report, 6.5, 3.5).is_empty());
    // Next to the hole the agent radius erodes the floor.
    assert!(span_at(&report, 5.95, 3.5)
        .iter()
        .all(|span| span.state == SpanState::Eroded));
    // Under the table the floor is blocked by the table, and the table top is a
    // separate region one step too high.
    let under = span_at(&report, 1.75, 3.0);
    assert!(under.iter().any(|span| matches!(
        &span.state,
        SpanState::Blocked { by } if by == &["table".to_owned()]
    )));
    assert!(under.iter().any(|span| (span.height - 0.75).abs() < 1e-5
        && matches!(span.state, SpanState::Walkable { .. })));
    // Walls block the floor they stand on.
    assert!(span_at(&report, 4.1, 0.5).iter().all(|span| span.height > 2.0
        || matches!(&span.state, SpanState::Blocked { by } if by == &["room-shell".to_owned()])));
}

#[test]
fn courtyard_keeps_generated_world_support_separate_from_observed() {
    let report = courtyard_report();
    assert!(report.diagnostics.is_empty(), "{:?}", report.diagnostics);
    assert!(report.walkable_observed_cells > 0 && report.walkable_inferred_cells > 0);
    assert_eq!(report.sources["local_derived"], 3);
    assert_eq!(report.sources["generated_world"], 1);
    let ground = floor_regions(&report);
    assert_eq!(ground.len(), 1, "observed and generated ground connect");
    let ground = ground[0];
    assert!(ground.observed_cells > 0 && ground.inferred_cells > 0);
    assert_eq!(
        ground.sources,
        BTreeSet::from([ColliderSource::LocalDerived, ColliderSource::GeneratedWorld])
    );
    assert!(ground
        .provenance
        .contains(&SceneProvenance::GenerativeCompletion));
    let class = |x, z| match &span_at(&report, x, z)[0].state {
        SpanState::Walkable { class, .. } => Some(*class),
        _ => None,
    };
    assert_eq!(class(1.0, 1.0), Some(WalkableClass::Observed));
    assert_eq!(class(-2.0, -2.0), Some(WalkableClass::Inferred));
    // The unobserved fountain area is not walkable free space.
    assert!(span_at(&report, 5.0, 5.0).is_empty());
    // The building roof is not reachable from the ground.
    assert!(report
        .regions
        .iter()
        .filter(|region| region.support == ["building".to_owned()])
        .all(|region| region.id != ground.id));
}

#[test]
fn generated_world_bodies_cannot_claim_observed_provenance() {
    let mut bodies = courtyard();
    bodies[1]
        .provenance
        .insert(SceneProvenance::GeometricMultiView);
    let error = NavigationReport::build(&bodies, SceneUnit::Meters, NavigationOptions::metric())
        .unwrap_err();
    assert!(error.contains("generated-surroundings"), "{error}");
}

#[test]
fn invalid_options_are_rejected() {
    let options = NavigationOptions {
        cell_size: 0.0,
        ..NavigationOptions::metric()
    };
    assert!(NavigationReport::build(&room(true), SceneUnit::Meters, options).is_err());
}

#[test]
fn coarse_collider_navigation_uses_the_downward_camera_frame() {
    // Raw reconstruction frame: +Y is down, so a floor below the camera has
    // larger Y and its walkable top is the slab's minimum Y.
    let collider = CoarseCollider {
        schema_version: 1,
        role: crate::coarse_collision::COLLIDER_ROLE,
        options: CoarseColliderOptions::default(),
        accepted_triangles: 2,
        source_triangles: 2,
        excluded: ColliderExclusions::default(),
        cell_size: Some(0.1),
        occupied_cells: 400,
        box_count: 1,
        max_surface_offset: Some(0.17),
        boxes: vec![b([-1.0, 1.0, 1.0], [1.0, 1.1, 3.0])],
    };
    let report = NavigationReport::from_coarse_collider(&collider);
    assert_eq!(report.unit, SceneUnit::ArbitraryMonocular);
    assert_eq!(report.regions.len(), 1);
    let region = &report.regions[0];
    assert!((region.bounds.min[1] - 1.0).abs() < 1e-6);
    // 20 x 20 cells minus the one-cell eroded border.
    assert_eq!(region.observed_cells, 18 * 18);
    assert!(report
        .diagnostic()
        .contains("relative to the collider cell"));

    let empty = CoarseCollider {
        cell_size: None,
        boxes: Vec::new(),
        box_count: 0,
        ..collider
    };
    let report = NavigationReport::from_coarse_collider(&empty);
    assert!(report.regions.is_empty() && report.spans.is_empty());
    assert!(report.diagnostic().contains("no free space is assumed"));
}

#[test]
fn navigation_previews_match_the_checked_in_fixtures() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/navigation");
    for (name, report) in [
        ("room", room_report(true)),
        ("courtyard", courtyard_report()),
    ] {
        let svg = report.preview_svg();
        let path = dir.join(format!("{name}.svg"));
        if std::env::var_os("UPDATE_NAVIGATION_PREVIEWS").is_some() {
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(&path, &svg).unwrap();
        }
        let expected = std::fs::read_to_string(&path).unwrap_or_else(|error| {
            panic!(
                "{}: {error}; regenerate with UPDATE_NAVIGATION_PREVIEWS=1",
                path.display()
            )
        });
        assert_eq!(
            svg, expected,
            "{name} preview changed; regenerate with UPDATE_NAVIGATION_PREVIEWS=1"
        );
    }
}
