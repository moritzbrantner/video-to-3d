//! Walkable surfaces and physical-plausibility diagnostics from collision geometry.
//!
//! Navigation reads collision bodies only; visual meshes never become walkable
//! surfaces. Each body carries its asset id, role, collider source (locally
//! derived, generated world, authored) and every provenance class it may contain,
//! so locally derived and generated-world colliders coexist without one being
//! relabeled as the other.
//!
//! Walkability is a column grid over the horizontal plane:
//! 1. Support: a cell is supported at height `h` only when the tops of collider
//!    boxes at `h` cover the whole cell. Partial coverage, holes, and cells with
//!    no collider stay unsupported; nothing is interpolated across gaps.
//! 2. Clearance: any collider (of any provenance) overlapping the column between
//!    `h` and `h + agent.height` blocks the cell and is recorded as the obstruction.
//! 3. Erosion: a walkable cell needs walkable neighbors within `agent.radius`
//!    (square neighborhood, step-compatible); the grid border counts as unknown.
//! 4. Regions: walkable cells connect to their four neighbors within `agent.max_step`.
//!
//! Support is labelled `observed` only when every supporting body is observed
//! geometry or authored; learned, generative, and estimated colliders yield
//! `inferred` walkable cells that are counted and shown separately.
//!
//! Plausibility diagnostics name the assets and the scene-frame region involved:
//! floating editable objects, editable objects whose collider disagrees with
//! their visual bounds, editable objects that separate walkable regions, and
//! editable objects that interpenetrate each other. Object/environment
//! interpenetration is not reported: a locally derived environment collider may
//! contain the observed object itself.

use crate::coarse_collision::{CoarseCollider, ColliderBox};
use crate::scene_model::{AssetRole, SceneProvenance, SceneUnit};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

pub const NAVIGATION_SCHEMA_VERSION: u32 = 1;

/// Direction of "up" in the frame the boxes are expressed in. The assembled
/// scene frame is `+Y` up; the raw reconstruction (camera) frame is `+Y` down.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VerticalAxis {
    PositiveY,
    NegativeY,
}

impl VerticalAxis {
    fn sign(self) -> f64 {
        match self {
            Self::PositiveY => 1.0,
            Self::NegativeY => -1.0,
        }
    }
}

/// Navigating agent, in scene units.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct NavigationAgent {
    pub height: f32,
    pub radius: f32,
    pub max_step: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct NavigationOptions {
    pub up: VerticalAxis,
    /// Horizontal grid cell edge, in scene units.
    pub cell_size: f32,
    /// The cell grows when either horizontal axis would exceed this many cells.
    pub max_cells_per_axis: u32,
    pub agent: NavigationAgent,
    /// Largest gap below an editable object that still counts as resting.
    pub support_gap: f32,
    /// Interpenetration depth tolerated between two editable objects.
    pub penetration_tolerance: f32,
    /// Smallest visual/collider bounding-box IoU that is not a mismatch.
    pub min_visual_collider_iou: f32,
}

impl NavigationOptions {
    /// Metric defaults for an adult walking agent in a `+Y`-up frame.
    pub fn metric() -> Self {
        Self {
            up: VerticalAxis::PositiveY,
            cell_size: 0.1,
            max_cells_per_axis: 256,
            agent: NavigationAgent {
                height: 1.8,
                radius: 0.2,
                max_step: 0.3,
            },
            support_gap: 0.05,
            penetration_tolerance: 0.02,
            min_visual_collider_iou: 0.5,
        }
    }

    /// Defaults for a frame without metric scale: every length is a multiple
    /// of `cell` (typically the coarse-collider cell). The agent is six cells
    /// tall, one cell wide, and climbs one cell.
    pub fn relative_to_cell(up: VerticalAxis, cell: f32) -> Self {
        Self {
            up,
            cell_size: cell,
            max_cells_per_axis: 128,
            agent: NavigationAgent {
                height: 6.0 * cell,
                radius: cell,
                max_step: cell,
            },
            support_gap: 0.5 * cell,
            penetration_tolerance: 0.2 * cell,
            min_visual_collider_iou: 0.5,
        }
    }

    fn validate(&self) -> Result<(), String> {
        let lengths = [
            ("cell_size", self.cell_size),
            ("agent.height", self.agent.height),
        ];
        for (name, value) in lengths {
            if !(value.is_finite() && value > 0.0) {
                return Err(format!("navigation option `{name}` must be positive"));
            }
        }
        let non_negative = [
            ("agent.radius", self.agent.radius),
            ("agent.max_step", self.agent.max_step),
            ("support_gap", self.support_gap),
            ("penetration_tolerance", self.penetration_tolerance),
        ];
        for (name, value) in non_negative {
            if !(value.is_finite() && value >= 0.0) {
                return Err(format!("navigation option `{name}` must be non-negative"));
            }
        }
        if !(0.0..=1.0).contains(&self.min_visual_collider_iou) {
            return Err("navigation option `min_visual_collider_iou` must be in [0, 1]".into());
        }
        if self.max_cells_per_axis == 0 {
            return Err("navigation option `max_cells_per_axis` must be positive".into());
        }
        Ok(())
    }
}

/// Where a body's collider data came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ColliderSource {
    /// Derived in this project from accepted local evidence.
    LocalDerived,
    /// Supplied with a generated-world bundle.
    GeneratedWorld,
    /// Authored or imported by a user.
    Authored,
}

/// One collision body in the navigation frame.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PhysicsBody {
    pub asset_id: String,
    pub role: AssetRole,
    pub source: ColliderSource,
    /// Every provenance class the collider may contain.
    pub provenance: BTreeSet<SceneProvenance>,
    pub boxes: Vec<ColliderBox>,
    /// How far the collider may extend beyond the surface it stands for.
    pub surface_tolerance: f32,
    /// Bounds of the visual representation, when the body has one.
    pub visual_bounds: Option<ColliderBox>,
}

impl PhysicsBody {
    /// The locally derived environment collider of one reconstruction. It
    /// contains only observed geometry (geometric multi-view or revalidated).
    pub fn local_environment(asset_id: impl Into<String>, collider: &CoarseCollider) -> Self {
        Self {
            asset_id: asset_id.into(),
            role: AssetRole::Environment,
            source: ColliderSource::LocalDerived,
            provenance: BTreeSet::from([
                SceneProvenance::GeometricMultiView,
                SceneProvenance::RevalidatedCompletion,
            ]),
            boxes: collider.boxes.clone(),
            surface_tolerance: collider.max_surface_offset.unwrap_or(0.0),
            visual_bounds: None,
        }
    }

    fn observed(&self) -> bool {
        !self.provenance.is_empty()
            && self.provenance.iter().all(|provenance| {
                provenance.is_observed_geometry() || *provenance == SceneProvenance::Authored
            })
    }

    fn validate(&self) -> Result<(), String> {
        if self.provenance.is_empty() {
            return Err(format!("body `{}` has no provenance", self.asset_id));
        }
        if self.source == ColliderSource::GeneratedWorld
            && self
                .provenance
                .iter()
                .any(|provenance| provenance.is_observed_geometry())
        {
            return Err(format!(
                "generated-world body `{}` cannot claim observed provenance",
                self.asset_id
            ));
        }
        if !(self.surface_tolerance.is_finite() && self.surface_tolerance >= 0.0) {
            return Err(format!(
                "body `{}` surface tolerance must be non-negative",
                self.asset_id
            ));
        }
        let valid = |b: &ColliderBox| {
            (0..3).all(|axis| {
                b.min[axis].is_finite() && b.max[axis].is_finite() && b.min[axis] <= b.max[axis]
            })
        };
        if !self.boxes.iter().chain(&self.visual_bounds).all(valid) {
            return Err(format!(
                "body `{}` has a non-finite or inverted box",
                self.asset_id
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WalkableClass {
    Observed,
    Inferred,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case", tag = "state")]
pub enum SpanState {
    Walkable {
        class: WalkableClass,
        region: usize,
    },
    /// Supported but within `agent.radius` of unknown or unwalkable cells.
    Eroded,
    /// Supported but without clearance; lists the obstructing assets.
    Blocked {
        by: Vec<String>,
    },
}

/// One supported level of a grid column.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct NavigationSpan {
    pub column: [u32; 2],
    /// Height of the support along the up axis.
    pub height: f32,
    pub support: Vec<String>,
    #[serde(flatten)]
    pub state: SpanState,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct WalkableRegion {
    pub id: usize,
    pub cells: usize,
    pub observed_cells: usize,
    pub inferred_cells: usize,
    pub area: f32,
    pub support: Vec<String>,
    pub provenance: BTreeSet<SceneProvenance>,
    pub sources: BTreeSet<ColliderSource>,
    /// Scene-frame bounds of the walkable cells at their support height.
    pub bounds: ColliderBox,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum PlausibilityDiagnostic {
    /// An editable object rests more than `support_gap` above anything below
    /// it, or nothing at all lies below it (`gap` and `below` are `None`).
    FloatingObject {
        asset: String,
        gap: Option<f32>,
        below: Option<String>,
        region: ColliderBox,
    },
    /// Collider and visual bounds disagree.
    ColliderMismatch {
        asset: String,
        iou: f32,
        center_offset: f32,
        collider: ColliderBox,
        visual: ColliderBox,
    },
    /// An editable object blocks cells adjacent to two or more walkable regions.
    BlockedNavigation {
        asset: String,
        blocked_cells: usize,
        separated_regions: Vec<usize>,
        region: ColliderBox,
    },
    /// Two editable objects interpenetrate beyond the tolerance.
    ImpossibleIntersection {
        assets: [String; 2],
        depth: f32,
        region: ColliderBox,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct NavigationReport {
    pub schema_version: u32,
    pub options: NavigationOptions,
    pub unit: SceneUnit,
    /// Effective cell edge after the `max_cells_per_axis` bound.
    pub cell_size: Option<f32>,
    /// Horizontal grid origin (`x`, `z`) and size in cells.
    pub grid_origin: Option<[f32; 2]>,
    pub grid_cells: [u32; 2],
    pub bodies: usize,
    pub sources: BTreeMap<String, usize>,
    pub walkable_observed_cells: usize,
    pub walkable_inferred_cells: usize,
    pub eroded_cells: usize,
    pub blocked_cells: usize,
    pub regions: Vec<WalkableRegion>,
    pub diagnostics: Vec<PlausibilityDiagnostic>,
    #[serde(skip)]
    pub spans: Vec<NavigationSpan>,
}

/// Box in height space: `x`, `z` horizontal and `low..high` along up.
#[derive(Clone, Copy, Debug)]
struct HBox {
    x: [f64; 2],
    z: [f64; 2],
    low: f64,
    high: f64,
    body: usize,
}

impl HBox {
    fn new(b: &ColliderBox, sign: f64, body: usize) -> Self {
        let (a, c) = (sign * f64::from(b.min[1]), sign * f64::from(b.max[1]));
        Self {
            x: [f64::from(b.min[0]), f64::from(b.max[0])],
            z: [f64::from(b.min[2]), f64::from(b.max[2])],
            low: a.min(c),
            high: a.max(c),
            body,
        }
    }

    fn overlaps_area(&self, x: [f64; 2], z: [f64; 2], eps: f64) -> bool {
        self.x[0] < x[1] - eps
            && self.x[1] > x[0] + eps
            && self.z[0] < z[1] - eps
            && self.z[1] > z[0] + eps
    }

    fn covers(&self, x: f64, z: f64, eps: f64) -> bool {
        self.x[0] - eps <= x && x <= self.x[1] + eps && self.z[0] - eps <= z && z <= self.z[1] + eps
    }
}

struct Grid {
    origin: [f64; 2],
    cell: f64,
    dims: [usize; 2],
}

impl Grid {
    fn column(&self, i: usize, j: usize) -> ([f64; 2], [f64; 2]) {
        let x0 = self.origin[0] + i as f64 * self.cell;
        let z0 = self.origin[1] + j as f64 * self.cell;
        ([x0, x0 + self.cell], [z0, z0 + self.cell])
    }

    fn range(&self, low: f64, high: f64, axis: usize) -> (usize, usize) {
        let to = |v: f64| ((v - self.origin[axis]) / self.cell).floor();
        let a = to(low).max(0.0) as usize;
        let b = (to(high).max(0.0) as usize).min(self.dims[axis] - 1);
        (a.min(self.dims[axis] - 1), b)
    }
}

#[derive(Clone)]
struct Span {
    height: f64,
    support: BTreeSet<usize>,
    blocked_by: BTreeSet<usize>,
    walkable: bool,
    region: Option<usize>,
}

impl NavigationReport {
    pub fn build(
        bodies: &[PhysicsBody],
        unit: SceneUnit,
        options: NavigationOptions,
    ) -> Result<Self, String> {
        options.validate()?;
        for body in bodies {
            body.validate()?;
        }
        let sign = options.up.sign();
        let boxes: Vec<HBox> = bodies
            .iter()
            .enumerate()
            .flat_map(|(index, body)| body.boxes.iter().map(move |b| HBox::new(b, sign, index)))
            .collect();
        let mut sources = BTreeMap::new();
        for body in bodies {
            let name = serde_json::to_value(body.source)
                .ok()
                .and_then(|value| value.as_str().map(str::to_owned))
                .unwrap_or_default();
            *sources.entry(name).or_insert(0) += 1;
        }
        let mut report = Self {
            schema_version: NAVIGATION_SCHEMA_VERSION,
            options,
            unit,
            cell_size: None,
            grid_origin: None,
            grid_cells: [0, 0],
            bodies: bodies.len(),
            sources,
            walkable_observed_cells: 0,
            walkable_inferred_cells: 0,
            eroded_cells: 0,
            blocked_cells: 0,
            regions: Vec::new(),
            diagnostics: Vec::new(),
            spans: Vec::new(),
        };
        report.object_diagnostics(bodies, &boxes, sign);
        let Some(grid) = fit_grid(&boxes, &options) else {
            return Ok(report);
        };
        report.cell_size = Some(grid.cell as f32);
        report.grid_origin = Some([grid.origin[0] as f32, grid.origin[1] as f32]);
        report.grid_cells = [grid.dims[0] as u32, grid.dims[1] as u32];

        let mut columns = support_spans(&grid, &boxes, &options);
        let max_step = f64::from(options.agent.max_step) + level_tolerance(grid.cell);
        erode(&grid, &mut columns, &options, max_step);
        let regions = connect(&grid, &mut columns, max_step);
        report.collect(bodies, &grid, &columns, regions, sign, max_step);
        Ok(report)
    }

    /// Walkability of one reconstruction's coarse collider, in the raw
    /// reconstruction frame (`+Y` down, scale arbitrary). Assumes the camera was
    /// held level, so gravity is along `+Y`.
    pub fn from_coarse_collider(collider: &CoarseCollider) -> Self {
        let Some(cell) = collider.cell_size else {
            return Self::build(
                &[],
                SceneUnit::ArbitraryMonocular,
                NavigationOptions::relative_to_cell(VerticalAxis::NegativeY, 1.0),
            )
            .expect("empty navigation is valid");
        };
        let body = PhysicsBody::local_environment("observed-environment", collider);
        Self::build(
            &[body],
            SceneUnit::ArbitraryMonocular,
            NavigationOptions::relative_to_cell(VerticalAxis::NegativeY, cell),
        )
        .expect("coarse collider boxes are finite and relative options are valid")
    }

    fn collect(
        &mut self,
        bodies: &[PhysicsBody],
        grid: &Grid,
        columns: &[Vec<Span>],
        region_count: usize,
        sign: f64,
        max_step: f64,
    ) {
        let cell = grid.cell;
        let names = |set: &BTreeSet<usize>| -> Vec<String> {
            set.iter()
                .map(|&body| bodies[body].asset_id.clone())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect()
        };
        let mut regions: Vec<Option<WalkableRegion>> = vec![None; region_count];
        for (index, spans) in columns.iter().enumerate() {
            let (i, j) = (index % grid.dims[0], index / grid.dims[0]);
            let (x, z) = grid.column(i, j);
            for span in spans {
                let state = if let Some(region) = span.region {
                    let observed = span.support.iter().all(|&body| bodies[body].observed());
                    let class = if observed {
                        self.walkable_observed_cells += 1;
                        WalkableClass::Observed
                    } else {
                        self.walkable_inferred_cells += 1;
                        WalkableClass::Inferred
                    };
                    let scene = scene_box(x, z, span.height, span.height, sign);
                    let entry = regions[region].get_or_insert_with(|| WalkableRegion {
                        id: region,
                        cells: 0,
                        observed_cells: 0,
                        inferred_cells: 0,
                        area: 0.0,
                        support: Vec::new(),
                        provenance: BTreeSet::new(),
                        sources: BTreeSet::new(),
                        bounds: scene,
                    });
                    entry.cells += 1;
                    if observed {
                        entry.observed_cells += 1;
                    } else {
                        entry.inferred_cells += 1;
                    }
                    entry.bounds = union(&entry.bounds, &scene);
                    for &body in &span.support {
                        entry
                            .provenance
                            .extend(bodies[body].provenance.iter().copied());
                        entry.sources.insert(bodies[body].source);
                        let name = &bodies[body].asset_id;
                        if !entry.support.contains(name) {
                            entry.support.push(name.clone());
                        }
                    }
                    SpanState::Walkable { class, region }
                } else if !span.blocked_by.is_empty() {
                    self.blocked_cells += 1;
                    SpanState::Blocked {
                        by: names(&span.blocked_by),
                    }
                } else {
                    self.eroded_cells += 1;
                    SpanState::Eroded
                };
                self.spans.push(NavigationSpan {
                    column: [i as u32, j as u32],
                    height: (span.height) as f32,
                    support: names(&span.support),
                    state,
                });
            }
        }
        self.regions = regions
            .into_iter()
            .flatten()
            .map(|mut region| {
                region.area = (region.cells as f64 * cell * cell) as f32;
                region.support.sort();
                region
            })
            .collect();

        // Editable objects that separate walkable regions.
        let reach = (f64::from(self.options.agent.radius) / cell - 1e-9)
            .ceil()
            .max(0.0) as isize
            + 1;
        let mut blocked: BTreeMap<usize, Vec<(usize, &Span)>> = BTreeMap::new();
        for (index, spans) in columns.iter().enumerate() {
            for span in spans.iter().filter(|span| span.region.is_none()) {
                for &body in &span.blocked_by {
                    if bodies[body].role == AssetRole::EditableObject {
                        blocked.entry(body).or_default().push((index, span));
                    }
                }
            }
        }
        for (body, cells) in blocked {
            let mut adjacent = BTreeSet::new();
            let mut bounds: Option<ColliderBox> = None;
            for &(index, span) in &cells {
                let (i, j) = (index % grid.dims[0], index / grid.dims[0]);
                let (x, z) = grid.column(i, j);
                let scene = scene_box(x, z, span.height, span.height, sign);
                bounds = Some(bounds.map_or(scene, |b| union(&b, &scene)));
                for (ni, nj) in neighborhood(grid, i, j, reach) {
                    for other in &columns[ni + nj * grid.dims[0]] {
                        if let Some(region) = other.region {
                            if (other.height - span.height).abs() <= max_step {
                                adjacent.insert(region);
                            }
                        }
                    }
                }
            }
            if adjacent.len() >= 2 {
                self.diagnostics
                    .push(PlausibilityDiagnostic::BlockedNavigation {
                        asset: bodies[body].asset_id.clone(),
                        blocked_cells: cells.len(),
                        separated_regions: adjacent.into_iter().collect(),
                        region: bounds.expect("blocked cells exist"),
                    });
            }
        }
    }

    fn object_diagnostics(&mut self, bodies: &[PhysicsBody], boxes: &[HBox], sign: f64) {
        let options = self.options;
        let eps = 1e-9;
        for (index, body) in bodies.iter().enumerate() {
            if body.role != AssetRole::EditableObject {
                continue;
            }
            let own: Vec<&HBox> = boxes.iter().filter(|b| b.body == index).collect();
            let Some(bottom) = own.iter().map(|b| b.low).min_by(f64::total_cmp) else {
                continue;
            };
            let tolerance = f64::from(options.penetration_tolerance + body.surface_tolerance);
            let support = boxes
                .iter()
                .filter(|other| other.body != index && other.high <= bottom + tolerance)
                .filter(|other| own.iter().any(|b| other.overlaps_area(b.x, b.z, eps)))
                .max_by(|a, b| a.high.total_cmp(&b.high));
            let region = own_bounds(&own, sign);
            match support {
                None => self
                    .diagnostics
                    .push(PlausibilityDiagnostic::FloatingObject {
                        asset: body.asset_id.clone(),
                        gap: None,
                        below: None,
                        region,
                    }),
                Some(below) => {
                    let gap = bottom - below.high;
                    let allowed = f64::from(
                        options.support_gap
                            + body.surface_tolerance
                            + bodies[below.body].surface_tolerance,
                    );
                    if gap > allowed {
                        self.diagnostics
                            .push(PlausibilityDiagnostic::FloatingObject {
                                asset: body.asset_id.clone(),
                                gap: Some(gap as f32),
                                below: Some(bodies[below.body].asset_id.clone()),
                                region,
                            });
                    }
                }
            }
        }

        for body in bodies
            .iter()
            .filter(|body| body.role == AssetRole::EditableObject)
        {
            let (Some(visual), Some(collider)) = (body.visual_bounds, bounds_of(&body.boxes))
            else {
                continue;
            };
            let pad = body.surface_tolerance + 1e-6;
            let iou = box_iou(&grow(&collider, pad), &grow(&visual, pad));
            if iou < options.min_visual_collider_iou {
                let center = |b: &ColliderBox| [0, 1, 2].map(|a| 0.5 * (b.min[a] + b.max[a]));
                let (a, b) = (center(&collider), center(&visual));
                let offset = (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt();
                self.diagnostics
                    .push(PlausibilityDiagnostic::ColliderMismatch {
                        asset: body.asset_id.clone(),
                        iou,
                        center_offset: offset,
                        collider,
                        visual,
                    });
            }
        }

        let objects: Vec<usize> = (0..bodies.len())
            .filter(|&index| bodies[index].role == AssetRole::EditableObject)
            .collect();
        for (n, &a) in objects.iter().enumerate() {
            for &b in &objects[n + 1..] {
                let tolerance = options.penetration_tolerance
                    + bodies[a].surface_tolerance
                    + bodies[b].surface_tolerance;
                let mut deepest: Option<(f32, ColliderBox)> = None;
                for left in &bodies[a].boxes {
                    for right in &bodies[b].boxes {
                        let overlap = ColliderBox {
                            min: [0, 1, 2].map(|k| left.min[k].max(right.min[k])),
                            max: [0, 1, 2].map(|k| left.max[k].min(right.max[k])),
                        };
                        let depth = (0..3)
                            .map(|k| overlap.max[k] - overlap.min[k])
                            .fold(f32::INFINITY, f32::min);
                        if depth > tolerance && deepest.is_none_or(|(d, _)| depth > d) {
                            deepest = Some((depth, overlap));
                        }
                    }
                }
                if let Some((depth, region)) = deepest {
                    self.diagnostics
                        .push(PlausibilityDiagnostic::ImpossibleIntersection {
                            assets: [bodies[a].asset_id.clone(), bodies[b].asset_id.clone()],
                            depth,
                            region,
                        });
                }
            }
        }
    }

    pub fn diagnostic(&self) -> String {
        let Some(cell) = self.cell_size else {
            return "Walkable surfaces: none. No collision geometry, so no free space is assumed."
                .into();
        };
        let area = |cells: usize| cells as f32 * cell * cell;
        let mut kinds: BTreeMap<&str, Vec<String>> = BTreeMap::new();
        for diagnostic in &self.diagnostics {
            let (kind, subject) = match diagnostic {
                PlausibilityDiagnostic::FloatingObject { asset, .. } => ("floating", asset.clone()),
                PlausibilityDiagnostic::ColliderMismatch { asset, .. } => {
                    ("collider mismatch", asset.clone())
                }
                PlausibilityDiagnostic::BlockedNavigation { asset, .. } => {
                    ("blocking navigation", asset.clone())
                }
                PlausibilityDiagnostic::ImpossibleIntersection { assets, .. } => {
                    ("intersecting", format!("{}+{}", assets[0], assets[1]))
                }
            };
            kinds.entry(kind).or_default().push(subject);
        }
        let plausibility = if kinds.is_empty() {
            "no plausibility issues".to_owned()
        } else {
            kinds
                .into_iter()
                .map(|(kind, subjects)| format!("{kind}: {}", subjects.join(", ")))
                .collect::<Vec<_>>()
                .join("; ")
        };
        let scale = match self.unit {
            SceneUnit::Meters => "",
            SceneUnit::ArbitraryMonocular => {
                " Agent size is relative to the collider cell because scale is unknown."
            }
        };
        format!(
            "Walkable surfaces v{}: {} regions, {:.3} observed and {:.3} inferred area ({} + {} cells of {:.3}); {} cells blocked, {} too close to unknown space. Unsupported space stays non-walkable; {}.{}",
            self.schema_version,
            self.regions.len(),
            area(self.walkable_observed_cells),
            area(self.walkable_inferred_cells),
            self.walkable_observed_cells,
            self.walkable_inferred_cells,
            cell,
            self.blocked_cells,
            self.eroded_cells,
            plausibility,
            scale,
        )
    }

    /// Deterministic top-down SVG of the lowest supported level of each column,
    /// with region ids and diagnostic regions outlined.
    pub fn preview_svg(&self) -> String {
        const SCALE: f32 = 24.0;
        let [w, h] = self.grid_cells;
        let mut svg = String::new();
        let (width, height) = (w as f32 * SCALE, h as f32 * SCALE + 3.0 * SCALE);
        let _ = writeln!(
            svg,
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="monospace" font-size="10">"#
        );
        let _ = writeln!(
            svg,
            r##"<rect width="{width}" height="{height}" fill="#ffffff"/>"##
        );
        let (Some(cell), Some(origin)) = (self.cell_size, self.grid_origin) else {
            let _ = writeln!(svg, r#"<text x="4" y="14">no collision geometry</text>"#);
            svg.push_str("</svg>\n");
            return svg;
        };
        // Keyed by (row, column) so equal states merge into runs along a row.
        let mut lowest: BTreeMap<[u32; 2], &NavigationSpan> = BTreeMap::new();
        for span in &self.spans {
            lowest
                .entry([span.column[1], span.column[0]])
                .and_modify(|current| {
                    if span.height < current.height {
                        *current = span;
                    }
                })
                .or_insert(span);
        }
        let mut runs: Vec<([u32; 2], u32, &str)> = Vec::new();
        for (&[row, column], span) in &lowest {
            let fill = match &span.state {
                SpanState::Walkable {
                    class: WalkableClass::Observed,
                    ..
                } => "#3f9e62",
                SpanState::Walkable {
                    class: WalkableClass::Inferred,
                    ..
                } => "#d9a23a",
                SpanState::Eroded => "#c8ccd2",
                SpanState::Blocked { .. } => "#c4473f",
            };
            match runs.last_mut() {
                Some((start, length, last))
                    if *last == fill && start[1] == row && start[0] + *length == column =>
                {
                    *length += 1;
                }
                _ => runs.push(([column, row], 1, fill)),
            }
        }
        for (start, length, fill) in runs {
            let _ = writeln!(
                svg,
                r#"<rect x="{}" y="{}" width="{}" height="{SCALE}" fill="{fill}"/>"#,
                start[0] as f32 * SCALE,
                start[1] as f32 * SCALE,
                length as f32 * SCALE,
            );
        }
        for region in &self.regions {
            let at = |b: &ColliderBox| {
                (
                    (0.5 * (b.min[0] + b.max[0]) - origin[0]) / cell * SCALE,
                    (0.5 * (b.min[2] + b.max[2]) - origin[1]) / cell * SCALE,
                )
            };
            let (x, y) = at(&region.bounds);
            let _ = writeln!(
                svg,
                r#"<text x="{x:.1}" y="{y:.1}" text-anchor="middle" fill="white">R{}</text>"#,
                region.id
            );
        }
        for diagnostic in &self.diagnostics {
            let (label, region) = match diagnostic {
                PlausibilityDiagnostic::FloatingObject { asset, region, .. } => {
                    (format!("floating {asset}"), region)
                }
                PlausibilityDiagnostic::ColliderMismatch {
                    asset, collider, ..
                } => (format!("mismatch {asset}"), collider),
                PlausibilityDiagnostic::BlockedNavigation { asset, region, .. } => {
                    (format!("blocks {asset}"), region)
                }
                PlausibilityDiagnostic::ImpossibleIntersection { assets, region, .. } => {
                    (format!("intersect {}+{}", assets[0], assets[1]), region)
                }
            };
            let x0 = (region.min[0] - origin[0]) / cell * SCALE;
            let z0 = (region.min[2] - origin[1]) / cell * SCALE;
            let dx = ((region.max[0] - region.min[0]) / cell * SCALE).max(2.0);
            let dz = ((region.max[2] - region.min[2]) / cell * SCALE).max(2.0);
            let _ = writeln!(
                svg,
                r##"<rect x="{x0:.1}" y="{z0:.1}" width="{dx:.1}" height="{dz:.1}" fill="none" stroke="#1b1f24" stroke-width="2" stroke-dasharray="4 2"/>"##
            );
            let _ = writeln!(
                svg,
                r##"<text x="{:.1}" y="{:.1}" fill="#1b1f24">{label}</text>"##,
                x0 + 2.0,
                z0 - 3.0
            );
        }
        let legend = h as f32 * SCALE + 16.0;
        let _ = writeln!(
            svg,
            r##"<text x="4" y="{legend:.1}"><tspan fill="#3f9e62">observed walkable</tspan> <tspan fill="#d9a23a">inferred walkable</tspan> <tspan fill="#c4473f">blocked</tspan> <tspan fill="#8a9099">eroded</tspan> blank: unsupported (lowest level per column; R labels mark regions at any level)</text>"##
        );
        let _ = writeln!(
            svg,
            r#"<text x="4" y="{:.1}">cell {cell:.3}, {} regions, {} diagnostics</text>"#,
            legend + 16.0,
            self.regions.len(),
            self.diagnostics.len()
        );
        svg.push_str("</svg>\n");
        svg
    }
}

fn level_tolerance(cell: f64) -> f64 {
    (0.02 * cell).max(1e-6)
}

fn fit_grid(boxes: &[HBox], options: &NavigationOptions) -> Option<Grid> {
    let mut x = [f64::INFINITY, f64::NEG_INFINITY];
    let mut z = [f64::INFINITY, f64::NEG_INFINITY];
    for b in boxes {
        x = [x[0].min(b.x[0]), x[1].max(b.x[1])];
        z = [z[0].min(b.z[0]), z[1].max(b.z[1])];
    }
    if boxes.is_empty() {
        return None;
    }
    let extent = (x[1] - x[0]).max(z[1] - z[0]);
    let cell = f64::from(options.cell_size).max(extent / f64::from(options.max_cells_per_axis));
    // Cells snap outward so every column lies on whole-cell boundaries.
    let count = |span: f64| ((span / cell - 1e-9).ceil() as usize).max(1);
    Some(Grid {
        origin: [x[0], z[0]],
        cell,
        dims: [count(x[1] - x[0]), count(z[1] - z[0])],
    })
}

fn support_spans(grid: &Grid, boxes: &[HBox], options: &NavigationOptions) -> Vec<Vec<Span>> {
    let eps = grid.cell * 1e-6;
    let level = level_tolerance(grid.cell);
    let clearance = f64::from(options.agent.height);
    let mut per_column: Vec<Vec<usize>> = vec![Vec::new(); grid.dims[0] * grid.dims[1]];
    for (index, b) in boxes.iter().enumerate() {
        let (i0, i1) = grid.range(b.x[0], b.x[1], 0);
        let (j0, j1) = grid.range(b.z[0], b.z[1], 1);
        for j in j0..=j1 {
            for i in i0..=i1 {
                let (x, z) = grid.column(i, j);
                if b.overlaps_area(x, z, eps) {
                    per_column[i + j * grid.dims[0]].push(index);
                }
            }
        }
    }
    let samples = [0.02, 0.5, 0.98];
    per_column
        .iter()
        .enumerate()
        .map(|(index, inside)| {
            let (x, z) = grid.column(index % grid.dims[0], index / grid.dims[0]);
            let mut tops: Vec<f64> = inside.iter().map(|&b| boxes[b].high).collect();
            tops.sort_by(f64::total_cmp);
            tops.dedup_by(|a, b| (*a - *b).abs() <= level);
            tops.into_iter()
                .filter_map(|height| {
                    let at_level = |b: &&usize| (boxes[**b].high - height).abs() <= level;
                    let covered = samples.iter().all(|&u| {
                        samples.iter().all(|&v| {
                            let (px, pz) = (x[0] + u * grid.cell, z[0] + v * grid.cell);
                            inside
                                .iter()
                                .filter(at_level)
                                .any(|&b| boxes[b].covers(px, pz, eps))
                        })
                    });
                    if !covered {
                        return None;
                    }
                    let support = inside
                        .iter()
                        .filter(at_level)
                        .map(|&b| boxes[b].body)
                        .collect();
                    let blocked_by = inside
                        .iter()
                        .map(|&b| &boxes[b])
                        .filter(|b| b.high > height + level && b.low < height + clearance)
                        .map(|b| b.body)
                        .collect::<BTreeSet<_>>();
                    Some(Span {
                        height,
                        support,
                        walkable: blocked_by.is_empty(),
                        blocked_by,
                        region: None,
                    })
                })
                .collect()
        })
        .collect()
}

fn neighborhood(
    grid: &Grid,
    i: usize,
    j: usize,
    r: isize,
) -> impl Iterator<Item = (usize, usize)> + '_ {
    (-r..=r).flat_map(move |dj| {
        (-r..=r).filter_map(move |di| {
            let (ni, nj) = (i as isize + di, j as isize + dj);
            (ni >= 0 && nj >= 0 && (ni as usize) < grid.dims[0] && (nj as usize) < grid.dims[1])
                .then_some((ni as usize, nj as usize))
        })
    })
}

fn erode(grid: &Grid, columns: &mut [Vec<Span>], options: &NavigationOptions, max_step: f64) {
    let r = (f64::from(options.agent.radius) / grid.cell - 1e-9)
        .ceil()
        .max(0.0) as isize;
    if r == 0 {
        return;
    }
    let mut keep = Vec::new();
    for (index, spans) in columns.iter().enumerate() {
        let (i, j) = (index % grid.dims[0], index / grid.dims[0]);
        for (s, span) in spans.iter().enumerate() {
            if !span.walkable {
                continue;
            }
            let inside = i as isize >= r
                && j as isize >= r
                && i + (r as usize) < grid.dims[0]
                && j + (r as usize) < grid.dims[1];
            let supported = inside
                && neighborhood(grid, i, j, r).all(|(ni, nj)| {
                    columns[ni + nj * grid.dims[0]].iter().any(|other| {
                        other.walkable && (other.height - span.height).abs() <= max_step
                    })
                });
            if !supported {
                keep.push((index, s));
            }
        }
    }
    for (index, s) in keep {
        columns[index][s].walkable = false;
    }
}

fn connect(grid: &Grid, columns: &mut [Vec<Span>], max_step: f64) -> usize {
    let mut regions = 0;
    for start in 0..columns.len() {
        for s in 0..columns[start].len() {
            if !columns[start][s].walkable || columns[start][s].region.is_some() {
                continue;
            }
            columns[start][s].region = Some(regions);
            let mut queue = VecDeque::from([(start, s)]);
            while let Some((index, s)) = queue.pop_front() {
                let height = columns[index][s].height;
                let (i, j) = (index % grid.dims[0], index / grid.dims[0]);
                let neighbors = [
                    (i > 0).then(|| index - 1),
                    (i + 1 < grid.dims[0]).then(|| index + 1),
                    (j > 0).then(|| index - grid.dims[0]),
                    (j + 1 < grid.dims[1]).then(|| index + grid.dims[0]),
                ];
                for next in neighbors.into_iter().flatten() {
                    for t in 0..columns[next].len() {
                        let other = &mut columns[next][t];
                        if other.walkable
                            && other.region.is_none()
                            && (other.height - height).abs() <= max_step
                        {
                            other.region = Some(regions);
                            queue.push_back((next, t));
                        }
                    }
                }
            }
            regions += 1;
        }
    }
    regions
}

fn scene_box(x: [f64; 2], z: [f64; 2], low: f64, high: f64, sign: f64) -> ColliderBox {
    let (a, b) = (sign * low, sign * high);
    ColliderBox {
        min: [x[0] as f32, a.min(b) as f32, z[0] as f32],
        max: [x[1] as f32, a.max(b) as f32, z[1] as f32],
    }
}

fn own_bounds(own: &[&HBox], sign: f64) -> ColliderBox {
    own.iter()
        .map(|b| scene_box(b.x, b.z, b.low, b.high, sign))
        .reduce(|a, b| union(&a, &b))
        .expect("caller checked boxes exist")
}

fn bounds_of(boxes: &[ColliderBox]) -> Option<ColliderBox> {
    boxes.iter().copied().reduce(|a, b| union(&a, &b))
}

fn union(a: &ColliderBox, b: &ColliderBox) -> ColliderBox {
    ColliderBox {
        min: [0, 1, 2].map(|k| a.min[k].min(b.min[k])),
        max: [0, 1, 2].map(|k| a.max[k].max(b.max[k])),
    }
}

fn grow(b: &ColliderBox, pad: f32) -> ColliderBox {
    ColliderBox {
        min: b.min.map(|v| v - pad),
        max: b.max.map(|v| v + pad),
    }
}

fn box_iou(a: &ColliderBox, b: &ColliderBox) -> f32 {
    let volume = |b: &ColliderBox| {
        (0..3)
            .map(|k| (b.max[k] - b.min[k]).max(0.0))
            .product::<f32>()
    };
    let overlap = ColliderBox {
        min: [0, 1, 2].map(|k| a.min[k].max(b.min[k])),
        max: [0, 1, 2].map(|k| a.max[k].min(b.max[k])),
    };
    let shared = volume(&overlap);
    let total = volume(a) + volume(b) - shared;
    if total > 0.0 {
        shared / total
    } else {
        0.0
    }
}

#[cfg(test)]
#[path = "navigation_tests.rs"]
mod tests;
