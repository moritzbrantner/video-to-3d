//! Whole-scene quality metrics of a built scene project (#76).
//!
//! Every metric is computed from the project's current, verified artifacts and
//! names the operation (stage) whose artifact it reads, its unit, and, for
//! ratios, its numerator and denominator. Metrics that need ground truth are
//! listed as omitted instead of being estimated. Gated metrics fail with the
//! responsible stage and the artifact path as evidence; the rest are reported
//! for inspection only.

use crate::object_identity::{IdentityStatus, ObjectIdentityArtifact};
use crate::object_masks::{MaskConsistency, MasksStatus, ObjectMasksArtifact};
use crate::object_placement::{ObjectPlacementArtifact, PlacementStatus};
use crate::scene_artifacts::{KeyframesArtifact, SurfaceMeshArtifact};
use crate::scene_model::{AssembledScene, CollisionShape};
use crate::scene_project::{ArtifactKind, ArtifactRecord, SceneProjectManifest};
use crate::scene_store::ProjectStore;
use crate::{CameraStageArtifact, DenseStageArtifact, EvidenceOrigin};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

/// Pass/fail limits of the gated metrics. Every other metric is informational.
#[derive(Clone, Debug, PartialEq)]
pub struct QualityThresholds {
    /// Registered cameras per sampled keyframe.
    pub min_registered_camera_ratio: f64,
    /// Median reprojection error of the retained sparse solve, in pixels.
    pub max_median_reprojection_error_pixels: f64,
    /// Surface triangles; a scene without observed surface is not accepted.
    pub min_surface_triangles: f64,
}

impl Default for QualityThresholds {
    fn default() -> Self {
        Self {
            min_registered_camera_ratio: 0.5,
            max_median_reprojection_error_pixels: 2.0,
            min_surface_triangles: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Gate {
    Min(f64),
    Max(f64),
}

impl Gate {
    fn passes(self, value: f64) -> bool {
        match self {
            Self::Min(limit) => value >= limit,
            Self::Max(limit) => value <= limit,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Metric {
    /// Operation whose artifact the metric reads.
    pub stage: String,
    pub id: &'static str,
    pub value: f64,
    pub unit: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub numerator: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub denominator: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gate: Option<Gate>,
    /// `None` for informational metrics.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub passed: Option<bool>,
}

/// A metric that could not be computed, and why.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Omitted {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
    pub id: &'static str,
    pub reason: String,
}

/// A failed check, with the stage and the evidence responsible.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Failure {
    pub stage: String,
    pub check: String,
    pub evidence: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct QualityReport {
    pub metrics: Vec<Metric>,
    pub omitted: Vec<Omitted>,
    pub failures: Vec<Failure>,
}

/// Metrics that compare against ground truth. Projects do not declare truth
/// yet, so they are always omitted rather than approximated.
pub const GROUND_TRUTH_METRICS: [&str; 3] = [
    "camera_pose_error",
    "object_silhouette_error",
    "object_transform_error",
];

impl QualityReport {
    fn push(&mut self, stage: &str, id: &'static str, value: f64, unit: &'static str) {
        self.metrics.push(Metric {
            stage: stage.into(),
            id,
            value,
            unit,
            numerator: None,
            denominator: None,
            gate: None,
            passed: None,
        });
    }

    /// `numerator / denominator`; omitted when the denominator is zero.
    fn ratio(&mut self, stage: &str, id: &'static str, numerator: usize, denominator: usize) {
        if denominator == 0 {
            self.omit(Some(stage), id, "the denominator is zero");
            return;
        }
        self.push(stage, id, numerator as f64 / denominator as f64, "ratio");
        let metric = self.metrics.last_mut().expect("just pushed");
        metric.numerator = Some(numerator as u64);
        metric.denominator = Some(denominator as u64);
    }

    fn gate(&mut self, gate: Gate, evidence: &str) {
        let metric = self.metrics.last_mut().expect("gate follows a metric");
        let passed = gate.passes(metric.value);
        metric.gate = Some(gate);
        metric.passed = Some(passed);
        if !passed {
            let check = format!(
                "{} = {} {} violates {:?}",
                metric.id, metric.value, metric.unit, gate
            );
            self.failures.push(Failure {
                stage: metric.stage.clone(),
                check,
                evidence: evidence.into(),
            });
        }
    }

    fn omit(&mut self, stage: Option<&str>, id: &'static str, reason: impl Into<String>) {
        self.omitted.push(Omitted {
            stage: stage.map(Into::into),
            id,
            reason: reason.into(),
        });
    }

    fn fail(&mut self, stage: &str, check: impl Into<String>, evidence: impl Into<String>) {
        self.failures.push(Failure {
            stage: stage.into(),
            check: check.into(),
            evidence: evidence.into(),
        });
    }

    pub fn passed(&self) -> bool {
        self.failures.is_empty()
    }
}

/// Compute the metrics of every current artifact of `manifest`. Artifacts of
/// an older operation identity are ignored: the caller reports the build
/// state separately.
pub fn evaluate_project(
    store: &ProjectStore,
    manifest: &SceneProjectManifest,
    thresholds: &QualityThresholds,
) -> QualityReport {
    let mut report = QualityReport::default();
    let current: Vec<&ArtifactRecord> = match manifest.operation_identities() {
        Ok(identities) => manifest
            .artifacts
            .iter()
            .filter(|artifact| {
                identities.get(&artifact.produced_by) == Some(&artifact.operation_identity)
            })
            .collect(),
        Err(error) => {
            report.fail("project", "operation identities", error.to_string());
            return report;
        }
    };
    let of_kind = |kind: ArtifactKind| current.iter().copied().filter(move |a| a.kind == kind);
    let read = |report: &mut QualityReport, artifact: &ArtifactRecord| {
        std::fs::read_to_string(store.resolve(&artifact.path))
            .map_err(|error| {
                report.fail(
                    &artifact.produced_by,
                    "read artifact",
                    format!("{}: {error}", artifact.path.as_str()),
                );
            })
            .ok()
    };

    let mut sampled_frames = None;
    for artifact in of_kind(ArtifactKind::Keyframes) {
        let Some(document) = read(&mut report, artifact) else {
            continue;
        };
        match KeyframesArtifact::from_json(&document) {
            Ok(frames) => {
                sampled_frames = Some(frames.frames.len());
                report.push(
                    &artifact.produced_by,
                    "sampled_frames",
                    frames.frames.len() as f64,
                    "frames",
                );
            }
            Err(error) => report.fail(&artifact.produced_by, "keyframes artifact", error),
        }
    }

    for artifact in of_kind(ArtifactKind::SparseReconstruction) {
        let Some(document) = read(&mut report, artifact) else {
            continue;
        };
        let stage = artifact.produced_by.as_str();
        let evidence = artifact.path.as_str();
        let cameras = match CameraStageArtifact::from_json(&document) {
            Ok(cameras) => cameras,
            Err(error) => {
                report.fail(stage, "camera artifact", error.to_string());
                continue;
            }
        };
        let registered = cameras.registered_frames().len();
        report.push(stage, "registered_cameras", registered as f64, "cameras");
        match sampled_frames {
            Some(frames) => {
                report.ratio(stage, "registered_camera_ratio", registered, frames);
                if frames > 0 {
                    report.gate(Gate::Min(thresholds.min_registered_camera_ratio), evidence);
                }
            }
            None => report.omit(
                Some(stage),
                "registered_camera_ratio",
                "no current keyframes artifact",
            ),
        }
        let adjustment = cameras.bundle_adjustment();
        // Adjusted geometry is retained only when bundle adjustment was accepted.
        let (median, rmse) = if adjustment.accepted {
            (
                adjustment.final_median_reprojection_error_pixels,
                adjustment.final_rmse_reprojection_error_pixels,
            )
        } else {
            (
                adjustment.initial_median_reprojection_error_pixels,
                adjustment.initial_rmse_reprojection_error_pixels,
            )
        };
        match median {
            Some(median) => {
                report.push(
                    stage,
                    "median_reprojection_error",
                    f64::from(median),
                    "pixels",
                );
                report.gate(
                    Gate::Max(thresholds.max_median_reprojection_error_pixels),
                    evidence,
                );
            }
            None => report.omit(
                Some(stage),
                "median_reprojection_error",
                "the solve recorded no reprojection residuals",
            ),
        }
        if let Some(rmse) = rmse {
            report.push(stage, "rmse_reprojection_error", f64::from(rmse), "pixels");
        }
    }

    for artifact in of_kind(ArtifactKind::DenseEvidence) {
        let Some(document) = read(&mut report, artifact) else {
            continue;
        };
        let stage = artifact.produced_by.as_str();
        match DenseStageArtifact::from_json(&document) {
            Ok(dense) => {
                let stats = dense.stats();
                report.push(
                    stage,
                    "dense_points",
                    stats.accepted_points as f64,
                    "points",
                );
                report.ratio(
                    stage,
                    "reciprocal_depth_consistency",
                    stats.reciprocal_consistent_points,
                    stats.reciprocal_checked_points,
                );
            }
            // Learned or provider dense evidence uses other documents.
            Err(error) => report.omit(
                Some(stage),
                "dense_points",
                format!("not a native dense artifact: {error}"),
            ),
        }
    }

    let mut registered_cameras = None;
    for artifact in of_kind(ArtifactKind::SurfaceMesh) {
        let Some(document) = read(&mut report, artifact) else {
            continue;
        };
        match SurfaceMeshArtifact::from_json(&document) {
            Ok(mesh) => {
                registered_cameras = Some(mesh.cameras.len());
                surface_metrics(
                    &mut report,
                    &artifact.produced_by,
                    artifact.path.as_str(),
                    &mesh,
                    thresholds,
                );
            }
            Err(error) => report.fail(&artifact.produced_by, "surface mesh artifact", error),
        }
    }
    if registered_cameras.is_none() {
        report.omit(
            None,
            "surface_triangles",
            "no current surface_mesh artifact",
        );
    }

    object_metrics(&mut report, &current, store);

    let mut scenes = 0;
    for artifact in of_kind(ArtifactKind::AssembledScene) {
        scenes += 1;
        let Some(document) = read(&mut report, artifact) else {
            continue;
        };
        match AssembledScene::from_json(&document) {
            Ok(scene) => scene_metrics(&mut report, &artifact.produced_by, &scene),
            Err(error) => report.fail(
                &artifact.produced_by,
                "assembled scene validity",
                error.to_string(),
            ),
        }
    }
    if scenes == 0 {
        report.fail(
            "project",
            "assembled scene",
            "no current assembled_scene artifact",
        );
    }

    for id in GROUND_TRUTH_METRICS {
        report.omit(None, id, "the project declares no ground truth");
    }
    report
}

/// Provenance classes in increasing order of inference, so a triangle takes
/// the least-supported origin of its corners.
fn origin_rank(origin: Option<EvidenceOrigin>) -> usize {
    match origin {
        Some(EvidenceOrigin::GeometricMultiView) => 0,
        Some(EvidenceOrigin::RevalidatedCompletion) => 1,
        Some(EvidenceOrigin::LearnedMultiView) => 2,
        Some(EvidenceOrigin::GenerativeCompletion) => 3,
        // Derived points without their own region.
        None => 4,
    }
}

fn surface_metrics(
    report: &mut QualityReport,
    stage: &str,
    evidence: &str,
    mesh: &SurfaceMeshArtifact,
    thresholds: &QualityThresholds,
) {
    let unit = match mesh.scale {
        crate::EvidenceScale::Metric => "square_meters",
        _ => "square_scene_units",
    };
    let mut origin = vec![None; mesh.points.len()];
    let mut source_frames = BTreeSet::new();
    for region in &mesh.regions {
        source_frames.extend(region.source_frames.iter().copied());
        source_frames.extend(region.reference_frame);
        let end = (region.points.start + region.points.count).min(origin.len());
        for slot in origin.iter_mut().take(end).skip(region.points.start) {
            *slot = Some(region.origin);
        }
    }
    report.push(stage, "surface_points", mesh.points.len() as f64, "points");
    report.push(
        stage,
        "surface_triangles",
        mesh.triangles.len() as f64,
        "triangles",
    );
    report.gate(Gate::Min(thresholds.min_surface_triangles), evidence);

    let mut invalid = 0;
    let mut degenerate = 0;
    let mut area = [0.0f64; 5];
    let mut edges: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut parent: Vec<usize> = (0..mesh.points.len()).collect();
    fn find(parent: &mut [usize], mut node: usize) -> usize {
        while parent[node] != node {
            parent[node] = parent[parent[node]];
            node = parent[node];
        }
        node
    }
    let mut used = BTreeSet::new();
    for triangle in &mesh.triangles {
        let corners = [triangle.a, triangle.b, triangle.c];
        if corners.iter().any(|&index| index >= mesh.points.len()) {
            invalid += 1;
            continue;
        }
        let [a, b, c] = corners.map(|index| {
            let point = &mesh.points[index];
            [f64::from(point.x), f64::from(point.y), f64::from(point.z)]
        });
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cross = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let triangle_area = 0.5 * (cross[0].powi(2) + cross[1].powi(2) + cross[2].powi(2)).sqrt();
        if corners[0] == corners[1]
            || corners[1] == corners[2]
            || corners[0] == corners[2]
            || triangle_area <= f64::EPSILON
        {
            degenerate += 1;
        }
        let rank = corners
            .iter()
            .map(|&index| origin_rank(origin[index]))
            .max()
            .unwrap_or(4);
        area[rank] += triangle_area;
        for (from, to) in [(0, 1), (1, 2), (2, 0)] {
            let edge = (
                corners[from].min(corners[to]),
                corners[from].max(corners[to]),
            );
            *edges.entry(edge).or_default() += 1;
        }
        let root = find(&mut parent, corners[0]);
        for &corner in &corners[1..] {
            let other = find(&mut parent, corner);
            parent[other] = root;
        }
        used.extend(corners);
    }
    let triangles = mesh.triangles.len();
    report.ratio(stage, "invalid_triangle_index_ratio", invalid, triangles);
    if triangles > 0 {
        report.gate(Gate::Max(0.0), evidence);
    }
    report.ratio(stage, "degenerate_triangle_ratio", degenerate, triangles);
    let non_manifold = edges.values().filter(|&&count| count > 2).count();
    report.ratio(stage, "non_manifold_edge_ratio", non_manifold, edges.len());
    let components: BTreeSet<usize> = used.iter().map(|&point| find(&mut parent, point)).collect();
    report.push(
        stage,
        "surface_components",
        components.len() as f64,
        "components",
    );

    let total: f64 = area.iter().sum();
    report.push(stage, "surface_area", total, unit);
    report.push(stage, "observed_surface_area", area[0] + area[1], unit);
    report.push(stage, "learned_surface_area", area[2], unit);
    report.push(stage, "generated_surface_area", area[3], unit);
    report.push(stage, "unattributed_surface_area", area[4], unit);
    if total > 0.0 {
        report.push(stage, "generated_area_ratio", area[3] / total, "ratio");
    } else {
        report.omit(
            Some(stage),
            "generated_area_ratio",
            "the surface has no area",
        );
    }
    // Registered views that contribute surface evidence.
    let cameras: BTreeSet<usize> = mesh
        .cameras
        .iter()
        .map(|camera| camera.frame_index)
        .collect();
    let contributing = cameras.intersection(&source_frames).count();
    report.ratio(
        stage,
        "surface_camera_coverage",
        contributing,
        cameras.len(),
    );

    let attributes = mesh.point_attributes.as_deref().unwrap_or_default();
    if attributes.is_empty() {
        report.omit(
            Some(stage),
            "mean_depth_margin",
            "the provider recorded no point attributes",
        );
    } else {
        let mean = attributes
            .iter()
            .map(|a| f64::from(a.depth_margin))
            .sum::<f64>()
            / attributes.len() as f64;
        report.push(stage, "mean_depth_margin", mean, "ratio");
    }
}

fn object_metrics(report: &mut QualityReport, current: &[&ArtifactRecord], store: &ProjectStore) {
    let read = |artifact: &ArtifactRecord| {
        std::fs::read_to_string(store.resolve(&artifact.path)).map_err(|e| e.to_string())
    };
    let mut identity_seen = false;
    for artifact in current
        .iter()
        .filter(|a| a.kind == ArtifactKind::ObjectIdentity)
    {
        identity_seen = true;
        let stage = artifact.produced_by.as_str();
        match read(artifact).and_then(|document| ObjectIdentityArtifact::from_json(&document)) {
            Ok(identity) if identity.status == IdentityStatus::Unavailable => report.omit(
                Some(stage),
                "multi_view_object_ratio",
                identity
                    .unavailable_reason
                    .unwrap_or_else(|| "object identity unavailable".into()),
            ),
            Ok(identity) => {
                report.push(stage, "objects", identity.objects.len() as f64, "objects");
                let tracked = identity
                    .objects
                    .iter()
                    .filter(|object| object.frames.len() >= 2)
                    .count();
                report.ratio(
                    stage,
                    "multi_view_object_ratio",
                    tracked,
                    identity.objects.len(),
                );
                report.push(
                    stage,
                    "identity_ambiguities",
                    identity.ambiguities.len() as f64,
                    "ambiguities",
                );
            }
            Err(error) => report.fail(stage, "object identity artifact", error),
        }
    }
    if !identity_seen {
        report.omit(
            None,
            "multi_view_object_ratio",
            "the project has no current object_identity artifact",
        );
    }
    for artifact in current
        .iter()
        .filter(|a| a.kind == ArtifactKind::ObjectMasks)
    {
        let stage = artifact.produced_by.as_str();
        match read(artifact).and_then(|document| ObjectMasksArtifact::from_json(&document)) {
            Ok(masks) if masks.status == MasksStatus::Unavailable => report.omit(
                Some(stage),
                "consistent_mask_ratio",
                masks
                    .unavailable_reason
                    .unwrap_or_else(|| "object masks unavailable".into()),
            ),
            Ok(masks) => {
                let count = |kind| {
                    masks
                        .masks
                        .iter()
                        .filter(|mask| mask.consistency == kind)
                        .count()
                };
                let consistent = count(MaskConsistency::Consistent);
                let checked = consistent + count(MaskConsistency::Inconsistent);
                report.ratio(stage, "consistent_mask_ratio", consistent, checked);
                report.ratio(
                    stage,
                    "unverified_mask_ratio",
                    masks.masks.len() - checked,
                    masks.masks.len(),
                );
            }
            Err(error) => report.fail(stage, "object masks artifact", error),
        }
    }
    for artifact in current
        .iter()
        .filter(|a| a.kind == ArtifactKind::ObjectPlacements)
    {
        let stage = artifact.produced_by.as_str();
        match read(artifact).and_then(|document| ObjectPlacementArtifact::from_json(&document)) {
            Ok(placement) if placement.status != PlacementStatus::Available => report.omit(
                Some(stage),
                "placed_object_ratio",
                placement
                    .unavailable_reason
                    .unwrap_or_else(|| "object placement unavailable".into()),
            ),
            Ok(placement) => {
                let placed = placement.placements.len();
                report.ratio(
                    stage,
                    "placed_object_ratio",
                    placed,
                    placed + placement.unplaced.len(),
                );
            }
            Err(error) => report.fail(stage, "object placement artifact", error),
        }
    }
}

fn scene_metrics(report: &mut QualityReport, stage: &str, scene: &AssembledScene) {
    report.push(stage, "scene_assets", scene.assets.len() as f64, "assets");
    report.push(
        stage,
        "scene_cameras",
        scene.cameras.len() as f64,
        "cameras",
    );
    let editable = scene
        .assets
        .iter()
        .filter(|asset| asset.role == crate::scene_model::AssetRole::EditableObject)
        .count();
    report.push(stage, "editable_objects", editable as f64, "assets");
    let generative = scene
        .assets
        .iter()
        .filter(|asset| {
            scene
                .asset_provenance(&asset.id)
                .is_some_and(|p| p.contains_generative())
        })
        .count();
    report.ratio(
        stage,
        "generative_asset_ratio",
        generative,
        scene.assets.len(),
    );
    // A collider mismatches its visual when it is missing or is a mesh collider
    // built from another mesh than the one displayed. Primitive proxies match.
    let visual: Vec<_> = scene
        .assets
        .iter()
        .filter_map(|asset| Some((asset, asset.visual.as_ref()?.mesh.as_ref()?)))
        .collect();
    let mismatched = visual
        .iter()
        .filter(|(asset, visual)| match &asset.collision {
            None => true,
            Some(CollisionShape::Mesh { mesh } | CollisionShape::ConvexHull { mesh }) => {
                *mesh != visual.mesh
            }
            Some(CollisionShape::Box { .. } | CollisionShape::Sphere { .. }) => false,
        })
        .count();
    report.ratio(stage, "collider_mismatch_ratio", mismatched, visual.len());
}
