//! The state of a project, derived without writing anything.

use crate::outcome::{open, project_error, Exit, Outcome};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;
use video_to_3d_core::scene_model::AssembledScene;
use video_to_3d_core::scene_project::{
    ArtifactKind, ArtifactRecord, OperationExecution, SceneProjectManifest,
};
use video_to_3d_core::scene_store::{Invalidation, ProjectStore, ReconcileReport, VerifyMode};

/// Per-operation status derived without writing anything.
pub(crate) struct Status {
    pub(crate) manifest: SceneProjectManifest,
    /// The manifest without the records that no longer verify.
    pub(crate) verified: SceneProjectManifest,
    reconcile: ReconcileReport,
    operations: BTreeMap<String, Value>,
    pub(crate) complete: bool,
}

pub(crate) fn compute_status(
    manifest_path: &Path,
) -> Result<(ProjectStore, Status), (String, Exit)> {
    let (store, manifest) = open(manifest_path)?;
    let mut verified = manifest.clone();
    let reconcile = store
        .reconcile(&mut verified, VerifyMode::Cached)
        .map_err(project_error)?;
    // status, inspect and export all explain verification problems.
    for line in reconcile.diagnostics() {
        eprintln!("{line}");
    }
    let identities = verified.operation_identities().map_err(project_error)?;
    let mut operations = BTreeMap::new();
    let mut complete = true;
    for operation in &verified.operations {
        let identity = &identities[&operation.id];
        let artifact = verified
            .artifacts
            .iter()
            .find(|artifact| artifact.produced_by == operation.id);
        let invalid = reconcile
            .invalidated
            .iter()
            .find(|(invalidated, _)| *invalidated == operation.id);
        let used = verified
            .attempt_usage
            .iter()
            .find(|usage| usage.operation == operation.id && usage.operation_identity == *identity)
            .map_or(0, |usage| usage.attempts);
        let mut value = match (artifact, invalid) {
            (Some(artifact), _) if artifact.operation_identity == *identity => {
                json!({ "state": "current" })
            }
            // Exhaustion of the current identity outranks an old artifact.
            _ if used >= operation.max_attempts => json!({ "state": "exhausted" }),
            (Some(_), _) => json!({ "state": "stale" }),
            (None, Some((_, reason))) => json!({
                "state": "invalid",
                "reason": invalidation_code(reason),
                "message": reason.describe(),
            }),
            (None, None) => json!({ "state": "pending" }),
        };
        if value["state"] != "current" {
            complete = false;
        }
        if used > 0 {
            value["attempts_used"] = json!(used);
            value["max_attempts"] = json!(operation.max_attempts);
        }
        operations.insert(operation.id.clone(), value);
    }
    Ok((
        store,
        Status {
            manifest,
            verified,
            reconcile,
            operations,
            complete,
        },
    ))
}

pub(crate) fn status(manifest_path: &Path) -> Outcome {
    let (_, status) = compute_status(manifest_path)?;
    let exit = if status.complete {
        Exit::Success
    } else if status
        .operations
        .values()
        .any(|value| value["state"] == "exhausted")
    {
        Exit::OperationFailure
    } else {
        Exit::Incomplete
    };
    Ok((
        json!({
            "command": "status",
            "project_id": status.manifest.project_id,
            "complete": status.complete,
            "verification": "cached",
            "reconcile": reconcile_json(&status.reconcile),
            "operations": status.operations,
        }),
        exit,
    ))
}

pub(crate) fn inspect(manifest_path: &Path) -> Outcome {
    let (store, status) = compute_status(manifest_path)?;
    let manifest = &status.verified;
    let identities = manifest.operation_identities().map_err(project_error)?;
    let mut operations = BTreeMap::new();
    let mut scene = Value::Null;
    for operation in &manifest.operations {
        let mut value = status.operations[&operation.id].clone();
        value["kind"] = serde_json::to_value(operation.kind).unwrap_or(Value::Null);
        value["execution"] = json!(match operation.kind.execution() {
            OperationExecution::BuiltIn => "built_in",
            OperationExecution::Provider => "provider",
        });
        value["identity"] = json!(identities[&operation.id].as_str());
        value["inputs"] = serde_json::to_value(&operation.inputs).unwrap_or(Value::Null);
        value["reachable_providers"] = json!(manifest
            .reachable_providers(operation)
            .iter()
            .map(|provider| json!({
                "id": provider.id,
                "location": provider.location,
                "revision": provider.revision,
            }))
            .collect::<Vec<_>>());
        if let Some(artifact) = manifest
            .artifacts
            .iter()
            .find(|artifact| artifact.produced_by == operation.id)
        {
            value["artifact"] = json!({
                "id": artifact.id,
                "kind": artifact.kind,
                "path": artifact.path.as_str(),
                "content_hash": artifact.content_hash.as_str(),
            });
            if is_final_scene(manifest, artifact)
                && artifact.operation_identity == identities[&operation.id]
            {
                scene = scene_summary(&store, artifact.path.as_str(), &artifact.path);
            }
        }
        if let Ok(Some(receipt)) = store.read_receipt(&operation.id) {
            value["receipt"] = json!({
                "provider": receipt.provider.as_ref().map(|provider| json!({
                    "id": provider.id,
                    "revision": provider.revision,
                })),
                "reproducibility": receipt.reproducibility,
                "observations": receipt.observations,
                "output_bytes": receipt.output.byte_length,
            });
        }
        operations.insert(operation.id.clone(), value);
    }
    Ok((
        json!({
            "command": "inspect",
            "project_id": manifest.project_id,
            "quality_mode": manifest.quality_mode,
            "execution_policy": manifest.provider_policy.execution,
            "requested_outputs": manifest.requested_outputs,
            "complete": status.complete,
            "reconcile": reconcile_json(&status.reconcile),
            "operations": operations,
            "assembled_scene": scene,
        }),
        Exit::Success,
    ))
}

/// Provenance summary of a current assembled-scene artifact, when readable.
fn scene_summary(
    store: &ProjectStore,
    label: &str,
    path: &video_to_3d_core::scene_project::ProjectPath,
) -> Value {
    let document = match std::fs::read_to_string(store.resolve(path)) {
        Ok(document) => document,
        Err(error) => return json!({ "path": label, "error": error.to_string() }),
    };
    let scene = match AssembledScene::from_json(&document) {
        Ok(scene) => scene,
        Err(error) => return json!({ "path": label, "error": error.to_string() }),
    };
    let assets: Vec<Value> = scene
        .assets
        .iter()
        .map(|asset| {
            let provenance = scene.asset_provenance(&asset.id);
            json!({
                "id": asset.id,
                "role": asset.role,
                "visual_provenance": provenance.as_ref().map(|p| &p.visual),
                "collision_provenance": provenance.as_ref().map(|p| &p.collision),
                "contains_generative": provenance.as_ref().is_some_and(|p| p.contains_generative()),
            })
        })
        .collect();
    json!({ "path": label, "unit": scene.frame.unit, "assets": assets, "edits": scene.edits })
}

/// An assembled scene no `scene_edit` derives another scene from: the
/// edited scene when edits are declared, else the assembly itself.
pub(crate) fn is_final_scene(manifest: &SceneProjectManifest, artifact: &ArtifactRecord) -> bool {
    use video_to_3d_core::scene_project::{OperationInput, OperationKind};
    artifact.kind == ArtifactKind::AssembledScene
        && !manifest.operations.iter().any(|operation| {
            operation.kind == OperationKind::SceneEdit
                && operation
                    .inputs
                    .contains(&OperationInput::Operation(artifact.produced_by.clone()))
        })
}

pub(crate) fn reconcile_json(report: &ReconcileReport) -> Value {
    json!({
        "verified": report.verified,
        "invalidated": report.invalidated.iter().map(|(operation, reason)| json!({
            "operation": operation,
            "reason": invalidation_code(reason),
            "message": reason.describe(),
        })).collect::<Vec<_>>(),
        "orphan_receipts": report.orphan_receipts,
    })
}

fn invalidation_code(reason: &Invalidation) -> &'static str {
    match reason {
        Invalidation::StaleIdentity => "stale_identity",
        Invalidation::MissingOutput => "missing_output",
        Invalidation::CorruptOutput { .. } => "corrupt_output",
        Invalidation::MissingReceipt => "missing_receipt",
        Invalidation::UnreadableReceipt(_) => "unreadable_receipt",
        Invalidation::ReceiptMismatch(_) => "receipt_mismatch",
        Invalidation::CorruptSidecar(_) => "corrupt_sidecar",
    }
}
