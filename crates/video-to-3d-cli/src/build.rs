//! Building a project and reporting what each operation did.

use crate::outcome::{open, project_error, Exit, Outcome};
use crate::settings;
use crate::status::reconcile_json;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;
use video_to_3d_core::scene_artifacts::BuiltInExecutor;
use video_to_3d_core::scene_runner::{CancellationToken, OperationState, RunOptions, RunReport};

pub(crate) fn run(manifest_path: &Path, jobs: usize) -> Outcome {
    let (store, mut manifest) = open(manifest_path)?;
    // Imported browser keyframes feed independent classic reconstruction
    // stages and observed scene assembly; unavailable capabilities stay explicit.
    // Reservations come from the reconciled manifest the build persists.
    let executor = BuiltInExecutor::for_project(store.root(), manifest_path)
        .with_camera_sidecar(settings::camera_sidecar())
        .with_semantic_sidecar(settings::semantic_sidecar())
        .with_clean_plate_sidecar(settings::clean_plate_sidecar())
        .with_object_generation_sidecar(settings::object_generation_sidecar());
    let report = store
        .build(
            &mut manifest,
            &executor,
            RunOptions {
                max_concurrency: jobs,
            },
            &CancellationToken::new(),
        )
        .map_err(project_error)?;
    for line in report
        .reconcile
        .diagnostics()
        .into_iter()
        .chain(report.run.diagnostics())
    {
        eprintln!("{line}");
    }
    let exit = run_exit(&report.run);
    let mut operations: BTreeMap<&String, Value> = BTreeMap::new();
    for (operation, state) in &report.run.states {
        let mut value = state_json(state);
        // Executed work reports its receipt observations (bake diagnostics,
        // reused/rewritten texture references) on stdout and stderr.
        if matches!(state, OperationState::Succeeded { .. }) {
            if let Ok(Some(receipt)) = store.read_receipt(operation) {
                for (key, observation) in &receipt.observations {
                    if matches!(key.as_str(), "diagnostic" | "appearance") {
                        eprintln!("{operation}: {observation}");
                    }
                }
                value["observations"] = json!(receipt.observations);
            }
        }
        operations.insert(operation, value);
    }
    Ok((
        json!({
            "command": "build",
            "project_id": manifest.project_id,
            "complete": report.run.is_complete(),
            "executed": report.run.executed,
            "reconcile": reconcile_json(&report.reconcile),
            "operations": operations,
        }),
        exit,
    ))
}

fn run_exit(report: &RunReport) -> Exit {
    if report.is_complete() {
        return Exit::Success;
    }
    let states = report.states.values();
    if states.clone().any(|state| {
        matches!(
            state,
            OperationState::Failed { .. } | OperationState::RetryableFailure { .. }
        )
    }) {
        Exit::OperationFailure
    } else if states
        .clone()
        .any(|state| matches!(state, OperationState::Unsupported { .. }))
    {
        Exit::Unsupported
    } else {
        Exit::Incomplete
    }
}

fn state_json(state: &OperationState) -> Value {
    let name = match state {
        OperationState::Reused => "reused",
        OperationState::Succeeded { .. } => "succeeded",
        OperationState::RetryableFailure { .. } => "retryable_failure",
        OperationState::Failed { .. } => "failed",
        OperationState::Unsupported { .. } => "unsupported",
        OperationState::Canceled { .. } => "canceled",
        OperationState::Blocked { .. } => "blocked",
    };
    let mut value = json!({ "state": name, "attempts": state.attempts() });
    match state {
        OperationState::Succeeded {
            provider: Some(provider),
            ..
        } => value["provider"] = json!(provider),
        OperationState::RetryableFailure { message, .. }
        | OperationState::Failed { message, .. }
        | OperationState::Unsupported { message, .. } => value["message"] = json!(message),
        OperationState::Blocked { upstream } => value["blocked_by"] = json!(upstream),
        _ => {}
    }
    value
}
