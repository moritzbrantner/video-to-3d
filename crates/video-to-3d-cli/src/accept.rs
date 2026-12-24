//! `video-to-3d accept`: build each project from its recorded state, verify
//! the artifact graph, compute whole-scene quality metrics, run and validate
//! every declared export, and report one aggregate status (#76). Every
//! project must pass for the aggregate to pass.

use crate::outcome::{open, project_error, Exit, Outcome};
use crate::{build, export};
use serde_json::{json, Value};
use std::path::Path;
use std::time::Instant;
use video_to_3d_core::scene_audio::AudioExport;
use video_to_3d_core::scene_export::SceneMode;
use video_to_3d_core::scene_project::{ExportFormat, OperationExecution};
use video_to_3d_core::scene_quality::{evaluate_project, QualityThresholds};
use video_to_3d_core::scene_store::VerifyMode;
use video_to_3d_core::web_bundle::verify_web_bundle;

pub(crate) fn run(manifests: &[String]) -> Outcome {
    if manifests.is_empty() {
        return Err((
            "accept needs at least one project manifest".into(),
            Exit::Usage,
        ));
    }
    let thresholds = QualityThresholds::default();
    let mut projects = Vec::new();
    let mut exit = Exit::Success;
    for manifest in manifests {
        let (report, project_exit) = accept_project(Path::new(manifest), &thresholds);
        eprint!("{}", human_report(&report));
        if exit == Exit::Success {
            exit = project_exit;
        }
        projects.push(report);
    }
    let passed = projects.iter().all(|project| project["passed"] == true);
    eprintln!(
        "acceptance: {} of {} project(s) passed; aggregate {}",
        projects
            .iter()
            .filter(|project| project["passed"] == true)
            .count(),
        projects.len(),
        if passed { "PASS" } else { "FAIL" }
    );
    Ok((
        json!({
            "command": "accept",
            "passed": passed,
            "thresholds": {
                "min_registered_camera_ratio": thresholds.min_registered_camera_ratio,
                "max_median_reprojection_error_pixels": thresholds.max_median_reprojection_error_pixels,
                "min_surface_triangles": thresholds.min_surface_triangles,
            },
            "projects": projects,
        }),
        exit,
    ))
}

fn failure(stage: &str, check: &str, evidence: impl Into<String>) -> Value {
    json!({ "stage": stage, "check": check, "evidence": evidence.into() })
}

/// One project's report and the exit code its first failure maps to.
fn accept_project(manifest_path: &Path, thresholds: &QualityThresholds) -> (Value, Exit) {
    let label = manifest_path.display().to_string();
    let rejected = |message: String, exit: Exit| {
        (
            json!({
                "manifest": label,
                "passed": false,
                "failures": [failure("project", "open project", message)],
            }),
            exit,
        )
    };
    let started = Instant::now();
    let (build_report, build_exit) = match build::run(manifest_path, 1) {
        Ok(result) => result,
        Err((message, exit)) => return rejected(message, exit),
    };
    let build_seconds = started.elapsed().as_secs_f64();
    let mut failures = Vec::new();
    let mut exit = build_exit;
    for (operation, state) in build_report["operations"].as_object().into_iter().flatten() {
        if !matches!(state["state"].as_str(), Some("reused" | "succeeded")) {
            let reason = state["message"]
                .as_str()
                .map(str::to_owned)
                .or_else(|| {
                    state["blocked_by"]
                        .as_str()
                        .map(|up| format!("blocked by {up}"))
                })
                .unwrap_or_default();
            failures.push(failure(
                operation,
                &format!("build {}", state["state"].as_str().unwrap_or("unknown")),
                reason,
            ));
        }
    }

    // Re-hash every recorded artifact against the manifest and receipts.
    let (store, mut manifest) = match open(manifest_path) {
        Ok(opened) => opened,
        Err((message, exit)) => return rejected(message, exit),
    };
    match store.reconcile(&mut manifest, VerifyMode::Full) {
        Ok(reconcile) => {
            for (operation, reason) in &reconcile.invalidated {
                failures.push(failure(operation, "artifact graph", reason.describe()));
            }
        }
        Err(error) => failures.push(failure("project", "artifact graph", project_error(error).0)),
    }

    let quality = evaluate_project(&store, &manifest, thresholds);
    for item in &quality.failures {
        failures.push(failure(&item.stage, &item.check, item.evidence.clone()));
    }

    let mut exports = Vec::new();
    if build_exit == Exit::Success {
        for declaration in &manifest.exports {
            let (target, result) = match declaration.format {
                ExportFormat::Glb => (
                    "glb",
                    export::glb(manifest_path, SceneMode::Completed, AudioExport::Include),
                ),
                ExportFormat::WebBundle => {
                    ("web", export::web(manifest_path, AudioExport::Include))
                }
            };
            let path = declaration.path.as_str();
            let checked = result.and_then(|(output, _)| {
                verify_export(
                    store.root(),
                    declaration.format,
                    path,
                    &output["export_receipt"],
                )
                .map_err(|message| (message, Exit::InvalidProject))
            });
            match checked {
                Ok(()) => exports.push(
                    json!({ "id": declaration.id, "target": target, "path": path, "valid": true }),
                ),
                Err((message, export_exit)) => {
                    exports.push(json!({ "id": declaration.id, "target": target, "path": path, "valid": false, "error": message }));
                    failures.push(failure(
                        &declaration.id,
                        &format!("{target} export"),
                        message,
                    ));
                    if exit == Exit::Success {
                        exit = export_exit;
                    }
                }
            }
        }
    }

    // Provider calls are attempts of provider operations this build executed.
    let provider_calls: u64 = manifest
        .operations
        .iter()
        .filter(|operation| operation.kind.execution() == OperationExecution::Provider)
        .map(|operation| &build_report["operations"][&operation.id])
        .filter(|state| state["state"] != "reused")
        .filter_map(|state| state["attempts"].as_u64())
        .sum();
    let mut omitted = serde_json::to_value(&quality.omitted).unwrap_or(Value::Null);
    if let Some(list) = omitted.as_array_mut() {
        list.push(json!({ "id": "cost", "reason": "local providers report no cost" }));
        if peak_rss_bytes().is_none() {
            list.push(json!({ "id": "peak_rss", "reason": "this platform reports no peak resident memory" }));
        }
    }
    let passed = failures.is_empty();
    if !passed && exit == Exit::Success {
        exit = Exit::AcceptanceFailure;
    }
    (
        json!({
            "manifest": label,
            "project_id": manifest.project_id,
            "passed": passed,
            "complete": build_report["complete"],
            "metrics": quality.metrics,
            "omitted": omitted,
            "exports": exports,
            // Resource use is informational, never a correctness claim.
            "resources": {
                "build_wall_seconds": build_seconds,
                "peak_rss_bytes": peak_rss_bytes(),
                "executed_operations": build_report["executed"],
                "provider_calls": provider_calls,
                "execution_policy": manifest.provider_policy.execution,
            },
            "failures": failures,
        }),
        exit,
    )
}

/// The declared destination holds the receipt's payload, and its format holds.
fn verify_export(
    root: &Path,
    format: ExportFormat,
    path: &str,
    receipt: &Value,
) -> Result<(), String> {
    let output = root.join(path);
    match format {
        ExportFormat::WebBundle => verify_web_bundle(&output)
            .map(|_| ())
            .map_err(|error| error.to_string()),
        ExportFormat::Glb => {
            let bytes = std::fs::read(&output).map_err(|e| format!("{path}: {e}"))?;
            let hash = video_to_3d_core::scene_project::ContentHash::of_bytes(&bytes);
            if receipt["output"]["content_hash"] != hash.as_str() {
                return Err(format!("{path} does not match its export receipt"));
            }
            let header_ok = bytes.len() >= 12
                && &bytes[0..4] == b"glTF"
                && u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) == 2
                && u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize
                    == bytes.len();
            if header_ok {
                Ok(())
            } else {
                Err(format!("{path} is not a binary glTF 2.0 container"))
            }
        }
    }
}

/// Peak resident memory of this process (Linux `VmHWM`). Provider
/// subprocesses are not included.
fn peak_rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|line| line.starts_with("VmHWM:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}

fn human_report(report: &Value) -> String {
    let mut text = format!(
        "accept {}: {}\n",
        report["project_id"]
            .as_str()
            .unwrap_or(report["manifest"].as_str().unwrap_or("?")),
        if report["passed"] == true {
            "PASS"
        } else {
            "FAIL"
        }
    );
    for metric in report["metrics"].as_array().into_iter().flatten() {
        let ratio = match (metric["numerator"].as_u64(), metric["denominator"].as_u64()) {
            (Some(n), Some(d)) => format!(" ({n}/{d})"),
            _ => String::new(),
        };
        let gate = match (&metric["gate"], metric["passed"].as_bool()) {
            (Value::Object(gate), Some(passed)) => {
                let (bound, limit) = gate
                    .iter()
                    .next()
                    .map_or(("", &Value::Null), |(k, v)| (k.as_str(), v));
                format!(
                    "  [{bound} {limit}: {}]",
                    if passed { "ok" } else { "FAILED" }
                )
            }
            _ => String::new(),
        };
        text += &format!(
            "  {:<12} {:<30} {:.4} {}{ratio}{gate}\n",
            metric["stage"].as_str().unwrap_or(""),
            metric["id"].as_str().unwrap_or(""),
            metric["value"].as_f64().unwrap_or(f64::NAN),
            metric["unit"].as_str().unwrap_or(""),
        );
    }
    for export in report["exports"].as_array().into_iter().flatten() {
        text += &format!(
            "  export {}: {}\n",
            export["target"].as_str().unwrap_or(""),
            if export["valid"] == true {
                "valid"
            } else {
                "INVALID"
            }
        );
    }
    for failure in report["failures"].as_array().into_iter().flatten() {
        text += &format!(
            "  FAILURE at {}: {} ({})\n",
            failure["stage"].as_str().unwrap_or(""),
            failure["check"].as_str().unwrap_or(""),
            failure["evidence"].as_str().unwrap_or("")
        );
    }
    text
}
