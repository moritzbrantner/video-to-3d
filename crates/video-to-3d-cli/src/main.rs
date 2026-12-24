//! `video-to-3d` command line: build, status, inspect, and export a scene
//! project from its manifest.
//!
//! Every command takes the manifest path explicitly; the project root is the
//! manifest's directory, never the working directory. Every invocation prints
//! exactly one JSON document on stdout (results, or `{command, error,
//! exit_code}` on failure); human-readable diagnostics go to stderr.

mod accept;
mod appearance;
mod audio;
mod colmap_surface;
mod generate_objects;

mod complete_scene;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use video_to_3d_core::scene_artifacts::BuiltInExecutor;
use video_to_3d_core::scene_audio::AudioExport;
use video_to_3d_core::scene_export::{export_project_glb, ExportError, SceneMode};
use video_to_3d_core::scene_model::AssembledScene;
use video_to_3d_core::scene_project::{
    ArtifactKind, ArtifactRecord, ExportFormat, OperationExecution, SceneProjectError,
    SceneProjectManifest,
};
use video_to_3d_core::scene_runner::{CancellationToken, OperationState, RunOptions, RunReport};
use video_to_3d_core::scene_store::{Invalidation, ProjectStore, ReconcileReport, VerifyMode};
use video_to_3d_core::web_bundle::export_project_web_bundle;

/// Process exit codes. Scripts can rely on these values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Exit {
    Success = 0,
    /// I/O or other unexpected failure.
    Internal = 1,
    /// The manifest is malformed, unsupported, or invalid.
    InvalidProject = 2,
    /// A required capability (operation executor, provider, exporter) is not
    /// available in this build.
    Unsupported = 3,
    /// An operation or provider failed.
    OperationFailure = 4,
    /// The build is not complete (blocked, canceled, or not yet run).
    Incomplete = 5,
    /// The build ran but a quality gate, artifact check or export validation
    /// failed (`accept`).
    AcceptanceFailure = 6,
    /// Bad command-line usage.
    Usage = 64,
}

const USAGE: &str = "usage:
  video-to-3d build <project.json> [--jobs <n>]
  video-to-3d accept <project.json> [<project.json>...]
  video-to-3d detect <keyframes.json> [object labels...]
  video-to-3d provider-benchmark <runs.json>
  video-to-3d native-provider <parity.json> <real-video-corpus.json>
  video-to-3d learned-surface <keyframes.json> <predictions.json> <output.glb> [--registration registered.json] [inventory.json]
  video-to-3d object-library <object-directory> <output.glb>
  video-to-3d complete-scene <observed.glb> <object-directory> <completed.glb>
  video-to-3d generate-objects <keyframes.json> <inventory.json> <geometry.json> <output-dir>
  video-to-3d appearance <scene.json> <keyframes.json> <output-scene.json> [adjustments.json]
  video-to-3d audio-request <scene.json> <request.json> [--objects <id,id,...>]
  video-to-3d attach-audio <scene.json> <request.json> <results.json> <project-root> <output-scene.json>
  video-to-3d review <project.json> <corrections.json>
  video-to-3d edit <project.json> <edits.json> | --undo
  video-to-3d status <project.json>
  video-to-3d inspect <project.json>
  video-to-3d export <project.json> --target web|glb [--scene-mode completed|observed] [--audio include|omit]

exit codes: 0 success, 1 internal error, 2 invalid project, 3 unsupported capability,
            4 operation/provider failure, 5 incomplete build, 6 acceptance failure,
            64 usage error";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (output, exit) = match dispatch(&args) {
        Ok((output, exit)) => (output, exit),
        Err((message, exit)) => {
            eprintln!("error: {message}");
            if exit == Exit::Usage {
                eprintln!("{USAGE}");
            }
            // Errors are part of the machine-readable contract too.
            (
                json!({
                    "command": args.first(),
                    "error": message,
                    "exit_code": exit as u8,
                }),
                exit,
            )
        }
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&output).expect("JSON values serialize")
    );
    ExitCode::from(exit as u8)
}

type Outcome = Result<(Value, Exit), (String, Exit)>;

/// Compare built-in, learned and hybrid runs of the same fixtures (#81). A hybrid
/// run that dropped the geometric registration fails the command.
fn provider_benchmark(path: &std::path::Path) -> Outcome {
    use video_to_3d_core::provider_benchmark::{evaluate, Tolerances};
    let document = std::fs::read_to_string(path).map_err(|e| (e.to_string(), Exit::Usage))?;
    let runs =
        serde_json::from_str(&document).map_err(|e| (e.to_string(), Exit::InvalidProject))?;
    let report = evaluate(runs, Tolerances::default()).map_err(|e| (e, Exit::InvalidProject))?;
    for fixture in &report.fixtures {
        for mode in &fixture.modes {
            let verdict = mode.comparison.as_ref().map_or("baseline".into(), |c| {
                format!(
                    "{:?} on {:?}, {:.2}x wall time",
                    c.verdict, c.basis, c.cost.wall_seconds_ratio
                )
            });
            eprintln!(
                "{} {:?} {}: {verdict}",
                fixture.fixture, mode.mode, mode.provider
            );
        }
    }
    for violation in &report.violations {
        eprintln!(
            "{} {}: {}",
            violation.fixture, violation.provider, violation.reason
        );
    }
    let exit = if report.violations.is_empty() {
        Exit::Success
    } else {
        Exit::AcceptanceFailure
    };
    let report = serde_json::to_value(report).map_err(|e| (e.to_string(), Exit::Internal))?;
    Ok((
        json!({ "command": "provider-benchmark", "report": report }),
        exit,
    ))
}

/// Pick the preferred native provider from a Rust/COLMAP parity record measured on
/// the corpus's first-release videos (#204). Rust wins only at parity on all of them.
fn native_provider(record: &std::path::Path, corpus: &std::path::Path) -> Outcome {
    use video_to_3d_core::native_provider::{prefer, ParityLimits};
    let read = |path: &std::path::Path| {
        std::fs::read_to_string(path).map_err(|e| (format!("{}: {e}", path.display()), Exit::Usage))
    };
    let record =
        serde_json::from_str(&read(record)?).map_err(|e| (e.to_string(), Exit::InvalidProject))?;
    let corpus: Value =
        serde_json::from_str(&read(corpus)?).map_err(|e| (e.to_string(), Exit::InvalidProject))?;
    let required: Vec<String> = corpus["subsets"]["first-release"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|id| id.as_str().map(String::from))
        .collect();
    let preference = prefer(&record, &required, ParityLimits::default())
        .map_err(|e| (e, Exit::InvalidProject))?;
    eprintln!("{:?}: {}", preference.provider, preference.reason);
    let preference =
        serde_json::to_value(preference).map_err(|e| (e.to_string(), Exit::Internal))?;
    Ok((
        json!({ "command": "native-provider", "preference": preference }),
        Exit::Success,
    ))
}

fn detect(path: &std::path::Path, terms: &[String]) -> Outcome {
    use video_to_3d_core::scene_artifacts::{
        detect_keyframe_objects, KeyframesArtifact, DEFAULT_SIDECAR, SIDECAR_ENVIRONMENT,
    };
    use video_to_3d_core::semantic_inventory::{
        default_room_vocabulary, SemanticVocabulary, VocabularySource,
    };
    let document =
        std::fs::read_to_string(path).map_err(|e| (e.to_string(), Exit::InvalidProject))?;
    let frames = KeyframesArtifact::from_json(&document).map_err(|e| (e, Exit::InvalidProject))?;
    let sidecar = std::env::var_os(SIDECAR_ENVIRONMENT)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_SIDECAR));
    let artifact = detect_keyframe_objects(
        path.parent().unwrap_or_else(|| std::path::Path::new(".")),
        &frames,
        &sidecar,
        "grounded-sam",
        "1",
        if terms.is_empty() {
            SemanticVocabulary {
                source: VocabularySource::Default,
                terms: default_room_vocabulary(),
            }
        } else {
            SemanticVocabulary {
                source: VocabularySource::Project,
                terms: terms.to_vec(),
            }
        },
        &CancellationToken::new(),
    )
    .map_err(|e| (e, Exit::OperationFailure))?
    .ok_or_else(|| ("object detection canceled".into(), Exit::Incomplete))?;
    Ok((
        serde_json::to_value(artifact).map_err(|e| (e.to_string(), Exit::Internal))?,
        Exit::Success,
    ))
}

/// Records user corrections of the project's object detections (#72) in the
/// manifest. Detection and every stage that does not read detections keep
/// their identity, so the next `build` reuses them and recomputes only the
/// review and its consumers, which are listed.
fn review(manifest_path: &std::path::Path, corrections: &std::path::Path) -> Outcome {
    use video_to_3d_core::scene_project::OperationKind;
    use video_to_3d_core::semantic_inventory::SemanticInventoryArtifact;
    use video_to_3d_core::semantic_review::{apply_corrections, SemanticCorrections};
    let document =
        std::fs::read_to_string(corrections).map_err(|e| (e.to_string(), Exit::Usage))?;
    let corrections =
        SemanticCorrections::from_json(&document).map_err(|e| (e, Exit::InvalidProject))?;
    let (store, mut manifest) = open(manifest_path)?;
    let before = manifest.operation_identities().map_err(project_error)?;
    // Check the corrections against recorded detections now, when there are
    // any, instead of failing at the next build.
    let detections = manifest
        .operations
        .iter()
        .filter(|operation| operation.kind == OperationKind::SemanticInventory)
        .filter_map(|operation| {
            manifest.artifacts.iter().find(|artifact| {
                artifact.produced_by == operation.id
                    && artifact.operation_identity == before[&operation.id]
            })
        })
        .collect::<Vec<_>>();
    if let [record] = detections.as_slice() {
        let inventory = std::fs::read_to_string(store.resolve(&record.path))
            .map_err(|e| e.to_string())
            .and_then(|text| SemanticInventoryArtifact::from_json(&text))
            .map_err(|e| (e, Exit::InvalidProject))?;
        apply_corrections(&inventory, &corrections).map_err(|e| (e, Exit::InvalidProject))?;
    }
    let count = corrections.corrections.len();
    let operation = manifest
        .review_semantic_inventory(corrections)
        .map_err(project_error)?;
    let after = manifest.operation_identities().map_err(project_error)?;
    store.save_manifest(&manifest).map_err(project_error)?;
    let invalidated: Vec<&String> = after
        .iter()
        .filter(|(id, identity)| before.get(*id) != Some(*identity))
        .map(|(id, _)| id)
        .collect();
    Ok((
        json!({
            "command": "review",
            "review_operation": operation,
            "corrections": count,
            "invalidated_operations": invalidated,
        }),
        Exit::Success,
    ))
}

/// Records semantic scene edits (#90) in the manifest, or with `--undo`
/// withdraws the most recent one. Reconstruction and assembly keep their
/// identity, so the next `build` reuses them and recomputes only the edit and
/// its consumers, which are listed. Replacement meshes omitting a content
/// hash are pinned to the file's current bytes.
fn edit(manifest_path: &std::path::Path, source: EditSource) -> Outcome {
    use video_to_3d_core::scene_edit::{SceneEdit, SceneEditsDocument};
    use video_to_3d_core::scene_project::ContentHash;
    let (store, mut manifest) = open(manifest_path)?;
    let before = manifest.operation_identities().map_err(project_error)?;
    let (operation, result) = match source {
        EditSource::Undo => {
            let (operation, edit) = manifest.undo_scene_edit().map_err(project_error)?;
            let edit = serde_json::to_value(edit).map_err(|e| (e.to_string(), Exit::Internal))?;
            (operation, json!({ "undone": edit }))
        }
        EditSource::Document(path) => {
            let document =
                std::fs::read_to_string(path).map_err(|e| (e.to_string(), Exit::Usage))?;
            let mut edits = SceneEditsDocument::from_json(&document)
                .map_err(|e| (e, Exit::InvalidProject))?
                .edits;
            for edit in &mut edits {
                if let SceneEdit::Replace {
                    mesh, content_hash, ..
                } = edit
                {
                    if content_hash.is_none() {
                        let bytes = std::fs::read(store.resolve(mesh)).map_err(|e| {
                            (
                                format!("cannot read `{}`: {e}", mesh.as_str()),
                                Exit::InvalidProject,
                            )
                        })?;
                        *content_hash = Some(ContentHash::of_bytes(&bytes));
                    }
                }
            }
            let count = edits.len();
            let operation = manifest.edit_scene(edits).map_err(project_error)?;
            check_edits(&store, &manifest, &before, &operation)?;
            (operation, json!({ "edits": count }))
        }
    };
    let after = manifest.operation_identities().map_err(project_error)?;
    store.save_manifest(&manifest).map_err(project_error)?;
    let invalidated: Vec<&String> = after
        .iter()
        .filter(|(id, identity)| before.get(*id) != Some(*identity))
        .map(|(id, _)| id)
        .collect();
    let declared = manifest
        .operations
        .iter()
        .find(|declaration| declaration.id == operation)
        .map_or(0, |declaration| declaration.edits.len());
    let mut output = json!({
        "command": "edit",
        "edit_operation": operation,
        "declared_edits": declared,
        "invalidated_operations": invalidated,
    });
    for (key, value) in result.as_object().into_iter().flatten() {
        output[key] = value.clone();
    }
    Ok((output, Exit::Success))
}

/// Applies the declared edits to the recorded upstream scene, when there is a
/// current one, so edits that do not fit fail now instead of at the next
/// build. Nothing is written.
fn check_edits(
    store: &ProjectStore,
    manifest: &SceneProjectManifest,
    identities: &BTreeMap<String, video_to_3d_core::scene_project::ContentHash>,
    operation: &str,
) -> Result<(), (String, Exit)> {
    use video_to_3d_core::scene_project::{ContentHash, OperationInput, ProjectPath};
    let declaration = manifest
        .operations
        .iter()
        .find(|declaration| declaration.id == operation)
        .ok_or_else(|| ("edit operation vanished".to_owned(), Exit::Internal))?;
    let [OperationInput::Operation(upstream)] = declaration.inputs.as_slice() else {
        return Ok(());
    };
    let Some(record) = manifest.artifacts.iter().find(|artifact| {
        artifact.produced_by == *upstream
            && Some(&artifact.operation_identity) == identities.get(upstream)
    }) else {
        return Ok(());
    };
    let scene = std::fs::read_to_string(store.resolve(&record.path))
        .map_err(|e| e.to_string())
        .and_then(|document| AssembledScene::from_json(&document).map_err(|e| e.to_string()))
        .map_err(|e| (e, Exit::InvalidProject))?;
    let mut verify = |number: usize, asset: &str, mesh: &ProjectPath, hash: &ContentHash| {
        let bytes = std::fs::read(store.resolve(mesh))
            .map_err(|e| format!("cannot read `{}`: {e}", mesh.as_str()))?;
        if ContentHash::of_bytes(&bytes) != *hash {
            return Err(format!(
                "`{}` does not match the content hash pinned by the edit",
                mesh.as_str()
            ));
        }
        // Where the build will copy it; nothing is written here.
        ProjectPath::new(format!(
            "artifacts/native/{operation}/{asset}-edit-{number}.glb"
        ))
        .map_err(|e| e.to_string())
    };
    video_to_3d_core::scene_edit::apply_edits(&scene, &declaration.edits, &mut verify)
        .map(|_| ())
        .map_err(|e| (e, Exit::InvalidProject))
}

enum EditSource<'a> {
    Document(&'a std::path::Path),
    Undo,
}

fn dispatch(args: &[String]) -> Outcome {
    let usage = |message: &str| Err((message.to_owned(), Exit::Usage));
    let Some(command) = args.first() else {
        return usage("missing command");
    };
    if command == "accept" {
        return accept::run(&args[1..]);
    }
    let Some(manifest) = args.get(1) else {
        return usage("missing project manifest path");
    };
    let manifest = PathBuf::from(manifest);
    let options = &args[2..];
    match command.as_str() {
        "generate-objects" => match options {
            [inventory, geometry, output] => generate_objects::run(&manifest, inventory.as_ref(), geometry.as_ref(), output.as_ref())
                .map(|result| (result, Exit::Success)).map_err(|reason| (reason, Exit::OperationFailure)),
            _ => usage("generate-objects needs keyframes.json, inventory.json, geometry.json and an output directory")
        },
        "appearance" => match options {
            [keyframes, output, adjustments @ ..] if adjustments.len() <= 1 => appearance::run(
                &manifest,
                keyframes.as_ref(),
                output.as_ref(),
                adjustments.first().map(|path| path.as_ref()),
            )
            .map(|report| (report, Exit::Success))
            .map_err(|e| (e, Exit::OperationFailure)),
            _ => usage("appearance needs scene.json, keyframes.json, an output scene path and optionally adjustments.json"),
        },
        "audio-request" => match options {
            [output] => audio::request(&manifest, output.as_ref(), None),
            [output, flag, objects] if flag == "--objects" => {
                audio::request(&manifest, output.as_ref(), Some(objects))
            }
            _ => return usage("audio-request needs scene.json, an output request path and optionally --objects <id,id,...>"),
        }
        .map(|result| (result, Exit::Success))
        .map_err(|e| (e, Exit::OperationFailure)),
        "attach-audio" => match options {
            [request, results, root, output] => audio::attach(
                &manifest,
                request.as_ref(),
                results.as_ref(),
                root.as_ref(),
                output.as_ref(),
            )
            .map(|result| (result, Exit::Success))
            .map_err(|e| (e, Exit::OperationFailure)),
            _ => usage("attach-audio needs scene.json, request.json, results.json, the project root and an output scene path"),
        },
        "object-library" => match options{
            [destination] => complete_scene::run(None,&manifest,std::path::Path::new(destination))
                .map(|report|(report,Exit::Success)).map_err(|e|(e,Exit::OperationFailure)),
            _=>usage("object-library requires <object-directory> <output.glb>"),
        },
        "complete-scene" => match options {
            [objects, destination] => complete_scene::run(Some(&manifest), std::path::Path::new(objects), std::path::Path::new(destination))
                .map(|report|(report,Exit::Success)).map_err(|e|(e,Exit::OperationFailure)),
            _ => usage("complete-scene requires <observed.glb> <object-directory> <completed.glb>"),
        },
        "learned-surface" => match options {
            [grids, output, rest @ ..] => {
                let (registration, inventory) = match rest {
                    [flag, path, inventory @ ..] if flag == "--registration" && inventory.len() <= 1 => (Some(path.as_ref()), inventory),
                    inventory if inventory.len() <= 1 => (None, inventory),
                    _ => return usage("expected [--registration registered.json] [inventory.json]"),
                };
                colmap_surface::run(&manifest, colmap_surface::Input::Learned(registration), grids.as_ref(), output.as_ref(), inventory.first().map(|path| path.as_ref()))
                    .map(|report| (report, Exit::Success))
                    .map_err(|e| (e, Exit::OperationFailure))
            }
            _ => usage("learned-surface needs keyframes.json, learned grids, a GLB destination and optionally an inventory"),
        },
        "colmap-surface" => match options {
            [registered, grids, output, inventory @ ..] if inventory.len() <= 1 => {
                colmap_surface::run(
                    &manifest,
                    colmap_surface::Input::Stereo(registered.as_ref()),
                    grids.as_ref(),
                    output.as_ref(),
                    inventory.first().map(|path| path.as_ref()),
                )
                .map(|report| (report, Exit::Success))
                .map_err(|e| (e, Exit::OperationFailure))
            }
            _ => usage("colmap-surface needs keyframes.json, registered.json, depth grids, a GLB destination and optionally an inventory"),
        },
        "provider-benchmark" if options.is_empty() => provider_benchmark(&manifest),
        "native-provider" => match options {
            [corpus] => native_provider(&manifest, corpus.as_ref()),
            _ => usage("native-provider needs parity.json and real-video-corpus.json"),
        },
        "detect" => detect(&manifest, options),
        "review" => match options {
            [corrections] => review(&manifest, corrections.as_ref()),
            _ => usage("review needs one corrections.json"),
        },
        "edit" => match options {
            [flag] if flag == "--undo" => edit(&manifest, EditSource::Undo),
            [edits] => edit(&manifest, EditSource::Document(edits.as_ref())),
            _ => usage("edit needs one edits.json or --undo"),
        },
        "build" => {
            let jobs = match options {
                [] => 1,
                [flag, value] if flag == "--jobs" => match value.parse::<usize>() {
                    Ok(jobs) if jobs > 0 => jobs,
                    _ => return usage("--jobs expects a positive integer"),
                },
                _ => return usage("build accepts only --jobs <n>"),
            };
            build(&manifest, jobs)
        }
        "status" if options.is_empty() => status(&manifest),
        "inspect" if options.is_empty() => inspect(&manifest),
        "export" => {
            let mut target = None;
            let mut scene_mode = None;
            let mut audio = None;
            for pair in options.chunks(2) {
                let [flag, value] = pair else {
                    return usage("export options require flag/value pairs");
                };
                match flag.as_str() {
                    "--target" if target.is_none() => target = Some(value.as_str()),
                    "--scene-mode" if scene_mode.is_none() => {
                        scene_mode = Some(match value.as_str() {
                            "completed" => SceneMode::Completed,
                            "observed" => SceneMode::Observed,
                            _ => return usage("--scene-mode expects completed or observed"),
                        });
                    }
                    "--audio" if audio.is_none() => {
                        audio = Some(match value.as_str() {
                            "include" => AudioExport::Include,
                            "omit" => AudioExport::Omit,
                            _ => return usage("--audio expects include or omit"),
                        });
                    }
                    _ => return usage("unknown or repeated export option"),
                }
            }
            let audio = audio.unwrap_or_default();
            match target {
                Some("web") if scene_mode.is_none() => export_web(&manifest, audio),
                Some("glb") => {
                    export_glb(&manifest, scene_mode.unwrap_or(SceneMode::Completed), audio)
                }
                _ => usage("export requires --target web or --target glb"),
            }
        }
        "status" | "inspect" => usage(&format!("{command} takes no options")),
        _ => usage(&format!("unknown command `{command}`")),
    }
}

fn project_error(error: SceneProjectError) -> (String, Exit) {
    let exit = match &error {
        SceneProjectError::Malformed(message) if message.starts_with("cannot ") => Exit::Internal,
        _ => Exit::InvalidProject,
    };
    (error.to_string(), exit)
}

fn open(
    manifest: &std::path::Path,
) -> Result<(ProjectStore, SceneProjectManifest), (String, Exit)> {
    ProjectStore::open(manifest).map_err(project_error)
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

fn reconcile_json(report: &ReconcileReport) -> Value {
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

fn build(manifest_path: &std::path::Path, jobs: usize) -> Outcome {
    let (store, mut manifest) = open(manifest_path)?;
    // Imported browser keyframes feed independent classic reconstruction
    // stages and observed scene assembly; unavailable capabilities stay explicit.
    // Reservations come from the reconciled manifest the build persists.
    let executor =
        BuiltInExecutor::for_project(store.root(), manifest_path).with_local_camera_registration();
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

/// Per-operation status derived without writing anything.
struct Status {
    manifest: SceneProjectManifest,
    verified: SceneProjectManifest,
    reconcile: ReconcileReport,
    operations: BTreeMap<String, Value>,
    complete: bool,
}

fn compute_status(
    manifest_path: &std::path::Path,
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

fn status(manifest_path: &std::path::Path) -> Outcome {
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

fn inspect(manifest_path: &std::path::Path) -> Outcome {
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

fn export_error(error: ExportError) -> (String, Exit) {
    let exit = match &error {
        ExportError::Incomplete(_) => Exit::Incomplete,
        ExportError::Unsupported(_) => Exit::Unsupported,
        ExportError::Invalid(_) => Exit::InvalidProject,
        ExportError::Io(_) => Exit::Internal,
    };
    (error.to_string(), exit)
}

/// An assembled scene no `scene_edit` derives another scene from: the
/// edited scene when edits are declared, else the assembly itself.
fn is_final_scene(manifest: &SceneProjectManifest, artifact: &ArtifactRecord) -> bool {
    use video_to_3d_core::scene_project::{OperationInput, OperationKind};
    artifact.kind == ArtifactKind::AssembledScene
        && !manifest.operations.iter().any(|operation| {
            operation.kind == OperationKind::SceneEdit
                && operation
                    .inputs
                    .contains(&OperationInput::Operation(artifact.produced_by.clone()))
        })
}

/// Shared export precondition: a complete build with one current scene.
fn current_scene(
    manifest_path: &std::path::Path,
    target: &str,
) -> Result<(ProjectStore, Status, ArtifactRecord), (String, Exit)> {
    let (store, status) = compute_status(manifest_path)?;
    if target == "web"
        && !status
            .manifest
            .exports
            .iter()
            .any(|export| export.format == ExportFormat::WebBundle)
    {
        return Err((
            "the project declares no web_bundle export".into(),
            Exit::InvalidProject,
        ));
    }
    if !status.complete {
        return Err((
            "the build is incomplete; run `video-to-3d build` first".into(),
            Exit::Incomplete,
        ));
    }
    let artifacts = status
        .verified
        .artifacts
        .iter()
        .filter(|artifact| is_final_scene(&status.verified, artifact))
        .cloned()
        .collect::<Vec<_>>();
    let [artifact] = artifacts.as_slice() else {
        return Err((
            format!("{target} export requires exactly one current assembled_scene artifact"),
            Exit::Incomplete,
        ));
    };
    let artifact = artifact.clone();
    Ok((store, status, artifact))
}

fn export_web(manifest_path: &std::path::Path, audio: AudioExport) -> Outcome {
    let (store, status, artifact) = current_scene(manifest_path, "web")?;
    let receipt =
        export_project_web_bundle(&store, &status.verified, manifest_path, &artifact, audio)
            .map_err(export_error)?;
    Ok((
        json!({"command":"export", "project_id":status.manifest.project_id,
        "export_receipt":receipt}),
        Exit::Success,
    ))
}

fn export_glb(manifest_path: &std::path::Path, mode: SceneMode, audio: AudioExport) -> Outcome {
    let (store, status, artifact) = current_scene(manifest_path, "GLB")?;
    let receipt = export_project_glb(
        &store,
        &status.verified,
        manifest_path,
        &artifact,
        mode,
        audio,
    )
    .map_err(export_error)?;
    Ok((
        json!({"command":"export", "project_id":status.manifest.project_id,
        "export_receipt":receipt}),
        Exit::Success,
    ))
}
