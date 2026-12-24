//! Exports of a complete project.

use crate::outcome::{Exit, Outcome};
use crate::status::{compute_status, is_final_scene, Status};
use serde_json::json;
use std::path::Path;
use video_to_3d_core::scene_audio::AudioExport;
use video_to_3d_core::scene_export::{export_project_glb, ExportError, SceneMode};
use video_to_3d_core::scene_project::{ArtifactRecord, ExportFormat};
use video_to_3d_core::scene_store::ProjectStore;
use video_to_3d_core::web_bundle::export_project_web_bundle;

/// Shared export precondition: a complete build with one current scene.
fn current_scene(
    manifest_path: &Path,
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

pub(crate) fn web(manifest_path: &Path, audio: AudioExport) -> Outcome {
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

pub(crate) fn glb(manifest_path: &Path, mode: SceneMode, audio: AudioExport) -> Outcome {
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

fn export_error(error: ExportError) -> (String, Exit) {
    let exit = match &error {
        ExportError::Incomplete(_) => Exit::Incomplete,
        ExportError::Unsupported(_) => Exit::Unsupported,
        ExportError::Invalid(_) => Exit::InvalidProject,
        ExportError::Io(_) => Exit::Internal,
    };
    (error.to_string(), exit)
}
