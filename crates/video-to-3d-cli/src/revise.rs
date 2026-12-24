//! User revisions recorded in a project: detection corrections and scene edits.

use crate::outcome::{open, project_error, Exit, Outcome};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::Path;
use video_to_3d_core::scene_model::AssembledScene;
use video_to_3d_core::scene_project::SceneProjectManifest;
use video_to_3d_core::scene_store::ProjectStore;

/// Records user corrections of the project's object detections (#72) in the
/// manifest. Detection and every stage that does not read detections keep
/// their identity, so the next `build` reuses them and recomputes only the
/// review and its consumers, which are listed.
pub(crate) fn review(manifest_path: &Path, corrections: &Path) -> Outcome {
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
pub(crate) fn edit(manifest_path: &Path, source: EditSource) -> Outcome {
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

pub(crate) enum EditSource<'a> {
    Document(&'a Path),
    Undo,
}
