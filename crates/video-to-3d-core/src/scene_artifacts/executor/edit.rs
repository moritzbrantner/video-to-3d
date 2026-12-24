//! Built-in `scene_edit` operation (#90): derives an edited assembled scene
//! from the upstream one and the declared edits. The upstream scene and the
//! replacement source files are read-only; replacements are copied, after
//! their pinned hash is checked, into this operation's own directory.
use super::*;
use crate::scene_edit::{apply_edits, SceneEditAction};
use crate::scene_model::AssembledScene;
use crate::scene_project::OperationDeclaration;
use std::fs;

/// Apply an edit operation's declared edits to the upstream scene without
/// writing anything, so edits that do not fit fail before the build.
pub fn check_scene_edits(
    root: &Path,
    scene: &AssembledScene,
    operation: &OperationDeclaration,
) -> Result<(), String> {
    let directory = native_directory(&operation.id);
    let mut verify = |number: usize, asset: &str, source: &ProjectPath, hash: &ContentHash| {
        pinned_replacement(root, source, hash)?;
        replacement_copy(&directory, asset, number)
    };
    apply_edits(scene, &operation.edits, &mut verify).map(|_| ())
}

/// The replacement mesh an edit names, refused unless it has the pinned hash.
fn pinned_replacement(
    root: &Path,
    source: &ProjectPath,
    hash: &ContentHash,
) -> Result<Vec<u8>, String> {
    let bytes = fs::read(source.resolve(root))
        .map_err(|error| format!("cannot read `{}`: {error}", source.as_str()))?;
    if ContentHash::of_bytes(&bytes) != *hash {
        return Err(format!(
            "`{}` does not match the content hash pinned by the edit",
            source.as_str()
        ));
    }
    Ok(bytes)
}

/// Where the build copies the replacement of the given edit.
fn replacement_copy(directory: &str, asset: &str, number: usize) -> Result<ProjectPath, String> {
    ProjectPath::new(format!("{directory}/{asset}-edit-{number}.glb"))
        .map_err(|error| error.to_string())
}

impl BuiltInExecutor {
    pub(super) fn scene_edit(
        &self,
        request: &OperationRequest,
        cancel: &CancellationToken,
    ) -> AttemptOutcome {
        let directory = match self.output_directory(request, "scene edit", cancel) {
            Ok(directory) => directory,
            Err(outcome) => return outcome,
        };
        let run = || -> Result<ProducedArtifact, String> {
            let record = self.input(request, ArtifactKind::AssembledScene)?;
            let scene = AssembledScene::from_json(&self.document(record, cancel)?)
                .map_err(|error| error.to_string())?;
            let mut place = |number: usize,
                             asset: &str,
                             source: &ProjectPath,
                             hash: &ContentHash|
             -> Result<ProjectPath, String> {
                if cancel.is_canceled() {
                    return Err("scene edit canceled".into());
                }
                let bytes = pinned_replacement(&self.root, source, hash)?;
                let copy = replacement_copy(&directory, asset, number)?;
                write_atomically(&copy.resolve(&self.root), &bytes)?;
                Ok(copy)
            };
            let edited = apply_edits(&scene, &request.operation.edits, &mut place)?;
            let document = edited
                .to_canonical_json()
                .map_err(|error| error.to_string())?;
            if cancel.is_canceled() {
                return Err("scene edit canceled".into());
            }
            let mut produced =
                self.publish_document(&directory, &document, Reproducibility::Deterministic)?;
            let count = |action: SceneEditAction| {
                edited
                    .edits
                    .iter()
                    .filter(|record| record.action == action)
                    .count()
                    .to_string()
            };
            let observations = &mut produced.observations;
            observations.insert("edits".into(), edited.edits.len().to_string());
            observations.insert("removed_objects".into(), count(SceneEditAction::Remove));
            observations.insert("replaced_objects".into(), count(SceneEditAction::Replace));
            observations.insert(
                "removed_assets".into(),
                edited
                    .edits
                    .iter()
                    .flat_map(|record| record.removed_assets.iter().cloned())
                    .collect::<Vec<_>>()
                    .join(","),
            );
            Ok(produced)
        };
        match run() {
            Ok(produced) => AttemptOutcome::Succeeded(produced),
            Err(_) if cancel.is_canceled() => AttemptOutcome::Canceled,
            // The declared edits, not the operation, are wrong: retrying
            // cannot help, so the attempt budget is not charged.
            Err(message) => AttemptOutcome::Unsupported(message),
        }
    }
}
