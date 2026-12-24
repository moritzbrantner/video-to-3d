//! Built-in `scene_edit` operation (#90): derives an edited assembled scene
//! from the upstream one and the declared edits. The upstream scene and the
//! replacement source files are read-only; replacements are copied, after
//! their pinned hash is checked, into this operation's own directory.
use super::*;
use crate::scene_edit::{apply_edits, SceneEditAction};
use crate::scene_model::AssembledScene;
use std::fs;

impl BuiltInExecutor {
    pub(super) fn scene_edit(
        &self,
        request: &OperationRequest,
        cancel: &CancellationToken,
    ) -> AttemptOutcome {
        if cancel.is_canceled() {
            return AttemptOutcome::Canceled;
        }
        let directory = format!("artifacts/native/{}", request.operation.id);
        match self.collision(&request.operation.id, &directory) {
            Ok(Some(path)) => {
                return AttemptOutcome::Unsupported(format!(
                    "scene edit output would overwrite declared path {}",
                    path.as_str()
                ))
            }
            Err(message) => return AttemptOutcome::Failed(message),
            Ok(None) => {}
        }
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
                let bytes = fs::read(source.resolve(&self.root))
                    .map_err(|error| format!("cannot read `{}`: {error}", source.as_str()))?;
                if ContentHash::of_bytes(&bytes) != *hash {
                    return Err(format!(
                        "`{}` does not match the content hash pinned by the edit",
                        source.as_str()
                    ));
                }
                let copy = ProjectPath::new(format!("{directory}/{asset}-edit-{number}.glb"))
                    .map_err(|error| error.to_string())?;
                write_atomically(&copy.resolve(&self.root), &bytes)?;
                Ok(copy)
            };
            let edited = apply_edits(&scene, &request.operation.edits, &mut place)?;
            let output = ProjectPath::new(format!("{directory}/artifact.json"))
                .map_err(|error| error.to_string())?;
            let document = edited
                .to_canonical_json()
                .map_err(|error| error.to_string())?;
            if cancel.is_canceled() {
                return Err("scene edit canceled".into());
            }
            write_atomically(&output.resolve(&self.root), document.as_bytes())?;
            let mut produced = ProducedArtifact::new(
                output,
                ContentHash::of_bytes(document.as_bytes()),
                Reproducibility::Deterministic,
            );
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
