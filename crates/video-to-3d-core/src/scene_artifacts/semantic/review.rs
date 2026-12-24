//! User corrections applied to a recorded inventory (#72).

use super::super::*;
use crate::semantic_inventory::SemanticInventoryArtifact;

impl BuiltInExecutor {
    /// Built-in semantic review (#72): the provider inventory with the
    /// declared user corrections applied, or passed through without any.
    /// Fails closed, without publishing, on corrections that do not fit the
    /// recorded evidence.
    pub(in crate::scene_artifacts) fn semantic_review(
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
                    "semantic review output would overwrite declared path {}",
                    path.as_str()
                ))
            }
            Err(message) => return AttemptOutcome::Failed(message),
            Ok(None) => {}
        }
        let run = || -> Result<ProducedArtifact, String> {
            let record = self.input(request, ArtifactKind::SemanticInventory)?;
            let inventory = SemanticInventoryArtifact::from_json(&self.document(record, cancel)?)?;
            let reviewed = match &request.operation.corrections {
                Some(corrections) => {
                    crate::semantic_review::apply_corrections(&inventory, corrections)?
                }
                None => inventory,
            };
            let output = ProjectPath::new(format!("{directory}/artifact.json"))
                .map_err(|e| e.to_string())?;
            let document = reviewed.to_json();
            write_atomically(&output.resolve(&self.root), document.as_bytes())?;
            let mut produced = ProducedArtifact::new(
                output,
                ContentHash::of_bytes(document.as_bytes()),
                Reproducibility::Deterministic,
            );
            let review = reviewed.review.as_ref();
            let observations = &mut produced.observations;
            observations.insert(
                "corrections".into(),
                request
                    .operation
                    .corrections
                    .as_ref()
                    .map_or(0, |corrections| corrections.corrections.len())
                    .to_string(),
            );
            observations.insert(
                "corrected_observations".into(),
                review
                    .map_or(0, |r| r.corrected_observations.len())
                    .to_string(),
            );
            observations.insert(
                "rejected_observations".into(),
                review
                    .map_or(0, |r| r.rejected_observations.len())
                    .to_string(),
            );
            observations.insert(
                "corrected_tracks".into(),
                review.map_or(0, |r| r.corrected_tracks.len()).to_string(),
            );
            Ok(produced)
        };
        match run() {
            Ok(produced) => AttemptOutcome::Succeeded(produced),
            Err(_) if cancel.is_canceled() => AttemptOutcome::Canceled,
            // The declared corrections, not the review, are wrong: retrying
            // cannot help, so the attempt budget is not charged.
            Err(message) => AttemptOutcome::Unsupported(message),
        }
    }
}
