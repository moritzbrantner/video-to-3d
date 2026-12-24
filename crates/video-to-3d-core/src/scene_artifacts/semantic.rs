//! Operations on semantic evidence: one module per operation, or per group of
//! operations over the same inputs. The steps every operation shares are here.

use super::*;

mod clean_plate;
mod generation;
mod inventory;
mod objects;
mod review;

pub use clean_plate::{CLEAN_PLATE_ENVIRONMENT, CLEAN_PLATE_PROTOCOL, DEFAULT_CLEAN_PLATE_SIDECAR};
pub use generation::{
    generate_object_candidates, DEFAULT_GENERATION_SIDECAR, GENERATION_ENVIRONMENT,
    GENERATION_PROTOCOL,
};
pub use inventory::{
    detect_keyframe_objects, DEFAULT_SIDECAR, SIDECAR_ENVIRONMENT, SIDECAR_PROTOCOL,
};

impl BuiltInExecutor {
    /// The directory an operation publishes into, or how the attempt ends when it
    /// is canceled or another owner declared a path there. `what` names the output.
    fn output_directory(
        &self,
        request: &OperationRequest,
        what: &str,
        cancel: &CancellationToken,
    ) -> Result<String, AttemptOutcome> {
        if cancel.is_canceled() {
            return Err(AttemptOutcome::Canceled);
        }
        let directory = format!("artifacts/native/{}", request.operation.id);
        match self.collision(&request.operation.id, &directory) {
            Ok(None) => Ok(directory),
            Ok(Some(path)) => Err(AttemptOutcome::Unsupported(format!(
                "{what} output would overwrite declared path {}",
                path.as_str()
            ))),
            Err(message) => Err(AttemptOutcome::Failed(message)),
        }
    }

    /// Write the operation's document and describe it, without observations yet.
    fn publish_document(
        &self,
        directory: &str,
        document: &str,
        reproducibility: Reproducibility,
    ) -> Result<ProducedArtifact, String> {
        let output =
            ProjectPath::new(format!("{directory}/artifact.json")).map_err(|e| e.to_string())?;
        write_atomically(&output.resolve(&self.root), document.as_bytes())?;
        Ok(ProducedArtifact::new(
            output,
            ContentHash::of_bytes(document.as_bytes()),
            reproducibility,
        ))
    }

    /// The keyframes a sidecar is offered. `what` names the reader when canceled.
    fn offered_keyframes(
        &self,
        request: &OperationRequest,
        what: &str,
        cancel: &CancellationToken,
    ) -> Result<KeyframesArtifact, String> {
        KeyframesArtifact::from_json_with_cancel(
            &self.document(self.input(request, ArtifactKind::Keyframes)?, cancel)?,
            || {
                if cancel.is_canceled() {
                    Err(format!("{what} keyframes read canceled"))
                } else {
                    Ok(())
                }
            },
        )
    }
}

/// How a run ends: an error after cancellation is a cancellation.
fn finished(
    result: Result<Option<ProducedArtifact>, String>,
    cancel: &CancellationToken,
) -> AttemptOutcome {
    match result {
        Ok(Some(produced)) => AttemptOutcome::Succeeded(produced),
        Ok(None) => AttemptOutcome::Canceled,
        Err(_) if cancel.is_canceled() => AttemptOutcome::Canceled,
        Err(message) => AttemptOutcome::Failed(message),
    }
}

/// A model's answer is not repeatable, and a missing model may answer later.
fn generated(available: bool) -> Reproducibility {
    if available {
        Reproducibility::NonDeterministic
    } else {
        Reproducibility::Provisional
    }
}

/// The program chosen on the executor, else by the environment, else on the `PATH`.
fn sidecar_program(chosen: &Option<PathBuf>, environment: &str, default: &str) -> PathBuf {
    chosen
        .clone()
        .or_else(|| std::env::var_os(environment).map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from(default))
}
