//! Operations on semantic evidence: one module per operation, or per group of
//! operations over the same inputs. The steps the sidecar operations share are here.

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
