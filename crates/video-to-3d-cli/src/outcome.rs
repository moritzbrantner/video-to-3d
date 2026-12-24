//! What a command returns: one JSON document and an exit code.

use serde_json::Value;
use std::path::Path;
use video_to_3d_core::scene_project::{SceneProjectError, SceneProjectManifest};
use video_to_3d_core::scene_store::ProjectStore;

/// Process exit codes. Scripts can rely on these values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Exit {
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

pub(crate) type Outcome = Result<(Value, Exit), (String, Exit)>;

pub(crate) fn project_error(error: SceneProjectError) -> (String, Exit) {
    let exit = match &error {
        SceneProjectError::Malformed(message) if message.starts_with("cannot ") => Exit::Internal,
        _ => Exit::InvalidProject,
    };
    (error.to_string(), exit)
}

pub(crate) fn open(
    manifest: &Path,
) -> Result<(ProjectStore, SceneProjectManifest), (String, Exit)> {
    ProjectStore::open(manifest).map_err(project_error)
}
