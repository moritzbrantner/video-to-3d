//! Built-in operations of a project build.

use super::files::*;
use super::keyframes::KeyframesArtifact;
use super::recorded_sidecars::recorded_sidecar_paths;
use super::surface_mesh::SurfaceMeshArtifact;
use super::texture_bake::{bake_classified, texture_bake_output, BakeFailure};
use crate::scene_project::{
    ArtifactKind, ContentHash, OperationKind, ProjectPath, SceneProjectManifest,
};
use crate::scene_runner::{
    AttemptOutcome, CancellationToken, OperationExecutor, OperationRequest, ProducedArtifact,
    ResolvedInput,
};
use crate::scene_store::Reproducibility;
use std::path::{Path, PathBuf};

mod edit;
mod native;
mod semantic;
mod sidecar;

pub use edit::check_scene_edits;
pub use semantic::{
    detect_keyframe_objects, generate_object_candidates, CLEAN_PLATE_ENVIRONMENT,
    CLEAN_PLATE_PROTOCOL, DEFAULT_CLEAN_PLATE_SIDECAR, DEFAULT_GENERATION_SIDECAR, DEFAULT_SIDECAR,
    GENERATION_ENVIRONMENT, GENERATION_PROTOCOL, SIDECAR_ENVIRONMENT, SIDECAR_PROTOCOL,
};

/// The directory the executor publishes an operation's files into.
fn native_directory(operation: &str) -> String {
    format!("artifacts/native/{operation}")
}

/// Native executor for the built-in operations that have an implementation.
/// Classic sparse/dense/mesh stages, observed environment assembly and
/// texture_bake are available. Video decoding remains browser-owned; other
/// capabilities and unintegrated provider adapters report unsupported.
#[derive(Clone, Debug)]
pub struct BuiltInExecutor {
    root: PathBuf,
    reservations: Reservations,
    camera_sidecar: Option<PathBuf>,
    /// Semantic sidecar program instead of the default.
    semantic_sidecar: Option<PathBuf>,
    /// Clean-plate sidecar program instead of the default.
    clean_plate_sidecar: Option<PathBuf>,
    /// Object-generation sidecar program instead of the default.
    generation_sidecar: Option<PathBuf>,
}

#[derive(Clone, Debug)]
enum Reservations {
    Fixed {
        manifest: std::sync::Arc<std::sync::RwLock<SceneProjectManifest>>,
    },
    /// Re-read at execution, so the reconciled manifest a build persisted
    /// before running decides (dropped stale records do not block an output).
    ManifestFile(PathBuf),
}

/// Declared paths and their owners (media inputs, exports, artifacts
/// recorded by operations and the sidecars those artifacts list), which an
/// output of another owner must never overwrite.
fn reserved_paths(root: &Path, manifest: &SceneProjectManifest) -> Vec<(String, ProjectPath)> {
    let mut reserved: Vec<(String, ProjectPath)> = manifest
        .inputs
        .iter()
        .map(|input| (String::new(), input.path.clone()))
        .collect();
    reserved.extend(
        manifest
            .exports
            .iter()
            .map(|export| (String::new(), export.path.clone())),
    );
    reserved.extend(
        manifest
            .artifacts
            .iter()
            .map(|artifact| (artifact.produced_by.clone(), artifact.path.clone())),
    );
    // Sidecar paths are unconstrained, so a recorded artifact may own files
    // anywhere in the project, including another bake's directory. An
    // unreadable or opaque document lists none (reconciliation judges it).
    for artifact in &manifest.artifacts {
        reserved.extend(
            recorded_sidecar_paths(root, artifact)
                .into_iter()
                .map(|path| (artifact.produced_by.clone(), path)),
        );
    }
    reserved
}

impl BuiltInExecutor {
    /// Reservations from an in-memory manifest.
    pub fn new(project_root: impl Into<PathBuf>, manifest: &SceneProjectManifest) -> Self {
        let root = project_root.into();
        let reservations = Reservations::Fixed {
            manifest: std::sync::Arc::new(std::sync::RwLock::new(manifest.clone())),
        };
        Self {
            root,
            reservations,
            semantic_sidecar: None,
            camera_sidecar: None,
            clean_plate_sidecar: None,
            generation_sidecar: None,
        }
    }

    /// Reservations re-read from the project manifest at each execution; use
    /// this with [`crate::scene_store::ProjectStore::build`], which reconciles
    /// and saves the manifest before running.
    pub fn for_project(
        project_root: impl Into<PathBuf>,
        manifest_path: impl Into<PathBuf>,
    ) -> Self {
        Self {
            root: project_root.into(),
            reservations: Reservations::ManifestFile(manifest_path.into()),
            semantic_sidecar: None,
            camera_sidecar: None,
            clean_plate_sidecar: None,
            generation_sidecar: None,
        }
    }

    /// A declared path of another owner inside `directory` (or the directory
    /// itself, or one of its ancestors).
    fn collision(&self, operation: &str, directory: &str) -> Result<Option<ProjectPath>, String> {
        let loaded;
        let reserved = match &self.reservations {
            Reservations::Fixed { manifest } => {
                let snapshot = manifest
                    .read()
                    .map_err(|_| "executor manifest lock poisoned")?
                    .clone();
                loaded = reserved_paths(&self.root, &snapshot);
                &loaded
            }
            Reservations::ManifestFile(path) => {
                loaded = reserved_paths(
                    &self.root,
                    &SceneProjectManifest::load(path).map_err(|error| error.to_string())?,
                );
                &loaded
            }
        };
        // ProjectPath manifest uniqueness folds ASCII case. Match it here,
        // including ancestor/descendant collisions, before any sidecar write.
        let folded_directory = directory.to_ascii_lowercase();
        Ok(reserved
            .iter()
            .filter(|(owner, _)| owner != operation)
            .map(|(_, path)| path)
            .find(|path| {
                let folded_path = path.as_str().to_ascii_lowercase();
                folded_path == folded_directory
                    || folded_path.starts_with(&format!("{folded_directory}/"))
                    || folded_directory.starts_with(&format!("{folded_path}/"))
            })
            .cloned())
    }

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
        let directory = native_directory(&request.operation.id);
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

    fn texture_bake(
        &self,
        request: &OperationRequest,
        cancel: &CancellationToken,
    ) -> AttemptOutcome {
        // Exactly one input of each kind: every input is part of the
        // operation identity, so an ignored extra input is not allowed.
        let inputs = |kind: ArtifactKind| -> Vec<ProjectPath> {
            request
                .inputs
                .iter()
                .filter_map(|input| match input {
                    ResolvedInput::Artifact(artifact) if artifact.kind == kind => {
                        Some(artifact.path.clone())
                    }
                    _ => None,
                })
                .collect()
        };
        let (keyframes, mesh) = (
            inputs(ArtifactKind::Keyframes),
            inputs(ArtifactKind::SurfaceMesh),
        );
        let ([keyframes], [mesh]) = (keyframes.as_slice(), mesh.as_slice()) else {
            return AttemptOutcome::Failed(format!(
                "texture_bake needs exactly one keyframes and one surface_mesh input (got {} and {})",
                keyframes.len(),
                mesh.len()
            ));
        };
        if request.inputs.len() != 2 {
            return AttemptOutcome::Failed(
                "texture_bake takes only a keyframes and a surface_mesh input".into(),
            );
        }
        let output = match texture_bake_output(&request.operation.id) {
            Ok(output) => output,
            Err(error) => return AttemptOutcome::Failed(error),
        };
        let directory = parent(&output).unwrap_or_default();
        let collision = match self.collision(&request.operation.id, directory) {
            Ok(collision) => collision,
            Err(error) => return AttemptOutcome::Failed(error),
        };
        // A declaration conflict is not an attempt: nothing was baked, and
        // fixing the declaration must not find the budget exhausted.
        if let Some(path) = collision {
            return AttemptOutcome::Unsupported(format!(
                "texture_bake output directory `{directory}` would overwrite the declared path `{}`",
                path.as_str()
            ));
        }
        match bake_classified(&self.root, &output, keyframes, mesh, cancel) {
            Ok(outcome) => {
                let list = |frames: &[usize]| {
                    frames
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(",")
                };
                let mut produced = ProducedArtifact::new(
                    output,
                    outcome.content_hash,
                    Reproducibility::Deterministic,
                );
                let observations = &mut produced.observations;
                observations.insert("diagnostic".into(), outcome.diagnostic);
                observations.insert("appearance".into(), outcome.invalidation.diagnostic());
                observations.insert("textures_written".into(), list(&outcome.written));
                observations.insert("textures_reused".into(), list(&outcome.reused));
                AttemptOutcome::Succeeded(produced)
            }
            Err(_) if cancel.is_canceled() => AttemptOutcome::Canceled,
            // Not charged against the bake's attempt budget: the input, not
            // the bake, is wrong.
            Err(BakeFailure::IncompatibleInput(message)) => AttemptOutcome::Unsupported(message),
            Err(BakeFailure::Other(message)) => AttemptOutcome::Failed(message),
        }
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

impl OperationExecutor for BuiltInExecutor {
    fn prepare_wave(
        &self,
        manifest: &SceneProjectManifest,
    ) -> Result<(), crate::scene_project::SceneProjectError> {
        if let Reservations::Fixed { manifest: current } = &self.reservations {
            *current.write().map_err(|_| {
                crate::scene_project::SceneProjectError::Invalid(
                    "executor manifest lock poisoned".into(),
                )
            })? = manifest.clone();
        }
        Ok(())
    }

    fn execute(&self, request: &OperationRequest, cancel: &CancellationToken) -> AttemptOutcome {
        let kind = request.operation.kind;
        if kind == OperationKind::TextureBake && request.provider.is_none() {
            return self.texture_bake(request, cancel);
        }
        let local = request.provider.as_ref().is_some_and(|provider| {
            provider.location == crate::scene_project::ProviderLocation::Local
        });
        if kind == OperationKind::SemanticInventory && local {
            return self.semantic_inventory(request, cancel);
        }
        if kind == OperationKind::CleanPlate && local {
            return self.clean_plate(request, cancel);
        }
        if kind == OperationKind::ObjectGeneration && local {
            return self.object_generation(request, cancel);
        }
        if kind == OperationKind::SemanticReview && request.provider.is_none() {
            return self.semantic_review(request, cancel);
        }
        if kind == OperationKind::SceneEdit && request.provider.is_none() {
            return self.scene_edit(request, cancel);
        }
        if kind == OperationKind::ObjectIdentity && request.provider.is_none() {
            return self.object_identity(request, cancel);
        }
        if kind == OperationKind::ObjectMasks && request.provider.is_none() {
            return self.object_masks(request, cancel);
        }
        if kind == OperationKind::ObjectReferences && request.provider.is_none() {
            return self.object_references(request, cancel);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if kind == OperationKind::ObjectPlacement && request.provider.is_none() {
            return self.object_placement(request, cancel);
        }
        if request.provider.is_none() {
            if let Some(outcome) = self.native_stage(request, cancel) {
                return outcome;
            }
        }
        let name = serde_json::to_value(kind)
            .ok()
            .and_then(|value| value.as_str().map(str::to_owned))
            .unwrap_or_else(|| "operation".into());
        AttemptOutcome::Unsupported(match &request.provider {
            Some(provider) => format!(
                "provider `{}` for {name} has no native adapter in this build",
                provider.id
            ),
            None => format!("{name} has no native executor in this build"),
        })
    }
}
