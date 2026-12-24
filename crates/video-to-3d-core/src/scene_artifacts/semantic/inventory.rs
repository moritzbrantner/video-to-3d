//! Native adapter of the `semantic_inventory` provider operation (#60).
//!
//! The model runtime is an external local program (the semantic sidecar,
//! protocol [`SIDECAR_PROTOCOL`]): Rust offers it the browser keyframes and
//! the vocabulary, the program answers with detections, masks and tracks (or
//! an honest `unavailable`), and Rust validates the answer with the shared
//! [`SemanticInventoryArtifact`] rules before anything is recorded. Swapping
//! the runtime (in-process ONNX, browser inference) changes only how the
//! answer is produced, never the artifact.
//!
//! The program is resolved from [`BuiltInExecutor::with_semantic_sidecar`],
//! else the [`SIDECAR_ENVIRONMENT`] variable, else [`DEFAULT_SIDECAR`] on the
//! `PATH`. A program that cannot be started records an unavailable result:
//! segmentation is an optional capability (Atlas 4.6), so the rest of the
//! build stays usable.
use super::super::sidecar::{run_sidecar, Exchange, SidecarRun};
use super::super::*;
use crate::semantic_inventory::{
    default_room_vocabulary, SegmentationStatus, SemanticFrame, SemanticInventoryArtifact,
    SemanticMeasurements, SemanticModel, SemanticObservation, SemanticProvider, SemanticRuntime,
    SemanticTrack, SemanticUncertainty, SemanticVocabulary, VocabularySource,
    SEMANTIC_INVENTORY_SCHEMA_VERSION,
};
use serde::Deserialize;

pub const SIDECAR_PROTOCOL: &str = "video-to-3d-semantic-sidecar/1";
/// Environment variable naming the sidecar executable.
pub const SIDECAR_ENVIRONMENT: &str = "VIDEO_TO_3D_SEMANTIC_SIDECAR";
/// The sidecar looked up on the `PATH` when nothing else names one; the
/// repository ships it as `tools/semantic-sidecar/video-to-3d-semantic-sidecar`.
pub const DEFAULT_SIDECAR: &str = "video-to-3d-semantic-sidecar";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AvailableResponse {
    protocol: String,
    #[allow(dead_code)]
    status: String,
    models: Vec<SemanticModel>,
    runtime: SemanticRuntime,
    observations: Vec<SemanticObservation>,
    tracks: Vec<SemanticTrack>,
    uncertainties: Vec<SemanticUncertainty>,
    measurements: Option<SemanticMeasurements>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UnavailableResponse {
    protocol: String,
    #[allow(dead_code)]
    status: String,
    reason: String,
}

impl BuiltInExecutor {
    /// Run semantic inventory with this sidecar program instead of the
    /// environment variable or the default.
    pub fn with_semantic_sidecar(mut self, program: impl Into<PathBuf>) -> Self {
        self.semantic_sidecar = Some(program.into());
        self
    }

    fn sidecar_program(&self) -> PathBuf {
        self.semantic_sidecar
            .clone()
            .or_else(|| std::env::var_os(SIDECAR_ENVIRONMENT).map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from(DEFAULT_SIDECAR))
    }

    pub(in crate::scene_artifacts) fn semantic_inventory(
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
                    "semantic output would overwrite declared path {}",
                    path.as_str()
                ))
            }
            Err(message) => return AttemptOutcome::Failed(message),
            Ok(None) => {}
        }
        match self.run_semantic_inventory(request, cancel, &directory) {
            Ok(Some(produced)) => AttemptOutcome::Succeeded(produced),
            Ok(None) => AttemptOutcome::Canceled,
            Err(_) if cancel.is_canceled() => AttemptOutcome::Canceled,
            Err(message) => AttemptOutcome::Failed(message),
        }
    }

    fn run_semantic_inventory(
        &self,
        request: &OperationRequest,
        cancel: &CancellationToken,
        directory: &str,
    ) -> Result<Option<ProducedArtifact>, String> {
        let provider = request
            .provider
            .as_ref()
            .ok_or("semantic inventory needs its declared provider")?;
        let keyframes = KeyframesArtifact::from_json_with_cancel(
            &self.document(self.input(request, ArtifactKind::Keyframes)?, cancel)?,
            || {
                if cancel.is_canceled() {
                    Err("semantic keyframes read canceled".into())
                } else {
                    Ok(())
                }
            },
        )?;
        let (source, terms) = match &request.operation.vocabulary {
            Some(terms) => (VocabularySource::Project, terms.clone()),
            None => (VocabularySource::Default, default_room_vocabulary()),
        };
        let Some(artifact) = detect_keyframe_objects(
            &self.root,
            &keyframes,
            &self.sidecar_program(),
            &provider.id,
            provider.revision.as_deref().unwrap_or_default(),
            SemanticVocabulary { source, terms },
            cancel,
        )?
        else {
            return Ok(None);
        };
        let output =
            ProjectPath::new(format!("{directory}/artifact.json")).map_err(|e| e.to_string())?;
        let document = artifact.to_json();
        write_atomically(&output.resolve(&self.root), document.as_bytes())?;
        let available = artifact.status == SegmentationStatus::Available;
        let mut produced = ProducedArtifact::new(
            output,
            ContentHash::of_bytes(document.as_bytes()),
            if available {
                Reproducibility::NonDeterministic
            } else {
                Reproducibility::Provisional
            },
        );
        produced.observations.insert(
            "segmentation".into(),
            if available {
                "available"
            } else {
                "unavailable"
            }
            .into(),
        );
        if let Some(reason) = &artifact.unavailable_reason {
            produced
                .observations
                .insert("segmentation_reason".into(), reason.clone());
        } else {
            produced.observations.insert(
                "semantic_observations".into(),
                artifact.observations.len().to_string(),
            );
            produced
                .observations
                .insert("semantic_tracks".into(), artifact.tracks.len().to_string());
        }
        Ok(Some(produced))
    }
}

/// Detect objects from locally decoded RGBA frames and validate their masks and tracks.
pub fn detect_keyframe_objects(
    root: &Path,
    keyframes: &KeyframesArtifact,
    program: &Path,
    provider_id: &str,
    revision: &str,
    vocabulary: SemanticVocabulary,
    cancel: &CancellationToken,
) -> Result<Option<SemanticInventoryArtifact>, String> {
    let SemanticVocabulary { source, terms } = vocabulary;
    let mut frames = Vec::with_capacity(keyframes.frames.len());
    let mut offered = Vec::with_capacity(keyframes.frames.len());
    for frame in &keyframes.frames {
        if cancel.is_canceled() {
            return Ok(None);
        }
        let path = frame.pixels.resolve(root);
        let expected = u64::from(frame.width) * u64::from(frame.height) * 4;
        match crate::scene_store::hash_file(&path) {
            Some((hash, length)) if hash == frame.content_hash && length == expected => {}
            _ => {
                return Err(format!(
                    "keyframe {} pixels do not match their recorded identity",
                    frame.frame_index
                ))
            }
        }
        let absolute = fs::canonicalize(&path).map_err(|error| error.to_string())?;
        offered.push(serde_json::json!({
            "frame_index": frame.frame_index,
            "width": frame.width,
            "height": frame.height,
            "content_hash": frame.content_hash.as_str(),
            "rgba_path": absolute,
        }));
        frames.push(SemanticFrame {
            frame_index: frame.frame_index,
            width: frame.width,
            height: frame.height,
            content_hash: frame.content_hash.clone(),
        });
    }
    let exchange = Exchange::new("inventory")?;
    let request_path = exchange.0.join("request.json");
    let response_path = exchange.0.join("response.json");
    let document = serde_json::json!({
        "protocol": SIDECAR_PROTOCOL,
        "provider": {"id": provider_id, "revision": revision},
        "vocabulary": terms,
        "frames": offered,
    });
    fs::write(&request_path, document.to_string()).map_err(|error| error.to_string())?;

    let mut artifact = SemanticInventoryArtifact {
        schema_version: SEMANTIC_INVENTORY_SCHEMA_VERSION,
        status: SegmentationStatus::Unavailable,
        unavailable_reason: None,
        provider: SemanticProvider {
            id: provider_id.to_owned(),
            revision: revision.to_owned(),
            models: Vec::new(),
            runtime: None,
        },
        vocabulary: SemanticVocabulary { source, terms },
        frames,
        observations: Vec::new(),
        tracks: Vec::new(),
        uncertainties: Vec::new(),
        measurements: None,
        review: None,
    };
    match run_sidecar(
        "semantic",
        program,
        &request_path,
        &response_path,
        &exchange.0,
        cancel,
    )? {
        SidecarRun::Canceled => return Ok(None),
        SidecarRun::NotStarted(reason) => artifact.unavailable_reason = Some(reason),
        SidecarRun::Response(bytes) => {
            let value: serde_json::Value = serde_json::from_slice(&bytes)
                .map_err(|error| format!("semantic sidecar response is not JSON: {error}"))?;
            match value.get("status").and_then(serde_json::Value::as_str) {
                Some("available") => {
                    let response: AvailableResponse = serde_json::from_value(value)
                        .map_err(|error| format!("semantic sidecar response: {error}"))?;
                    check_protocol(&response.protocol)?;
                    artifact.status = SegmentationStatus::Available;
                    artifact.provider.models = response.models;
                    artifact.provider.runtime = Some(response.runtime);
                    artifact.observations = response.observations;
                    artifact.tracks = response.tracks;
                    artifact.uncertainties = response.uncertainties;
                    artifact.measurements = response.measurements;
                }
                Some("unavailable") => {
                    let response: UnavailableResponse = serde_json::from_value(value)
                        .map_err(|error| format!("semantic sidecar response: {error}"))?;
                    check_protocol(&response.protocol)?;
                    artifact.unavailable_reason = Some(response.reason);
                }
                _ => return Err("semantic sidecar response has no valid status".into()),
            }
        }
    }
    artifact.validate()?;
    artifact.validate_against_keyframes(keyframes)?;
    if cancel.is_canceled() {
        return Ok(None);
    }
    Ok(Some(artifact))
}

fn check_protocol(protocol: &str) -> Result<(), String> {
    if protocol == SIDECAR_PROTOCOL {
        Ok(())
    } else {
        Err(format!(
            "semantic sidecar speaks `{protocol}`, expected `{SIDECAR_PROTOCOL}`"
        ))
    }
}
