//! Clean-plate references (#64) from the local inpainting sidecar.

use super::super::sidecar::{run_sidecar, Exchange, SidecarRun};
use super::super::*;
use crate::semantic_inventory::{SemanticInventoryArtifact, SemanticModel, SemanticRuntime};
use serde::Deserialize;

/// Protocol of the local clean-plate (inpainting) sidecar.
pub const CLEAN_PLATE_PROTOCOL: &str = "video-to-3d-clean-plate-sidecar/1";
/// Environment variable naming the clean-plate sidecar executable.
pub const CLEAN_PLATE_ENVIRONMENT: &str = "VIDEO_TO_3D_CLEAN_PLATE_SIDECAR";
/// The clean-plate sidecar looked up on the `PATH` by default; the repository
/// ships it as `tools/semantic-sidecar/video-to-3d-clean-plate-sidecar`.
pub const DEFAULT_CLEAN_PLATE_SIDECAR: &str = "video-to-3d-clean-plate-sidecar";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PlateEditResult {
    edit_id: String,
    status: String,
    #[serde(default)]
    reason: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PlateResponse {
    protocol: String,
    status: String,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    models: Vec<SemanticModel>,
    #[serde(default)]
    runtime: Option<SemanticRuntime>,
    #[serde(default)]
    edits: Vec<PlateEditResult>,
}

impl BuiltInExecutor {
    /// Run clean plates with this sidecar program instead of the environment
    /// variable or the default.
    pub fn with_clean_plate_sidecar(mut self, program: impl Into<PathBuf>) -> Self {
        self.clean_plate_sidecar = Some(program.into());
        self
    }

    /// Clean-plate references (#64) from a local inpainting sidecar.
    pub(in crate::scene_artifacts) fn clean_plate(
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
                    "clean plate output would overwrite declared path {}",
                    path.as_str()
                ))
            }
            Err(message) => return AttemptOutcome::Failed(message),
            Ok(None) => {}
        }
        match self.run_clean_plate(request, cancel, &directory) {
            Ok(Some(produced)) => AttemptOutcome::Succeeded(produced),
            Ok(None) => AttemptOutcome::Canceled,
            Err(_) if cancel.is_canceled() => AttemptOutcome::Canceled,
            Err(message) => AttemptOutcome::Failed(message),
        }
    }

    fn run_clean_plate(
        &self,
        request: &OperationRequest,
        cancel: &CancellationToken,
        directory: &str,
    ) -> Result<Option<ProducedArtifact>, String> {
        use crate::clean_plate::{
            plan_clean_plates, CleanPlate, CleanPlateArtifact, PlateClassification, PlateOutput,
            PlateProvider, PlateStatus, CLEAN_PLATE_SCHEMA_VERSION,
        };
        let provider = request
            .provider
            .as_ref()
            .ok_or("clean plates need their declared provider")?;
        let revision = provider.revision.clone().unwrap_or_default();
        let keyframes = KeyframesArtifact::from_json_with_cancel(
            &self.document(self.input(request, ArtifactKind::Keyframes)?, cancel)?,
            || {
                if cancel.is_canceled() {
                    Err("clean plate keyframes read canceled".into())
                } else {
                    Ok(())
                }
            },
        )?;
        let inventory = SemanticInventoryArtifact::from_json(&self.document(
            self.input(request, ArtifactKind::SemanticInventory)?,
            cancel,
        )?)?;
        inventory.validate_against_keyframes(&keyframes)?;
        let references_record = self.input(request, ArtifactKind::ObjectReferences)?;
        let references = crate::object_references::ObjectReferencesArtifact::from_json(
            &self.document(references_record, cancel)?,
        )?;
        let requests = plan_clean_plates(&inventory, &references, (&provider.id, &revision));
        let mut artifact = CleanPlateArtifact {
            schema_version: CLEAN_PLATE_SCHEMA_VERSION,
            status: PlateStatus::Available,
            unavailable_reason: None,
            provider: PlateProvider {
                id: provider.id.clone(),
                revision: revision.clone(),
                models: Vec::new(),
                runtime: None,
            },
            object_references: references_record.content_hash.clone(),
            plates: Vec::new(),
        };
        let exchange = Exchange::new(&request.operation.id)?;
        let mut edits = Vec::new();
        for plan in &requests {
            let keyframe = keyframes
                .frames
                .iter()
                .find(|frame| frame.frame_index == plan.frame_index)
                .ok_or("clean plate frame is not a keyframe")?;
            let source = fs::canonicalize(keyframe.pixels.resolve(&self.root))
                .map_err(|error| error.to_string())?;
            edits.push(serde_json::json!({
                "edit_id": plan.edit_id,
                "width": plan.width,
                "height": plan.height,
                "rgba_path": source,
                "mask_counts": plan.removal_mask.counts,
                "output_path": exchange.0.join(format!("{}.rgba", plan.edit_id)),
            }));
        }
        let mut available = true;
        if !requests.is_empty() {
            let request_path = exchange.0.join("request.json");
            let response_path = exchange.0.join("response.json");
            fs::write(
                &request_path,
                serde_json::json!({
                    "protocol": CLEAN_PLATE_PROTOCOL,
                    "provider": {"id": provider.id, "revision": revision},
                    "edits": edits,
                })
                .to_string(),
            )
            .map_err(|error| error.to_string())?;
            let program = self
                .clean_plate_sidecar
                .clone()
                .or_else(|| std::env::var_os(CLEAN_PLATE_ENVIRONMENT).map(PathBuf::from))
                .unwrap_or_else(|| PathBuf::from(DEFAULT_CLEAN_PLATE_SIDECAR));
            let results: BTreeMap<String, PlateEditResult> = match run_sidecar(
                "semantic",
                &program,
                &request_path,
                &response_path,
                &exchange.0,
                cancel,
            )? {
                SidecarRun::Canceled => return Ok(None),
                SidecarRun::NotStarted(reason) => {
                    available = false;
                    artifact.unavailable_reason = Some(reason.replace(
                        "semantic sidecar is unavailable",
                        "clean plates are unavailable",
                    ));
                    BTreeMap::new()
                }
                SidecarRun::Response(bytes) => {
                    let response: PlateResponse = serde_json::from_slice(&bytes)
                        .map_err(|error| format!("clean plate sidecar response: {error}"))?;
                    if response.protocol != CLEAN_PLATE_PROTOCOL {
                        return Err(format!(
                            "clean plate sidecar speaks `{}`, expected `{CLEAN_PLATE_PROTOCOL}`",
                            response.protocol
                        ));
                    }
                    match response.status.as_str() {
                        "available" => {
                            artifact.provider.models = response.models;
                            artifact.provider.runtime = response.runtime;
                            response
                                .edits
                                .into_iter()
                                .map(|edit| (edit.edit_id.clone(), edit))
                                .collect()
                        }
                        "unavailable" => {
                            available = false;
                            artifact.unavailable_reason = Some(
                                response
                                    .reason
                                    .filter(|reason| !reason.trim().is_empty())
                                    .unwrap_or_else(|| "clean plates are unavailable".into()),
                            );
                            BTreeMap::new()
                        }
                        other => return Err(format!("clean plate sidecar status `{other}`")),
                    }
                }
            };
            for plan in requests {
                if cancel.is_canceled() {
                    return Ok(None);
                }
                let (output, failure) = if !available {
                    (None, Some("clean plates were unavailable".into()))
                } else {
                    match results.get(&plan.edit_id) {
                        Some(result) if result.status == "ok" => {
                            let produced = exchange.0.join(format!("{}.rgba", plan.edit_id));
                            let bytes = fs::read(&produced).map_err(|error| {
                                format!(
                                    "clean plate {} output is unreadable: {error}",
                                    plan.edit_id
                                )
                            })?;
                            if bytes.len() as u64
                                != u64::from(plan.width) * u64::from(plan.height) * 4
                            {
                                return Err(format!(
                                    "clean plate {} output has the wrong size",
                                    plan.edit_id
                                ));
                            }
                            let path = ProjectPath::new(format!(
                                "{directory}/plates/{}.rgba",
                                plan.edit_id
                            ))
                            .map_err(|e| e.to_string())?;
                            write_atomically(&path.resolve(&self.root), &bytes)?;
                            (
                                Some(PlateOutput {
                                    path,
                                    content_hash: ContentHash::of_bytes(&bytes),
                                }),
                                None,
                            )
                        }
                        Some(result) => (
                            None,
                            Some(
                                result
                                    .reason
                                    .clone()
                                    .filter(|reason| !reason.trim().is_empty())
                                    .unwrap_or_else(|| "inpainting failed".into()),
                            ),
                        ),
                        None => (
                            None,
                            Some("the sidecar returned no result for this edit".into()),
                        ),
                    }
                };
                artifact.plates.push(CleanPlate {
                    request: plan,
                    classification: PlateClassification::GeneratedEdit,
                    output,
                    failure,
                });
            }
        }
        if !available {
            artifact.status = PlateStatus::Unavailable;
        }
        artifact.validate()?;
        let output =
            ProjectPath::new(format!("{directory}/artifact.json")).map_err(|e| e.to_string())?;
        let document = artifact.to_json();
        write_atomically(&output.resolve(&self.root), document.as_bytes())?;
        let mut produced = ProducedArtifact::new(
            output,
            ContentHash::of_bytes(document.as_bytes()),
            if available {
                Reproducibility::NonDeterministic
            } else {
                Reproducibility::Provisional
            },
        );
        let succeeded = artifact
            .plates
            .iter()
            .filter(|plate| plate.output.is_some())
            .count();
        produced
            .observations
            .insert("clean_plates".into(), succeeded.to_string());
        produced.observations.insert(
            "failed_plates".into(),
            (artifact.plates.len() - succeeded).to_string(),
        );
        if let Some(reason) = &artifact.unavailable_reason {
            produced
                .observations
                .insert("clean_plate_reason".into(), reason.clone());
        }
        Ok(Some(produced))
    }
}
