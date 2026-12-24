//! Optional ambient and object-interaction audio for an assembled scene (#92).
//!
//! Audio is never on the visual critical path. The flow has three explicit
//! steps, and a scene without audio stays a complete, valid scene at each:
//!
//! 1. [`derive_audio_request`] reads the scene inventory (semantic labels of
//!    environment and editable assets) and derives a bounded request: one
//!    scene-wide ambience item and up to [`MAX_OBJECT_SFX`] object items. Each
//!    item's `parameters` are exactly asset-tooling's provider-neutral
//!    `audio.model.generate@1` parameters minus the model identity, which the
//!    dispatcher supplies.
//! 2. A dispatcher (`scripts/scene-audio.ts`) runs the asset-tooling operation
//!    per item and reports, per item, either a generated clip with its provider
//!    receipt or a failure.
//! 3. [`attach_scene_audio`] adds each generated clip as a generative-completion
//!    audio resource carrying its [`GenerationReceipt`], plus an anchor: ambient
//!    for the scene-wide item, attached to the canonical asset for object items.
//!    Failed, missing or unusable results are reported and skipped; they never
//!    invalidate the scene, and the visual content is checked to be unchanged.
//!
//! Exports include or omit audio with [`without_audio`] /
//! [`strip_audio_document`].

use crate::scene_model::{
    AssembledScene, AssetRole, AudioAnchor, GenerationReceipt, ResourceKind, SceneAsset,
    SceneProvenance, SceneResource,
};
use crate::scene_project::{ContentHash, ProjectPath};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

pub const AUDIO_REQUEST_SCHEMA_VERSION: u32 = 1;
pub const AUDIO_RESULTS_SCHEMA_VERSION: u32 = 1;
/// asset-tooling's provider-neutral audio generation operation.
pub const AUDIO_GENERATE_OPERATION: &str = "audio.model.generate@1";
/// Most inventory terms the ambience description names.
pub const MAX_AMBIENT_TERMS: usize = 8;
/// Most objects that receive an interaction sound per request.
pub const MAX_OBJECT_SFX: usize = 8;
/// Longest inventory term carried into a prompt, in bytes.
pub const MAX_TERM_LENGTH: usize = 32;
pub const AUDIO_SAMPLE_RATE: u32 = 44_100;
/// Ambience: a 10 s stereo loop.
pub const AMBIENT_CHANNELS: u8 = 2;
pub const AMBIENT_FRAMES: u32 = 10 * AUDIO_SAMPLE_RATE;
/// Object interaction: a 1.5 s mono one-shot.
pub const SFX_CHANNELS: u8 = 1;
pub const SFX_FRAMES: u32 = 3 * AUDIO_SAMPLE_RATE / 2;
/// Request item id of the scene-wide ambience.
pub const AMBIENT_ITEM_ID: &str = "ambient";
/// Object ids longer than this are keyed by a digest in item ids.
const MAX_KEY_LENGTH: usize = 40;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioRequestKind {
    /// Scene-wide ambience; unpositioned.
    Ambient,
    /// Interaction one-shot attached to one editable asset.
    ObjectSfx,
}

/// `audio.model.generate@1` parameters without `modelId`/`modelRevision`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AudioGenerateParameters {
    pub prompt: String,
    /// Decimal string, as asset-tooling requires.
    pub seed: String,
    pub sample_rate: u32,
    pub channels: u8,
    pub frame_count: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioRequestItem {
    pub id: String,
    pub kind: AudioRequestKind,
    /// Canonical scene asset the sound belongs to (object items only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    /// Inventory terms the prompt was derived from.
    pub labels: Vec<String>,
    pub parameters: AudioGenerateParameters,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneAudioRequest {
    pub schema_version: u32,
    pub operation: String,
    /// [`visual_fingerprint`] of the scene the request was derived from.
    pub scene: ContentHash,
    pub items: Vec<AudioRequestItem>,
}

/// One dispatcher outcome.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum AudioResult {
    Generated {
        id: String,
        /// Project-relative path of the canonical clip.
        path: ProjectPath,
        content_hash: ContentHash,
        generation: GenerationReceipt,
    },
    Failed {
        id: String,
        reason: String,
    },
}

impl AudioResult {
    pub fn id(&self) -> &str {
        match self {
            Self::Generated { id, .. } | Self::Failed { id, .. } => id,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneAudioResults {
    pub schema_version: u32,
    pub items: Vec<AudioResult>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AudioFailure {
    pub id: String,
    pub reason: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AudioReport {
    /// Anchor ids added or replaced.
    pub attached: Vec<String>,
    /// Items whose generation failed or whose result could not be used.
    pub failed: Vec<AudioFailure>,
    /// Requested items with no result at all.
    pub missing: Vec<String>,
    /// The scene without audio is byte-identical before and after.
    pub visual_unchanged: bool,
}

impl AudioReport {
    pub fn diagnostic(&self) -> String {
        let mut line = format!(
            "Audio: {} clip(s) attached, {} failed, {} missing; visual scene {}.",
            self.attached.len(),
            self.failed.len(),
            self.missing.len(),
            if self.visual_unchanged {
                "unchanged"
            } else {
                "CHANGED"
            },
        );
        for failure in &self.failed {
            line.push_str(&format!(" `{}`: {}.", failure.id, failure.reason));
        }
        line
    }
}

/// Whether an export carries the scene's audio.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioExport {
    #[default]
    Include,
    /// Drop every audio anchor and audio clip payload; the visual scene is
    /// exported unchanged.
    Omit,
}

/// The scene with every audio anchor and audio clip resource removed.
pub fn without_audio(scene: &AssembledScene) -> AssembledScene {
    let mut silent = scene.clone();
    silent.audio.clear();
    silent
        .resources
        .retain(|resource| resource.kind != ResourceKind::AudioClip);
    silent
}

/// [`without_audio`] applied to a scene document, leaving every other value in
/// its accepted form.
pub fn strip_audio_document(document: &mut Value) {
    if let Some(object) = document.as_object_mut() {
        object.remove("audio");
    }
    if let Some(resources) = document["resources"].as_array_mut() {
        resources.retain(|resource| resource["kind"] != "audio_clip");
    }
}

/// Identity of everything except audio. Audio passes must not change it.
pub fn visual_fingerprint(scene: &AssembledScene) -> Result<ContentHash, String> {
    let mut silent = without_audio(scene);
    silent.canonicalize();
    let bytes = serde_json::to_vec(&silent).map_err(|error| error.to_string())?;
    Ok(ContentHash::of_bytes(&bytes))
}

/// Anchor id of a request item.
pub fn anchor_id(item: &str) -> String {
    format!("audio.{item}")
}

/// Clip resource id of a request item.
pub fn clip_id(item: &str) -> String {
    format!("audio.{item}.clip")
}

fn object_item_id(asset: &str) -> String {
    if asset.len() <= MAX_KEY_LENGTH {
        format!("sfx.{asset}")
    } else {
        format!("sfx.{}", &digest_hex(asset)[..16])
    }
}

fn digest_hex(value: &str) -> String {
    Sha256::digest(value.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Stable per-item seed, so a rebuilt request asks for the same sound.
fn seed(item: &str) -> String {
    let digest = Sha256::digest(item.as_bytes());
    u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]).to_string()
}

/// Lowercase ASCII words of a label, bounded; `None` when nothing remains.
fn term(label: &str) -> Option<String> {
    let mut words = String::new();
    for word in label
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
    {
        let next = if words.is_empty() {
            word.to_ascii_lowercase()
        } else {
            format!(" {}", word.to_ascii_lowercase())
        };
        if words.len() + next.len() > MAX_TERM_LENGTH {
            break;
        }
        words.push_str(&next);
    }
    (!words.is_empty()).then_some(words)
}

/// Labels without a confidence were reviewed or authored and rank first.
fn confidence(value: Option<f32>) -> f32 {
    value.unwrap_or(1.0)
}

/// Best usable label of an asset: highest confidence, then name.
fn best_term(asset: &SceneAsset) -> Option<(String, f32)> {
    let mut labels = asset
        .labels
        .iter()
        .filter_map(|label| term(&label.name).map(|term| (term, confidence(label.confidence))))
        .collect::<Vec<_>>();
    labels.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    labels.into_iter().next()
}

/// Derive the bounded semantic audio request. `selected` restricts object
/// sounds to the named editable assets (at most [`MAX_OBJECT_SFX`]); without it
/// the highest-confidence labelled editable objects are chosen.
pub fn derive_audio_request(
    scene: &AssembledScene,
    selected: Option<&[String]>,
) -> Result<SceneAudioRequest, String> {
    scene.validate().map_err(|error| error.to_string())?;
    let mut scene = scene.clone();
    scene.canonicalize();

    // Ambience: environment labels first, then object labels by frequency.
    let mut terms = Vec::new();
    let mut environment = scene
        .assets
        .iter()
        .filter(|asset| asset.role == AssetRole::Environment)
        .flat_map(|asset| &asset.labels)
        .filter_map(|label| term(&label.name).map(|term| (term, confidence(label.confidence))))
        .collect::<Vec<_>>();
    environment.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    terms.extend(environment.into_iter().map(|(term, _)| term));
    let mut counts = BTreeMap::<String, usize>::new();
    for asset in scene
        .assets
        .iter()
        .filter(|asset| asset.role == AssetRole::EditableObject)
    {
        if let Some((term, _)) = best_term(asset) {
            *counts.entry(term).or_default() += 1;
        }
    }
    let mut objects = counts.into_iter().collect::<Vec<_>>();
    objects.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    terms.extend(objects.into_iter().map(|(term, _)| term));
    let mut seen = BTreeSet::new();
    terms.retain(|term| seen.insert(term.clone()));
    terms.truncate(MAX_AMBIENT_TERMS);
    let ambient_prompt = if terms.is_empty() {
        "Quiet neutral ambient room tone.".to_owned()
    } else {
        format!(
            "Ambient background sound of a scene with {}.",
            terms.join(", ")
        )
    };
    let mut items = vec![AudioRequestItem {
        id: AMBIENT_ITEM_ID.into(),
        kind: AudioRequestKind::Ambient,
        target: None,
        labels: terms,
        parameters: AudioGenerateParameters {
            prompt: ambient_prompt,
            seed: seed(AMBIENT_ITEM_ID),
            sample_rate: AUDIO_SAMPLE_RATE,
            channels: AMBIENT_CHANNELS,
            frame_count: AMBIENT_FRAMES,
        },
    }];

    // Object interaction sounds.
    let labelled = scene
        .assets
        .iter()
        .filter(|asset| asset.role == AssetRole::EditableObject)
        .filter_map(|asset| best_term(asset).map(|(term, score)| (asset.id.as_str(), term, score)))
        .collect::<Vec<_>>();
    let mut chosen = match selected {
        Some(selected) => {
            if selected.len() > MAX_OBJECT_SFX {
                return Err(format!(
                    "at most {MAX_OBJECT_SFX} objects can be selected for interaction sounds"
                ));
            }
            let mut chosen = Vec::new();
            for id in selected.iter().collect::<BTreeSet<_>>() {
                let Some(entry) = labelled.iter().find(|(asset, _, _)| asset == id) else {
                    return Err(format!(
                        "selected object `{id}` is not a labelled editable asset of the scene"
                    ));
                };
                chosen.push(entry.clone());
            }
            chosen
        }
        None => {
            let mut ranked = labelled;
            ranked.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(b.0)));
            ranked.truncate(MAX_OBJECT_SFX);
            ranked
        }
    };
    chosen.sort_by(|a, b| a.0.cmp(b.0));
    for (asset, term, _) in chosen {
        let id = object_item_id(asset);
        items.push(AudioRequestItem {
            parameters: AudioGenerateParameters {
                prompt: format!("Short interaction sound of a {term} being handled."),
                seed: seed(&id),
                sample_rate: AUDIO_SAMPLE_RATE,
                channels: SFX_CHANNELS,
                frame_count: SFX_FRAMES,
            },
            id,
            kind: AudioRequestKind::ObjectSfx,
            target: Some(asset.to_owned()),
            labels: vec![term],
        });
    }
    Ok(SceneAudioRequest {
        schema_version: AUDIO_REQUEST_SCHEMA_VERSION,
        operation: AUDIO_GENERATE_OPERATION.into(),
        scene: visual_fingerprint(&scene)?,
        items,
    })
}

/// Attach generated clips to a copy of `scene`. The request must have been
/// derived from this scene's visual content; individual results that failed or
/// cannot be used are reported and skipped. A previous clip for the same item
/// is replaced only by a usable new one.
pub fn attach_scene_audio(
    scene: &AssembledScene,
    request: &SceneAudioRequest,
    results: &SceneAudioResults,
) -> Result<(AssembledScene, AudioReport), String> {
    if request.schema_version != AUDIO_REQUEST_SCHEMA_VERSION {
        return Err(format!(
            "unsupported audio request schema version {}",
            request.schema_version
        ));
    }
    if results.schema_version != AUDIO_RESULTS_SCHEMA_VERSION {
        return Err(format!(
            "unsupported audio results schema version {}",
            results.schema_version
        ));
    }
    scene.validate().map_err(|error| error.to_string())?;
    let before = visual_fingerprint(scene)?;
    if request.scene != before {
        return Err(
            "the audio request was derived from a different visual scene; derive it again".into(),
        );
    }
    let requested = request
        .items
        .iter()
        .map(|item| (item.id.as_str(), item))
        .collect::<BTreeMap<_, _>>();
    let mut answered = BTreeSet::new();
    for result in &results.items {
        if !answered.insert(result.id()) {
            return Err(format!(
                "audio results list item `{}` more than once",
                result.id()
            ));
        }
    }

    let mut output = scene.clone();
    let mut report = AudioReport {
        attached: Vec::new(),
        failed: Vec::new(),
        missing: Vec::new(),
        visual_unchanged: false,
    };
    let mut fail = |id: &str, reason: String| {
        report.failed.push(AudioFailure {
            id: id.to_owned(),
            reason,
        })
    };
    for result in &results.items {
        let Some(item) = requested.get(result.id()) else {
            fail(result.id(), "not part of the request".into());
            continue;
        };
        let (path, content_hash, generation) = match result {
            AudioResult::Failed { reason, .. } => {
                fail(&item.id, format!("generation failed: {reason}"));
                continue;
            }
            AudioResult::Generated {
                path,
                content_hash,
                generation,
                ..
            } => (path, content_hash, generation),
        };
        if generation.operation != request.operation || generation.prompt != item.parameters.prompt
        {
            fail(
                &item.id,
                "the provider receipt does not answer this request item".into(),
            );
            continue;
        }
        let (anchor, clip) = (anchor_id(&item.id), clip_id(&item.id));
        let mut candidate = output.clone();
        candidate.audio.retain(|existing| existing.id != anchor);
        candidate.resources.retain(|existing| existing.id != clip);
        candidate.resources.push(SceneResource {
            id: clip.clone(),
            kind: ResourceKind::AudioClip,
            path: path.clone(),
            content_hash: content_hash.clone(),
            provenance: vec![SceneProvenance::GenerativeCompletion],
            confidence: None,
            source_frames: Vec::new(),
            generation: Some(generation.clone()),
        });
        candidate.audio.push(AudioAnchor {
            id: anchor.clone(),
            clip,
            ambient: item.kind == AudioRequestKind::Ambient,
            attached_to: item.target.clone(),
            transform: None,
            provenance: SceneProvenance::GenerativeCompletion,
        });
        match candidate.validate() {
            Ok(()) => {
                output = candidate;
                report.attached.push(anchor);
            }
            Err(error) => fail(&item.id, format!("not attachable: {error}")),
        }
    }
    report.missing = requested
        .keys()
        .filter(|id| !answered.contains(*id))
        .map(|id| (*id).to_owned())
        .collect();
    output.canonicalize();
    report.visual_unchanged = visual_fingerprint(&output)? == before;
    if !report.visual_unchanged {
        return Err("attaching audio changed the visual scene".into());
    }
    Ok((output, report))
}

#[cfg(test)]
#[path = "scene_audio_tests.rs"]
mod tests;
