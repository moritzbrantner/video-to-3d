//! User corrections of semantic evidence in sampled source frames (#72,
//! Decision Atlas 5.4.1).
//!
//! Detection stays automatic. A user may optionally correct what the provider
//! proposed in the sampled frames before the expensive object stages run:
//!
//! - **Identity.** [`SemanticCorrection::Relabel`] renames an observed object
//!   (the observation and every member of its track) to another vocabulary
//!   term; [`SemanticCorrection::Reject`] removes a detection that is not a
//!   real object.
//! - **Mask.** [`SemanticCorrection::ReplaceMask`] replaces an observation's
//!   pixel mask; its box becomes the mask's tight bounds.
//! - **Association.** [`SemanticCorrection::Associate`] states that two
//!   observations in different frames show the same object (joining tracks),
//!   [`SemanticCorrection::Detach`] removes an observation from its track.
//!
//! Corrections never touch source frames or the recorded provider inventory:
//! [`apply_corrections`] derives a separate reviewed inventory whose
//! [`SemanticReview`] provenance names the provider inventory and every
//! user-asserted observation and track. Uncertainties the provider reported
//! stay attached, so ambiguous evidence is never silently promoted. In a
//! scene project the `semantic_review` operation applies them, so changing
//! corrections reruns only the operations that consume the reviewed inventory.

use crate::scene_project::ContentHash;
use crate::semantic_inventory::{
    SegmentationStatus, SemanticInventoryArtifact, SemanticMask, SemanticReview, SemanticTrack,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const SEMANTIC_CORRECTIONS_SCHEMA_VERSION: u32 = 1;
/// Association confidence of a track a user created or joined: the link is
/// asserted, and [`SemanticReview::corrected_tracks`] says by whom.
pub const USER_ASSOCIATION_CONFIDENCE: f64 = 1.0;
/// Mask confidence of a user-drawn mask, named in
/// [`SemanticReview::corrected_observations`].
pub const USER_MASK_CONFIDENCE: f64 = 1.0;
/// Prefix of track ids created by an association of untracked observations.
pub const REVIEW_TRACK_PREFIX: &str = "review-";

/// One user correction, applied in document order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum SemanticCorrection {
    /// The object is a `label` (a vocabulary term): relabels the observation
    /// and, when tracked, every member of its track.
    Relabel { observation: String, label: String },
    /// Replaces the observation's mask (frame-sized, non-empty).
    ReplaceMask {
        observation: String,
        mask: SemanticMask,
    },
    /// `observation` shows the same object as `with` (in another frame): it
    /// leaves its track and joins `with`'s track, taking its label.
    Associate { observation: String, with: String },
    /// `observation` is not the object of its track.
    Detach { observation: String },
    /// `observation` is not a real object.
    Reject { observation: String },
}

impl SemanticCorrection {
    pub fn observation(&self) -> &str {
        match self {
            Self::Relabel { observation, .. }
            | Self::ReplaceMask { observation, .. }
            | Self::Associate { observation, .. }
            | Self::Detach { observation }
            | Self::Reject { observation } => observation,
        }
    }
}

/// Versioned corrections of one provider inventory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticCorrections {
    pub schema_version: u32,
    /// [`inventory_identity`] of the inventory these corrections were made
    /// on. Corrections of different evidence are refused, never reinterpreted.
    pub source_inventory: ContentHash,
    pub corrections: Vec<SemanticCorrection>,
}

impl SemanticCorrections {
    pub fn from_json(document: &str) -> Result<Self, String> {
        let corrections: Self = serde_json::from_str(document)
            .map_err(|error| format!("semantic corrections: {error}"))?;
        corrections.validate()?;
        Ok(corrections)
    }

    /// Structural checks that need no inventory.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != SEMANTIC_CORRECTIONS_SCHEMA_VERSION {
            return Err(format!(
                "unsupported semantic corrections schema version {}",
                self.schema_version
            ));
        }
        for correction in &self.corrections {
            if correction.observation().trim().is_empty() {
                return Err("semantic correction names a blank observation".into());
            }
            match correction {
                SemanticCorrection::Relabel { label, .. } if label.trim().is_empty() => {
                    return Err("semantic relabel needs a label".into())
                }
                SemanticCorrection::Associate { observation, with } if observation == with => {
                    return Err(format!(
                        "semantic correction associates {observation} with itself"
                    ))
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Canonical identity recorded in [`SemanticReview::corrections`].
    pub fn identity(&self) -> ContentHash {
        ContentHash::of_bytes(&serde_json::to_vec(self).expect("corrections serialize"))
    }
}

/// Canonical identity of an inventory: the hash of its stored document, so
/// the browser and the project runner agree regardless of formatting.
pub fn inventory_identity(inventory: &SemanticInventoryArtifact) -> ContentHash {
    ContentHash::of_bytes(inventory.to_json().as_bytes())
}

/// The reviewed inventory: `inventory` with `corrections` applied and their
/// provenance recorded. Fails closed on corrections of other evidence,
/// unknown observations, labels outside the vocabulary, invalid masks and
/// associations that would put two observations of one frame on one track.
/// Without corrections the inventory passes through unchanged.
pub fn apply_corrections(
    inventory: &SemanticInventoryArtifact,
    corrections: &SemanticCorrections,
) -> Result<SemanticInventoryArtifact, String> {
    corrections.validate()?;
    inventory.validate()?;
    if inventory.review.is_some() {
        return Err(
            "semantic corrections apply to provider evidence, not a reviewed inventory".into(),
        );
    }
    if corrections.source_inventory != inventory_identity(inventory) {
        return Err(
            "semantic corrections were made on different object detections; review them again"
                .into(),
        );
    }
    if corrections.corrections.is_empty() {
        return Ok(inventory.clone());
    }
    if inventory.status == SegmentationStatus::Unavailable {
        return Err("object detection was unavailable, so there is nothing to correct".into());
    }
    let mut reviewed = inventory.clone();
    let mut observations = BTreeSet::new();
    let mut rejected = BTreeSet::new();
    let mut tracks = BTreeSet::new();
    for correction in &corrections.corrections {
        apply(
            &mut reviewed,
            correction,
            &mut observations,
            &mut rejected,
            &mut tracks,
        )?;
    }
    let present: BTreeSet<&str> = reviewed
        .observations
        .iter()
        .map(|o| o.id.as_str())
        .collect();
    let track_ids: BTreeSet<&str> = reviewed.tracks.iter().map(|t| t.id.as_str()).collect();
    reviewed.review = Some(SemanticReview {
        source_inventory: corrections.source_inventory.clone(),
        corrections: corrections.identity(),
        corrected_observations: observations
            .into_iter()
            .filter(|id: &String| present.contains(id.as_str()))
            .collect(),
        rejected_observations: rejected.into_iter().collect(),
        corrected_tracks: tracks
            .into_iter()
            .filter(|id: &String| track_ids.contains(id.as_str()))
            .collect(),
    });
    reviewed.validate()?;
    Ok(reviewed)
}

/// Document-level review for the browser: `corrections` is a JSON list of
/// [`SemanticCorrection`]s made on the `inventory` document. Returns the
/// versioned corrections document (bound to that inventory) and the reviewed
/// inventory document.
pub fn review_documents(inventory: &str, corrections: &str) -> Result<(String, String), String> {
    let inventory = SemanticInventoryArtifact::from_json(inventory)?;
    let list: Vec<SemanticCorrection> = serde_json::from_str(corrections)
        .map_err(|error| format!("semantic corrections: {error}"))?;
    let corrections = SemanticCorrections {
        schema_version: SEMANTIC_CORRECTIONS_SCHEMA_VERSION,
        source_inventory: inventory_identity(&inventory),
        corrections: list,
    };
    let reviewed = apply_corrections(&inventory, &corrections)?;
    let mut document = serde_json::to_string_pretty(&corrections).expect("corrections serialize");
    document.push('\n');
    Ok((document, reviewed.to_json()))
}

fn track_of(inventory: &SemanticInventoryArtifact, observation: &str) -> Option<usize> {
    inventory
        .tracks
        .iter()
        .position(|track| track.observations.iter().any(|id| id == observation))
}

/// Removes `observation` from its track, dropping a track left empty.
fn leave_track(
    inventory: &mut SemanticInventoryArtifact,
    observation: &str,
    tracks: &mut BTreeSet<String>,
) {
    if let Some(index) = track_of(inventory, observation) {
        let track = &mut inventory.tracks[index];
        track.observations.retain(|id| id != observation);
        tracks.insert(track.id.clone());
        if track.observations.is_empty() {
            inventory.tracks.remove(index);
        }
    }
}

fn apply(
    inventory: &mut SemanticInventoryArtifact,
    correction: &SemanticCorrection,
    observations: &mut BTreeSet<String>,
    rejected: &mut BTreeSet<String>,
    tracks: &mut BTreeSet<String>,
) -> Result<(), String> {
    let id = correction.observation();
    let index = inventory
        .observations
        .iter()
        .position(|observation| observation.id == id)
        .ok_or_else(|| format!("semantic correction names unknown observation {id}"))?;
    match correction {
        SemanticCorrection::Relabel { label, .. } => {
            if !inventory.vocabulary.terms.contains(label) {
                return Err(format!(
                    "`{label}` is not one of the detection vocabulary terms"
                ));
            }
            let members = match track_of(inventory, id) {
                Some(track) => {
                    let track = &mut inventory.tracks[track];
                    track.label = label.clone();
                    tracks.insert(track.id.clone());
                    track.observations.clone()
                }
                None => vec![id.to_owned()],
            };
            for observation in &mut inventory.observations {
                if members.contains(&observation.id) && observation.label != *label {
                    observation.label = label.clone();
                    observations.insert(observation.id.clone());
                }
            }
            observations.insert(id.to_owned());
        }
        SemanticCorrection::ReplaceMask { mask, .. } => {
            let observation = &inventory.observations[index];
            let frame = inventory
                .frames
                .iter()
                .find(|frame| frame.frame_index == observation.frame_index)
                .ok_or_else(|| format!("observation {id} has no recorded frame"))?;
            if mask.width != frame.width || mask.height != frame.height {
                return Err(format!(
                    "corrected mask of {id} is {}x{} for a {}x{} frame",
                    mask.width, mask.height, frame.width, frame.height
                ));
            }
            let total = u64::from(mask.width) * u64::from(mask.height);
            if mask
                .counts
                .iter()
                .try_fold(0u64, |sum, run| sum.checked_add(*run))
                != Some(total)
            {
                return Err(format!("corrected mask of {id} does not cover its frame"));
            }
            let bounds = mask.foreground_bounds().ok_or_else(|| {
                format!("corrected mask of {id} is empty; reject the detection instead")
            })?;
            mask.validate(frame, &bounds, id)?;
            let observation = &mut inventory.observations[index];
            observation.bbox = bounds;
            observation.mask = Some(mask.clone());
            observation.mask_confidence = Some(USER_MASK_CONFIDENCE);
            observations.insert(id.to_owned());
        }
        SemanticCorrection::Associate { with, .. } => {
            let partner = inventory
                .observations
                .iter()
                .find(|observation| observation.id == *with)
                .ok_or_else(|| format!("semantic correction names unknown observation {with}"))?
                .clone();
            if track_of(inventory, id).is_some()
                && track_of(inventory, id) == track_of(inventory, with)
            {
                return Ok(());
            }
            leave_track(inventory, id, tracks);
            let target = match track_of(inventory, with) {
                Some(track) => track,
                None => {
                    let track_id = format!("{REVIEW_TRACK_PREFIX}{with}");
                    if inventory.tracks.iter().any(|track| track.id == track_id) {
                        return Err(format!("track {track_id} already exists"));
                    }
                    inventory.tracks.push(SemanticTrack {
                        id: track_id,
                        label: partner.label.clone(),
                        observations: vec![with.clone()],
                        association_confidence: USER_ASSOCIATION_CONFIDENCE,
                    });
                    observations.insert(with.clone());
                    inventory.tracks.len() - 1
                }
            };
            let frame = inventory.observations[index].frame_index;
            let frames: Vec<usize> = inventory.tracks[target]
                .observations
                .iter()
                .filter_map(|member| {
                    inventory
                        .observations
                        .iter()
                        .find(|observation| observation.id == *member)
                        .map(|observation| observation.frame_index)
                })
                .collect();
            if frames.contains(&frame) {
                return Err(format!(
                    "track {} already has an object in frame {}; detach it first",
                    inventory.tracks[target].id,
                    frame + 1
                ));
            }
            let observation = &mut inventory.observations[index];
            observation.label = partner.label.clone();
            let track = &mut inventory.tracks[target];
            track.observations.push(id.to_owned());
            track.association_confidence = USER_ASSOCIATION_CONFIDENCE;
            tracks.insert(track.id.clone());
            // Members in frame order, so the reviewed track is deterministic.
            let mut order: Vec<(usize, String)> = track
                .observations
                .iter()
                .map(|member| {
                    let frame = inventory
                        .observations
                        .iter()
                        .find(|observation| observation.id == *member)
                        .map_or(usize::MAX, |observation| observation.frame_index);
                    (frame, member.clone())
                })
                .collect();
            order.sort();
            inventory.tracks[target].observations = order.into_iter().map(|(_, id)| id).collect();
            observations.insert(id.to_owned());
        }
        SemanticCorrection::Detach { .. } => {
            if track_of(inventory, id).is_none() {
                return Err(format!("observation {id} is not on a track"));
            }
            leave_track(inventory, id, tracks);
            observations.insert(id.to_owned());
        }
        SemanticCorrection::Reject { .. } => {
            leave_track(inventory, id, tracks);
            inventory.observations.remove(index);
            // A rejected detection's own uncertainties go with it; frame-level
            // gaps stay.
            inventory
                .uncertainties
                .retain(|uncertainty| uncertainty.observation.as_deref() != Some(id));
            observations.remove(id);
            rejected.insert(id.to_owned());
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "semantic_review_tests.rs"]
mod tests;
