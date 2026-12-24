//! The keyframes artifact: an index of sampled frames and their pixel sidecars.

use super::document::{parse_versioned_with_cancel, to_document};
use super::files::*;
use super::recorded_sidecars::recorded_sidecar_paths;
use crate::scene_project::{ContentHash, ProjectPath, SceneProjectManifest};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

pub const KEYFRAMES_ARTIFACT_SCHEMA_VERSION: u32 = 1;

/// One sampled frame of a keyframes artifact.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeyframeRecord {
    /// Index of the sampled frame; evidence cameras and regions refer to it.
    pub frame_index: usize,
    /// Presentation time in the source video.
    pub timestamp_seconds: f64,
    pub width: u32,
    pub height: u32,
    /// Raw row-major RGBA8 pixels, `width * height * 4` bytes.
    pub pixels: ProjectPath,
    pub content_hash: ContentHash,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeyframesArtifact {
    pub schema_version: u32,
    /// Sorted by `frame_index`, which is unique.
    pub frames: Vec<KeyframeRecord>,
}

/// A sampled frame handed to [`write_keyframes_artifact`].
#[derive(Clone, Copy, Debug)]
pub struct SampledFrame<'a> {
    pub frame_index: usize,
    pub timestamp_seconds: f64,
    pub width: u32,
    pub height: u32,
    pub rgba: &'a [u8],
}

pub(super) fn rgba_length(width: u32, height: u32) -> Option<usize> {
    (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(4)
        .filter(|length| *length > 0)
}

impl KeyframesArtifact {
    pub fn from_json(document: &str) -> Result<Self, String> {
        Self::from_json_with_cancel(document, || Ok(()))
    }

    pub(crate) fn from_json_with_cancel(
        document: &str,
        mut poll: impl FnMut() -> Result<(), String>,
    ) -> Result<Self, String> {
        let artifact: Self = parse_versioned_with_cancel(
            document,
            "keyframes artifact",
            KEYFRAMES_ARTIFACT_SCHEMA_VERSION,
            &mut poll,
        )?;
        artifact.validate_with_cancel(&mut poll)?;
        Ok(artifact)
    }

    pub fn validate(&self) -> Result<(), String> {
        self.validate_with_cancel(&mut || Ok(()))
    }

    fn validate_with_cancel(
        &self,
        poll: &mut dyn FnMut() -> Result<(), String>,
    ) -> Result<(), String> {
        let mut previous = None;
        for frame in &self.frames {
            poll()?;
            if previous.is_some_and(|index| index >= frame.frame_index) {
                return Err(format!(
                    "keyframes artifact: frame {} is duplicated or out of order",
                    frame.frame_index
                ));
            }
            previous = Some(frame.frame_index);
            if !frame.timestamp_seconds.is_finite() || frame.timestamp_seconds < 0.0 {
                return Err(format!(
                    "keyframes artifact: frame {} has an invalid timestamp",
                    frame.frame_index
                ));
            }
            if rgba_length(frame.width, frame.height).is_none() {
                return Err(format!(
                    "keyframes artifact: frame {} has invalid dimensions {}x{}",
                    frame.frame_index, frame.width, frame.height
                ));
            }
        }
        Ok(())
    }

    pub fn to_json(&self) -> String {
        to_document(self)
    }

    /// Read and verify the pixels of one frame.
    pub fn load_pixels(&self, root: &Path, frame_index: usize) -> Result<Vec<u8>, String> {
        self.load_pixels_with_cancel(root, frame_index, || false)
    }

    /// [`Self::load_pixels`], streaming and hashing the sidecar in bounded
    /// chunks with cooperative cancellation.
    pub(crate) fn load_pixels_with_cancel(
        &self,
        root: &Path,
        frame_index: usize,
        is_canceled: impl FnMut() -> bool,
    ) -> Result<Vec<u8>, String> {
        let frame = self
            .frames
            .iter()
            .find(|frame| frame.frame_index == frame_index)
            .ok_or_else(|| format!("keyframes artifact has no frame {frame_index}"))?;
        let expected = rgba_length(frame.width, frame.height);
        let rgba = read_verified_with_cancel(
            root,
            &frame.pixels,
            &frame.content_hash,
            expected,
            is_canceled,
        )
        .map_err(|error| {
            if error.contains("format requires") {
                format!(
                    "keyframe {frame_index} pixels are not {}x{} RGBA",
                    frame.width, frame.height
                )
            } else {
                error
            }
        })?;
        if Some(rgba.len()) != expected {
            return Err(format!(
                "keyframe {frame_index} pixels are not {}x{} RGBA",
                frame.width, frame.height
            ));
        }
        Ok(rgba)
    }
}

/// Write a keyframes artifact at `index` with one pixel sidecar per frame under
/// `frames/` next to it. Returns the written index and its content hash.
pub fn write_keyframes_artifact(
    root: &Path,
    index: &ProjectPath,
    frames: &[SampledFrame<'_>],
) -> Result<(KeyframesArtifact, ContentHash), String> {
    write_keyframes(root, index, frames).map(|(artifact, hash, _)| (artifact, hash))
}

/// [`write_keyframes_artifact`] inside a scene project: after the replacement
/// index is committed, the previous version's sidecars are removed when they
/// are provably unreferenced, i.e. inside this index's `frames/` directory,
/// not listed by the new version, and not listed by any keyframes artifact
/// the manifest records (sidecar paths are otherwise unconstrained, so only
/// the project's records can establish that no other artifact uses a file).
/// Media inputs, exports, other recorded documents and the sidecars of every
/// other record are protected too.
pub fn write_project_keyframes_artifact(
    root: &Path,
    manifest: &SceneProjectManifest,
    index: &ProjectPath,
    frames: &[SampledFrame<'_>],
) -> Result<(KeyframesArtifact, ContentHash), String> {
    let (artifact, hash, previous) = write_keyframes(root, index, frames)?;
    if let Some(previous) = previous {
        // Every path another project entry owns: the new frames, media
        // inputs, exports (directories), every other recorded document and
        // every sidecar those documents list, whatever their kind.
        let mut referenced: Vec<String> = artifact
            .frames
            .iter()
            .map(|frame| frame.pixels.as_str().to_ascii_lowercase())
            .chain(
                manifest
                    .inputs
                    .iter()
                    .map(|input| input.path.as_str().to_ascii_lowercase()),
            )
            .chain(
                manifest
                    .exports
                    .iter()
                    .map(|export| export.path.as_str().to_ascii_lowercase()),
            )
            .collect();
        for record in &manifest.artifacts {
            if !record.path.as_str().eq_ignore_ascii_case(index.as_str()) {
                referenced.push(record.path.as_str().to_ascii_lowercase());
                referenced.extend(
                    recorded_sidecar_paths(root, record)
                        .iter()
                        .map(|path| path.as_str().to_ascii_lowercase()),
                );
            }
        }
        let owned = |folded: &str| {
            referenced.iter().any(|path| {
                path == folded
                    || folded.starts_with(&format!("{path}/"))
                    || path.starts_with(&format!("{folded}/"))
            })
        };
        let frames_directory =
            format!("{}/", sibling(index, "frames")?.as_str()).to_ascii_lowercase();
        for frame in &previous.frames {
            let folded = frame.pixels.as_str().to_ascii_lowercase();
            if folded.starts_with(&frames_directory) && !owned(&folded) {
                let _ = fs::remove_file(frame.pixels.resolve(root));
            }
        }
    }
    Ok((artifact, hash))
}

#[allow(clippy::type_complexity)]
fn write_keyframes(
    root: &Path,
    index: &ProjectPath,
    frames: &[SampledFrame<'_>],
) -> Result<(KeyframesArtifact, ContentHash, Option<KeyframesArtifact>), String> {
    // Validate the complete replacement first. Sidecars are content-addressed,
    // so writing them never changes a file an existing index refers to.
    let mut records = Vec::with_capacity(frames.len());
    for frame in frames {
        if Some(frame.rgba.len()) != rgba_length(frame.width, frame.height) {
            return Err(format!(
                "sampled frame {} must be non-empty RGBA of {}x{} pixels",
                frame.frame_index, frame.width, frame.height
            ));
        }
        let content_hash = ContentHash::of_bytes(frame.rgba);
        let digest = &content_hash.as_str()["sha256:".len()..];
        let pixels = sibling(index, &format!("frames/{digest}.rgba"))?;
        records.push(KeyframeRecord {
            frame_index: frame.frame_index,
            timestamp_seconds: frame.timestamp_seconds,
            width: frame.width,
            height: frame.height,
            pixels,
            content_hash,
        });
    }
    records.sort_by_key(|record| record.frame_index);
    let artifact = KeyframesArtifact {
        schema_version: KEYFRAMES_ARTIFACT_SCHEMA_VERSION,
        frames: records,
    };
    artifact.validate()?;
    let previous = fs::read_to_string(index.resolve(root))
        .ok()
        .and_then(|document| KeyframesArtifact::from_json(&document).ok());
    // Sidecars this write created: removed again unless the replacement index
    // is committed, so failed writes leave no unreferenced frames behind.
    // Files that existed before (possibly owned by another index) are kept.
    let mut created = CreatedFiles(Vec::new());
    for (record, frame) in artifact.frames.iter().zip({
        let mut sorted: Vec<&SampledFrame<'_>> = frames.iter().collect();
        sorted.sort_by_key(|frame| frame.frame_index);
        sorted
    }) {
        let target = record.pixels.resolve(root);
        if read_verified(root, &record.pixels, &record.content_hash).is_err() {
            if !target.exists() {
                created.0.push(target.clone());
            }
            write_atomically(&target, frame.rgba)?;
        }
    }
    let document = artifact.to_json();
    write_atomically(&index.resolve(root), document.as_bytes())?;
    created.0.clear();
    Ok((
        artifact,
        ContentHash::of_bytes(document.as_bytes()),
        previous,
    ))
}
