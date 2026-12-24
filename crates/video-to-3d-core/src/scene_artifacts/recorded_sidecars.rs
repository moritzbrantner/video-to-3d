//! The sidecar files that recorded artifact documents list.

use super::keyframes::{rgba_length, KeyframesArtifact};
use super::surface_textures::SurfaceTexturesArtifact;
use crate::scene_project::{ArtifactKind, ContentHash, ProjectPath};
use std::fs;
use std::path::Path;

/// One sidecar file a recorded artifact document refers to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactSidecar {
    pub path: ProjectPath,
    pub content_hash: ContentHash,
    /// Exact byte length the document's format requires (RGBA keyframes),
    /// when it fixes one.
    pub byte_length: Option<u64>,
    /// Dimensions of the 8-bit RGB PNG the sidecar must be (baked textures).
    pub png_rgb8: Option<(u32, u32)>,
}

/// Sidecar files a recorded artifact document refers to, with their hashes.
/// Reconciliation verifies them next to the document itself; artifact kinds
/// without sidecars return an empty list.
pub fn artifact_sidecars(
    kind: ArtifactKind,
    document: &str,
) -> Result<Vec<ArtifactSidecar>, String> {
    Ok(match kind {
        ArtifactKind::Keyframes => KeyframesArtifact::from_json(document)?
            .frames
            .into_iter()
            .map(|frame| ArtifactSidecar {
                byte_length: rgba_length(frame.width, frame.height).map(|length| length as u64),
                png_rgb8: None,
                path: frame.pixels,
                content_hash: frame.content_hash,
            })
            .collect(),
        ArtifactKind::SurfaceTextures => SurfaceTexturesArtifact::from_json(document)?
            .materials
            .into_iter()
            .map(|material| ArtifactSidecar {
                png_rgb8: Some((material.texture.width, material.texture.height)),
                path: material.texture.path,
                content_hash: material.texture.content_hash,
                byte_length: None,
            })
            .collect(),
        ArtifactKind::AssembledScene => crate::scene_model::AssembledScene::from_json(document)
            .map_err(|error| error.to_string())?
            .resources
            .into_iter()
            .map(|resource| ArtifactSidecar {
                path: resource.path,
                content_hash: resource.content_hash,
                byte_length: None,
                png_rgb8: None,
            })
            .collect(),
        ArtifactKind::CleanPlates => crate::clean_plate::CleanPlateArtifact::from_json(document)?
            .plates
            .into_iter()
            .filter_map(|plate| {
                let request = plate.request;
                plate.output.map(|output| ArtifactSidecar {
                    byte_length: rgba_length(request.width, request.height)
                        .map(|length| length as u64),
                    png_rgb8: None,
                    path: output.path,
                    content_hash: output.content_hash,
                })
            })
            .collect(),
        ArtifactKind::GeneratedObjects => {
            crate::object_generation::ObjectGenerationArtifact::from_json(document)?
                .objects
                .into_iter()
                .filter_map(|object| {
                    object.output.map(|mesh| ArtifactSidecar {
                        byte_length: None,
                        png_rgb8: None,
                        path: mesh.path,
                        content_hash: mesh.content_hash,
                    })
                })
                .collect()
        }
        _ => Vec::new(),
    })
}

/// Sidecar paths a recorded artifact's document lists. An unreadable,
/// opaque (non-UTF-8) or unparsable document lists none; reconciliation
/// judges its validity separately.
pub(crate) fn recorded_sidecar_paths(
    root: &Path,
    artifact: &crate::scene_project::ArtifactRecord,
) -> Vec<ProjectPath> {
    if !matches!(
        artifact.kind,
        ArtifactKind::Keyframes
            | ArtifactKind::SurfaceTextures
            | ArtifactKind::AssembledScene
            | ArtifactKind::CleanPlates
            | ArtifactKind::GeneratedObjects
    ) {
        return Vec::new();
    }
    let Ok(bytes) = fs::read(artifact.path.resolve(root)) else {
        return Vec::new();
    };
    let Ok(document) = std::str::from_utf8(&bytes) else {
        return Vec::new();
    };
    artifact_sidecars(artifact.kind, document)
        .map(|sidecars| sidecars.into_iter().map(|sidecar| sidecar.path).collect())
        .unwrap_or_default()
}
