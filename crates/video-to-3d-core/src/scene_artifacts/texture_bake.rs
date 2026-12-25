//! The texture bake over artifact files: reads keyframes and a mesh, reuses
//! unchanged textures and commits the new manifest last.

use super::files::*;
use super::keyframes::KeyframesArtifact;
use super::png::decode_png_rgb8_with_cancel;
use super::surface_mesh::SurfaceMeshArtifact;
use super::surface_textures::*;
use crate::scene_project::{ContentHash, ProjectPath};
use crate::scene_runner::CancellationToken;
use crate::surface_materials::{
    bake_incremental, AppearanceArtifact, AppearanceInvalidation, MaterialRule, ReferenceShape,
    SURFACE_MATERIAL_BAKE_SCHEMA_VERSION,
};
use crate::textured_glb::encode_png_rgb_with_cancel;
use crate::EvidenceOrigin;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

/// What a texture bake wrote.
#[derive(Clone, Debug, PartialEq)]
pub struct TextureBakeOutcome {
    pub artifact: SurfaceTexturesArtifact,
    pub content_hash: ContentHash,
    /// Bake diagnostic (textured/fallback counts).
    pub diagnostic: String,
    /// Appearance comparison against the previous artifact at the same path.
    pub invalidation: AppearanceInvalidation,
    /// Reference frames whose texture sidecar was (re)written.
    pub written: Vec<usize>,
    /// Reference frames whose existing texture sidecar was kept.
    pub reused: Vec<usize>,
}

/// Bake surface textures from a keyframes and a surface mesh artifact and
/// write the surface-textures artifact at `output`.
///
/// A texture sidecar is rewritten only when its reference's appearance key
/// changed (or the previous sidecar no longer verifies); sidecars of dropped
/// or invalidated references are removed after the new manifest is written.
pub fn bake_texture_artifact(
    root: &Path,
    output: &ProjectPath,
    keyframes: &ProjectPath,
    surface_mesh: &ProjectPath,
    cancel: &CancellationToken,
) -> Result<TextureBakeOutcome, String> {
    bake_classified(root, output, keyframes, surface_mesh, cancel).map_err(
        |failure| match failure {
            BakeFailure::IncompatibleInput(message) | BakeFailure::Other(message) => message,
        },
    )
}

/// Why a texture bake did not complete.
pub(super) enum BakeFailure {
    /// An input is not in the versioned format the bake reads (for example an
    /// opaque or legacy output of an earlier producer). Nothing was baked.
    IncompatibleInput(String),
    Other(String),
}

pub(super) fn bake_classified(
    root: &Path,
    output: &ProjectPath,
    keyframes: &ProjectPath,
    surface_mesh: &ProjectPath,
    cancel: &CancellationToken,
) -> Result<TextureBakeOutcome, BakeFailure> {
    // Inputs that are not the versioned documents the bake reads.
    let incompatible = |path: &ProjectPath, label: &str, error: String| {
        if cancel.is_canceled() {
            BakeFailure::Other("texture bake was canceled".into())
        } else {
            BakeFailure::IncompatibleInput(format!(
                "`{}` is not a versioned {label} artifact ({error}); rebuild it with a producer of that format",
                path.as_str()
            ))
        }
    };
    let read = |path: &ProjectPath, label: &str| -> Result<String, BakeFailure> {
        let bytes =
            read_with_cancel(root, path, || cancel.is_canceled()).map_err(BakeFailure::Other)?;
        String::from_utf8(bytes)
            .map_err(|_| incompatible(path, label, "the document is not UTF-8".into()))
    };
    let keyframes_artifact = KeyframesArtifact::from_json(&read(keyframes, "keyframes")?)
        .map_err(|error| incompatible(keyframes, "keyframes", error))?;
    let mesh_document = read(surface_mesh, "surface mesh")?;
    let check = || {
        if cancel.is_canceled() {
            Err("texture bake was canceled".to_owned())
        } else {
            Ok(())
        }
    };
    check().map_err(BakeFailure::Other)?;
    let mesh = SurfaceMeshArtifact::from_json_with_cancel(&mesh_document, check)
        .map_err(|error| incompatible(surface_mesh, "surface mesh", error))?;
    drop(mesh_document);
    bake_parsed(root, output, &keyframes_artifact, &mesh, cancel).map_err(BakeFailure::Other)
}

pub(super) fn bake_parsed(
    root: &Path,
    output: &ProjectPath,
    keyframes: &KeyframesArtifact,
    mesh: &SurfaceMeshArtifact,
    cancel: &CancellationToken,
) -> Result<TextureBakeOutcome, String> {
    let check_canceled = || {
        if cancel.is_canceled() {
            Err("texture bake was canceled".to_owned())
        } else {
            Ok(())
        }
    };
    check_canceled()?;
    // The mesh was validated once while parsing, cancel-aware; the bake below
    // re-checks the same view with the same polling before it relies on it.
    let evidence = mesh.evidence_view();

    // Only reference frames of observed regions can be textured.
    let references: BTreeSet<usize> = evidence
        .regions
        .iter()
        .filter(|region| {
            matches!(
                region.origin,
                EvidenceOrigin::GeometricMultiView | EvidenceOrigin::RevalidatedCompletion
            )
        })
        .filter_map(|region| region.reference_frame)
        .collect();
    // Only shapes are known up front: the bake assigns triangles first and
    // then loads, crops and drops one participating reference at a time, so a
    // reference that textures nothing is never read.
    let shapes: Vec<ReferenceShape> = keyframes
        .frames
        .iter()
        .filter(|frame| references.contains(&frame.frame_index))
        .map(|frame| ReferenceShape {
            frame_index: frame.frame_index,
            width: frame.width,
            height: frame.height,
            available_bytes: None,
        })
        .collect();
    check_canceled()?;
    let bake = bake_incremental(
        &evidence,
        &mesh.grid_sites,
        &shapes,
        None,
        crate::surface_materials::GridAppearance::Observed,
        |frame| {
            keyframes
                .load_pixels_with_cancel(root, frame, || cancel.is_canceled())
                .map(Cow::Owned)
        },
        || cancel.is_canceled(),
    )?;
    check_canceled()?;

    let previous = fs::read_to_string(output.resolve(root))
        .ok()
        .and_then(|document| SurfaceTexturesArtifact::from_json(&document).ok());
    let mut invalidation = bake.invalidation_against(
        &previous
            .as_ref()
            .map(SurfaceTexturesArtifact::recorded_appearance)
            .unwrap_or_default(),
    );
    let previous_files: BTreeMap<&ContentHash, &SurfaceTextureFile> = previous
        .iter()
        .flat_map(|artifact| &artifact.materials)
        .map(|material| (&material.appearance_key, &material.texture))
        .collect();

    let mut materials = Vec::with_capacity(bake.materials.len());
    let (mut written, mut reused) = (Vec::new(), Vec::new());
    // Textures this run created: removed again unless the new document is
    // committed, so interrupted bakes leave no unreferenced files behind.
    let mut created = CreatedFiles(Vec::new());
    for material in &bake.materials {
        check_canceled()?;
        // This artifact records same-reference materials only; the bake runs
        // without seam intrinsics, so a seam material would be a contract bug.
        if material.rule != MaterialRule::SameReferenceGrid {
            return Err(format!(
                "texture bake produced a {:?} material for frame {}, which surface-textures artifacts cannot record",
                material.rule, material.reference_frame
            ));
        }
        let digest = &material.appearance_key.as_str()["sha256:".len()..];
        let path = sibling(output, &format!("textures/{digest}.png"))?;
        let kept = previous_files.get(&material.appearance_key).filter(|file| {
            file.path == path
                && file.width == material.texture.width
                && file.height == material.texture.height
                && read_verified_with_cancel(root, &file.path, &file.content_hash, None, || {
                    cancel.is_canceled()
                })
                .is_ok_and(|png| {
                    // The cached PNG must decode to exactly the pixels this
                    // bake produced; format and hash alone do not bind it to
                    // the appearance key.
                    decode_png_rgb8_with_cancel(
                        &png,
                        material.texture.width,
                        material.texture.height,
                        || cancel.is_canceled(),
                    )
                    .is_ok_and(|rgb| {
                        rgb.len() * 4 == material.texture.rgba.len() * 3
                            && rgb
                                .as_chunks::<3>()
                                .0
                                .iter()
                                .zip(material.texture.rgba.as_chunks::<4>().0)
                                .all(|(cached, expected)| cached[..] == expected[..3])
                    })
                })
        });
        // A canceled read or validation must not fall through to re-encoding.
        check_canceled()?;
        let content_hash = match kept {
            Some(file) => {
                reused.push(material.reference_frame);
                file.content_hash.clone()
            }
            None => {
                let png = encode_png_rgb_with_cancel(
                    material.texture.width,
                    material.texture.height,
                    &material.texture.rgba,
                    || cancel.is_canceled(),
                )
                .map_err(|error| {
                    if cancel.is_canceled() {
                        "texture bake was canceled".to_owned()
                    } else {
                        error
                    }
                })?;
                check_canceled()?;
                let file = path.resolve(root);
                if !file.exists() {
                    created.0.push(file.clone());
                }
                write_atomically(&file, &png)?;
                written.push(material.reference_frame);
                ContentHash::of_bytes(&png)
            }
        };
        materials.push(SurfaceTextureMaterial {
            reference_frame: material.reference_frame,
            appearance_key: material.appearance_key.clone(),
            camera_authority: material.camera_authority,
            camera_rotation: material.camera_rotation,
            camera_translation: material.camera_translation,
            source_frames: material.source_frames.clone(),
            provenance: material.provenance.clone(),
            triangles: material.triangles.clone(),
            corner_uvs: material.corner_uvs.clone(),
            texture: SurfaceTextureFile {
                path,
                content_hash,
                width: material.texture.width,
                height: material.texture.height,
                crop_origin: material.texture.crop_origin,
                source_image_width: material.texture.source_image_width,
                source_image_height: material.texture.source_image_height,
            },
        });
    }
    // A reference whose appearance key is unchanged but whose recorded
    // sidecar no longer verified was repaired, not reused.
    let repaired: Vec<AppearanceArtifact> = invalidation
        .reused
        .iter()
        .copied()
        .filter(|artifact| written.contains(&artifact.reference_frame))
        .collect();
    if !repaired.is_empty() {
        invalidation
            .reused
            .retain(|artifact| !repaired.contains(artifact));
        invalidation.invalidated.extend(repaired);
        invalidation.invalidated.sort_unstable();
    }
    let artifact = SurfaceTexturesArtifact {
        schema_version: SURFACE_TEXTURES_ARTIFACT_SCHEMA_VERSION,
        bake_schema_version: SURFACE_MATERIAL_BAKE_SCHEMA_VERSION,
        point_count: bake.point_count,
        triangle_count: bake.triangle_count,
        materials,
        fallback_triangles: bake.fallback.triangles.clone(),
        fallback_reasons: bake.fallback.reasons.clone(),
    };
    artifact.validate()?;
    let document = artifact.to_json();
    check_canceled()?;
    write_atomically(&output.resolve(root), document.as_bytes())?;
    created.0.clear();

    // Drop sidecars the new manifest no longer references. Only files inside
    // this operation's own texture directory are ever removed.
    let texture_directory = format!("{}/", sibling(output, "textures")?.as_str());
    // Paths fold ASCII case, as manifest paths do: on a case-insensitive
    // filesystem `ABC.png` and `abc.png` are one file.
    let current: BTreeSet<String> = artifact
        .materials
        .iter()
        .map(|material| material.texture.path.as_str().to_ascii_lowercase())
        .collect();
    let texture_directory = texture_directory.to_ascii_lowercase();
    for file in previous_files.values() {
        let folded = file.path.as_str().to_ascii_lowercase();
        if !current.contains(&folded) && folded.starts_with(&texture_directory) {
            let _ = fs::remove_file(file.path.resolve(root));
        }
    }

    Ok(TextureBakeOutcome {
        content_hash: ContentHash::of_bytes(document.as_bytes()),
        diagnostic: bake.diagnostic(),
        invalidation,
        written,
        reused,
        artifact,
    })
}

/// Project-relative output path of a texture-bake operation.
pub fn texture_bake_output(operation_id: &str) -> Result<ProjectPath, String> {
    ProjectPath::new(format!("artifacts/{operation_id}/{SURFACE_TEXTURES_FILE}"))
        .map_err(|error| error.to_string())
}
