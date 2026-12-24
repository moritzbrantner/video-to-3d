//! The surface-textures artifact: a material manifest over baked PNG sidecars.

use super::document::{parse_versioned, to_document};
use super::files::read_verified;
use crate::scene_model::{Material, ResourceKind, SceneProvenance, SceneResource};
use crate::scene_project::{ContentHash, ProjectPath};
use crate::surface_materials::{
    FallbackReasons, MaterialRule, RecordedAppearance, SURFACE_MATERIAL_BAKE_SCHEMA_VERSION,
};
use crate::{EvidenceCameraAuthority, EvidenceOrigin};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::Path;

pub const SURFACE_TEXTURES_ARTIFACT_SCHEMA_VERSION: u32 = 1;
/// File name of the material manifest inside a texture-bake output directory.
pub const SURFACE_TEXTURES_FILE: &str = "surface-textures.json";
/// Identifier limit of the assembled scene model.
const MAX_SCENE_IDENTIFIER_LENGTH: usize = 64;

/// Largest texture (in pixels) a surface-textures artifact may declare;
/// decoding allocates in proportion to it. Baked textures are crops of one
/// keyframe, far below this.
pub const MAX_TEXTURE_PIXELS: u64 = 1 << 25;

/// PNG sidecar of one baked reference material.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurfaceTextureFile {
    /// 8-bit RGB PNG of the cropped reference pixels.
    pub path: ProjectPath,
    pub content_hash: ContentHash,
    pub width: u32,
    pub height: u32,
    /// Crop origin in the reference image, in pixels.
    pub crop_origin: [u32; 2],
    pub source_image_width: u32,
    pub source_image_height: u32,
}

/// One baked reference material, as recorded in a surface-textures artifact.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurfaceTextureMaterial {
    pub reference_frame: usize,
    pub appearance_key: ContentHash,
    pub camera_authority: EvidenceCameraAuthority,
    /// World-to-camera rotation (row-major) of the reference camera.
    pub camera_rotation: [f32; 9],
    pub camera_translation: [f32; 3],
    /// Reference frame plus every supporting source frame.
    pub source_frames: Vec<usize>,
    pub provenance: Vec<EvidenceOrigin>,
    /// Indices into the surface mesh triangle list, in mesh order.
    pub triangles: Vec<usize>,
    /// Per triangle corner `[a, b, c]`, normalized to the texture with `(0, 0)`
    /// at its top-left corner.
    pub corner_uvs: Vec<[[f32; 2]; 3]>,
    pub texture: SurfaceTextureFile,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurfaceTexturesArtifact {
    pub schema_version: u32,
    /// Schema version of the bake whose output this records.
    pub bake_schema_version: u32,
    pub point_count: usize,
    pub triangle_count: usize,
    /// Sorted by `reference_frame`, which is unique.
    pub materials: Vec<SurfaceTextureMaterial>,
    /// Accepted triangles that keep the untextured vertex-color fallback.
    pub fallback_triangles: Vec<usize>,
    pub fallback_reasons: FallbackReasons,
}

impl SurfaceTexturesArtifact {
    pub fn from_json(document: &str) -> Result<Self, String> {
        let artifact: Self = parse_versioned(
            document,
            "surface textures artifact",
            SURFACE_TEXTURES_ARTIFACT_SCHEMA_VERSION,
        )?;
        artifact.validate()?;
        Ok(artifact)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.bake_schema_version != SURFACE_MATERIAL_BAKE_SCHEMA_VERSION {
            return Err(format!(
                "surface textures artifact: unsupported bake schema version {} (expected {})",
                self.bake_schema_version, SURFACE_MATERIAL_BAKE_SCHEMA_VERSION
            ));
        }
        let mut frames = BTreeSet::new();
        let mut texture_paths = BTreeSet::new();
        let mut appearance_keys = BTreeSet::new();
        for material in &self.materials {
            if !appearance_keys.insert(&material.appearance_key) {
                return Err(format!(
                    "surface textures artifact uses appearance key {} twice",
                    material.appearance_key.as_str()
                ));
            }
            // No PNG has a zero extent, so neither can a recorded crop.
            if material.texture.width == 0 || material.texture.height == 0 {
                return Err(format!(
                    "surface textures material for frame {} has an empty {}x{} texture crop",
                    material.reference_frame, material.texture.width, material.texture.height
                ));
            }
            if u64::from(material.texture.width) * u64::from(material.texture.height)
                > MAX_TEXTURE_PIXELS
            {
                return Err(format!(
                    "surface textures material for frame {} exceeds the {MAX_TEXTURE_PIXELS}-pixel texture limit",
                    material.reference_frame
                ));
            }
            // Scene resource paths must be unique, folding ASCII case as
            // manifest paths do.
            if !texture_paths.insert(material.texture.path.as_str().to_ascii_lowercase()) {
                return Err(format!(
                    "surface textures artifact names texture `{}` twice",
                    material.texture.path.as_str()
                ));
            }
            if !frames.insert(material.reference_frame) {
                return Err(format!(
                    "surface textures artifact lists reference frame {} twice",
                    material.reference_frame
                ));
            }
            if material.triangles.is_empty() {
                return Err(format!(
                    "surface textures material for frame {} textures no triangle",
                    material.reference_frame
                ));
            }
            let texture = &material.texture;
            let fits = |origin: u32, extent: u32, source: u32| {
                source > 0 && origin.checked_add(extent).is_some_and(|end| end <= source)
            };
            if !fits(
                texture.crop_origin[0],
                texture.width,
                texture.source_image_width,
            ) || !fits(
                texture.crop_origin[1],
                texture.height,
                texture.source_image_height,
            ) {
                return Err(format!(
                    "surface textures material for frame {} crops {}x{} at {:?} outside its {}x{} source image",
                    material.reference_frame,
                    texture.width,
                    texture.height,
                    texture.crop_origin,
                    texture.source_image_width,
                    texture.source_image_height
                ));
            }
            if material.corner_uvs.len() != material.triangles.len() {
                return Err(format!(
                    "surface textures material for frame {} has {} UV triples for {} triangles",
                    material.reference_frame,
                    material.corner_uvs.len(),
                    material.triangles.len()
                ));
            }
            if material.source_frames.is_empty() || material.provenance.is_empty() {
                return Err(format!(
                    "surface textures material for frame {} must cite source frames and provenance",
                    material.reference_frame
                ));
            }
            let mut sources = BTreeSet::new();
            for &source in &material.source_frames {
                if !sources.insert(source) {
                    return Err(format!(
                        "surface textures material for frame {} cites source frame {source} more than once",
                        material.reference_frame
                    ));
                }
            }
            if !sources.contains(&material.reference_frame) {
                return Err(format!(
                    "surface textures material for frame {} must cite its reference frame",
                    material.reference_frame
                ));
            }
            // Observed provenance needs source-camera support beyond the
            // reference view itself.
            if sources.len() < 2 {
                return Err(format!(
                    "surface textures material for frame {} cites no supporting frame besides its reference",
                    material.reference_frame
                ));
            }
            let mut origins = Vec::new();
            for &origin in &material.provenance {
                if !matches!(
                    origin,
                    EvidenceOrigin::GeometricMultiView | EvidenceOrigin::RevalidatedCompletion
                ) {
                    return Err(format!(
                        "surface textures material for frame {} cannot claim non-observed provenance {origin:?}",
                        material.reference_frame
                    ));
                }
                if origins.contains(&origin) {
                    return Err(format!(
                        "surface textures material for frame {} repeats provenance {origin:?}",
                        material.reference_frame
                    ));
                }
                origins.push(origin);
            }
        }
        // These counts are deserialized from untrusted JSON: do not overflow
        // before checking the claimed partition.
        let reasons = [
            self.fallback_reasons.mixed_reference,
            self.fallback_reasons.unobserved_reference,
            self.fallback_reasons.missing_reference_image,
            self.fallback_reasons.missing_grid_site,
            self.fallback_reasons.degenerate_footprint,
        ]
        .into_iter()
        .try_fold(0usize, |sum, count| sum.checked_add(count))
        .ok_or_else(|| "surface textures fallback reason count overflows".to_owned())?;
        if reasons != self.fallback_triangles.len() {
            return Err(format!(
                "surface textures artifact has {reasons} fallback reason(s) for {} fallback triangle(s)",
                self.fallback_triangles.len()
            ));
        }
        // A triangle needs three points.
        if self.triangle_count > 0 && self.point_count < 3 {
            return Err(format!(
                "surface textures artifact claims {} triangle(s) over {} point(s)",
                self.triangle_count, self.point_count
            ));
        }
        // Textured and fallback triangles partition the accepted triangles.
        // Check the count first so an untrusted `triangle_count` never sizes
        // an allocation beyond the listed indices.
        let listed_count = self
            .materials
            .iter()
            .map(|material| material.triangles.len())
            .sum::<usize>()
            + self.fallback_triangles.len();
        if listed_count != self.triangle_count {
            return Err(format!(
                "surface textures artifact assigns {listed_count} triangle(s) for {} accepted triangles",
                self.triangle_count
            ));
        }
        let mut seen = vec![false; self.triangle_count];
        let listed = self
            .materials
            .iter()
            .flat_map(|material| &material.triangles)
            .chain(&self.fallback_triangles);
        for &triangle in listed {
            match seen.get_mut(triangle) {
                Some(slot) if !*slot => *slot = true,
                Some(_) => {
                    return Err(format!(
                        "surface textures artifact lists triangle {triangle} more than once"
                    ))
                }
                None => {
                    return Err(format!(
                        "surface textures artifact names triangle {triangle} of {}",
                        self.triangle_count
                    ))
                }
            }
        }
        if let Some(missing) = seen.iter().position(|seen| !seen) {
            return Err(format!(
                "surface textures artifact does not assign triangle {missing}"
            ));
        }
        Ok(())
    }

    pub fn to_json(&self) -> String {
        to_document(self)
    }

    pub fn recorded_appearance(&self) -> Vec<RecordedAppearance> {
        self.materials
            .iter()
            .map(|material| RecordedAppearance {
                reference_frame: material.reference_frame,
                rule: MaterialRule::SameReferenceGrid,
                appearance_key: material.appearance_key.clone(),
            })
            .collect()
    }

    /// Check every texture sidecar against its recorded hash.
    pub fn verify_textures(&self, root: &Path) -> Result<(), String> {
        for material in &self.materials {
            read_verified(root, &material.texture.path, &material.texture.content_hash)?;
        }
        Ok(())
    }

    /// Assembled-scene entries for the baked materials: one camera-backed
    /// `Texture` resource and one `Material` per reference.
    ///
    /// The texture resource carries the observed provenance and supporting
    /// source frames of the geometry it was baked for. The material factors
    /// are neutral constants (white, non-metallic, fully rough) and are marked
    /// `Estimated`, since material factors carry no evidence links of their
    /// own. The scene must declare an accepted camera for every cited frame.
    /// `namespace` (for example the producing operation id) prefixes every
    /// generated identifier, so entries of several bakes can share one scene.
    pub fn scene_entries(
        &self,
        namespace: &str,
    ) -> Result<(Vec<SceneResource>, Vec<Material>), String> {
        self.validate()?;
        // Scene identifiers are at most 64 bytes; reject a namespace that
        // cannot carry the longest generated suffix.
        if let Some(longest) = self
            .materials
            .iter()
            .map(|material| {
                surface_material_id(namespace, material.reference_frame)
                    .len()
                    .max(surface_texture_id(namespace, material.reference_frame).len())
            })
            .max()
        {
            if longest > MAX_SCENE_IDENTIFIER_LENGTH {
                return Err(format!(
                    "scene entry namespace `{namespace}` makes identifiers of {longest} bytes (limit {MAX_SCENE_IDENTIFIER_LENGTH})"
                ));
            }
        }
        let mut resources = Vec::with_capacity(self.materials.len());
        let mut materials = Vec::with_capacity(self.materials.len());
        for material in &self.materials {
            let texture_id = surface_texture_id(namespace, material.reference_frame);
            crate::scene_model::validate_identifier(&texture_id)
                .map_err(|error| error.to_string())?;
            crate::scene_model::validate_identifier(&surface_material_id(
                namespace,
                material.reference_frame,
            ))
            .map_err(|error| error.to_string())?;
            let mut provenance: Vec<SceneProvenance> = material
                .provenance
                .iter()
                .map(|origin| SceneProvenance::from(*origin))
                .collect();
            provenance.sort();
            provenance.dedup();
            resources.push(SceneResource {
                id: texture_id.clone(),
                kind: ResourceKind::Texture,
                path: material.texture.path.clone(),
                content_hash: material.texture.content_hash.clone(),
                provenance,
                confidence: None,
                source_frames: material.source_frames.clone(),
                generation: None,
            });
            materials.push(Material {
                id: surface_material_id(namespace, material.reference_frame),
                base_color: [1.0; 4],
                base_color_texture: Some(texture_id),
                metallic: 0.0,
                roughness: 1.0,
                provenance: SceneProvenance::Estimated,
                derived_from: None,
            });
        }
        Ok((resources, materials))
    }

    pub fn diagnostic(&self) -> String {
        let textured: usize = self
            .materials
            .iter()
            .map(|material| material.triangles.len())
            .sum();
        format!(
            "Surface textures v{}: {} reference texture(s) cover {textured} of {} accepted triangles; {} keep the vertex-color fallback.",
            self.schema_version,
            self.materials.len(),
            self.triangle_count,
            self.fallback_triangles.len(),
        )
    }
}

/// Scene resource id of the baked texture of one reference frame.
pub fn surface_texture_id(namespace: &str, reference_frame: usize) -> String {
    format!("{namespace}.texture-f{reference_frame}")
}

/// Scene material id of the baked material of one reference frame.
pub fn surface_material_id(namespace: &str, reference_frame: usize) -> String {
    format!("{namespace}.material-f{reference_frame}")
}
