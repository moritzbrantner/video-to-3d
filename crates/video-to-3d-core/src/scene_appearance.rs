//! Visual coherence of an assembled scene: material normalization, an
//! inspectable environment-lighting estimate, bounded contact shadows and
//! controlled appearance adjustment of inserted objects.
//!
//! Every change is appearance-only. Materials are derived, never rewritten:
//! a derived material names its source and operation and keeps the source's
//! provenance and texture evidence. Cameras, resources, transforms, parents and
//! collision are never touched, and the before/after report checks that with a
//! geometry fingerprint kept apart from the visual-coherence measurements.
//!
//! The lighting estimate is an ordinary scene light with a stable id, so it can
//! be inspected and replaced: any other light in the scene supersedes it. When
//! the frames cannot support an estimate, a neutral fallback light is inserted
//! instead and inserted objects receive no automatic adjustment.

use crate::scene_model::{
    AssembledScene, AssetRole, CollisionShape, ContactShadow, LightKind, Material,
    MaterialDerivation, MaterialOperation, SceneLight, SceneProvenance, Transform,
};
use crate::scene_project::ContentHash;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Light inserted when the frames support an estimate.
pub const ESTIMATED_LIGHT_ID: &str = "appearance-estimated-ambient";
/// Light inserted when lighting inference is weak.
pub const FALLBACK_LIGHT_ID: &str = "appearance-fallback-ambient";
const NORMALIZED_SUFFIX: &str = ".normalized";
const ADJUSTED_SUFFIX: &str = ".appearance";

/// Tuning of the appearance pass. All values are deliberate defaults.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct AppearanceThresholds {
    /// Fewer usable frames than this make the lighting estimate weak.
    pub min_frames: usize,
    /// Mean linear luminance below which the scene is too dark to estimate.
    pub min_mean_luminance: f32,
    /// Mean fraction of clipped (any channel >= 250) samples above which the
    /// estimate is weak.
    pub max_clipped_fraction: f32,
    /// Coefficient of variation of per-frame luminance above which lighting
    /// is considered unstable across the clip.
    pub max_luminance_variation: f32,
    /// Pixels sampled per frame (evenly strided).
    pub samples_per_frame: usize,
    /// Untextured base-color albedo range of the production PBR path (linear).
    pub albedo_range: (f32, f32),
    /// Lowest roughness kept; mirror-perfect factors render inconsistently.
    pub min_roughness: f32,
    /// Bounds of the automatic white-balance gain for inserted objects.
    pub auto_gain_range: (f32, f32),
    /// Linear luminance mapped to ambient intensity 1.
    pub mid_grey: f32,
    /// Ambient intensity bounds of the estimate.
    pub ambient_intensity_range: (f32, f32),
    /// Contact-shadow radius as a multiple of the horizontal footprint.
    pub contact_shadow_radius_factor: f32,
    pub contact_shadow_opacity: f32,
    /// Lighter shadow when lighting inference is weak.
    pub fallback_contact_shadow_opacity: f32,
}

pub const APPEARANCE_THRESHOLDS: AppearanceThresholds = AppearanceThresholds {
    min_frames: 2,
    min_mean_luminance: 0.02,
    max_clipped_fraction: 0.2,
    max_luminance_variation: 0.5,
    samples_per_frame: 16_384,
    albedo_range: (0.02, 0.95),
    min_roughness: 0.04,
    auto_gain_range: (0.85, 1.15),
    mid_grey: 0.18,
    ambient_intensity_range: (0.1, 4.0),
    contact_shadow_radius_factor: 1.15,
    contact_shadow_opacity: 0.5,
    fallback_contact_shadow_opacity: 0.3,
};

/// One decoded source frame (row-major RGBA8).
#[derive(Clone, Copy, Debug)]
pub struct FrameSample<'a> {
    pub frame_index: usize,
    pub width: u32,
    pub height: u32,
    pub rgba: &'a [u8],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WeakLighting {
    TooFewFrames,
    Underexposed,
    Clipped,
    Unstable,
}

/// Inspectable environment-lighting estimate from source frames.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LightingEstimate {
    pub frames: Vec<usize>,
    pub mean_linear_rgb: [f32; 3],
    pub mean_luminance: f32,
    pub luminance_variation: f32,
    pub clipped_fraction: f32,
    /// Empty when the estimate is usable.
    pub weak: Vec<WeakLighting>,
}

impl LightingEstimate {
    pub fn usable(&self) -> bool {
        self.weak.is_empty()
    }

    /// Scene white balance: mean color divided by its channel mean.
    fn tint(&self) -> Option<[f32; 3]> {
        chroma(self.mean_linear_rgb)
    }
}

fn srgb_to_linear(value: u8) -> f32 {
    let c = f32::from(value) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn luminance([r, g, b]: [f32; 3]) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

fn chroma(rgb: [f32; 3]) -> Option<[f32; 3]> {
    let mean = rgb.iter().sum::<f32>() / 3.0;
    (mean > f32::EPSILON).then(|| rgb.map(|value| value / mean))
}

/// Estimate scene lighting from decoded frames.
pub fn estimate_lighting(frames: &[FrameSample<'_>]) -> Result<LightingEstimate, String> {
    let thresholds = APPEARANCE_THRESHOLDS;
    let mut indices = Vec::with_capacity(frames.len());
    let mut means = Vec::with_capacity(frames.len());
    let mut clipped = 0.0;
    for frame in frames {
        let pixels = (frame.width as usize) * (frame.height as usize);
        if pixels == 0 || frame.rgba.len() != pixels * 4 {
            return Err(format!(
                "frame {} pixels are not {}x{} RGBA",
                frame.frame_index, frame.width, frame.height
            ));
        }
        let step = pixels.div_ceil(thresholds.samples_per_frame).max(1);
        let mut sum = [0.0f64; 3];
        let mut count = 0usize;
        let mut saturated = 0usize;
        for pixel in frame.rgba.as_chunks::<4>().0.iter().step_by(step) {
            for (channel, value) in sum.iter_mut().zip(pixel) {
                *channel += f64::from(srgb_to_linear(*value));
            }
            if pixel[..3].iter().any(|value| *value >= 250) {
                saturated += 1;
            }
            count += 1;
        }
        means.push(sum.map(|value| (value / count as f64) as f32));
        clipped += saturated as f32 / count as f32;
        indices.push(frame.frame_index);
    }
    let n = means.len().max(1) as f32;
    let mut mean_linear_rgb = [0.0f32; 3];
    for mean in &means {
        for (total, value) in mean_linear_rgb.iter_mut().zip(mean) {
            *total += value / n;
        }
    }
    let lumas: Vec<f32> = means.iter().map(|mean| luminance(*mean)).collect();
    let mean_luminance = lumas.iter().sum::<f32>() / n;
    let luminance_variation = if mean_luminance > f32::EPSILON {
        (lumas
            .iter()
            .map(|luma| (luma - mean_luminance).powi(2))
            .sum::<f32>()
            / n)
            .sqrt()
            / mean_luminance
    } else {
        0.0
    };
    let clipped_fraction = clipped / n;
    let mut weak = Vec::new();
    if means.len() < thresholds.min_frames {
        weak.push(WeakLighting::TooFewFrames);
    }
    if mean_luminance < thresholds.min_mean_luminance {
        weak.push(WeakLighting::Underexposed);
    }
    if clipped_fraction > thresholds.max_clipped_fraction {
        weak.push(WeakLighting::Clipped);
    }
    if luminance_variation > thresholds.max_luminance_variation {
        weak.push(WeakLighting::Unstable);
    }
    indices.sort_unstable();
    Ok(LightingEstimate {
        frames: indices,
        mean_linear_rgb,
        mean_luminance,
        luminance_variation,
        clipped_fraction,
        weak,
    })
}

/// Controlled appearance adjustment of one inserted object.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AppearanceAdjustment {
    #[serde(default)]
    pub exposure_ev: f32,
    #[serde(default = "unit_gain")]
    pub color_gain: [f32; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roughness: Option<f32>,
}

fn unit_gain() -> [f32; 3] {
    [1.0; 3]
}

impl AppearanceAdjustment {
    pub const IDENTITY: Self = Self {
        exposure_ev: 0.0,
        color_gain: [1.0; 3],
        roughness: None,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AdjustmentSource {
    Requested,
    Automatic,
    /// Lighting inference is weak: inserted objects keep their appearance.
    WeakLightingFallback,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case", tag = "outcome")]
pub enum LightOutcome {
    Estimated {
        light: String,
    },
    Fallback {
        light: String,
    },
    /// The scene already has lighting; the estimate is reported only.
    Superseded {
        by: Vec<String>,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MaterialChange {
    pub material: String,
    pub source: String,
    pub operation: MaterialOperation,
}

/// Before/after view of one asset with a mesh material or an inserted object.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ObjectAppearance {
    pub asset: String,
    pub inserted: bool,
    pub material_before: Option<String>,
    pub material_after: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adjustment: Option<AppearanceAdjustment>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adjustment_source: Option<AdjustmentSource>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contact_shadow: Option<ContactShadow>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contact_shadow_skipped: Option<&'static str>,
    /// Factor-level white-balance distance to the scene (L1 of chroma),
    /// before and after; absent without a usable estimate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tint_distance_before: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tint_distance_after: Option<f32>,
}

/// Geometry correctness, checked separately from visual coherence.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct GeometryCheck {
    pub fingerprint_before: String,
    pub fingerprint_after: String,
    pub unchanged: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AppearanceReport {
    pub thresholds: AppearanceThresholds,
    pub lighting: LightingEstimate,
    pub light: LightOutcome,
    pub materials: Vec<MaterialChange>,
    pub objects: Vec<ObjectAppearance>,
    pub geometry: GeometryCheck,
}

impl AppearanceReport {
    pub fn diagnostic(&self) -> String {
        let light = match &self.light {
            LightOutcome::Estimated { light } => format!("estimated ambient `{light}`"),
            LightOutcome::Fallback { light } => format!(
                "weak lighting inference ({:?}); neutral fallback `{light}`",
                self.lighting.weak
            ),
            LightOutcome::Superseded { by } => {
                format!("estimate superseded by scene lights {by:?}")
            }
        };
        let inserted = self.objects.iter().filter(|object| object.inserted).count();
        let shadows = self
            .objects
            .iter()
            .filter(|object| object.contact_shadow.is_some())
            .count();
        format!(
            "Appearance: {light} from {} frame(s); {} derived material(s); {inserted} inserted object(s), {shadows} contact shadow(s); geometry {}.",
            self.lighting.frames.len(),
            self.materials.len(),
            if self.geometry.unchanged { "unchanged" } else { "CHANGED" },
        )
    }
}

/// Fingerprint of everything an appearance pass must not change: frame,
/// cameras, resources, and assets without their material binding and contact
/// shadow.
pub fn geometry_fingerprint(scene: &AssembledScene) -> Result<String, String> {
    let mut geometry = scene.clone();
    geometry.canonicalize();
    geometry.materials.clear();
    geometry.lights.clear();
    geometry.audio.clear();
    for asset in &mut geometry.assets {
        asset.contact_shadow = None;
        if let Some(mesh) = asset
            .visual
            .as_mut()
            .and_then(|visual| visual.mesh.as_mut())
        {
            mesh.material = None;
        }
    }
    let bytes = serde_json::to_vec(&geometry).map_err(|error| error.to_string())?;
    Ok(ContentHash::of_bytes(&bytes).as_str().to_owned())
}

fn is_owned_material(material: &Material) -> bool {
    material.derived_from.is_some()
        && (material.id.ends_with(NORMALIZED_SUFFIX) || material.id.ends_with(ADJUSTED_SUFFIX))
}

/// Remove the output of an earlier pass so the pass is idempotent.
fn strip_previous_pass(scene: &AssembledScene) -> AssembledScene {
    let mut base = scene.clone();
    base.lights
        .retain(|light| light.id != ESTIMATED_LIGHT_ID && light.id != FALLBACK_LIGHT_ID);
    let by_id: BTreeMap<&str, &Material> = scene
        .materials
        .iter()
        .map(|material| (material.id.as_str(), material))
        .collect();
    let root = |id: &str| {
        let mut id = id.to_owned();
        while let Some(material) = by_id
            .get(id.as_str())
            .filter(|material| is_owned_material(material))
        {
            id.clone_from(
                &material
                    .derived_from
                    .as_ref()
                    .expect("owned is derived")
                    .source,
            );
        }
        id
    };
    for asset in &mut base.assets {
        asset.contact_shadow = None;
        if let Some(mesh) = asset
            .visual
            .as_mut()
            .and_then(|visual| visual.mesh.as_mut())
        {
            mesh.material = mesh.material.as_deref().map(root);
        }
    }
    base.materials
        .retain(|material| !is_owned_material(material));
    base
}

fn normalized_factors(material: &Material) -> Material {
    let thresholds = APPEARANCE_THRESHOLDS;
    let mut normalized = material.clone();
    // A texture carries the albedo; its factor only tints it.
    if material.base_color_texture.is_none() {
        let (low, high) = thresholds.albedo_range;
        for channel in &mut normalized.base_color[..3] {
            *channel = channel.clamp(low, high);
        }
    }
    normalized.roughness = normalized.roughness.max(thresholds.min_roughness);
    normalized
}

#[cfg(not(target_arch = "wasm32"))]
fn check_production_pbr(material: &Material) -> Result<(), String> {
    let [r, g, b, a] = material.base_color;
    three_d_assets::Material::pbr_metallic_roughness(
        Some(material.id.clone()),
        three_d_assets::BaseColorFactor::new(r, g, b, a).map_err(|e| e.to_string())?,
        material.metallic,
        material.roughness,
        false,
    )
    .map(|_| ())
    .map_err(|error| format!("material `{}`: {error}", material.id))
}

#[cfg(target_arch = "wasm32")]
fn check_production_pbr(_: &Material) -> Result<(), String> {
    Ok(())
}

fn adjusted_factors(source: &Material, id: String, adjustment: &AppearanceAdjustment) -> Material {
    let scale = adjustment.exposure_ev.exp2();
    let mut base_color = source.base_color;
    for (channel, gain) in base_color[..3].iter_mut().zip(adjustment.color_gain) {
        *channel = (*channel * gain * scale).clamp(0.0, 1.0);
    }
    Material {
        id,
        base_color,
        base_color_texture: source.base_color_texture.clone(),
        metallic: source.metallic,
        roughness: adjustment.roughness.unwrap_or(source.roughness),
        provenance: source.provenance,
        derived_from: Some(MaterialDerivation {
            source: source.id.clone(),
            operation: MaterialOperation::Adjusted {
                exposure_ev: adjustment.exposure_ev,
                color_gain: adjustment.color_gain,
                roughness: adjustment.roughness,
            },
        }),
    }
}

fn horizontal_footprint(collision: Option<&CollisionShape>, transform: &Transform) -> Option<f32> {
    let [sx, _, sz] = transform.scale;
    match collision? {
        CollisionShape::Box { half_extents } => {
            Some((half_extents[0] * sx).max(half_extents[2] * sz))
        }
        CollisionShape::Sphere { radius } => Some(radius * sx.max(sz)),
        CollisionShape::Mesh { .. } | CollisionShape::ConvexHull { .. } => None,
    }
}

fn tint_distance(color: [f32; 4], scene_tint: Option<[f32; 3]>) -> Option<f32> {
    let scene_tint = scene_tint?;
    let tint = chroma([color[0], color[1], color[2]])?;
    Some(
        tint.iter()
            .zip(scene_tint)
            .map(|(a, b)| (a - b).abs())
            .sum(),
    )
}

/// Apply the appearance pass. `requested` holds controlled adjustments keyed by
/// inserted-object asset id; they replace the automatic adjustment.
pub fn apply_scene_appearance(
    scene: &AssembledScene,
    lighting: &LightingEstimate,
    requested: &BTreeMap<String, AppearanceAdjustment>,
) -> Result<(AssembledScene, AppearanceReport), String> {
    let thresholds = APPEARANCE_THRESHOLDS;
    scene.validate().map_err(|error| error.to_string())?;
    let fingerprint_before = geometry_fingerprint(scene)?;
    let mut output = strip_previous_pass(scene);
    let usable = lighting.usable();
    let scene_tint = lighting.tint().filter(|_| usable);

    let light = if !output.lights.is_empty() {
        LightOutcome::Superseded {
            by: output.lights.iter().map(|light| light.id.clone()).collect(),
        }
    } else if let (true, Some(tint)) = (usable, scene_tint) {
        let peak = tint.iter().copied().fold(f32::EPSILON, f32::max);
        let (low, high) = thresholds.ambient_intensity_range;
        output.lights.push(SceneLight {
            id: ESTIMATED_LIGHT_ID.into(),
            kind: LightKind::Ambient,
            transform: Transform::IDENTITY,
            color: tint.map(|value| value / peak),
            intensity: (lighting.mean_luminance / thresholds.mid_grey).clamp(low, high),
            provenance: SceneProvenance::Estimated,
        });
        LightOutcome::Estimated {
            light: ESTIMATED_LIGHT_ID.into(),
        }
    } else {
        output.lights.push(SceneLight {
            id: FALLBACK_LIGHT_ID.into(),
            kind: LightKind::Ambient,
            transform: Transform::IDENTITY,
            color: [1.0; 3],
            intensity: 1.0,
            provenance: SceneProvenance::Authored,
        });
        LightOutcome::Fallback {
            light: FALLBACK_LIGHT_ID.into(),
        }
    };

    let inserted: BTreeSet<String> = output
        .assets
        .iter()
        .filter(|asset| asset.role == AssetRole::EditableObject)
        .filter(|asset| {
            output
                .asset_provenance(&asset.id)
                .is_some_and(|provenance| {
                    !provenance.visual.is_empty()
                        && !provenance
                            .visual
                            .iter()
                            .any(|class| class.requires_camera_evidence())
                })
        })
        .map(|asset| asset.id.clone())
        .collect();
    for asset in requested.keys() {
        if !inserted.contains(asset) {
            return Err(format!(
                "appearance adjustment for `{asset}`: only inserted (non-observed) editable objects can be adjusted"
            ));
        }
    }

    let mut materials: BTreeMap<String, Material> = output
        .materials
        .iter()
        .map(|material| (material.id.clone(), material.clone()))
        .collect();
    let mut changes = Vec::new();
    let mut objects = Vec::new();
    for asset in &mut output.assets {
        let is_inserted = inserted.contains(&asset.id);
        let material_before = asset
            .visual
            .as_ref()
            .and_then(|visual| visual.mesh.as_ref())
            .and_then(|mesh| mesh.material.clone());
        if material_before.is_none() && !is_inserted {
            continue;
        }
        let mut current = material_before.clone();
        if let Some(id) = &material_before {
            let source = materials[id].clone();
            let normalized = normalized_factors(&source);
            if normalized != source {
                let derived_id = format!("{id}{NORMALIZED_SUFFIX}");
                if !materials.contains_key(&derived_id) {
                    let derived = Material {
                        id: derived_id.clone(),
                        derived_from: Some(MaterialDerivation {
                            source: id.clone(),
                            operation: MaterialOperation::Normalized,
                        }),
                        ..normalized
                    };
                    check_production_pbr(&derived)?;
                    changes.push(MaterialChange {
                        material: derived_id.clone(),
                        source: id.clone(),
                        operation: MaterialOperation::Normalized,
                    });
                    materials.insert(derived_id.clone(), derived);
                }
                current = Some(derived_id);
            }
        }

        let mut adjustment = None;
        let mut adjustment_source = None;
        let mut contact_shadow = None;
        let mut contact_shadow_skipped = None;
        if is_inserted && current.is_none() && requested.contains_key(&asset.id) {
            return Err(format!(
                "appearance adjustment for `{}`: the object has no material to derive from",
                asset.id
            ));
        }
        if is_inserted {
            let (chosen, source) = match requested.get(&asset.id) {
                Some(requested) => (*requested, AdjustmentSource::Requested),
                None => match scene_tint {
                    Some(tint) => {
                        let (low, high) = thresholds.auto_gain_range;
                        (
                            AppearanceAdjustment {
                                color_gain: tint.map(|value| value.clamp(low, high)),
                                ..AppearanceAdjustment::IDENTITY
                            },
                            AdjustmentSource::Automatic,
                        )
                    }
                    None => (
                        AppearanceAdjustment::IDENTITY,
                        AdjustmentSource::WeakLightingFallback,
                    ),
                },
            };
            if current.is_some() {
                adjustment = Some(chosen);
                adjustment_source = Some(source);
            }
            if let Some(id) = current
                .as_ref()
                .filter(|_| chosen != AppearanceAdjustment::IDENTITY)
            {
                let derived_id = format!("{}{ADJUSTED_SUFFIX}", asset.id);
                let derived = adjusted_factors(&materials[id], derived_id.clone(), &chosen);
                check_production_pbr(&derived)?;
                if materials.contains_key(&derived_id) {
                    return Err(format!(
                        "material id `{derived_id}` is already used by another material"
                    ));
                }
                changes.push(MaterialChange {
                    material: derived_id.clone(),
                    source: id.clone(),
                    operation: derived
                        .derived_from
                        .as_ref()
                        .expect("adjusted is derived")
                        .operation
                        .clone(),
                });
                materials.insert(derived_id.clone(), derived);
                current = Some(derived_id);
            }
            match horizontal_footprint(asset.collision.as_ref(), &asset.transform) {
                Some(footprint) if footprint.is_finite() && footprint > 0.0 => {
                    let shadow = ContactShadow {
                        radius: footprint * thresholds.contact_shadow_radius_factor,
                        opacity: if usable {
                            thresholds.contact_shadow_opacity
                        } else {
                            thresholds.fallback_contact_shadow_opacity
                        },
                        provenance: if usable {
                            SceneProvenance::Estimated
                        } else {
                            SceneProvenance::Authored
                        },
                    };
                    asset.contact_shadow = Some(shadow);
                    contact_shadow = Some(shadow);
                }
                _ => contact_shadow_skipped = Some("no bounded box or sphere footprint"),
            }
        }
        if let Some(mesh) = asset
            .visual
            .as_mut()
            .and_then(|visual| visual.mesh.as_mut())
        {
            mesh.material = current.clone();
        }
        let color_of = |id: &Option<String>| {
            id.as_ref()
                .map(|id| materials[id].base_color)
                .unwrap_or([1.0; 4])
        };
        let (tint_distance_before, tint_distance_after) = if is_inserted {
            (
                tint_distance(color_of(&material_before), scene_tint),
                tint_distance(color_of(&current), scene_tint),
            )
        } else {
            (None, None)
        };
        objects.push(ObjectAppearance {
            asset: asset.id.clone(),
            inserted: is_inserted,
            material_before,
            material_after: current,
            adjustment,
            adjustment_source,
            contact_shadow,
            contact_shadow_skipped,
            tint_distance_before,
            tint_distance_after,
        });
    }
    output.materials = materials.into_values().collect();
    output.canonicalize();
    output.validate().map_err(|error| error.to_string())?;
    let fingerprint_after = geometry_fingerprint(&output)?;
    if fingerprint_after != fingerprint_before {
        return Err("appearance pass changed scene geometry".into());
    }
    let report = AppearanceReport {
        thresholds,
        lighting: lighting.clone(),
        light,
        materials: changes,
        objects,
        geometry: GeometryCheck {
            unchanged: true,
            fingerprint_before,
            fingerprint_after,
        },
    };
    Ok((output, report))
}

#[cfg(test)]
#[path = "scene_appearance_tests.rs"]
mod tests;
