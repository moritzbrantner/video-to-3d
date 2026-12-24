//! Semantic scene edits (#90): user mutations of an assembled scene against
//! stable object identities, recorded in the project manifest.
//!
//! Edits are declared on a `scene_edit` operation and are part of that
//! operation's identity only, so changing them reruns the edit and its
//! consumers while reconstruction, assembly and every unrelated stage are
//! reused. The upstream assembled scene is never modified: the operation
//! derives an edited copy whose `edits` list says what changed and what the
//! replaced content was. Replacement geometry is pinned by content hash and
//! keeps its declared camera-free provenance, so an authored or generated mesh
//! never reads as observed geometry. Undo is the same declaration with the
//! last edit removed; the derived scene is a pure function of the declared
//! edits and the upstream scene.

use crate::scene_model::{
    AssembledScene, AssetRole, CollisionShape, LightKind, MeshVisual, ResourceKind, SceneAsset,
    SceneProvenance, SceneResource, SemanticLabel, VisualRepresentation,
};
use crate::scene_project::{ContentHash, ProjectPath};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const SCENE_EDITS_SCHEMA_VERSION: u32 = 1;
const MAX_IDENTIFIER_LENGTH: usize = 64;

/// One user edit of the assembled scene, applied in declaration order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum SceneEdit {
    /// Removes an editable object together with the assets parented to it
    /// and the audio attached to them.
    Remove { asset: String },
    /// Replaces the geometry of an editable object with a GLB mesh inside the
    /// project, keeping its identity, placement and (primitive) collider.
    Replace {
        asset: String,
        mesh: ProjectPath,
        /// Pins the replacement bytes. Required in a manifest; the `edit`
        /// command fills it in from the file when an edits document omits it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        content_hash: Option<ContentHash>,
        /// Camera-free origin of the replacement: `authored` or
        /// `generative_completion`.
        provenance: SceneProvenance,
        /// Replaces the object's semantic labels when given.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },
}

impl SceneEdit {
    pub fn asset(&self) -> &str {
        match self {
            Self::Remove { asset } | Self::Replace { asset, .. } => asset,
        }
    }

    /// Declaration rules that need no scene: valid identity, pinned GLB
    /// replacement with camera-free provenance and a usable label.
    pub fn validate(&self) -> Result<(), String> {
        let asset = self.asset();
        crate::scene_model::validate_identifier(asset).map_err(|error| error.to_string())?;
        if let Self::Replace {
            mesh,
            content_hash,
            provenance,
            label,
            ..
        } = self
        {
            if content_hash.is_none() {
                return Err(format!(
                    "replacement of `{asset}` must pin the content_hash of `{}`",
                    mesh.as_str()
                ));
            }
            if !mesh.as_str().to_ascii_lowercase().ends_with(".glb") {
                return Err(format!(
                    "replacement of `{asset}` must be a .glb mesh, not `{}`",
                    mesh.as_str()
                ));
            }
            if !matches!(
                provenance,
                SceneProvenance::Authored | SceneProvenance::GenerativeCompletion
            ) {
                return Err(format!(
                    "replacement of `{asset}` must be `authored` or `generative_completion`, never {provenance:?}: it has no camera evidence"
                ));
            }
            if label
                .as_ref()
                .is_some_and(|label| label.trim().is_empty() || label.chars().any(char::is_control))
            {
                return Err(format!("replacement of `{asset}` has an empty label"));
            }
        }
        Ok(())
    }
}

/// Versioned edits document accepted by `video-to-3d edit`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneEditsDocument {
    pub schema_version: u32,
    pub edits: Vec<SceneEdit>,
}

impl SceneEditsDocument {
    pub fn from_json(document: &str) -> Result<Self, String> {
        let edits: Self = serde_json::from_str(document).map_err(|error| error.to_string())?;
        if edits.schema_version != SCENE_EDITS_SCHEMA_VERSION {
            return Err(format!(
                "unsupported scene edits schema version {}",
                edits.schema_version
            ));
        }
        if edits.edits.is_empty() {
            return Err("an edits document needs at least one edit".into());
        }
        Ok(edits)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SceneEditAction {
    Remove,
    Replace,
}

/// What one declared edit changed, kept in the edited scene.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AppliedSceneEdit {
    /// 1-based position in the declared edit list.
    pub edit: usize,
    pub action: SceneEditAction,
    pub asset: String,
    /// Assets removed by a `remove` (the target and its descendants).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub removed_assets: Vec<String>,
    /// Mesh resource of a `replace`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource: Option<String>,
    /// Visual provenance of the content the edit removed or replaced.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub replaced_provenance: Vec<SceneProvenance>,
}

/// Places a replacement mesh: receives the 1-based edit number, the asset,
/// the declared mesh path and its pinned hash, and returns the project path of
/// the verified copy the edited scene should reference.
pub type PlaceReplacement<'a> =
    dyn FnMut(usize, &str, &ProjectPath, &ContentHash) -> Result<ProjectPath, String> + 'a;

/// Applies `edits` to a copy of `scene`.
pub fn apply_edits(
    scene: &AssembledScene,
    edits: &[SceneEdit],
    place: &mut PlaceReplacement<'_>,
) -> Result<AssembledScene, String> {
    let mut scene = scene.clone();
    for (index, edit) in edits.iter().enumerate() {
        let number = index + 1;
        edit.validate()
            .map_err(|error| format!("edit {number}: {error}"))?;
        let asset = edit.asset();
        let target = scene
            .assets
            .iter()
            .find(|candidate| candidate.id == asset)
            .ok_or_else(|| format!("edit {number}: the scene has no asset `{asset}`"))?;
        if target.role != AssetRole::EditableObject {
            return Err(format!(
                "edit {number}: `{asset}` is {:?}, not an editable object",
                target.role
            ));
        }
        let replaced_provenance: Vec<SceneProvenance> = scene
            .asset_provenance(asset)
            .map(|provenance| provenance.visual.into_iter().collect())
            .unwrap_or_default();
        let record = match edit {
            SceneEdit::Remove { .. } => {
                let mut removed = BTreeSet::from([asset.to_owned()]);
                loop {
                    let children: Vec<String> = scene
                        .assets
                        .iter()
                        .filter(|candidate| {
                            !removed.contains(&candidate.id)
                                && candidate
                                    .parent
                                    .as_ref()
                                    .is_some_and(|parent| removed.contains(parent))
                        })
                        .map(|candidate| candidate.id.clone())
                        .collect();
                    if children.is_empty() {
                        break;
                    }
                    removed.extend(children);
                }
                let mut released = (BTreeSet::new(), BTreeSet::new());
                for candidate in scene.assets.iter().filter(|a| removed.contains(&a.id)) {
                    references(candidate, &mut released.0, &mut released.1);
                }
                for anchor in &scene.audio {
                    if anchor
                        .attached_to
                        .as_ref()
                        .is_some_and(|attached| removed.contains(attached))
                    {
                        released.0.insert(anchor.clip.clone());
                    }
                }
                scene
                    .assets
                    .retain(|candidate| !removed.contains(&candidate.id));
                scene.audio.retain(|anchor| {
                    !anchor
                        .attached_to
                        .as_ref()
                        .is_some_and(|attached| removed.contains(attached))
                });
                prune(&mut scene, released);
                AppliedSceneEdit {
                    edit: number,
                    action: SceneEditAction::Remove,
                    asset: asset.to_owned(),
                    removed_assets: removed.into_iter().collect(),
                    resource: None,
                    replaced_provenance,
                }
            }
            SceneEdit::Replace {
                mesh,
                content_hash,
                provenance,
                label,
                ..
            } => {
                let hash = content_hash.as_ref().expect("validated");
                let path = place(number, asset, mesh, hash)
                    .map_err(|error| format!("edit {number}: {error}"))?;
                let resource = unused_id(&scene, asset, number);
                scene.resources.push(SceneResource {
                    id: resource.clone(),
                    kind: ResourceKind::Mesh,
                    path,
                    content_hash: hash.clone(),
                    provenance: vec![*provenance],
                    confidence: None,
                    source_frames: Vec::new(),
                    generation: None,
                });
                let target = scene
                    .assets
                    .iter_mut()
                    .find(|candidate| candidate.id == asset)
                    .expect("found above");
                let mut released = (BTreeSet::new(), BTreeSet::new());
                references(target, &mut released.0, &mut released.1);
                let old_mesh = target
                    .visual
                    .as_ref()
                    .and_then(|visual| visual.mesh.as_ref())
                    .map(|mesh| mesh.mesh.clone());
                target.visual = Some(VisualRepresentation {
                    mesh: Some(MeshVisual {
                        mesh: resource.clone(),
                        material: None,
                    }),
                    splat: None,
                });
                // A collider derived from the replaced geometry follows the
                // replacement; primitive proxies keep their placement.
                if let Some(CollisionShape::Mesh { mesh } | CollisionShape::ConvexHull { mesh }) =
                    &mut target.collision
                {
                    if old_mesh.as_ref() == Some(mesh) {
                        *mesh = resource.clone();
                    }
                }
                if let Some(label) = label {
                    target.labels = vec![SemanticLabel {
                        name: label.clone(),
                        confidence: None,
                    }];
                }
                prune(&mut scene, released);
                AppliedSceneEdit {
                    edit: number,
                    action: SceneEditAction::Replace,
                    asset: asset.to_owned(),
                    removed_assets: Vec::new(),
                    resource: Some(resource),
                    replaced_provenance,
                }
            }
        };
        scene.edits.push(record);
    }
    scene.validate().map_err(|error| error.to_string())?;
    scene.canonicalize();
    Ok(scene)
}

/// Resources and materials an asset references directly.
fn references(
    asset: &SceneAsset,
    resources: &mut BTreeSet<String>,
    materials: &mut BTreeSet<String>,
) {
    if let Some(visual) = &asset.visual {
        if let Some(mesh) = &visual.mesh {
            resources.insert(mesh.mesh.clone());
            if let Some(material) = &mesh.material {
                materials.insert(material.clone());
            }
        }
        if let Some(splat) = &visual.splat {
            resources.insert(splat.clone());
        }
    }
    if let Some(CollisionShape::Mesh { mesh } | CollisionShape::ConvexHull { mesh }) =
        &asset.collision
    {
        resources.insert(mesh.clone());
    }
}

/// Drops released materials and resources nothing in the scene still uses,
/// so an edited export does not carry content no asset shows.
fn prune(
    scene: &mut AssembledScene,
    (mut resources, materials): (BTreeSet<String>, BTreeSet<String>),
) {
    let mut used_materials = BTreeSet::new();
    let mut used_resources = BTreeSet::new();
    for asset in &scene.assets {
        references(asset, &mut used_resources, &mut used_materials);
    }
    // Derivation sources stay with the materials derived from them.
    loop {
        let sources: Vec<String> = scene
            .materials
            .iter()
            .filter(|material| used_materials.contains(&material.id))
            .filter_map(|material| material.derived_from.as_ref())
            .map(|derivation| derivation.source.clone())
            .filter(|source| !used_materials.contains(source))
            .collect();
        if sources.is_empty() {
            break;
        }
        used_materials.extend(sources);
    }
    let dropped: Vec<String> = materials
        .into_iter()
        .filter(|material| !used_materials.contains(material))
        .collect();
    for material in &scene.materials {
        if dropped.contains(&material.id) {
            resources.extend(material.base_color_texture.clone());
        }
    }
    scene
        .materials
        .retain(|material| !dropped.contains(&material.id));
    for material in &scene.materials {
        used_resources.extend(material.base_color_texture.clone());
    }
    for anchor in &scene.audio {
        used_resources.insert(anchor.clip.clone());
    }
    for light in &scene.lights {
        if let LightKind::Environment { map } = &light.kind {
            used_resources.insert(map.clone());
        }
    }
    scene.resources.retain(|resource| {
        !resources.contains(&resource.id) || used_resources.contains(&resource.id)
    });
}

/// Deterministic resource id for the replacement mesh of edit `number`.
fn unused_id(scene: &AssembledScene, asset: &str, number: usize) -> String {
    let taken: BTreeSet<&str> = scene
        .cameras
        .iter()
        .map(|camera| camera.id.as_str())
        .chain(scene.resources.iter().map(|resource| resource.id.as_str()))
        .chain(scene.materials.iter().map(|material| material.id.as_str()))
        .chain(scene.assets.iter().map(|asset| asset.id.as_str()))
        .chain(scene.lights.iter().map(|light| light.id.as_str()))
        .chain(scene.audio.iter().map(|anchor| anchor.id.as_str()))
        .collect();
    let base = format!("{asset}-edit-{number}");
    let base = if base.len() <= MAX_IDENTIFIER_LENGTH - 4 {
        base
    } else {
        format!("edit-{number}")
    };
    (0..)
        .map(|n| match n {
            0 => base.clone(),
            n => format!("{base}-{n}"),
        })
        .find(|id| !taken.contains(id.as_str()))
        .expect("an unused id exists")
}

#[cfg(test)]
#[path = "scene_edit_tests.rs"]
mod tests;
