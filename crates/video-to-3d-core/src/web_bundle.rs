//! Self-contained web scene bundle (#73).
//!
//! A bundle is one directory that a browser can load without the build
//! workspace, a provider, or the network:
//!
//! ```text
//! <export>/bundle.json   closure manifest, written last
//! <export>/scene.json    assembled scene; resource paths point into payloads/
//! <export>/viewer.json   viewer configuration (frame, representations, camera)
//! <export>/payloads/sha256-<hex>.<ext>   content-addressed payloads
//! ```
//!
//! Payload bytes are copied unchanged, so meshes, splats, textures, collision
//! meshes, audio and provenance sidecars keep the identity they were accepted
//! with. Scene provenance and the coordinate frame travel inside `scene.json`;
//! the producing artifact records travel inside `bundle.json`.
use crate::scene_audio::{strip_audio_document, without_audio, AudioExport};
use crate::scene_export::{aliases, physical_export_path, temporary_path, ExportError};
use crate::scene_model::{AssembledScene, AssetRole, SceneFrame};
use crate::scene_project::{
    ArtifactKind, ArtifactRecord, ContentHash, ExportFormat, ProjectPath, SceneProjectManifest,
    STATE_DIRECTORY,
};
use crate::scene_store::{hash_file, ProjectStore};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

pub const WEB_BUNDLE_SCHEMA_VERSION: u32 = 1;
pub const BUNDLE_MANIFEST: &str = "bundle.json";
pub const BUNDLE_SCENE: &str = "scene.json";
pub const BUNDLE_VIEWER: &str = "viewer.json";
const PAYLOAD_DIRECTORY: &str = "payloads";

/// Which render data the bundled scene carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Representation {
    Mesh,
    Splat,
    Hybrid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DisplayMode {
    Mesh,
    Splat,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleFile {
    pub path: String,
    pub content_hash: ContentHash,
    pub byte_length: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleResource {
    pub path: String,
    pub content_hash: ContentHash,
    pub byte_length: u64,
    /// Project-relative path the payload was accepted at.
    pub source_path: ProjectPath,
}

/// A bundled project artifact and the record that produced it. For the scene
/// itself `path`/`content_hash` describe the rewritten `scene.json`, while
/// `record` keeps the accepted project artifact identity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleArtifact {
    pub path: String,
    pub content_hash: ContentHash,
    pub byte_length: u64,
    pub record: ArtifactRecord,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WebBundleManifest {
    pub schema_version: u32,
    pub project_id: String,
    pub representation: Representation,
    pub scene: BundleArtifact,
    pub viewer: BundleFile,
    /// Scene resources by canonical resource id.
    pub resources: BTreeMap<String, BundleResource>,
    /// Additional declared artifacts (provenance sidecars) by artifact id.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub artifacts: BTreeMap<String, BundleArtifact>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewerAsset {
    pub role: AssetRole,
    pub available: Vec<DisplayMode>,
    pub display: DisplayMode,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewerConfig {
    pub schema_version: u32,
    pub frame: SceneFrame,
    pub representation: Representation,
    /// Accepted scene camera to open on; `None` means frame the scene bounds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_camera: Option<String>,
    pub assets: BTreeMap<String, ViewerAsset>,
}

#[derive(Debug, Serialize)]
pub struct WebBundleReceipt {
    pub schema_version: u32,
    pub target: &'static str,
    /// Project-relative bundle directory.
    pub path: String,
    pub representation: Representation,
    pub audio: AudioExport,
    pub manifest: BundleFile,
    pub file_count: usize,
    /// True when the existing bundle already matched and nothing was written.
    pub unchanged: bool,
}

/// A bundle whose every file was verified against `bundle.json`.
#[derive(Debug)]
pub struct VerifiedWebBundle {
    pub manifest: WebBundleManifest,
    pub scene: AssembledScene,
    pub viewer: ViewerConfig,
}

enum Source {
    Copy(PathBuf),
    Bytes(Vec<u8>),
}

struct Planned {
    path: String,
    source: Source,
    content_hash: ContentHash,
}

fn incomplete(message: impl Into<String>) -> ExportError {
    ExportError::Incomplete(message.into())
}
fn invalid(message: impl Into<String>) -> ExportError {
    ExportError::Invalid(message.into())
}
fn unsupported(error: impl std::fmt::Display) -> ExportError {
    ExportError::Unsupported(error.to_string())
}

/// Hash-verify one project payload in place without loading it into memory.
fn verified_source(
    root: &Path,
    path: &ProjectPath,
    expected: &ContentHash,
) -> Result<(PathBuf, u64), ExportError> {
    let resolved = path
        .resolve(root)
        .canonicalize()
        .map_err(|error| incomplete(format!("missing payload {}: {error}", path.as_str())))?;
    if !resolved.starts_with(root) {
        return Err(incomplete(format!(
            "payload {} escapes the verified project root",
            path.as_str()
        )));
    }
    let (actual, length) = hash_file(&resolved)
        .ok_or_else(|| incomplete(format!("cannot read payload {}", path.as_str())))?;
    if actual != *expected {
        return Err(incomplete(format!(
            "payload hash mismatch: {}",
            path.as_str()
        )));
    }
    Ok((resolved, length))
}

fn payload_path(hash: &ContentHash, source: &ProjectPath) -> String {
    let digest = hash.as_str().trim_start_matches("sha256:");
    let extension = Path::new(source.as_str())
        .extension()
        .and_then(|extension| extension.to_str())
        .filter(|extension| {
            !extension.is_empty()
                && extension.len() <= 8
                && extension.chars().all(|c| c.is_ascii_alphanumeric())
        })
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| "bin".into());
    format!("{PAYLOAD_DIRECTORY}/sha256-{digest}.{extension}")
}

fn pretty(value: &impl Serialize) -> Result<Vec<u8>, ExportError> {
    let mut bytes = serde_json::to_vec_pretty(value).map_err(unsupported)?;
    bytes.push(b'\n');
    Ok(bytes)
}

/// Viewer defaults (Atlas Decision 1.7): editable objects open as meshes,
/// environment regions open as splats where both exist.
fn viewer_config(scene: &AssembledScene) -> Result<ViewerConfig, ExportError> {
    let mut assets = BTreeMap::new();
    let (mut meshes, mut splats) = (false, false);
    for asset in &scene.assets {
        let Some(visual) = &asset.visual else {
            continue;
        };
        let mut available = Vec::new();
        if visual.mesh.is_some() {
            available.push(DisplayMode::Mesh);
            meshes = true;
        }
        if visual.splat.is_some() {
            available.push(DisplayMode::Splat);
            splats = true;
        }
        let display = match (asset.role, available.as_slice()) {
            (_, []) => continue,
            (_, [only]) => *only,
            (AssetRole::EditableObject, _) => DisplayMode::Mesh,
            (AssetRole::Environment, _) => DisplayMode::Splat,
        };
        assets.insert(
            asset.id.clone(),
            ViewerAsset {
                role: asset.role,
                available,
                display,
            },
        );
    }
    let representation = match (meshes, splats) {
        (true, true) => Representation::Hybrid,
        (true, false) => Representation::Mesh,
        (false, true) => Representation::Splat,
        (false, false) => {
            return Err(unsupported(
                "web bundle requires at least one mesh or splat visual",
            ))
        }
    };
    Ok(ViewerConfig {
        schema_version: WEB_BUNDLE_SCHEMA_VERSION,
        frame: scene.frame,
        representation,
        initial_camera: scene.cameras.first().map(|camera| camera.id.clone()),
        assets,
    })
}

/// Export the manifest-declared web bundle for a current assembled scene.
/// Every payload is hash-verified before any output is touched; the bundle is
/// staged beside its destination and swapped in whole.
pub fn export_project_web_bundle(
    store: &ProjectStore,
    manifest: &SceneProjectManifest,
    manifest_path: &Path,
    scene_artifact: &ArtifactRecord,
    audio: AudioExport,
) -> Result<WebBundleReceipt, ExportError> {
    let declarations = manifest
        .exports
        .iter()
        .filter(|export| export.format == ExportFormat::WebBundle)
        .collect::<Vec<_>>();
    let [declaration] = declarations.as_slice() else {
        return Err(invalid(
            "web export requires exactly one manifest-declared web_bundle destination",
        ));
    };
    if !declaration.includes.contains(&ArtifactKind::AssembledScene) {
        return Err(invalid("web bundle export must include assembled_scene"));
    }
    let root = store
        .root()
        .canonicalize()
        .map_err(|error| incomplete(format!("cannot resolve project root: {error}")))?;

    let (scene_source, _) =
        verified_source(&root, &scene_artifact.path, &scene_artifact.content_hash)?;
    let scene_bytes = fs::read(&scene_source)?;
    let mut scene =
        AssembledScene::from_json(std::str::from_utf8(&scene_bytes).map_err(unsupported)?)
            .map_err(unsupported)?;
    // Edit the verified document rather than re-serializing the typed model,
    // so every value other than resource paths keeps its accepted form.
    let mut document: Value = serde_json::from_slice(&scene_bytes).map_err(unsupported)?;
    if audio == AudioExport::Omit {
        scene = without_audio(&scene);
        strip_audio_document(&mut document);
    }

    let mut planned: BTreeMap<String, Planned> = BTreeMap::new();
    let mut resources = BTreeMap::new();
    for resource in &scene.resources {
        let (source, byte_length) = verified_source(&root, &resource.path, &resource.content_hash)?;
        let path = payload_path(&resource.content_hash, &resource.path);
        planned.entry(path.clone()).or_insert(Planned {
            path: path.clone(),
            source: Source::Copy(source),
            content_hash: resource.content_hash.clone(),
        });
        resources.insert(
            resource.id.clone(),
            BundleResource {
                path,
                content_hash: resource.content_hash.clone(),
                byte_length,
                source_path: resource.path.clone(),
            },
        );
    }
    for entry in document["resources"]
        .as_array_mut()
        .map(Vec::as_mut_slice)
        .unwrap_or_default()
    {
        let id = entry["id"]
            .as_str()
            .ok_or_else(|| unsupported("scene resource has no identity"))?;
        entry["path"] = Value::String(resources[id].path.clone());
    }

    let mut artifacts = BTreeMap::new();
    for kind in &declaration.includes {
        if *kind == ArtifactKind::AssembledScene {
            continue;
        }
        let records = manifest
            .artifacts
            .iter()
            .filter(|artifact| artifact.kind == *kind)
            .collect::<Vec<_>>();
        if records.is_empty() {
            return Err(incomplete(format!(
                "web bundle includes {} but the project has no current artifact of that kind",
                serde_json::to_value(kind).map_err(unsupported)?
            )));
        }
        for record in records {
            let (source, byte_length) = verified_source(&root, &record.path, &record.content_hash)?;
            let path = payload_path(&record.content_hash, &record.path);
            planned.entry(path.clone()).or_insert(Planned {
                path: path.clone(),
                source: Source::Copy(source),
                content_hash: record.content_hash.clone(),
            });
            artifacts.insert(
                record.id.clone(),
                BundleArtifact {
                    path,
                    content_hash: record.content_hash.clone(),
                    byte_length,
                    record: record.clone(),
                },
            );
        }
    }

    let bundled_scene = pretty(&document)?;
    // The rewritten document must still be a valid canonical scene.
    AssembledScene::from_json(std::str::from_utf8(&bundled_scene).map_err(unsupported)?)
        .map_err(unsupported)?;
    let viewer = viewer_config(&scene)?;
    let viewer_bytes = pretty(&viewer)?;
    let bundle = WebBundleManifest {
        schema_version: WEB_BUNDLE_SCHEMA_VERSION,
        project_id: manifest.project_id.clone(),
        representation: viewer.representation,
        scene: BundleArtifact {
            path: BUNDLE_SCENE.into(),
            content_hash: ContentHash::of_bytes(&bundled_scene),
            byte_length: bundled_scene.len() as u64,
            record: scene_artifact.clone(),
        },
        viewer: BundleFile {
            path: BUNDLE_VIEWER.into(),
            content_hash: ContentHash::of_bytes(&viewer_bytes),
            byte_length: viewer_bytes.len() as u64,
        },
        resources,
        artifacts,
    };
    let bundle_bytes = pretty(&bundle)?;
    for (path, bytes) in [(BUNDLE_SCENE, bundled_scene), (BUNDLE_VIEWER, viewer_bytes)] {
        planned.insert(
            path.into(),
            Planned {
                path: path.into(),
                content_hash: ContentHash::of_bytes(&bytes),
                source: Source::Bytes(bytes),
            },
        );
    }

    let destination = declaration.path.resolve(&root);
    let staging = temporary_path(&destination);
    let mut retired = destination.as_os_str().to_owned();
    retired.push(".old");
    let retired = PathBuf::from(retired);
    preflight(
        &root,
        manifest,
        manifest_path,
        &scene,
        &destination,
        &[&staging, &retired],
    )?;
    let receipt = |unchanged| WebBundleReceipt {
        schema_version: WEB_BUNDLE_SCHEMA_VERSION,
        target: "web",
        path: declaration.path.as_str().to_owned(),
        representation: bundle.representation,
        audio,
        manifest: BundleFile {
            path: BUNDLE_MANIFEST.into(),
            content_hash: ContentHash::of_bytes(&bundle_bytes),
            byte_length: bundle_bytes.len() as u64,
        },
        file_count: planned.len() + 1,
        unchanged,
    };

    let expected_files = planned
        .keys()
        .cloned()
        .chain(std::iter::once(BUNDLE_MANIFEST.to_owned()))
        .collect::<BTreeSet<_>>();
    match fs::symlink_metadata(&destination) {
        Ok(metadata) if !metadata.is_dir() => {
            return Err(invalid(
                "web bundle destination exists and is not a directory",
            ))
        }
        Ok(_) => {
            let existing = bundle_files(&destination)?;
            if fs::read(destination.join(BUNDLE_MANIFEST)).ok().as_deref()
                == Some(bundle_bytes.as_slice())
                && existing == expected_files
                && verify_web_bundle(&destination).is_ok()
            {
                return Ok(receipt(true));
            }
            if !existing.is_empty() && !existing.contains(BUNDLE_MANIFEST) {
                return Err(invalid(
                    "web bundle destination holds files that are not a previous web bundle",
                ));
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }

    for stale in [&staging, &retired] {
        if fs::symlink_metadata(stale).is_ok() {
            fs::remove_dir_all(stale)?;
        }
    }
    fs::create_dir_all(staging.join(PAYLOAD_DIRECTORY))?;
    for file in planned.values() {
        let target = staging.join(&file.path);
        match &file.source {
            Source::Copy(source) => {
                fs::copy(source, &target)?;
            }
            Source::Bytes(bytes) => fs::write(&target, bytes)?,
        }
        // Re-hash the copy: a payload replaced after preflight fails here
        // instead of publishing a bundle that disagrees with its manifest.
        if hash_file(&target).map(|(hash, _)| hash) != Some(file.content_hash.clone()) {
            let _ = fs::remove_dir_all(&staging);
            return Err(incomplete(format!(
                "payload changed while exporting: {}",
                file.path
            )));
        }
    }
    // Written last: a bundle without its manifest never claims completeness.
    fs::write(staging.join(BUNDLE_MANIFEST), &bundle_bytes)?;
    if let Err(error) = verify_web_bundle(&staging) {
        let _ = fs::remove_dir_all(&staging);
        return Err(error);
    }
    if destination.exists() {
        fs::rename(&destination, &retired)?;
    } else if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::rename(&staging, &destination)?;
    if retired.exists() {
        fs::remove_dir_all(&retired)?;
    }
    Ok(receipt(false))
}

fn preflight(
    root: &Path,
    manifest: &SceneProjectManifest,
    manifest_path: &Path,
    scene: &AssembledScene,
    destination: &Path,
    companions: &[&Path],
) -> Result<(), ExportError> {
    let mut protected = vec![manifest_path.canonicalize()?, root.join(STATE_DIRECTORY)];
    for path in manifest
        .inputs
        .iter()
        .map(|input| &input.path)
        .chain(manifest.artifacts.iter().map(|artifact| &artifact.path))
        .chain(scene.resources.iter().map(|resource| &resource.path))
    {
        protected.push(path.resolve(root));
        if let Ok(actual) = path.resolve(root).canonicalize() {
            protected.push(actual);
        }
    }
    for export in &manifest.exports {
        let path = export.path.resolve(root);
        if path != destination {
            protected.push(physical_export_path(&path)?);
            protected.push(path);
        }
    }
    for output in std::iter::once(destination).chain(companions.iter().copied()) {
        if protected.iter().any(|source| aliases(output, source)) {
            return Err(invalid(
                "web bundle export overlaps protected project source, metadata or another export",
            ));
        }
        let relative = output
            .strip_prefix(root)
            .map_err(|_| invalid("web bundle destination escapes project root"))?;
        let mut current = root.to_path_buf();
        for component in relative.components() {
            current.push(component);
            match fs::symlink_metadata(&current) {
                Ok(metadata) if metadata.file_type().is_symlink() => {
                    return Err(invalid("web bundle export destination contains a symlink"))
                }
                Ok(_) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
    }
    Ok(())
}

/// Relative paths of every regular file under `directory`.
fn bundle_files(directory: &Path) -> Result<BTreeSet<String>, ExportError> {
    let mut files = BTreeSet::new();
    let mut stack = vec![directory.to_path_buf()];
    while let Some(current) = stack.pop() {
        for entry in fs::read_dir(&current)? {
            let entry = entry?;
            let path = entry.path();
            if entry.file_type()?.is_dir() {
                stack.push(path);
            } else {
                let relative = path
                    .strip_prefix(directory)
                    .map_err(|_| invalid("bundle file escapes its directory"))?;
                let relative = relative
                    .components()
                    .map(|component| component.as_os_str().to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join("/");
                files.insert(relative);
            }
        }
    }
    Ok(files)
}

fn checked_file(
    directory: &Path,
    path: &str,
    expected: &ContentHash,
    byte_length: u64,
) -> Result<PathBuf, ExportError> {
    let relative = ProjectPath::new(path)
        .map_err(|error| invalid(format!("bundle path {path} is not portable: {error}")))?;
    let mut current = directory.to_path_buf();
    for component in Path::new(relative.as_str()).components() {
        current.push(component);
        let metadata = fs::symlink_metadata(&current)
            .map_err(|error| incomplete(format!("bundle file {path} is missing: {error}")))?;
        if metadata.file_type().is_symlink() {
            return Err(invalid(format!("bundle file {path} is a symlink")));
        }
    }
    let (actual, length) =
        hash_file(&current).ok_or_else(|| incomplete(format!("cannot read bundle file {path}")))?;
    if actual != *expected || length != byte_length {
        return Err(incomplete(format!("bundle file hash mismatch: {path}")));
    }
    Ok(current)
}

/// Load a bundle using only its own directory: no project, provider or
/// network. Every listed file must be present and hash-correct, and every
/// scene resource must resolve to its bundled payload.
pub fn verify_web_bundle(directory: &Path) -> Result<VerifiedWebBundle, ExportError> {
    let manifest_bytes = fs::read(directory.join(BUNDLE_MANIFEST))
        .map_err(|error| incomplete(format!("bundle manifest is missing: {error}")))?;
    let manifest: WebBundleManifest = serde_json::from_slice(&manifest_bytes)
        .map_err(|error| invalid(format!("bundle manifest is malformed: {error}")))?;
    if manifest.schema_version != WEB_BUNDLE_SCHEMA_VERSION {
        return Err(unsupported(format!(
            "unsupported web bundle schema version {}",
            manifest.schema_version
        )));
    }
    let scene_path = checked_file(
        directory,
        &manifest.scene.path,
        &manifest.scene.content_hash,
        manifest.scene.byte_length,
    )?;
    let scene = AssembledScene::from_json(&fs::read_to_string(scene_path)?)
        .map_err(|error| invalid(format!("bundled scene is invalid: {error}")))?;
    let viewer_path = checked_file(
        directory,
        &manifest.viewer.path,
        &manifest.viewer.content_hash,
        manifest.viewer.byte_length,
    )?;
    let viewer: ViewerConfig = serde_json::from_slice(&fs::read(viewer_path)?)
        .map_err(|error| invalid(format!("viewer configuration is malformed: {error}")))?;
    if viewer.representation != manifest.representation || viewer.frame != scene.frame {
        return Err(invalid(
            "viewer configuration disagrees with the bundled scene",
        ));
    }
    if scene.resources.len() != manifest.resources.len() {
        return Err(invalid(
            "bundle resource table disagrees with the bundled scene",
        ));
    }
    for resource in &scene.resources {
        let entry = manifest.resources.get(&resource.id).ok_or_else(|| {
            invalid(format!(
                "scene resource {} is not in the bundle",
                resource.id
            ))
        })?;
        if entry.path != resource.path.as_str() || entry.content_hash != resource.content_hash {
            return Err(invalid(format!(
                "scene resource {} does not resolve to its bundled payload",
                resource.id
            )));
        }
        checked_file(
            directory,
            &entry.path,
            &entry.content_hash,
            entry.byte_length,
        )?;
    }
    for artifact in manifest.artifacts.values() {
        checked_file(
            directory,
            &artifact.path,
            &artifact.content_hash,
            artifact.byte_length,
        )?;
    }
    Ok(VerifiedWebBundle {
        manifest,
        scene,
        viewer,
    })
}

#[cfg(test)]
#[path = "web_bundle_tests.rs"]
mod tests;
