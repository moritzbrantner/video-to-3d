use super::*;
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};

const MESH: &[u8] = b"glTF environment mesh payload";
const CHAIR: &[u8] = b"glTF chair mesh payload";
const SPLAT: &[u8] = b"ply splat payload";
const AUDIO: &[u8] = b"OggS ambient payload";

struct Fixture {
    root: PathBuf,
    audio: std::cell::Cell<AudioExport>,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn temp_dir(name: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let root = std::env::temp_dir().join(format!(
        "video-to-3d-web-bundle-{name}-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::SeqCst)
    ));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    root
}

fn identity() -> Value {
    json!({ "translation": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1] })
}

fn resource(id: &str, kind: &str, path: &str, bytes: &[u8], provenance: &str) -> Value {
    let mut value = json!({
        "id": id, "kind": kind, "path": path,
        "content_hash": ContentHash::of_bytes(bytes).as_str(),
        "provenance": [provenance],
    });
    if provenance == "geometric_multi_view" {
        value["source_frames"] = json!([0]);
        value["confidence"] = json!(0.875);
    }
    value
}

/// Scene with an environment (mesh and/or splat), an editable chair mesh and
/// ambient audio.
fn scene(mesh: bool, splat: bool) -> Value {
    let mut resources = vec![resource(
        "audio",
        "audio_clip",
        "audio/room.ogg",
        AUDIO,
        "authored",
    )];
    let mut environment = json!({});
    if mesh {
        resources.push(resource(
            "env-mesh",
            "mesh",
            "meshes/env.glb",
            MESH,
            "geometric_multi_view",
        ));
        resources.push(resource(
            "chair-mesh",
            "mesh",
            "objects/chair.glb",
            CHAIR,
            "generative_completion",
        ));
        environment["mesh"] = json!({ "mesh": "env-mesh" });
    }
    if splat {
        resources.push(resource(
            "env-splat",
            "splat_field",
            "splats/room.ply",
            SPLAT,
            "geometric_multi_view",
        ));
        environment["splat"] = json!("env-splat");
    }
    let mut assets = vec![json!({
        "id": "room", "role": "environment", "transform": identity(), "visual": environment
    })];
    if mesh {
        assets.push(json!({
            "id": "chair", "role": "editable_object", "parent": "room",
            "transform": { "translation": [0.25, 0, -1.5], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1] },
            "visual": { "mesh": { "mesh": "chair-mesh" } },
            "collision": { "convex_hull": { "mesh": "chair-mesh" } },
            "labels": [{ "name": "chair", "confidence": 0.9 }]
        }));
    }
    json!({
        "schema_version": 1,
        "frame": { "unit": "meters", "handedness": "right_handed", "up_axis": "positive_y" },
        "cameras": [{ "id": "cam-0", "source_frame": 0, "authority": "registered_geometry", "transform": identity() }],
        "resources": resources,
        "assets": assets,
        "audio": [{ "id": "ambience", "clip": "audio", "ambient": true, "provenance": "authored" }]
    })
}

impl Fixture {
    fn new(name: &str, mesh: bool, splat: bool) -> Self {
        let root = temp_dir(name);
        let write = |path: &str, bytes: &[u8]| {
            let file = root.join(path);
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(file, bytes).unwrap();
        };
        write("media/clip.webm", b"clip");
        write("audio/room.ogg", AUDIO);
        if mesh {
            write("meshes/env.glb", MESH);
            write("objects/chair.glb", CHAIR);
        }
        if splat {
            write("splats/room.ply", SPLAT);
        }
        write(
            "artifacts/scene.json",
            scene(mesh, splat).to_string().as_bytes(),
        );
        write("artifacts/inventory.json", br#"{"objects":["chair"]}"#);
        let manifest = json!({
            "schema_version": 1,
            "project_id": "bundle",
            "quality_mode": "preview",
            "inputs": [{ "id": "clip", "path": "media/clip.webm",
                "content_hash": ContentHash::of_bytes(b"clip").as_str(), "byte_length": 4 }],
            "provider_policy": { "execution": "local_only" },
            "operations": [
                { "id": "ingest", "kind": "ingest_video", "inputs": [{ "media": "clip" }] },
                { "id": "sparse", "kind": "sparse_reconstruction", "inputs": [{ "operation": "ingest" }] },
                { "id": "assemble", "kind": "scene_assembly", "inputs": [{ "operation": "sparse" }] }
            ],
            "requested_outputs": ["assembled_scene"],
            "exports": [
                { "id": "web", "format": "web_bundle", "path": "exports/web", "includes": ["assembled_scene"] }
            ]
        });
        write("project.json", manifest.to_string().as_bytes());
        Self {
            root,
            audio: std::cell::Cell::new(AudioExport::Include),
        }
    }

    fn manifest_path(&self) -> PathBuf {
        self.root.join("project.json")
    }

    fn record(&self, id: &str, kind: ArtifactKind, path: &str) -> ArtifactRecord {
        ArtifactRecord {
            id: id.into(),
            kind,
            produced_by: "assemble".into(),
            operation_identity: ContentHash::of_bytes(id.as_bytes()),
            path: ProjectPath::new(path).unwrap(),
            content_hash: ContentHash::of_bytes(&fs::read(self.root.join(path)).unwrap()),
            provider: None,
        }
    }

    fn export_with(
        &self,
        edit: impl FnOnce(&mut SceneProjectManifest),
    ) -> Result<WebBundleReceipt, ExportError> {
        let (store, mut manifest) = ProjectStore::open(&self.manifest_path()).unwrap();
        let scene = self.record(
            "assemble",
            ArtifactKind::AssembledScene,
            "artifacts/scene.json",
        );
        manifest.artifacts.push(scene.clone());
        edit(&mut manifest);
        export_project_web_bundle(
            &store,
            &manifest,
            &self.manifest_path(),
            &scene,
            self.audio.get(),
        )
    }

    fn export(&self) -> Result<WebBundleReceipt, ExportError> {
        self.export_with(|_| {})
    }

    fn bundle(&self) -> PathBuf {
        self.root.join("exports/web")
    }
}

fn snapshot(root: &Path) -> BTreeMap<String, (Vec<u8>, std::time::SystemTime)> {
    bundle_files(root)
        .unwrap()
        .into_iter()
        .map(|path| {
            let file = root.join(&path);
            let modified = fs::metadata(&file).unwrap().modified().unwrap();
            (path, (fs::read(file).unwrap(), modified))
        })
        .collect()
}

#[test]
fn mesh_only_splat_only_and_hybrid_scenes_bundle_with_matching_viewer_defaults() {
    for (name, mesh, splat, representation) in [
        ("mesh", true, false, Representation::Mesh),
        ("splat", false, true, Representation::Splat),
        ("hybrid", true, true, Representation::Hybrid),
    ] {
        let fixture = Fixture::new(name, mesh, splat);
        let receipt = fixture.export().unwrap();
        assert_eq!(receipt.representation, representation, "{name}");
        assert!(!receipt.unchanged);
        let verified = verify_web_bundle(&fixture.bundle()).unwrap();
        assert_eq!(verified.manifest.representation, representation);
        let room = &verified.viewer.assets["room"];
        match representation {
            Representation::Mesh => assert_eq!(room.available, [DisplayMode::Mesh]),
            Representation::Splat => assert_eq!(room.display, DisplayMode::Splat),
            Representation::Hybrid => {
                assert_eq!(room.available, [DisplayMode::Mesh, DisplayMode::Splat]);
                // Decision 1.7: splat surroundings, editable object meshes.
                assert_eq!(room.display, DisplayMode::Splat);
                assert_eq!(verified.viewer.assets["chair"].display, DisplayMode::Mesh);
            }
        }
        assert_eq!(verified.viewer.initial_camera.as_deref(), Some("cam-0"));
        for (id, entry) in &verified.manifest.resources {
            assert!(
                entry.path.starts_with("payloads/sha256-"),
                "{id}: {}",
                entry.path
            );
        }
    }
}

#[test]
fn bundle_loads_from_a_clean_copy_without_the_project() {
    let fixture = Fixture::new("clean", true, true);
    fixture.export().unwrap();
    let elsewhere = temp_dir("clean-copy");
    for path in bundle_files(&fixture.bundle()).unwrap() {
        let target = elsewhere.join(&path);
        fs::create_dir_all(target.parent().unwrap()).unwrap();
        fs::copy(fixture.bundle().join(&path), target).unwrap();
    }
    drop(fixture);
    let verified = verify_web_bundle(&elsewhere).unwrap();
    for resource in &verified.scene.resources {
        let bytes = fs::read(elsewhere.join(resource.path.as_str())).unwrap();
        assert_eq!(ContentHash::of_bytes(&bytes), resource.content_hash);
    }
    let _ = fs::remove_dir_all(&elsewhere);
}

#[test]
fn provenance_and_coordinate_metadata_survive_export() {
    let fixture = Fixture::new("provenance", true, true);
    fixture.export().unwrap();
    let verified = verify_web_bundle(&fixture.bundle()).unwrap();
    let source = AssembledScene::from_json(
        &fs::read_to_string(fixture.root.join("artifacts/scene.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(verified.scene.frame, source.frame);
    assert_eq!(verified.viewer.frame, source.frame);
    assert_eq!(verified.scene.cameras, source.cameras);
    assert_eq!(verified.scene.assets, source.assets);
    assert_eq!(verified.scene.audio, source.audio);
    for (bundled, original) in verified.scene.resources.iter().zip(&source.resources) {
        assert_eq!(bundled.provenance, original.provenance);
        assert_eq!(bundled.source_frames, original.source_frames);
        assert_eq!(bundled.confidence, original.confidence);
        assert_eq!(bundled.content_hash, original.content_hash);
        assert_eq!(
            verified.manifest.resources[&bundled.id].source_path,
            original.path
        );
    }
    let chair = verified.scene.asset_provenance("chair").unwrap();
    assert!(chair.contains_generative());
    let record = &verified.manifest.scene.record;
    assert_eq!(record.produced_by, "assemble");
    assert_eq!(record.path.as_str(), "artifacts/scene.json");
}

#[test]
fn declared_sidecar_artifacts_are_bundled_with_their_records() {
    let fixture = Fixture::new("sidecar", true, false);
    fixture
        .export_with(|manifest| {
            let inventory = fixture.record(
                "inventory",
                ArtifactKind::SemanticInventory,
                "artifacts/inventory.json",
            );
            manifest.artifacts.push(inventory);
            manifest.exports[0]
                .includes
                .push(ArtifactKind::SemanticInventory);
        })
        .unwrap();
    let verified = verify_web_bundle(&fixture.bundle()).unwrap();
    let inventory = &verified.manifest.artifacts["inventory"];
    assert_eq!(inventory.record.kind, ArtifactKind::SemanticInventory);
    assert_eq!(
        fs::read(fixture.bundle().join(&inventory.path)).unwrap(),
        fs::read(fixture.root.join("artifacts/inventory.json")).unwrap()
    );

    let missing = Fixture::new("sidecar-missing", true, false);
    let error = missing
        .export_with(|manifest| {
            manifest.exports[0]
                .includes
                .push(ArtifactKind::SemanticInventory)
        })
        .unwrap_err();
    assert!(matches!(error, ExportError::Incomplete(_)), "{error}");
    assert!(!missing.bundle().exists());
}

#[test]
fn reexport_of_unchanged_state_is_idempotent_and_changes_replace_the_bundle() {
    let fixture = Fixture::new("idempotent", true, true);
    let first = fixture.export().unwrap();
    let before = snapshot(&fixture.bundle());
    let second = fixture.export().unwrap();
    assert!(second.unchanged);
    assert_eq!(second.manifest, first.manifest);
    assert_eq!(
        snapshot(&fixture.bundle()),
        before,
        "bytes and mtimes untouched"
    );

    // A changed scene replaces the bundle whole; no stale payload survives.
    fs::write(fixture.root.join("splats/room.ply"), b"ply new splat").unwrap();
    let mut document = scene(true, true);
    for entry in document["resources"].as_array_mut().unwrap() {
        if entry["id"] == "env-splat" {
            entry["content_hash"] = json!(ContentHash::of_bytes(b"ply new splat").as_str());
        }
    }
    fs::write(
        fixture.root.join("artifacts/scene.json"),
        document.to_string(),
    )
    .unwrap();
    let third = fixture.export().unwrap();
    assert!(!third.unchanged);
    assert_ne!(third.manifest, first.manifest);
    let files = bundle_files(&fixture.bundle()).unwrap();
    assert_eq!(files.len(), third.file_count);
    assert!(!files
        .iter()
        .any(|path| path.contains(&ContentHash::of_bytes(SPLAT).as_str()[7..])));
    assert!(!fixture.root.join("exports/web.tmp").exists());
    assert!(!fixture.root.join("exports/web.old").exists());
}

#[test]
fn missing_or_corrupt_payloads_fail_before_any_output() {
    let fixture = Fixture::new("corrupt", true, true);
    fs::write(fixture.root.join("splats/room.ply"), b"tampered").unwrap();
    let error = fixture.export().unwrap_err();
    assert!(matches!(error, ExportError::Incomplete(_)), "{error}");
    assert!(error.to_string().contains("splats/room.ply"));
    assert!(!fixture.root.join("exports").exists());

    let fixture = Fixture::new("missing", true, false);
    fs::remove_file(fixture.root.join("objects/chair.glb")).unwrap();
    assert!(matches!(
        fixture.export().unwrap_err(),
        ExportError::Incomplete(_)
    ));
    assert!(!fixture.root.join("exports").exists());
}

#[test]
fn verification_rejects_tampered_or_incomplete_bundles() {
    let fixture = Fixture::new("tamper", true, true);
    fixture.export().unwrap();
    let verified = verify_web_bundle(&fixture.bundle()).unwrap();
    let payload = fixture
        .bundle()
        .join(&verified.manifest.resources["env-splat"].path);
    fs::write(&payload, b"tampered").unwrap();
    assert!(verify_web_bundle(&fixture.bundle()).is_err());
    fs::remove_file(&payload).unwrap();
    assert!(verify_web_bundle(&fixture.bundle()).is_err());
    // A damaged bundle is rebuilt instead of reported unchanged.
    assert!(!fixture.export().unwrap().unchanged);
    verify_web_bundle(&fixture.bundle()).unwrap();
}

#[test]
fn destinations_that_hold_foreign_files_or_project_sources_are_refused() {
    let fixture = Fixture::new("foreign", true, false);
    fs::create_dir_all(fixture.bundle()).unwrap();
    fs::write(fixture.bundle().join("notes.txt"), b"mine").unwrap();
    assert!(matches!(
        fixture.export().unwrap_err(),
        ExportError::Invalid(_)
    ));
    assert_eq!(
        fs::read(fixture.bundle().join("notes.txt")).unwrap(),
        b"mine"
    );

    let fixture = Fixture::new("overlap", true, false);
    let error = fixture
        .export_with(|manifest| {
            manifest.exports[0].path = ProjectPath::new("objects").unwrap();
        })
        .unwrap_err();
    assert!(matches!(error, ExportError::Invalid(_)), "{error}");
    assert_eq!(
        fs::read(fixture.root.join("objects/chair.glb")).unwrap(),
        CHAIR
    );
}

/// The committed hybrid bundle is the cross-language contract fixture: the
/// browser loader test (`scripts/scene-bundle.test.ts`) reads the same files.
/// Regenerate with `UPDATE_WEB_BUNDLE_FIXTURE=1` after an intended format change.
#[test]
fn committed_hybrid_bundle_fixture_matches_the_exporter() {
    let golden = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/web-bundle-hybrid");
    let fixture = Fixture::new("golden", true, true);
    fixture.export().unwrap();
    let files = bundle_files(&fixture.bundle()).unwrap();
    if std::env::var_os("UPDATE_WEB_BUNDLE_FIXTURE").is_some() {
        let _ = fs::remove_dir_all(&golden);
        for path in &files {
            let target = golden.join(path);
            fs::create_dir_all(target.parent().unwrap()).unwrap();
            fs::copy(fixture.bundle().join(path), target).unwrap();
        }
    }
    assert_eq!(bundle_files(&golden).unwrap(), files);
    for path in &files {
        assert_eq!(
            fs::read(golden.join(path)).unwrap(),
            fs::read(fixture.bundle().join(path)).unwrap(),
            "{path}"
        );
    }
    verify_web_bundle(&golden).unwrap();
}

#[test]
fn audio_can_be_omitted_from_the_bundle() {
    let fixture = Fixture::new("omit-audio", true, true);
    fixture.audio.set(AudioExport::Omit);
    let receipt = fixture.export().unwrap();
    assert_eq!(receipt.audio, AudioExport::Omit);
    let verified = verify_web_bundle(&fixture.bundle()).unwrap();
    assert!(verified.scene.audio.is_empty());
    assert!(!verified.manifest.resources.contains_key("audio"));
    let source = AssembledScene::from_json(
        &fs::read_to_string(fixture.root.join("artifacts/scene.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(verified.scene.assets, source.assets);
    assert_eq!(
        verified.scene.resources.len() + 1,
        source.resources.len(),
        "only the audio clip is dropped"
    );
    assert!(bundle_files(&fixture.bundle())
        .unwrap()
        .iter()
        .all(|path| !path.ends_with(".ogg")));

    // Including it again restores the clip in the same destination.
    fixture.audio.set(AudioExport::Include);
    fixture.export().unwrap();
    let verified = verify_web_bundle(&fixture.bundle()).unwrap();
    assert_eq!(verified.scene.audio, source.audio);
}
