//! Semantic scene editing (#90) through the real CLI and project runner:
//! remove an object (with what it carries) and replace another, resume
//! without rerunning reconstruction or assembly, export the edited scene,
//! undo deterministically from persisted state, and refuse edits that do not
//! fit the recorded scene.
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use video_to_3d_core::scene_model::{AssembledScene, SceneProvenance};
use video_to_3d_core::scene_project::{ContentHash, ProjectPath};
use video_to_3d_core::scene_runner::{
    AttemptOutcome, CancellationToken, OperationExecutor, OperationRequest, ProducedArtifact,
    RunOptions,
};
use video_to_3d_core::scene_store::{ProjectStore, Reproducibility};

/// One-triangle GLB with a single mesh node, `size` units wide.
fn triangle_glb(size: f32) -> Vec<u8> {
    let bin: Vec<u8> = [0.0, 0.0, 0.0, size, 0.0, 0.0, 0.0, size, 0.0f32]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let mut document = json!({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}], "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": bin.len()}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                       "min": [0.0, 0.0, 0.0], "max": [size, size, 0.0]}]
    })
    .to_string()
    .into_bytes();
    while !document.len().is_multiple_of(4) {
        document.push(b' ');
    }
    let total = 12 + 8 + document.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total as u32).to_le_bytes());
    glb.extend_from_slice(&(document.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"JSON");
    glb.extend_from_slice(&document);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"BIN\0");
    glb.extend_from_slice(&bin);
    glb
}

fn identity() -> Value {
    json!({"translation": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]})
}

/// Records upstream stages without claiming reconstruction: ingest and sparse
/// write their identity, assembly writes a room with an observed table that
/// carries a generated mug and a generated chair.
struct Upstream(PathBuf, Value);
impl OperationExecutor for Upstream {
    fn execute(&self, request: &OperationRequest, _: &CancellationToken) -> AttemptOutcome {
        let bytes = if request.operation.id == "assemble" {
            self.1.to_string().into_bytes()
        } else {
            request.identity.as_str().as_bytes().to_vec()
        };
        let path = ProjectPath::new(format!("artifacts/{}.json", request.operation.id)).unwrap();
        fs::create_dir_all(self.0.join("artifacts")).unwrap();
        fs::write(path.resolve(&self.0), &bytes).unwrap();
        AttemptOutcome::Succeeded(ProducedArtifact::new(
            path,
            ContentHash::of_bytes(&bytes),
            Reproducibility::Deterministic,
        ))
    }
}

fn project() -> PathBuf {
    let root = std::env::temp_dir().join(format!("video-to-3d-scene-edit-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(root.join("resources")).unwrap();
    fs::create_dir_all(root.join("media")).unwrap();
    let mut resources = Vec::new();
    for (id, size, provenance) in [
        ("room", 4.0, "geometric_multi_view"),
        ("table", 1.0, "geometric_multi_view"),
        ("mug", 0.1, "generative_completion"),
        ("chair", 0.5, "generative_completion"),
    ] {
        let bytes = triangle_glb(size);
        let path = format!("resources/{id}.glb");
        fs::write(root.join(&path), &bytes).unwrap();
        let mut resource = json!({"id": format!("{id}-mesh"), "kind": "mesh", "path": path,
            "content_hash": ContentHash::of_bytes(&bytes).as_str(), "provenance": [provenance]});
        if provenance == "geometric_multi_view" {
            resource["source_frames"] = json!([0]);
        }
        resources.push(resource);
    }
    let object = |id: &str, parent: Option<&str>| {
        let mut asset = json!({"id": id, "role": "editable_object", "transform": identity(),
            "visual": {"mesh": {"mesh": format!("{id}-mesh")}}, "labels": [{"name": id}]});
        if let Some(parent) = parent {
            asset["parent"] = json!(parent);
        }
        asset
    };
    let scene = json!({
        "schema_version": 1,
        "frame": {"unit": "arbitrary_monocular", "handedness": "right_handed", "up_axis": "positive_y"},
        "cameras": [{"id": "cam-0", "source_frame": 0, "authority": "calibrated_seed", "transform": identity()}],
        "resources": resources,
        "assets": [
            {"id": "environment", "role": "environment", "transform": identity(),
             "visual": {"mesh": {"mesh": "room-mesh"}}},
            object("table", None), object("mug", Some("table")), object("chair", None)
        ]
    });
    let source: &[u8] = b"synthetic scene-edit source";
    fs::write(root.join("media/source.txt"), source).unwrap();
    fs::write(root.join("project.json"), json!({
        "schema_version": 1, "project_id": "scene-edit", "quality_mode": "preview",
        "inputs": [{"id": "clip", "path": "media/source.txt",
                    "content_hash": ContentHash::of_bytes(source).as_str(), "byte_length": source.len()}],
        "provider_policy": {"execution": "local_only"},
        "operations": [
            {"id": "ingest", "kind": "ingest_video", "inputs": [{"media": "clip"}]},
            {"id": "sparse", "kind": "sparse_reconstruction", "inputs": [{"operation": "ingest"}]},
            {"id": "assemble", "kind": "scene_assembly", "inputs": [{"operation": "sparse"}]}
        ],
        "requested_outputs": ["assembled_scene"],
        "exports": [{"id": "blender", "format": "glb", "path": "exports/scene.glb", "includes": ["assembled_scene"]}]
    }).to_string()).unwrap();
    let (store, mut manifest) = ProjectStore::open(&root.join("project.json")).unwrap();
    let result = store
        .build(
            &mut manifest,
            &Upstream(root.clone(), scene),
            RunOptions::default(),
            &CancellationToken::new(),
        )
        .unwrap();
    assert!(result.run.is_complete());
    root
}

fn cli(root: &Path, args: &[&str]) -> (Value, i32) {
    let output = Command::new(env!("CARGO_BIN_EXE_video-to-3d"))
        .arg(args[0])
        .arg(root.join("project.json"))
        .args(&args[1..])
        .output()
        .unwrap();
    (
        serde_json::from_slice(&output.stdout).unwrap(),
        output.status.code().unwrap(),
    )
}

fn states(build: &Value) -> Vec<(String, String)> {
    build["operations"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(id, value)| (id.clone(), value["state"].as_str().unwrap().to_owned()))
        .collect()
}

fn artifact(root: &Path, operation: &str) -> (ContentHash, AssembledScene) {
    let (_, manifest) = ProjectStore::open(&root.join("project.json")).unwrap();
    let record = manifest
        .artifacts
        .iter()
        .find(|a| a.produced_by == operation)
        .unwrap();
    let scene =
        AssembledScene::from_json(&fs::read_to_string(record.path.resolve(root)).unwrap()).unwrap();
    (record.content_hash.clone(), scene)
}

fn asset_ids(scene: &AssembledScene) -> Vec<&str> {
    scene.assets.iter().map(|asset| asset.id.as_str()).collect()
}

/// Ids of the nodes in an exported GLB.
fn exported_ids(root: &Path) -> Vec<String> {
    let glb = fs::read(root.join("exports/scene.glb")).unwrap();
    let length = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let document: Value = serde_json::from_slice(&glb[20..20 + length]).unwrap();
    let mut ids: Vec<String> = document["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|node| node["extras"]["video_to_3d_id"].as_str().map(str::to_owned))
        .collect();
    ids.sort();
    ids
}

#[test]
fn edits_remove_and_replace_objects_without_rerunning_reconstruction() {
    let root = project();
    let (build, exit) = cli(&root, &["build"]);
    assert_eq!(exit, 0, "{build}");
    let (upstream_hash, upstream) = artifact(&root, "assemble");
    let (exported, exit) = cli(&root, &["export", "--target", "glb"]);
    assert_eq!(exit, 0, "{exported}");
    assert_eq!(
        exported_ids(&root),
        ["chair", "environment", "mug", "table"]
    );

    // An edit that does not fit the recorded scene is refused and leaves the
    // project as it was.
    let manifest_before = fs::read_to_string(root.join("project.json")).unwrap();
    let edits = root.join("edits.json");
    fs::write(
        &edits,
        json!({"schema_version": 1, "edits": [{"action": "remove", "asset": "sofa"}]}).to_string(),
    )
    .unwrap();
    let (refused, exit) = cli(&root, &["edit", edits.to_str().unwrap()]);
    assert_eq!(exit, 2, "{refused}");
    assert!(
        refused["error"]
            .as_str()
            .unwrap()
            .contains("no asset `sofa`"),
        "{refused}"
    );
    assert_eq!(
        fs::read_to_string(root.join("project.json")).unwrap(),
        manifest_before
    );

    // Replace the chair with an authored armchair and clear the table away.
    let armchair = triangle_glb(0.75);
    fs::write(root.join("media/armchair.glb"), &armchair).unwrap();
    fs::write(
        &edits,
        json!({"schema_version": 1, "edits": [
            {"action": "replace", "asset": "chair", "mesh": "media/armchair.glb",
             "provenance": "authored", "label": "armchair"},
            {"action": "remove", "asset": "table"}
        ]})
        .to_string(),
    )
    .unwrap();
    let (edited, exit) = cli(&root, &["edit", edits.to_str().unwrap()]);
    assert_eq!(exit, 0, "{edited}");
    assert_eq!(edited["edit_operation"], "assemble-edit");
    assert_eq!(edited["declared_edits"], 2);
    assert_eq!(edited["invalidated_operations"], json!(["assemble-edit"]));

    // Resume: reconstruction and assembly are reused; only the edit runs.
    let (resumed, exit) = cli(&root, &["build"]);
    assert_eq!(exit, 0, "{resumed}");
    assert_eq!(
        states(&resumed),
        [
            ("assemble".into(), "reused".into()),
            ("assemble-edit".into(), "succeeded".into()),
            ("ingest".into(), "reused".into()),
            ("sparse".into(), "reused".into()),
        ]
    );
    let observations = &resumed["operations"]["assemble-edit"]["observations"];
    assert_eq!(observations["edits"], "2", "{resumed}");
    assert_eq!(observations["removed_assets"], "mug,table", "{resumed}");

    // Source observations and the upstream scene are untouched.
    assert_eq!(
        artifact(&root, "assemble"),
        (upstream_hash.clone(), upstream.clone())
    );
    assert_eq!(fs::read(root.join("media/armchair.glb")).unwrap(), armchair);
    let (edited_hash, scene) = artifact(&root, "assemble-edit");
    assert_eq!(asset_ids(&scene), ["chair", "environment"]);
    let replacement = scene
        .resources
        .iter()
        .find(|resource| resource.id == "chair-edit-1")
        .unwrap();
    assert_eq!(replacement.provenance, [SceneProvenance::Authored]);
    assert_eq!(replacement.content_hash, ContentHash::of_bytes(&armchair));
    assert_eq!(scene.edits.len(), 2);
    assert_eq!(
        scene.edits[0].replaced_provenance,
        [SceneProvenance::GenerativeCompletion]
    );
    assert_eq!(scene.edits[1].removed_assets, ["mug", "table"]);
    assert_eq!(
        scene.edits[1].replaced_provenance,
        [SceneProvenance::GeometricMultiView]
    );

    // Inspection and export follow the edited scene.
    let (inspected, _) = cli(&root, &["inspect"]);
    assert_eq!(
        inspected["assembled_scene"]["edits"]
            .as_array()
            .unwrap()
            .len(),
        2,
        "{inspected}"
    );
    let (exported, exit) = cli(&root, &["export", "--target", "glb"]);
    assert_eq!(exit, 0, "{exported}");
    assert_eq!(exported_ids(&root), ["chair", "environment"]);

    // Reopen: nothing recomputes.
    let (reopened, _) = cli(&root, &["build"]);
    assert!(
        states(&reopened).iter().all(|(_, state)| state == "reused"),
        "{reopened}"
    );

    // Undo the removal: the table and mug come back, the replacement stays.
    let (undone, exit) = cli(&root, &["edit", "--undo"]);
    assert_eq!(exit, 0, "{undone}");
    assert_eq!(
        undone["undone"],
        json!({"action": "remove", "asset": "table"})
    );
    assert_eq!(undone["invalidated_operations"], json!(["assemble-edit"]));
    cli(&root, &["build"]);
    let (_, scene) = artifact(&root, "assemble-edit");
    assert_eq!(asset_ids(&scene), ["chair", "environment", "mug", "table"]);
    assert_eq!(scene.edits.len(), 1);

    // Undoing everything reproduces the upstream scene.
    cli(&root, &["edit", "--undo"]);
    cli(&root, &["build"]);
    let (_, scene) = artifact(&root, "assemble-edit");
    assert_eq!(scene, upstream);

    // Redeclaring the same edits reproduces the same bytes.
    let (_, exit) = cli(&root, &["edit", edits.to_str().unwrap()]);
    assert_eq!(exit, 0);
    let (rebuilt, _) = cli(&root, &["build"]);
    assert_eq!(rebuilt["operations"]["assemble"]["state"], "reused");
    assert_eq!(artifact(&root, "assemble-edit").0, edited_hash);
    let _ = fs::remove_dir_all(&root);
}
