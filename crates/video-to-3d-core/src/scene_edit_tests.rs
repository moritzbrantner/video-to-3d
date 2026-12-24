use super::*;
use crate::scene_model::SceneProvenance;
use serde_json::{json, Value};

const HASH_A: &str = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const HASH_B: &str = "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const HASH_C: &str = "sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
const HASH_D: &str = "sha256:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";
const HASH_E: &str = "sha256:eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";
const HASH_F: &str = "sha256:ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
const HASH_R: &str = "sha256:1111111111111111111111111111111111111111111111111111111111111111";

fn identity() -> Value {
    json!({ "translation": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] })
}

/// An observed room with an observed table carrying a generated mug, and a
/// generated chair with a hull collider and attached audio.
fn scene() -> AssembledScene {
    AssembledScene::from_json(
        &json!({
            "schema_version": 1,
            "frame": { "unit": "arbitrary_monocular", "handedness": "right_handed", "up_axis": "positive_y" },
            "cameras": [{ "id": "cam-0", "source_frame": 0, "authority": "calibrated_seed", "transform": identity() }],
            "resources": [
                { "id": "room-mesh", "kind": "mesh", "path": "scene/room.glb", "content_hash": HASH_A,
                  "provenance": ["geometric_multi_view"], "source_frames": [0] },
                { "id": "table-mesh", "kind": "mesh", "path": "scene/table.glb", "content_hash": HASH_B,
                  "provenance": ["geometric_multi_view"], "source_frames": [0] },
                { "id": "table-albedo", "kind": "texture", "path": "scene/table.png", "content_hash": HASH_C,
                  "provenance": ["geometric_multi_view"], "source_frames": [0] },
                { "id": "mug-mesh", "kind": "mesh", "path": "objects/mug.glb", "content_hash": HASH_D,
                  "provenance": ["generative_completion"] },
                { "id": "chair-mesh", "kind": "mesh", "path": "objects/chair.glb", "content_hash": HASH_E,
                  "provenance": ["generative_completion"] },
                { "id": "creak", "kind": "audio_clip", "path": "audio/creak.ogg", "content_hash": HASH_F,
                  "provenance": ["authored"] }
            ],
            "materials": [
                { "id": "table-material", "base_color": [1.0, 1.0, 1.0, 1.0], "base_color_texture": "table-albedo",
                  "metallic": 0.0, "roughness": 0.7, "provenance": "estimated" }
            ],
            "assets": [
                { "id": "environment", "role": "environment", "transform": identity(),
                  "visual": { "mesh": { "mesh": "room-mesh" } }, "collision": { "mesh": { "mesh": "room-mesh" } } },
                { "id": "table", "role": "editable_object", "transform": identity(),
                  "visual": { "mesh": { "mesh": "table-mesh", "material": "table-material" } },
                  "labels": [{ "name": "table" }] },
                { "id": "mug", "role": "editable_object", "parent": "table", "transform": identity(),
                  "visual": { "mesh": { "mesh": "mug-mesh" } },
                  "collision": { "box": { "half_extents": [0.05, 0.05, 0.05] } }, "collision_provenance": "generative_completion" },
                { "id": "chair", "role": "editable_object", "transform": identity(),
                  "visual": { "mesh": { "mesh": "chair-mesh" } },
                  "collision": { "convex_hull": { "mesh": "chair-mesh" } },
                  "labels": [{ "name": "chair", "confidence": 0.8 }] }
            ],
            "audio": [
                { "id": "chair-creak", "clip": "creak", "ambient": false, "attached_to": "chair", "provenance": "authored" }
            ]
        })
        .to_string(),
    )
    .unwrap()
}

fn remove(asset: &str) -> SceneEdit {
    SceneEdit::Remove {
        asset: asset.into(),
    }
}

fn replace(asset: &str, provenance: SceneProvenance) -> SceneEdit {
    SceneEdit::Replace {
        asset: asset.into(),
        mesh: ProjectPath::new("media/armchair.glb").unwrap(),
        content_hash: Some(ContentHash::new(HASH_R).unwrap()),
        provenance,
        label: Some("armchair".into()),
    }
}

fn copy(
    number: usize,
    asset: &str,
    _: &ProjectPath,
    _: &ContentHash,
) -> Result<ProjectPath, String> {
    Ok(ProjectPath::new(format!("edits/{asset}-{number}.glb")).unwrap())
}

fn ids<T>(items: &[T], id: impl Fn(&T) -> &str) -> Vec<String> {
    items.iter().map(|item| id(item).to_owned()).collect()
}

#[test]
fn removing_an_object_takes_its_descendants_and_unused_content() {
    let source = scene();
    let edited = apply_edits(&source, &[remove("table")], &mut copy).unwrap();
    assert_eq!(ids(&edited.assets, |a| &a.id), ["chair", "environment"]);
    // The table's mesh, material and texture and the mug mesh are gone; the
    // rest of the scene is untouched.
    assert_eq!(
        ids(&edited.resources, |r| &r.id),
        ["chair-mesh", "creak", "room-mesh"]
    );
    assert!(edited.materials.is_empty());
    assert_eq!(edited.cameras, source.cameras);
    assert_eq!(
        edited.edits,
        [AppliedSceneEdit {
            edit: 1,
            action: SceneEditAction::Remove,
            asset: "table".into(),
            removed_assets: vec!["mug".into(), "table".into()],
            resource: None,
            replaced_provenance: vec![
                SceneProvenance::GeometricMultiView,
                SceneProvenance::Estimated
            ],
        }]
    );
    // The upstream scene is not modified.
    assert_eq!(source, scene());
}

#[test]
fn replacing_an_object_keeps_identity_and_marks_the_new_geometry() {
    let edited = apply_edits(
        &scene(),
        &[replace("chair", SceneProvenance::Authored)],
        &mut copy,
    )
    .unwrap();
    let chair = edited.assets.iter().find(|a| a.id == "chair").unwrap();
    assert_eq!(chair.transform, scene().assets[1].transform);
    assert_eq!(
        chair.visual.as_ref().unwrap().mesh.as_ref().unwrap().mesh,
        "chair-edit-1"
    );
    assert_eq!(
        chair.collision,
        Some(CollisionShape::ConvexHull {
            mesh: "chair-edit-1".into()
        })
    );
    assert_eq!(chair.labels[0].name, "armchair");
    let resource = edited
        .resources
        .iter()
        .find(|r| r.id == "chair-edit-1")
        .unwrap();
    assert_eq!(resource.path.as_str(), "edits/chair-1.glb");
    assert_eq!(resource.provenance, [SceneProvenance::Authored]);
    assert!(resource.source_frames.is_empty());
    assert!(edited.resources.iter().all(|r| r.id != "chair-mesh"));
    // Attached audio follows the object.
    assert_eq!(edited.audio.len(), 1);
    let provenance = edited.asset_provenance("chair").unwrap();
    assert!(provenance.visual.contains(&SceneProvenance::Authored));
    assert_eq!(
        edited.edits[0].replaced_provenance,
        [SceneProvenance::GenerativeCompletion]
    );
    // The edited scene round-trips through the validated document.
    let document = edited.to_canonical_json().unwrap();
    assert_eq!(AssembledScene::from_json(&document).unwrap(), edited);
}

#[test]
fn edits_compose_and_replay_deterministically() {
    let edits = [
        replace("chair", SceneProvenance::GenerativeCompletion),
        remove("mug"),
        replace("chair", SceneProvenance::Authored),
        remove("chair"),
    ];
    let first = apply_edits(&scene(), &edits, &mut copy).unwrap();
    let again = apply_edits(&scene(), &edits, &mut copy).unwrap();
    assert_eq!(
        first.to_canonical_json().unwrap(),
        again.to_canonical_json().unwrap()
    );
    assert_eq!(ids(&first.assets, |a| &a.id), ["environment", "table"]);
    assert_eq!(first.edits.len(), 4);
    // Undo is the shorter declaration: replaying the prefix reproduces the
    // earlier scene exactly.
    let undone = apply_edits(&scene(), &edits[..2], &mut copy).unwrap();
    let earlier = apply_edits(&scene(), &edits[..2], &mut copy).unwrap();
    assert_eq!(undone, earlier);
    assert!(undone.assets.iter().any(|a| a.id == "chair"));
    assert!(apply_edits(&scene(), &[], &mut copy).unwrap() == scene());
}

#[test]
fn edits_that_do_not_fit_the_scene_fail_closed() {
    let error = |edits: &[SceneEdit]| apply_edits(&scene(), edits, &mut copy).unwrap_err();
    assert!(error(&[remove("sofa")]).contains("no asset `sofa`"));
    assert!(error(&[remove("environment")]).contains("not an editable object"));
    assert!(
        error(&[remove("table"), remove("mug")]).contains("edit 2: the scene has no asset `mug`")
    );
    assert!(
        error(&[replace("chair", SceneProvenance::GeometricMultiView)])
            .contains("no camera evidence")
    );
    let unpinned = SceneEdit::Replace {
        asset: "chair".into(),
        mesh: ProjectPath::new("media/armchair.glb").unwrap(),
        content_hash: None,
        provenance: SceneProvenance::Authored,
        label: None,
    };
    assert!(error(&[unpinned]).contains("content_hash"));
    let mut refuse =
        |_: usize, _: &str, _: &ProjectPath, _: &ContentHash| -> Result<ProjectPath, String> {
            Err("hash mismatch".into())
        };
    assert!(apply_edits(
        &scene(),
        &[replace("chair", SceneProvenance::Authored)],
        &mut refuse
    )
    .unwrap_err()
    .contains("edit 1: hash mismatch"));
}

#[test]
fn edits_documents_are_versioned() {
    let document = json!({ "schema_version": 1, "edits": [
        { "action": "remove", "asset": "mug" },
        { "action": "replace", "asset": "chair", "mesh": "media/armchair.glb", "provenance": "authored" }
    ]});
    let parsed = SceneEditsDocument::from_json(&document.to_string()).unwrap();
    assert_eq!(parsed.edits.len(), 2);
    assert!(SceneEditsDocument::from_json(
        &json!({ "schema_version": 2, "edits": [{ "action": "remove", "asset": "mug" }] })
            .to_string()
    )
    .is_err());
    assert!(SceneEditsDocument::from_json(
        &json!({ "schema_version": 1, "edits": [] }).to_string()
    )
    .is_err());
    assert!(SceneEditsDocument::from_json(
        &json!({ "schema_version": 1, "edits": [{ "action": "remove", "asset": "mug", "extra": 1 }] }).to_string()
    )
    .is_err());
}

#[test]
fn malformed_edit_records_are_rejected() {
    let edited = apply_edits(&scene(), &[remove("mug")], &mut copy).unwrap();
    let mut value: Value = serde_json::from_str(&edited.to_canonical_json().unwrap()).unwrap();
    value["edits"][0]["removed_assets"] = json!(["chair"]);
    assert!(AssembledScene::from_json(&value.to_string()).is_err());
}
