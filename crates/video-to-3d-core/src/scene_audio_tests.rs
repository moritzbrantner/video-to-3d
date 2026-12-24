use super::*;
use crate::scene_model::GenerationReproducibility;
use serde_json::json;

const HASH_A: &str = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const HASH_B: &str = "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const HASH_C: &str = "sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
const HASH_M: &str = "sha256:1111111111111111111111111111111111111111111111111111111111111111";

fn identity() -> Value {
    json!({ "translation": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] })
}

fn object(id: &str, labels: Value) -> Value {
    json!({ "id": id, "role": "editable_object", "parent": "environment", "transform": identity(),
            "collision": { "box": { "half_extents": [0.2, 0.2, 0.2] } }, "collision_provenance": "estimated",
            "labels": labels })
}

fn scene_with(objects: Vec<Value>) -> AssembledScene {
    let mut assets = vec![
        json!({ "id": "environment", "role": "environment", "transform": identity(),
        "visual": { "mesh": { "mesh": "room-mesh" } },
        "labels": [{ "name": "Kitchen", "confidence": 0.7 }] }),
    ];
    assets.extend(objects);
    let document = json!({
        "schema_version": 1,
        "frame": { "unit": "meters", "handedness": "right_handed", "up_axis": "positive_y" },
        "resources": [
            { "id": "room-mesh", "kind": "mesh", "path": "scene/room.mesh", "content_hash": HASH_A,
              "provenance": ["generative_completion"] }
        ],
        "assets": assets
    });
    AssembledScene::from_json(&document.to_string()).expect("fixture scene")
}

fn scene() -> AssembledScene {
    scene_with(vec![
        object(
            "chair",
            json!([{ "name": "office_chair", "confidence": 0.9 }, { "name": "seat", "confidence": 0.4 }]),
        ),
        object("mug", json!([{ "name": "mug", "confidence": 0.6 }])),
        object("crate", json!([])),
    ])
}

fn receipt(prompt: &str) -> GenerationReceipt {
    GenerationReceipt {
        operation: AUDIO_GENERATE_OPERATION.into(),
        provider: "fixture.adapter@1".into(),
        model: "fixture-model@rev-1".into(),
        reproducibility: GenerationReproducibility::Exact,
        prompt: prompt.into(),
        source_inputs: vec![ContentHash::new(HASH_M).unwrap()],
    }
}

fn generated(request: &SceneAudioRequest, id: &str, path: &str, hash: &str) -> AudioResult {
    let item = request.items.iter().find(|item| item.id == id).unwrap();
    AudioResult::Generated {
        id: id.into(),
        path: ProjectPath::new(path).unwrap(),
        content_hash: ContentHash::new(hash).unwrap(),
        generation: receipt(&item.parameters.prompt),
    }
}

fn results(items: Vec<AudioResult>) -> SceneAudioResults {
    SceneAudioResults {
        schema_version: AUDIO_RESULTS_SCHEMA_VERSION,
        items,
    }
}

#[test]
fn request_is_derived_from_the_inventory_and_bounded() {
    let request = derive_audio_request(&scene(), None).unwrap();
    assert_eq!(request.operation, "audio.model.generate@1");
    assert_eq!(request.scene, visual_fingerprint(&scene()).unwrap());
    let ids = request
        .items
        .iter()
        .map(|item| item.id.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        ids,
        ["ambient", "sfx.chair", "sfx.mug"],
        "unlabelled objects get no sound"
    );

    let ambient = &request.items[0];
    assert_eq!(ambient.kind, AudioRequestKind::Ambient);
    assert_eq!(ambient.target, None);
    assert_eq!(ambient.labels, ["kitchen", "mug", "office chair"]);
    assert_eq!(
        ambient.parameters.prompt,
        "Ambient background sound of a scene with kitchen, mug, office chair."
    );
    assert_eq!(
        (
            ambient.parameters.sample_rate,
            ambient.parameters.channels,
            ambient.parameters.frame_count
        ),
        (44_100, 2, 441_000)
    );

    let chair = &request.items[1];
    assert_eq!(chair.kind, AudioRequestKind::ObjectSfx);
    assert_eq!(chair.target.as_deref(), Some("chair"));
    assert_eq!(
        chair.parameters.prompt,
        "Short interaction sound of a office chair being handled."
    );
    assert_eq!(
        (chair.parameters.channels, chair.parameters.frame_count),
        (1, 66_150)
    );

    // Deterministic, and serialized exactly as asset-tooling's parameters.
    assert_eq!(derive_audio_request(&scene(), None).unwrap(), request);
    let parameters = serde_json::to_value(&chair.parameters).unwrap();
    let keys = parameters
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect::<Vec<_>>();
    assert_eq!(
        keys,
        ["channels", "frameCount", "prompt", "sampleRate", "seed"]
    );
    assert!(chair.parameters.seed.parse::<u32>().is_ok());
    assert_ne!(chair.parameters.seed, ambient.parameters.seed);
}

#[test]
fn a_scene_without_labels_still_gets_neutral_ambience_only() {
    let mut unlabelled = scene_with(vec![object("crate", json!([]))]);
    for asset in &mut unlabelled.assets {
        asset.labels.clear();
    }
    let request = derive_audio_request(&unlabelled, None).unwrap();
    assert_eq!(request.items.len(), 1);
    assert_eq!(request.items[0].labels, Vec::<String>::new());
    assert_eq!(
        request.items[0].parameters.prompt,
        "Quiet neutral ambient room tone."
    );
}

#[test]
fn object_sounds_are_ranked_and_capped() {
    let objects = (0..12)
        .map(|index| {
            object(
                &format!("thing-{index:02}"),
                json!([{ "name": format!("thing {index}"), "confidence": index as f32 / 20.0 }]),
            )
        })
        .collect();
    let request = derive_audio_request(&scene_with(objects), None).unwrap();
    let targets = request
        .items
        .iter()
        .filter_map(|item| item.target.as_deref())
        .collect::<Vec<_>>();
    assert_eq!(targets.len(), MAX_OBJECT_SFX);
    assert_eq!(
        targets.first(),
        Some(&"thing-04"),
        "the four least confident are dropped"
    );
    assert!(request.items[0].labels.len() <= MAX_AMBIENT_TERMS);

    let long = "a".repeat(64);
    let request = derive_audio_request(
        &scene_with(vec![object(&long, json!([{ "name": "lamp" }]))]),
        None,
    )
    .unwrap();
    let item = &request.items[1];
    assert_eq!(item.target.as_deref(), Some(long.as_str()));
    assert!(
        clip_id(&item.id).len() <= 64,
        "item ids stay valid scene identifiers"
    );
}

#[test]
fn selection_restricts_object_sounds() {
    let request = derive_audio_request(&scene(), Some(&["mug".to_owned()])).unwrap();
    let targets = request
        .items
        .iter()
        .filter_map(|item| item.target.as_deref())
        .collect::<Vec<_>>();
    assert_eq!(targets, ["mug"]);
    for bad in ["crate", "ghost", "environment"] {
        let error = derive_audio_request(&scene(), Some(&[bad.to_owned()])).unwrap_err();
        assert!(error.contains("not a labelled editable asset"), "{error}");
    }
    let many = (0..=MAX_OBJECT_SFX)
        .map(|index| index.to_string())
        .collect::<Vec<_>>();
    assert!(derive_audio_request(&scene(), Some(&many))
        .unwrap_err()
        .contains("at most"));
}

#[test]
fn generated_clips_attach_with_provenance_and_failures_are_skipped() {
    let scene = scene();
    let request = derive_audio_request(&scene, None).unwrap();
    let outcome = results(vec![
        generated(&request, "ambient", "audio/ambient.wav", HASH_B),
        generated(&request, "sfx.chair", "audio/chair.wav", HASH_C),
        AudioResult::Failed {
            id: "sfx.mug".into(),
            reason: "adapter crashed".into(),
        },
    ]);
    let (audible, report) = attach_scene_audio(&scene, &request, &outcome).unwrap();
    assert_eq!(report.attached, ["audio.ambient", "audio.sfx.chair"]);
    assert_eq!(
        report.failed,
        [AudioFailure {
            id: "sfx.mug".into(),
            reason: "generation failed: adapter crashed".into()
        }]
    );
    assert!(report.missing.is_empty());
    assert!(report.visual_unchanged);
    assert!(report.diagnostic().contains("2 clip(s) attached, 1 failed"));

    let ambient = audible
        .audio
        .iter()
        .find(|anchor| anchor.id == "audio.ambient")
        .unwrap();
    assert!(ambient.ambient && ambient.attached_to.is_none() && ambient.transform.is_none());
    let chair = audible
        .audio
        .iter()
        .find(|anchor| anchor.id == "audio.sfx.chair")
        .unwrap();
    assert_eq!(
        (chair.ambient, chair.attached_to.as_deref()),
        (false, Some("chair"))
    );
    assert_eq!(chair.provenance, SceneProvenance::GenerativeCompletion);
    let clip = audible
        .resources
        .iter()
        .find(|resource| resource.id == "audio.sfx.chair.clip")
        .unwrap();
    assert_eq!(clip.kind, ResourceKind::AudioClip);
    assert_eq!(clip.provenance, [SceneProvenance::GenerativeCompletion]);
    let generation = clip.generation.as_ref().unwrap();
    assert_eq!(generation.provider, "fixture.adapter@1");
    assert_eq!(
        generation.source_inputs,
        [ContentHash::new(HASH_M).unwrap()]
    );

    // The receipt survives a canonical round trip, and removing audio gives
    // back exactly the visual scene.
    let reloaded = AssembledScene::from_json(&audible.to_canonical_json().unwrap()).unwrap();
    assert_eq!(reloaded, audible);
    let mut silent = scene.clone();
    silent.canonicalize();
    assert_eq!(without_audio(&audible), silent);
    let mut document = serde_json::to_value(&audible).unwrap();
    strip_audio_document(&mut document);
    assert!(document.get("audio").is_none());
    assert_eq!(
        serde_json::from_value::<AssembledScene>(document).unwrap(),
        silent
    );

    // Re-attaching after the audio pass replaces the same anchors in place.
    let again = results(vec![generated(
        &request,
        "sfx.chair",
        "audio/chair-2.wav",
        HASH_M,
    )]);
    let (replaced, report) = attach_scene_audio(&audible, &request, &again).unwrap();
    assert_eq!(report.attached, ["audio.sfx.chair"]);
    assert_eq!(report.missing, ["ambient", "sfx.mug"]);
    assert_eq!(replaced.audio.len(), 2);
    let clip = replaced
        .resources
        .iter()
        .find(|resource| resource.id == "audio.sfx.chair.clip")
        .unwrap();
    assert_eq!(clip.path.as_str(), "audio/chair-2.wav");
}

#[test]
fn total_audio_failure_leaves_the_visual_scene_valid_and_unchanged() {
    let scene = scene();
    let request = derive_audio_request(&scene, None).unwrap();
    let outcome = results(vec![AudioResult::Failed {
        id: "ambient".into(),
        reason: "no model".into(),
    }]);
    let (unchanged, report) = attach_scene_audio(&scene, &request, &outcome).unwrap();
    assert!(report.attached.is_empty());
    assert_eq!(report.missing, ["sfx.chair", "sfx.mug"]);
    let mut expected = scene.clone();
    expected.canonicalize();
    assert_eq!(unchanged, expected);
    unchanged.validate().unwrap();
}

#[test]
fn unusable_results_are_reported_not_attached() {
    let scene = scene();
    let request = derive_audio_request(&scene, None).unwrap();
    let mut wrong_prompt = generated(&request, "sfx.chair", "audio/chair.wav", HASH_C);
    if let AudioResult::Generated { generation, .. } = &mut wrong_prompt {
        generation.prompt = "Something else.".into();
    }
    let outcome = results(vec![
        wrong_prompt,
        // Collides with the environment mesh payload path.
        generated(&request, "sfx.mug", "scene/room.mesh", HASH_C),
        AudioResult::Failed {
            id: "sfx.ghost".into(),
            reason: "x".into(),
        },
    ]);
    let (unchanged, report) = attach_scene_audio(&scene, &request, &outcome).unwrap();
    assert!(unchanged.audio.is_empty());
    let reasons = report
        .failed
        .iter()
        .map(|failure| failure.reason.as_str())
        .collect::<Vec<_>>();
    assert!(reasons[0].contains("does not answer"), "{reasons:?}");
    assert!(reasons[1].contains("not attachable"), "{reasons:?}");
    assert_eq!(reasons[2], "not part of the request");
}

#[test]
fn stale_requests_and_duplicate_results_are_rejected() {
    let request = derive_audio_request(&scene(), None).unwrap();
    let changed = scene_with(vec![object("chair", json!([{ "name": "chair" }]))]);
    let error = attach_scene_audio(&changed, &request, &results(Vec::new())).unwrap_err();
    assert!(error.contains("different visual scene"), "{error}");

    let duplicate = results(vec![
        AudioResult::Failed {
            id: "ambient".into(),
            reason: "a".into(),
        },
        AudioResult::Failed {
            id: "ambient".into(),
            reason: "b".into(),
        },
    ]);
    assert!(attach_scene_audio(&scene(), &request, &duplicate)
        .unwrap_err()
        .contains("more than once"));
}

#[test]
fn results_documents_use_tagged_statuses() {
    let document = json!({ "schema_version": 1, "items": [
        { "status": "failed", "id": "ambient", "reason": "no model" },
        { "status": "generated", "id": "sfx.mug", "path": "audio/mug.wav", "content_hash": HASH_B,
          "generation": { "operation": "audio.model.generate@1", "provider": "p@1", "model": "m@1",
                          "reproducibility": "approximate", "prompt": "Mug." } }
    ]});
    let parsed: SceneAudioResults = serde_json::from_value(document).unwrap();
    assert_eq!(parsed.items[0].id(), "ambient");
    assert!(matches!(parsed.items[1], AudioResult::Generated { .. }));
}
