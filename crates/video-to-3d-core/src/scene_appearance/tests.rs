use super::*;
use crate::scene_project::SceneProjectError;
use serde_json::{json, Value};

const HASH_A: &str = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const HASH_C: &str = "sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
const HASH_D: &str = "sha256:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";

fn identity() -> Value {
    json!({ "translation": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] })
}

fn document() -> Value {
    json!({
        "schema_version": 1,
        "frame": { "unit": "arbitrary_monocular", "handedness": "right_handed", "up_axis": "positive_y" },
        "cameras": [
            { "id": "cam-0", "source_frame": 0, "authority": "calibrated_seed", "transform": identity() }
        ],
        "resources": [
            { "id": "room-mesh", "kind": "mesh", "path": "scene/room.glb", "content_hash": HASH_A,
              "provenance": ["geometric_multi_view"], "source_frames": [0] },
            { "id": "room-albedo", "kind": "texture", "path": "scene/room.png", "content_hash": HASH_C,
              "provenance": ["geometric_multi_view"], "source_frames": [0] },
            { "id": "chair-mesh", "kind": "mesh", "path": "objects/chair.glb", "content_hash": HASH_D,
              "provenance": ["generative_completion"] }
        ],
        "materials": [
            { "id": "room-material", "base_color": [1.0, 1.0, 1.0, 1.0], "base_color_texture": "room-albedo",
              "metallic": 0.0, "roughness": 1.0, "provenance": "estimated" },
            { "id": "chair-paint", "base_color": [1.0, 0.5, 0.0, 1.0],
              "metallic": 0.0, "roughness": 0.0, "provenance": "generative_completion" }
        ],
        "assets": [
            { "id": "environment", "role": "environment", "transform": identity(),
              "visual": { "mesh": { "mesh": "room-mesh", "material": "room-material" } } },
            { "id": "chair", "role": "editable_object", "parent": "environment",
              "transform": { "translation": [0.2, 0.0, 1.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [2.0, 1.0, 1.0] },
              "visual": { "mesh": { "mesh": "chair-mesh", "material": "chair-paint" } },
              "collision": { "box": { "half_extents": [0.25, 0.5, 0.4] } }, "collision_provenance": "generative_completion" }
        ]
    })
}

fn scene() -> AssembledScene {
    AssembledScene::from_json(&document().to_string()).expect("fixture scene")
}

fn frame(rgb: [u8; 3]) -> Vec<u8> {
    [rgb[0], rgb[1], rgb[2], 255].repeat(8 * 6)
}

fn estimate(frames: &[[u8; 3]]) -> LightingEstimate {
    let pixels: Vec<Vec<u8>> = frames.iter().map(|rgb| frame(*rgb)).collect();
    let samples: Vec<FrameSample<'_>> = pixels
        .iter()
        .enumerate()
        .map(|(index, rgba)| FrameSample {
            frame_index: index,
            width: 8,
            height: 6,
            rgba,
        })
        .collect();
    estimate_lighting(&samples).expect("valid frames")
}

fn warm() -> LightingEstimate {
    estimate(&[[200, 150, 110], [190, 145, 105], [205, 155, 112]])
}

fn material<'a>(scene: &'a AssembledScene, id: &str) -> &'a Material {
    scene.materials.iter().find(|m| m.id == id).unwrap()
}

fn asset_material(scene: &AssembledScene, id: &str) -> Option<String> {
    let asset = scene.assets.iter().find(|asset| asset.id == id).unwrap();
    asset.visual.as_ref()?.mesh.as_ref()?.material.clone()
}

#[test]
fn lighting_estimate_reports_why_inference_is_weak() {
    let usable = warm();
    assert!(usable.usable(), "{usable:?}");
    assert_eq!(usable.frames, vec![0, 1, 2]);
    assert!(usable.mean_linear_rgb[0] > usable.mean_linear_rgb[2]);

    assert_eq!(
        estimate(&[[128, 128, 128]]).weak,
        vec![WeakLighting::TooFewFrames]
    );
    assert_eq!(
        estimate(&[[5, 5, 5], [6, 6, 6]]).weak,
        vec![WeakLighting::Underexposed]
    );
    assert_eq!(
        estimate(&[[255, 255, 255], [252, 252, 252]]).weak,
        vec![WeakLighting::Clipped]
    );
    assert_eq!(
        estimate(&[[40, 40, 40], [230, 230, 230]]).weak,
        vec![WeakLighting::Unstable]
    );
    let bad = FrameSample {
        frame_index: 3,
        width: 8,
        height: 6,
        rgba: &[0; 7],
    };
    assert!(estimate_lighting(&[bad]).is_err());
}

#[test]
fn appearance_pass_derives_materials_and_never_rewrites_geometry() {
    let input = scene();
    let (output, report) = apply_scene_appearance(&input, &warm(), &BTreeMap::new()).unwrap();

    // Geometry correctness is checked apart from visual coherence.
    assert!(report.geometry.unchanged);
    assert_eq!(output.cameras, input.cameras);
    assert_eq!(output.resources, input.resources);
    for (before, after) in input.assets.iter().zip(&output.assets) {
        assert_eq!(before.transform, after.transform);
        assert_eq!(before.collision, after.collision);
        assert_eq!(before.parent, after.parent);
    }

    // The observed environment is already normal and keeps its material.
    assert_eq!(
        asset_material(&output, "environment").as_deref(),
        Some("room-material")
    );

    // The inserted chair: source -> normalized -> adjusted, provenance kept.
    assert_eq!(
        asset_material(&output, "chair").as_deref(),
        Some("chair.appearance")
    );
    assert_eq!(
        material(&output, "chair-paint"),
        material(&input, "chair-paint")
    );
    let normalized = material(&output, "chair-paint.normalized");
    assert_eq!(
        normalized.derived_from,
        Some(MaterialDerivation {
            source: "chair-paint".into(),
            operation: MaterialOperation::Normalized
        })
    );
    assert_eq!(normalized.roughness, APPEARANCE_THRESHOLDS.min_roughness);
    assert_eq!(normalized.base_color, [0.95, 0.5, 0.02, 1.0]);
    let adjusted = material(&output, "chair.appearance");
    assert_eq!(adjusted.provenance, SceneProvenance::GenerativeCompletion);
    let Some(MaterialDerivation {
        source,
        operation: MaterialOperation::Adjusted { color_gain, .. },
    }) = &adjusted.derived_from
    else {
        panic!("adjusted lineage: {:?}", adjusted.derived_from);
    };
    assert_eq!(source, "chair-paint.normalized");
    assert!(color_gain[0] > 1.0 && color_gain[2] < 1.0);
    assert!(color_gain.iter().all(|gain| (0.85..=1.15).contains(gain)));
    assert!(output
        .asset_provenance("chair")
        .unwrap()
        .contains_generative());

    // Inspectable, replaceable estimate.
    assert_eq!(
        report.light,
        LightOutcome::Estimated {
            light: ESTIMATED_LIGHT_ID.into()
        }
    );
    let light = &output.lights[0];
    assert_eq!(light.provenance, SceneProvenance::Estimated);
    assert_eq!(light.kind, LightKind::Ambient);
    assert!(light.color[0] == 1.0 && light.color[2] < light.color[1]);

    // Contact shadow from the scaled box footprint (max(0.25*2, 0.4) * 1.15).
    let chair = report.objects.iter().find(|o| o.asset == "chair").unwrap();
    let shadow = chair.contact_shadow.unwrap();
    assert!((shadow.radius - 0.575).abs() < 1e-6);
    assert_eq!(shadow.opacity, 0.5);
    assert!(chair.tint_distance_after.unwrap() < chair.tint_distance_before.unwrap());
    assert_eq!(chair.adjustment_source, Some(AdjustmentSource::Automatic));
    assert!(report.diagnostic().contains("geometry unchanged"));

    // Round trip and idempotency.
    let reloaded = AssembledScene::from_json(&output.to_canonical_json().unwrap()).unwrap();
    assert_eq!(reloaded, output);
    let (again, _) = apply_scene_appearance(&output, &warm(), &BTreeMap::new()).unwrap();
    assert_eq!(again, output);
}

#[test]
fn weak_lighting_falls_back_to_a_neutral_light_without_auto_adjustment() {
    let weak = estimate(&[[128, 128, 128]]);
    let (output, report) = apply_scene_appearance(&scene(), &weak, &BTreeMap::new()).unwrap();
    assert_eq!(
        report.light,
        LightOutcome::Fallback {
            light: FALLBACK_LIGHT_ID.into()
        }
    );
    assert_eq!(output.lights[0].color, [1.0; 3]);
    assert_eq!(output.lights[0].provenance, SceneProvenance::Authored);
    let chair = report.objects.iter().find(|o| o.asset == "chair").unwrap();
    assert_eq!(
        chair.adjustment_source,
        Some(AdjustmentSource::WeakLightingFallback)
    );
    assert_eq!(chair.adjustment, Some(AppearanceAdjustment::IDENTITY));
    // Normalization still applies; no adjusted material is derived.
    assert_eq!(
        asset_material(&output, "chair").as_deref(),
        Some("chair-paint.normalized")
    );
    assert_eq!(chair.contact_shadow.unwrap().opacity, 0.3);
    assert_eq!(chair.tint_distance_before, None);
}

#[test]
fn existing_scene_lights_supersede_the_estimate() {
    let mut input = document();
    input["lights"] = json!([{ "id": "key", "kind": "directional", "transform": identity(),
        "color": [1.0, 1.0, 1.0], "intensity": 3.0, "provenance": "authored" }]);
    let input = AssembledScene::from_json(&input.to_string()).unwrap();
    let (output, report) = apply_scene_appearance(&input, &warm(), &BTreeMap::new()).unwrap();
    assert_eq!(
        report.light,
        LightOutcome::Superseded {
            by: vec!["key".into()]
        }
    );
    assert_eq!(output.lights, input.lights);
}

#[test]
fn requested_adjustments_are_bounded_and_limited_to_inserted_objects() {
    let requested = |asset: &str, adjustment: AppearanceAdjustment| {
        BTreeMap::from([(asset.to_owned(), adjustment)])
    };
    let darker = AppearanceAdjustment {
        exposure_ev: -1.0,
        color_gain: [1.0; 3],
        roughness: Some(0.6),
    };
    let (output, report) =
        apply_scene_appearance(&scene(), &warm(), &requested("chair", darker)).unwrap();
    let adjusted = material(&output, "chair.appearance");
    assert_eq!(adjusted.base_color, [0.475, 0.25, 0.01, 1.0]);
    assert_eq!(adjusted.roughness, 0.6);
    let chair = report.objects.iter().find(|o| o.asset == "chair").unwrap();
    assert_eq!(chair.adjustment_source, Some(AdjustmentSource::Requested));

    let error =
        apply_scene_appearance(&scene(), &warm(), &requested("environment", darker)).unwrap_err();
    assert!(error.contains("only inserted"), "{error}");
    let too_bright = AppearanceAdjustment {
        exposure_ev: 3.0,
        ..AppearanceAdjustment::IDENTITY
    };
    let error =
        apply_scene_appearance(&scene(), &warm(), &requested("chair", too_bright)).unwrap_err();
    assert!(error.contains("adjustment exceeds its bounds"), "{error}");
}

fn expect_invalid(document: &Value, needle: &str) {
    match AssembledScene::from_json(&document.to_string()) {
        Err(SceneProjectError::Invalid(message)) => {
            assert!(
                message.contains(needle),
                "expected `{needle}` in `{message}`"
            )
        }
        other => panic!("expected invalid scene containing `{needle}`, got {other:?}"),
    }
}

#[test]
fn scene_model_rejects_lineage_and_shadow_violations() {
    let derived = |provenance: &str, source: &str| {
        let mut document = document();
        document["materials"].as_array_mut().unwrap().push(json!({
            "id": "chair-paint.normalized", "base_color": [0.9, 0.5, 0.02, 1.0], "metallic": 0.0,
            "roughness": 0.04, "provenance": provenance,
            "derived_from": { "source": source, "operation": "normalized" }
        }));
        document
    };
    AssembledScene::from_json(&derived("generative_completion", "chair-paint").to_string())
        .expect("valid derivation");
    expect_invalid(
        &derived("authored", "chair-paint"),
        "must keep the provenance and texture",
    );
    expect_invalid(
        &derived("generative_completion", "missing"),
        "derives from unknown material",
    );
    expect_invalid(
        &derived("generative_completion", "chair-paint.normalized"),
        "cyclic derivation chain",
    );

    let mut shadowed = document();
    shadowed["assets"][0]["contact_shadow"] =
        json!({ "radius": 1.0, "opacity": 0.5, "provenance": "estimated" });
    expect_invalid(&shadowed, "only defined for editable objects");
    let mut dark = document();
    dark["assets"][1]["contact_shadow"] =
        json!({ "radius": 1.0, "opacity": 0.95, "provenance": "estimated" });
    expect_invalid(&dark, "opacity within");
}
