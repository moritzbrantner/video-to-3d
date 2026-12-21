use serde_json::{json, Value};
use std::fs;
use std::process::Command;
use video_to_3d_core::scene_artifacts::{write_keyframes_artifact, SampledFrame};
use video_to_3d_core::scene_project::ProjectPath;

#[test]
fn appearance_writes_a_derived_scene_and_an_inspectable_report() {
    let root = std::env::temp_dir().join(format!("video-to-3d-appearance-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    let pixels: Vec<Vec<u8>> = [[200u8, 150, 110], [190, 145, 105]]
        .iter()
        .map(|rgb| [rgb[0], rgb[1], rgb[2], 255].repeat(16))
        .collect();
    let frames: Vec<SampledFrame<'_>> = pixels
        .iter()
        .enumerate()
        .map(|(index, rgba)| SampledFrame {
            frame_index: index,
            timestamp_seconds: index as f64,
            width: 4,
            height: 4,
            rgba,
        })
        .collect();
    write_keyframes_artifact(&root, &ProjectPath::new("keyframes.json").unwrap(), &frames).unwrap();
    let identity =
        json!({"translation":[0.0,0.0,0.0],"rotation":[0.0,0.0,0.0,1.0],"scale":[1.0,1.0,1.0]});
    let scene = json!({
        "schema_version": 1,
        "frame": {"unit":"arbitrary_monocular","handedness":"right_handed","up_axis":"positive_y"},
        "resources": [{"id":"chair-mesh","kind":"mesh","path":"objects/chair.glb",
            "content_hash":"sha256:dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
            "provenance":["generative_completion"]}],
        "materials": [{"id":"chair-paint","base_color":[0.5,0.5,0.5,1.0],"metallic":0.0,"roughness":0.5,
            "provenance":"generative_completion"}],
        "assets": [{"id":"chair","role":"editable_object","transform":identity,
            "visual":{"mesh":{"mesh":"chair-mesh","material":"chair-paint"}},
            "collision":{"sphere":{"radius":0.5}},"collision_provenance":"generative_completion"}]
    });
    fs::write(root.join("scene.json"), scene.to_string()).unwrap();
    fs::write(
        root.join("adjust.json"),
        json!({"chair":{"exposure_ev":0.5}}).to_string(),
    )
    .unwrap();
    let run = || {
        Command::new(env!("CARGO_BIN_EXE_video-to-3d"))
            .arg("appearance")
            .args(
                [
                    "scene.json",
                    "keyframes.json",
                    "coherent.json",
                    "adjust.json",
                ]
                .map(|name| root.join(name)),
            )
            .output()
            .unwrap()
    };
    let output = run();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["report"]["light"]["outcome"], "estimated");
    assert_eq!(report["report"]["geometry"]["unchanged"], true);
    assert_eq!(
        report["report"]["objects"][0]["adjustment_source"],
        "requested"
    );
    let coherent: Value =
        serde_json::from_str(&fs::read_to_string(root.join("coherent.json")).unwrap()).unwrap();
    let derived = coherent["materials"]
        .as_array()
        .unwrap()
        .iter()
        .find(|material| material["id"] == "chair.appearance")
        .unwrap();
    assert_eq!(derived["derived_from"]["source"], "chair-paint");
    assert_eq!(derived["provenance"], "generative_completion");
    assert_eq!(
        coherent["assets"][0]["contact_shadow"]["provenance"],
        "estimated"
    );
    // An existing output is never overwritten.
    assert!(!run().status.success());
    let _ = fs::remove_dir_all(&root);
}
