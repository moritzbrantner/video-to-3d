use serde_json::{json, Value};
use std::fs;
use std::path::Path;
use std::process::{Command, Output};
use video_to_3d_core::scene_project::ContentHash;

fn run(root: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_video-to-3d"))
        .args(args.iter().enumerate().map(|(index, arg)| {
            if index == 0 || index >= 3 {
                arg.to_string()
            } else {
                root.join(arg).to_string_lossy().into_owned()
            }
        }))
        .output()
        .unwrap()
}

/// Smallest canonical-looking PCM WAV: header plus `frames` silent mono frames.
fn wav(frames: u32) -> Vec<u8> {
    let data = frames * 2;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&44_100u32.to_le_bytes());
    bytes.extend_from_slice(&88_200u32.to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data.to_le_bytes());
    bytes.resize(bytes.len() + data as usize, 0);
    bytes
}

#[test]
fn audio_request_and_attach_round_trip_through_the_cli() {
    let root = std::env::temp_dir().join(format!("video-to-3d-audio-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(root.join("audio")).unwrap();
    let identity =
        json!({"translation":[0.0,0.0,0.0],"rotation":[0.0,0.0,0.0,1.0],"scale":[1.0,1.0,1.0]});
    let scene = json!({
        "schema_version": 1,
        "frame": {"unit":"meters","handedness":"right_handed","up_axis":"positive_y"},
        "assets": [
            {"id":"room","role":"environment","transform":identity,
             "collision":{"box":{"half_extents":[2.0,0.1,2.0]}},"collision_provenance":"estimated",
             "labels":[{"name":"office"}]},
            {"id":"chair","role":"editable_object","parent":"room","transform":identity,
             "collision":{"sphere":{"radius":0.4}},"collision_provenance":"estimated",
             "labels":[{"name":"chair","confidence":0.8}]},
            {"id":"lamp","role":"editable_object","parent":"room","transform":identity,
             "collision":{"sphere":{"radius":0.2}},"collision_provenance":"estimated",
             "labels":[{"name":"lamp","confidence":0.7}]}
        ]
    });
    fs::write(root.join("scene.json"), scene.to_string()).unwrap();

    let output = run(
        &root,
        &[
            "audio-request",
            "scene.json",
            "request.json",
            "--objects",
            "chair",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let request: Value =
        serde_json::from_str(&fs::read_to_string(root.join("request.json")).unwrap()).unwrap();
    let items = request["items"].as_array().unwrap();
    assert_eq!(items.len(), 2, "ambience plus the one selected object");
    assert_eq!(items[1]["target"], "chair");
    assert_eq!(items[1]["parameters"]["sampleRate"], 44_100);

    let good = wav(8);
    fs::write(root.join("audio/ambient.wav"), &good).unwrap();
    fs::write(root.join("audio/chair.wav"), b"not audio at all").unwrap();
    let receipt = |item: &Value| {
        json!({"operation":"audio.model.generate@1","provider":"fixture.adapter@1",
               "model":"fixture@rev-1","reproducibility":"exact","prompt":item["parameters"]["prompt"]})
    };
    let results = json!({"schema_version":1,"items":[
        {"status":"generated","id":"ambient","path":"audio/ambient.wav",
         "content_hash":ContentHash::of_bytes(&good).as_str(),"generation":receipt(&items[0])},
        // The recorded hash matches but the payload is not a WAV file.
        {"status":"generated","id":"sfx.chair","path":"audio/chair.wav",
         "content_hash":ContentHash::of_bytes(b"not audio at all").as_str(),"generation":receipt(&items[1])}
    ]});
    fs::write(root.join("results.json"), results.to_string()).unwrap();

    let attach = |output: &str| {
        Command::new(env!("CARGO_BIN_EXE_video-to-3d"))
            .arg("attach-audio")
            .args(["scene.json", "request.json", "results.json"].map(|name| root.join(name)))
            .arg(&root)
            .arg(root.join(output))
            .output()
            .unwrap()
    };
    let output = attach("audible.json");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["report"]["attached"], json!(["audio.ambient"]));
    assert_eq!(report["report"]["failed"][0]["id"], "sfx.chair");
    assert!(report["report"]["failed"][0]["reason"]
        .as_str()
        .unwrap()
        .contains("not a WAV file"));
    assert_eq!(report["report"]["visual_unchanged"], true);

    let audible: Value =
        serde_json::from_str(&fs::read_to_string(root.join("audible.json")).unwrap()).unwrap();
    assert_eq!(audible["audio"][0]["id"], "audio.ambient");
    assert_eq!(
        audible["resources"][0]["generation"]["provider"],
        "fixture.adapter@1"
    );
    assert_eq!(
        audible["resources"][0]["provenance"],
        json!(["generative_completion"])
    );

    // Outputs are never overwritten.
    assert!(!attach("audible.json").status.success());
    let _ = fs::remove_dir_all(&root);
}
