//! `audio-request` / `attach-audio`: optional scene audio (#92).
//!
//! Neither command touches its input scene: `attach-audio` writes a new scene
//! document, and a failed or skipped audio pass leaves the visual scene as the
//! valid build output it already was.
use serde_json::{json, Value};
use std::fs;
use std::io::Write;
use std::path::Path;
use video_to_3d_core::scene_audio::{
    attach_scene_audio, derive_audio_request, AudioResult, SceneAudioRequest, SceneAudioResults,
};
use video_to_3d_core::scene_model::AssembledScene;
use video_to_3d_core::scene_project::ContentHash;

fn read(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))
}

/// Never overwrite: inputs and earlier outputs stay intact.
fn write_new(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut file =
        fs::File::create_new(path).map_err(|error| format!("{}: {error}", path.display()))?;
    file.write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(|error| format!("{}: {error}", path.display()))
}

pub(super) fn request(
    scene_path: &Path,
    output: &Path,
    objects: Option<&str>,
) -> Result<Value, String> {
    let scene = AssembledScene::from_json(&read(scene_path)?).map_err(|e| e.to_string())?;
    let selected = objects.map(|list| {
        list.split(',')
            .filter(|id| !id.is_empty())
            .map(str::to_owned)
            .collect::<Vec<_>>()
    });
    let request = derive_audio_request(&scene, selected.as_deref())?;
    let mut document = serde_json::to_string_pretty(&request).map_err(|e| e.to_string())?;
    document.push('\n');
    write_new(output, document.as_bytes())?;
    Ok(json!({"command":"audio-request","output":output,"items":request.items.len()}))
}

/// A generated clip whose payload is missing, altered or not a WAV file is
/// reported as a failed item rather than attached.
fn verify_payloads(results: &mut SceneAudioResults, project_root: &Path) {
    for result in &mut results.items {
        let AudioResult::Generated {
            id,
            path,
            content_hash,
            ..
        } = result
        else {
            continue;
        };
        let problem = match fs::read(path.resolve(project_root)) {
            Err(error) => Some(format!("clip `{}` is unreadable: {error}", path.as_str())),
            Ok(bytes) if ContentHash::of_bytes(&bytes) != *content_hash => Some(format!(
                "clip `{}` does not match its content hash",
                path.as_str()
            )),
            Ok(bytes) if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" => {
                Some(format!("clip `{}` is not a WAV file", path.as_str()))
            }
            Ok(_) => None,
        };
        if let Some(reason) = problem {
            *result = AudioResult::Failed {
                id: id.clone(),
                reason,
            };
        }
    }
}

pub(super) fn attach(
    scene_path: &Path,
    request_path: &Path,
    results_path: &Path,
    project_root: &Path,
    output: &Path,
) -> Result<Value, String> {
    let scene = AssembledScene::from_json(&read(scene_path)?).map_err(|e| e.to_string())?;
    let request: SceneAudioRequest = serde_json::from_str(&read(request_path)?)
        .map_err(|error| format!("{}: {error}", request_path.display()))?;
    let mut results: SceneAudioResults = serde_json::from_str(&read(results_path)?)
        .map_err(|error| format!("{}: {error}", results_path.display()))?;
    verify_payloads(&mut results, project_root);
    let (audible, report) = attach_scene_audio(&scene, &request, &results)?;
    let document = audible.to_canonical_json().map_err(|e| e.to_string())?;
    write_new(output, document.as_bytes())?;
    eprintln!("{}", report.diagnostic());
    Ok(
        json!({"command":"attach-audio","output":output,"diagnostic":report.diagnostic(),"report":report}),
    )
}
