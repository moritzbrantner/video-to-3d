//! `appearance`: derive a visually coherent copy of an assembled scene.
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::Path;
use video_to_3d_core::scene_appearance::{
    apply_scene_appearance, estimate_lighting, AppearanceAdjustment, FrameSample,
};
use video_to_3d_core::scene_artifacts::KeyframesArtifact;
use video_to_3d_core::scene_model::AssembledScene;

fn read(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))
}

pub(super) fn run(
    scene_path: &Path,
    keyframes_path: &Path,
    output: &Path,
    adjustments: Option<&Path>,
) -> Result<Value, String> {
    let scene = AssembledScene::from_json(&read(scene_path)?).map_err(|e| e.to_string())?;
    let keyframes = KeyframesArtifact::from_json(&read(keyframes_path)?)?;
    let requested: BTreeMap<String, AppearanceAdjustment> = match adjustments {
        Some(path) => serde_json::from_str(&read(path)?)
            .map_err(|error| format!("{}: {error}", path.display()))?,
        None => BTreeMap::new(),
    };
    // Estimate only from frames with an accepted camera when the scene has any.
    let accepted: BTreeSet<usize> = scene.cameras.iter().map(|c| c.source_frame).collect();
    let root = keyframes_path.parent().unwrap_or_else(|| Path::new("."));
    let mut pixels = Vec::new();
    for frame in &keyframes.frames {
        if accepted.is_empty() || accepted.contains(&frame.frame_index) {
            pixels.push((frame, keyframes.load_pixels(root, frame.frame_index)?));
        }
    }
    let samples: Vec<FrameSample<'_>> = pixels
        .iter()
        .map(|(frame, rgba)| FrameSample {
            frame_index: frame.frame_index,
            width: frame.width,
            height: frame.height,
            rgba,
        })
        .collect();
    let lighting = estimate_lighting(&samples)?;
    let (coherent, report) = apply_scene_appearance(&scene, &lighting, &requested)?;
    let document = coherent.to_canonical_json().map_err(|e| e.to_string())?;
    // Never overwrite: the input scene and earlier outputs stay intact.
    let mut file =
        fs::File::create_new(output).map_err(|error| format!("{}: {error}", output.display()))?;
    file.write_all(document.as_bytes())
        .and_then(|()| file.sync_all())
        .map_err(|error| format!("{}: {error}", output.display()))?;
    eprintln!("{}", report.diagnostic());
    Ok(
        json!({"command":"appearance","output":output,"diagnostic":report.diagnostic(),"report":report}),
    )
}
