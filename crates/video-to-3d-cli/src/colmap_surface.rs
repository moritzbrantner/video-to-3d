use serde_json::Value;
use std::{fs, io::Write, path::Path};
use video_to_3d_core::{scene_artifacts::KeyframesArtifact, FrameInput, ReconstructionRequest};

pub(super) enum Input<'a> {
    Stereo(&'a Path),
    Learned(Option<&'a Path>),
}

pub(super) fn run(
    manifest: &Path,
    input: Input<'_>,
    grids: &Path,
    output: &Path,
    inventory_path: Option<&Path>,
) -> Result<Value, String> {
    let read = |p: &Path| fs::read_to_string(p).map_err(|e| e.to_string());
    let frames = KeyframesArtifact::from_json(&read(manifest)?)?;
    let inventory = inventory_path
        .map(|path| {
            let doc = read(path)?;
            let inventory =
                video_to_3d_core::semantic_inventory::SemanticInventoryArtifact::from_json(&doc)?;
            inventory.validate_against_keyframes(&frames)?;
            let hash = video_to_3d_core::scene_project::ContentHash::of_bytes(doc.as_bytes());
            Ok::<_, String>((inventory, hash))
        })
        .transpose()?;
    let root = manifest.parent().ok_or("missing keyframe directory")?;
    let request = ReconstructionRequest {
        frames: frames
            .frames
            .iter()
            .map(|f| {
                Ok(FrameInput {
                    width: f.width,
                    height: f.height,
                    rgba: frames.load_pixels(root, f.frame_index)?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?,
        options: Default::default(),
    };
    let inventory = inventory
        .as_ref()
        .map(|(inventory, hash)| (inventory, hash.clone()));
    let (glb, mut report) = match input {
        Input::Stereo(registration) => {
            let registration =
                serde_json::from_str(&read(registration)?).map_err(|e| e.to_string())?;
            let grids = serde_json::from_str(&read(grids)?).map_err(|e| e.to_string())?;
            video_to_3d_core::colmap_surface::export(&request, registration, grids, inventory)?
        }
        Input::Learned(path) => {
            let registration = path
                .map(|p| serde_json::from_str(&read(p)?).map_err(|e| e.to_string()))
                .transpose()?;
            let learned = serde_json::from_str(&read(grids)?).map_err(|e| e.to_string())?;
            video_to_3d_core::colmap_surface::export_learned(
                &request,
                learned,
                registration,
                inventory,
            )?
        }
    };
    publish(output, &glb)?;
    if let Some(variant) = report.outline_glb.take() {
        if let Err(error) = publish(&output.with_extension("outlines.glb"), &variant) {
            report.outline_error = Some(format!("Outline export failed. {error}"));
        }
    }
    if let Some(variant) = report.catalog_glb.take() {
        if let Err(error) = publish(&output.with_extension("catalog.glb"), &variant) {
            report.catalog_error = Some(format!("Catalog export failed. {error}"));
        }
    }
    serde_json::to_value(report).map_err(|e| e.to_string())
}

fn publish(output: &Path, glb: &[u8]) -> Result<(), String> {
    let mut partial = output.as_os_str().to_owned();
    partial.push(format!(".partial-{}", std::process::id()));
    let partial = std::path::PathBuf::from(partial);
    let mut destination = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&partial)
        .map_err(|e| e.to_string())?;
    let publish = destination.write_all(glb).and_then(|_| {
        drop(destination);
        fs::hard_link(&partial, output)
    });
    let _ = fs::remove_file(partial);
    publish.map_err(|e| e.to_string())
}
