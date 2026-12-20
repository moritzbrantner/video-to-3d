use std::{env, fs, path::Path};
use video_to_3d_core::{
    room_layout, scene_artifacts::KeyframesArtifact, semantic_inventory::SemanticInventoryArtifact,
    FrameInput, ReconstructionRequest,
};
fn main() -> Result<(), String> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let read = |p: &std::ffi::OsStr| fs::read_to_string(p).map_err(|e| e.to_string());
    if let [option, primary, windows @ ..] = args.as_slice() {
        if option == "--combine-inventories" {
            let combined = SemanticInventoryArtifact::from_json(&read(primary)?)?
                .with_detail_windows(
                    windows
                        .iter()
                        .map(|file| SemanticInventoryArtifact::from_json(&read(file)?))
                        .collect::<Result<_, _>>()?,
                )?;
            println!("{}", combined.to_json());
            return Ok(());
        }
    }
    if let [option, file] = args.as_slice() {
        if option == "--check-catalog" {
            let text = fs::read_to_string(file).map_err(|e| e.to_string())?;
            return room_layout::Catalog::from_json(&text).map(|_| ());
        }
    }
    let [manifest, registration, inventory, cameras, rest @ ..] = args.as_slice() else {
        return Err(
            "Expected keyframes, registration, semantic inventory and appearance cameras".into(),
        );
    };
    let (rest, parts) = match rest {
        [_, _, proposals] => (&rest[..2], Some(read(proposals)?)),
        _ => (rest, None),
    };
    let (output, rules) = match rest {
        [] => (None, room_layout::DEFAULT_CATALOG.to_owned()),
        [out] => (Some(out), room_layout::DEFAULT_CATALOG.to_owned()),
        [out, file] => (Some(out), read(file)?),
        _ => return Err("Expected optional source-crop directory and catalog path".into()),
    };
    let catalog = room_layout::Catalog::from_json(&rules)?;
    let frames = KeyframesArtifact::from_json(&read(manifest)?)?;
    let root = Path::new(manifest).parent().ok_or("No frame directory")?;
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
    let reg = serde_json::from_str(&read(registration)?).map_err(|e| e.to_string())?;
    let observations = SemanticInventoryArtifact::from_json(&read(inventory)?)?;
    let appearance: Vec<_> = serde_json::from_str(&read(cameras)?).map_err(|e| e.to_string())?;
    let recipe = room_layout::infer_with_parts(
        &request,
        reg,
        &observations,
        &catalog,
        &appearance,
        parts.as_deref(),
    )?;
    if let Some(directory) = output {
        write_crops(Path::new(directory), &recipe, &request)?;
    }
    println!("{recipe}");
    Ok(())
}

fn write_crops(
    directory: &Path,
    recipe: &serde_json::Value,
    request: &ReconstructionRequest,
) -> Result<(), String> {
    fs::create_dir(directory).map_err(|e| e.to_string())?;
    let mut exported = std::collections::BTreeSet::new();
    for row in recipe["diagnostics"]
        .as_array()
        .ok_or("Missing diagnostics")?
    {
        for entry in row["parts"]["frames"].as_array().into_iter().flatten() {
            let frame = entry["frame"]
                .as_u64()
                .ok_or("Missing segmentation frame")? as usize;
            if exported.insert(frame) {
                let image = request
                    .frames
                    .get(frame)
                    .ok_or("Invalid segmentation frame")?;
                let png = video_to_3d_core::textured_glb::encode_png_rgb(
                    image.width,
                    image.height,
                    &image.rgba,
                )?;
                fs::write(directory.join(format!("parts-{frame}.png")), png)
                    .map_err(|e| e.to_string())?;
            }
        }
    }
    for item in recipe["objects"].as_array().ok_or("Missing placements")? {
        if item["layer"] != "object" {
            continue;
        }
        let id = item["id"].as_str().ok_or("Missing track id")?;
        if id.is_empty() || !id.bytes().all(|n| n.is_ascii_alphanumeric() || n == b'-') {
            return Err("Invalid track id".into());
        }
        let frame = item["held_frame"].as_u64().ok_or("Missing check view")? as usize;
        let image = request.frames.get(frame).ok_or("Missing check frame")?;
        let [x, y, r, b]: [u32; 4] =
            serde_json::from_value::<[f64; 4]>(item["held_bounds"].clone())
                .map_err(|e| e.to_string())?
                .map(|n| n as u32);
        if r > image.width || b > image.height || x >= r || y >= b {
            return Err("Invalid mask bounds".into());
        }
        let mut pixels = vec![];
        for j in y..b {
            let start = 4 * j as usize * image.width as usize;
            pixels.extend_from_slice(&image.rgba[start + 4 * x as usize..start + 4 * r as usize]);
        }
        let png = video_to_3d_core::textured_glb::encode_png_rgb(r - x, b - y, &pixels)?;
        fs::write(directory.join(format!("{id}.png")), png).map_err(|e| e.to_string())?;
    }
    Ok(())
}
