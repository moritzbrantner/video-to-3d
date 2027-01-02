//! Judge a fitted generator with the checks that carved shapes have to pass.
use nalgebra::{Matrix3, Vector3};
use serde::{de::DeserializeOwned, Deserialize};
use std::{collections::BTreeMap, env, fs};
use video_to_3d_core::{
    multi_view_objects::check_solid, object_identity::FrameCamera,
    semantic_inventory::SemanticInventoryArtifact,
};

#[derive(Deserialize)]
struct Registration {
    width: u32,
    height: u32,
    focal_pixels: f64,
    cameras: Vec<Camera>,
    landmarks: Vec<Landmark>,
}
#[derive(Deserialize)]
struct Camera {
    frame_index: usize,
    rotation: [f64; 9],
    translation: [f64; 3],
}
#[derive(Deserialize)]
struct Landmark {
    xyz: [f64; 3],
}
#[derive(Deserialize)]
struct Fit {
    track: String,
    registration: Similarity,
    parts: Vec<Part>,
}
#[derive(Deserialize)]
struct Similarity {
    scale: f64,
    rotation: [[f64; 3]; 3],
    translation: [f64; 3],
}
#[derive(Deserialize)]
struct Part {
    vertices: Vec<[f64; 3]>,
    faces: Vec<[u32; 3]>,
}

fn read<T: DeserializeOwned>(path: &str) -> Result<T, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))
}

fn main() -> Result<(), String> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [registration, inventory, fit] = args.as_slice() else {
        return Err("Expected registration, semantic inventory and fitted generator".into());
    };
    let text = fs::read_to_string(inventory).map_err(|e| e.to_string())?;
    let inventory = SemanticInventoryArtifact::from_json(&text)?;
    let source: Registration = read(registration)?;
    let fit: Fit = read(fit)?;

    // Registered cameras and points move into the upright room frame of the
    // fitted mesh, because the landmark test measures against object height.
    let turn = Matrix3::from_fn(|i, j| fit.registration.rotation[i][j]);
    let shift = Vector3::from(fit.registration.translation);
    let scale = fit.registration.scale;
    let cameras: BTreeMap<_, _> = source
        .cameras
        .iter()
        .map(|c| {
            let rotation = Matrix3::from_row_slice(&c.rotation) * turn.transpose();
            let translation = Vector3::from(c.translation) * scale - rotation * shift;
            (
                c.frame_index,
                FrameCamera {
                    frame_index: c.frame_index,
                    rotation: std::array::from_fn(|i| rotation[(i / 3, i % 3)]),
                    translation: translation.into(),
                    focal_pixels: source.focal_pixels,
                    principal_point: [source.width, source.height].map(|n| f64::from(n) * 0.5),
                },
            )
        })
        .collect();
    let points: Vec<[f64; 3]> = source
        .landmarks
        .iter()
        .map(|p| (turn * Vector3::from(p.xyz) * scale + shift).into())
        .collect();

    let track = inventory
        .tracks
        .iter()
        .find(|t| t.id == fit.track)
        .ok_or("Unknown track")?;
    let views: Vec<_> = inventory
        .observations
        .iter()
        .filter(|o| track.observations.contains(&o.id))
        .filter_map(|o| Some((o, cameras.get(&o.frame_index)?)))
        .collect();
    let (mut vertices, mut faces) = (vec![], vec![]);
    for part in fit.parts {
        let offset = vertices.len() as u32;
        vertices.extend(part.vertices);
        faces.extend(part.faces.into_iter().map(|f| f.map(|i| i + offset)));
    }
    let (overlap, validation) = check_solid(&vertices, &faces, &views, &points)?;
    println!(
        "{}",
        serde_json::json!({"track":fit.track,"mask_iou":overlap,"validation":validation})
    );
    Ok(())
}
