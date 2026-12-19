//! Infer editable catalog placements from tracked silhouettes in the validated
//! camera gauge. Outputs are proposals, separate from observed scene geometry.
use crate::{
    registered_sparse::RegisteredSparseInput, scene_project::ContentHash,
    semantic_inventory::SemanticInventoryArtifact, ReconstructionRequest,
};
use nalgebra::{Matrix3, Vector3};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;

mod axes;
mod catalog;
mod fit;
mod recipe;
use fit::{Fit, View};
type V = Vector3<f64>;
type M = Matrix3<f64>;

/// Camera centers and world-to-camera rotations from the *prepared* Brush scene.
#[derive(Deserialize)]
pub struct AppearanceCamera {
    frame: usize,
    eye: [f64; 3],
    rotation: [[f64; 3]; 3],
}

struct Track<'a> {
    id: &'a str,
    label: &'a str,
    views: Vec<View>,
    held: View,
    model: V,
    free: Fit,
}
struct Basis {
    origin: V,
    rotation: M,
    baseline: f64,
}

fn gauge(
    appearance: &[AppearanceCamera],
    cameras: &[crate::multi_view::RegisteredCamera],
) -> Result<Basis, String> {
    let lookup: BTreeMap<_, _> = appearance.iter().map(|a| (a.frame, a)).collect();
    if cameras.len() < 3 || lookup.len() != cameras.len() || appearance.len() != cameras.len() {
        return Err("Expected identical registered and appearance frames".into());
    }
    let get = |i: usize| {
        lookup
            .get(&cameras[i].frame_index)
            .ok_or("Missing appearance pose")
    };
    let first = get(0)?;
    let origin = V::from(first.eye);
    let rotation = M::from_fn(|r, c| first.rotation[r][c]);
    let baseline = (V::from(get(1)?.eye) - origin).norm();
    if (rotation.transpose() * rotation - M::identity()).norm() > 1e-5
        || baseline < 1e-8
        || !baseline.is_finite()
        || (rotation.determinant() - 1.).abs() > 1e-5
    {
        return Err("Invalid appearance gauge".into());
    }
    for (i, c) in cameras.iter().enumerate() {
        let a = get(i)?;
        let r = M::from_fn(|i, j| a.rotation[i][j]);
        if (c.rotation * rotation - r).norm() > 1e-5
            || (rotation * (V::from(a.eye) - origin) / baseline - c.camera_center()).norm() > 1e-5
        {
            return Err(format!(
                "Appearance pose differs from registration at frame {}",
                a.frame
            ));
        }
    }
    Ok(Basis {
        origin,
        rotation,
        baseline,
    })
}

fn dimensions(label: &str) -> Option<V> {
    // Visible dimensions in metres. Built-ins expose only a front panel.
    let d = match label {
        "sink" => [0.85, 0.45, 0.035],
        "microwave" => [0.75, 0.055, 0.39],
        "oven" => [0.762, 0.06, 0.915],
        "refrigerator" => [0.90, 0.14, 1.77],
        "cabinet" => [1.12, 0.06, 0.84],
        "pendant light" => [0.195, 0.195, 1.1],
        "kitchen counter" | "kitchen island" => [2.2, 1.24, 0.91],
        "globe" => [0.28; 3],
        "dice" | "die" => [0.085; 3],
        "window" => [1.1, 0.04, 1.3],
        _ => return None,
    };
    Some(V::from(d))
}

pub fn infer(
    request: &ReconstructionRequest,
    registration: RegisteredSparseInput,
    inventory: &SemanticInventoryArtifact,
    appearance: &[AppearanceCamera],
) -> Result<Value, String> {
    inventory.validate()?;
    if let Some(reason) = &inventory.unavailable_reason {
        return Err(reason.clone());
    }
    for item in &inventory.frames {
        let f = request
            .frames
            .get(item.frame_index)
            .ok_or("Semantic frame absent from shot")?;
        if item.width != f.width
            || item.height != f.height
            || item.content_hash != ContentHash::of_bytes(&f.rgba)
        {
            return Err(format!(
                "Semantic pixels differ at frame {}",
                item.frame_index
            ));
        }
    }
    // This checks the exact frame bytes, pose gauge and feature tracks and
    // passes the resulting cameras through ReconstructionEvidenceView.
    let sparse = registration.sparse(request)?;
    let cameras: Vec<_> = sparse
        .final_cameras
        .iter()
        .map(|v| v.registered())
        .collect();
    let basis = gauge(appearance, &cameras)?;
    let f = f64::from(sparse.focal_length_pixels);
    let axes = axes::estimate(&cameras, &request.frames, f)?;
    let obs: BTreeMap<_, _> = inventory.observations.iter().map(|o| (&o.id, o)).collect();
    let mut tracks = Vec::new();
    let mut diagnostics = Vec::new();
    for t in &inventory.tracks {
        let Some(model) = dimensions(&t.label) else {
            diagnostics.push(
                json!({"track":t.id,"label":t.label,"reason":"no independent catalog model"}),
            );
            continue;
        };
        let mut views: Vec<_> = t
            .observations
            .iter()
            .filter_map(|id| {
                let o = obs.get(id)?;
                let cam = cameras.iter().find(|c| c.frame_index == o.frame_index)?;
                let mask = o.mask.as_ref()?;
                if o.mask_confidence? < 0.5 {
                    return None;
                }
                Some(View {
                    frame: o.frame_index,
                    eye: axes * cam.camera_center(),
                    rotation: cam.rotation * axes.transpose(),
                    f,
                    size: [f64::from(mask.width), f64::from(mask.height)],
                    bounds: mask.foreground_bounds()?,
                })
            })
            .collect();
        views.sort_by_key(|v| v.frame);
        if views.len() < 4 {
            diagnostics.push(json!({"track":t.id,"label":t.label,"reason":"need three registered masks and a check view"}));
            continue;
        }
        // Preserve the widest available temporal baseline in the fitting set.
        // On longer tracks reserve an interior frame in the first third.
        let held = views.remove(if views.len() > 10 {
            views.len() / 3
        } else {
            views.len() / 2
        });
        let Some(free) = fit::fit(&views, model, None, 0.15) else {
            diagnostics.push(json!({"track":t.id,"label":t.label,"reason":"need three registered masks with independent constraints"}));
            continue;
        };
        tracks.push(Track {
            id: &t.id,
            label: &t.label,
            views,
            held,
            model,
            free,
        });
    }
    recipe::assemble(
        tracks,
        axes,
        &basis,
        &cameras,
        diagnostics,
        request,
        inventory,
    )
}

#[cfg(test)]
mod tests;
