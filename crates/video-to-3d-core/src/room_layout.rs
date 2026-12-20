//! Infer editable catalog placements from tracked silhouettes in the validated
//! camera gauge. Outputs are proposals, separate from observed scene geometry.
use crate::{
    registered_sparse::RegisteredSparseInput,
    scene_project::ContentHash,
    semantic_inventory::{SemanticInventoryArtifact, SemanticMask},
    ReconstructionRequest,
};
use nalgebra::{Matrix3, Vector3};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;

mod axes;
mod ground;
mod hull;
mod level;
mod parts;
mod profile;
mod relations;
pub use profile::{Catalog, DEFAULT_CATALOG};
use profile::{Mode, Model};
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

#[derive(Clone)]
struct Track<'a> {
    id: &'a str,
    label: &'a str,
    spec: &'a Model,
    views: Vec<View>,
    masks: BTreeMap<usize, &'a SemanticMask>,
    held: View,
    partial_frames: Vec<usize>,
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

/// Fit with the bundled data. Use `infer_with_catalog` for other vocabularies
/// or an empty model list to reconstruct from silhouettes alone.
pub fn infer(
    request: &ReconstructionRequest,
    registration: RegisteredSparseInput,
    inventory: &SemanticInventoryArtifact,
    appearance: &[AppearanceCamera],
) -> Result<Value, String> {
    infer_with_catalog(
        request,
        registration,
        inventory,
        &Catalog::from_json(DEFAULT_CATALOG)?,
        appearance,
    )
}

pub fn infer_with_catalog(
    request: &ReconstructionRequest,
    registration: RegisteredSparseInput,
    inventory: &SemanticInventoryArtifact,
    catalog: &Catalog,
    appearance: &[AppearanceCamera],
) -> Result<Value, String> {
    infer_with_parts(request, registration, inventory, catalog, appearance, None)
}

pub fn infer_with_parts(
    request: &ReconstructionRequest,
    registration: RegisteredSparseInput,
    inventory: &SemanticInventoryArtifact,
    catalog: &Catalog,
    appearance: &[AppearanceCamera],
    proposals: Option<&str>,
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
    let (sparse, regions) = registration.sparse_with_support(request)?;
    let cameras: Vec<_> = sparse
        .final_cameras
        .iter()
        .map(|v| v.registered())
        .collect();
    let basis = gauge(appearance, &cameras)?;
    let f = f64::from(sparse.focal_length_pixels);
    let axes = axes::estimate(&cameras, &request.frames, f)?;
    let unknown = Model::unconstrained();
    let solve = |axes| {
        fit_tracks(
            Fitting {
                sparse: &sparse,
                regions: &regions,
                cameras: &cameras,
                inventory,
                catalog,
                request,
                unknown: &unknown,
            },
            axes,
        )
    };
    let mut solution = solve(axes);
    let mut tilt = None;
    if let Some((rotation, degrees)) = solution.level() {
        let mut candidate = solve(rotation * axes);
        if !candidate.grounded && solution.preserves_tracks(&candidate) {
            solution.keep_stronger_faces(&mut candidate, rotation);
            solution = candidate;
            tilt = Some(degrees);
        }
    }
    hull::recover_panels(&mut solution, &regions, inventory, request);
    let aligned = solution.align_measured_faces();
    if let Some((top, _, _)) = &aligned {
        recipe::retain_selected(&mut solution);
        hull::seat_on_surface(&mut solution, top, inventory, &regions);
    }
    let orientation = hull::tangents::refine(&mut solution, inventory, request, &regions);
    let Solution {
        tracks,
        diagnostics,
        surfaces,
        landmarks,
        grounded,
        axes,
    } = solution;
    let parts = proposals
        .map(|source| parts::Evidence::read(source, inventory))
        .transpose()?;
    let scene = recipe::Scene {
        parts: parts.as_ref(),
        aligned_back: aligned.as_ref().map(|(_, back, _)| back.as_str()),
        regions: &regions,
        landmarks: landmarks.as_deref().unwrap_or_default(),
        grounded,
        axes,
        basis: &basis,
        cameras: &cameras,
        request,
        inventory,
        catalog,
        surfaces,
    };
    let mut layout = recipe::assemble(tracks, diagnostics, scene)?;
    use hull::tangents::Outcome;
    if let Some(Outcome::Adjusted {
        degrees,
        previous_fit,
        previous_check,
    }) = orientation
    {
        let note = layout["assumption"].as_str().unwrap_or_default();
        layout["assumption"] = json!(format!(
            "{note} Adjusted orientation by {degrees:.1}° using two independent sets of fitting silhouettes."
        ));
        layout["orientation"] =
            json!({"degrees":degrees,"previous_fit":previous_fit,"previous_check":previous_check});
    } else if let Some(Outcome::Unchanged) = orientation {
        let note = layout["assumption"].as_str().unwrap_or_default();
        layout["assumption"] = json!(format!(
            "{note} Kept the original orientation. The fitting silhouettes and validation checks did not establish a better pose."
        ));
        layout["orientation"] = json!({"status":"unchanged"});
    }
    if let Some(degrees) = tilt {
        let note = layout["assumption"].as_str().unwrap_or_default();
        layout["assumption"] = json!(format!(
            "{note} Adjusted room level by {degrees:.1}° using matching slopes on separate horizontal surfaces."
        ));
    }
    if let Some((top, back, degrees)) = aligned {
        let note = layout["assumption"].as_str().unwrap_or_default();
        layout["assumption"]=json!(format!("{note} Room axes inferred from perpendicular surfaces {top} and {back}. Adjusted level by {degrees:.1}°."));
    }
    Ok(layout)
}

struct Fitting<'a> {
    sparse: &'a crate::reconstruction_stages::SparseReconstruction,
    cameras: &'a [crate::multi_view::RegisteredCamera],
    regions: &'a [crate::SurfaceEvidenceRegion],
    request: &'a ReconstructionRequest,
    inventory: &'a SemanticInventoryArtifact,
    catalog: &'a Catalog,
    unknown: &'a Model,
}

struct Solution<'a> {
    tracks: Vec<Track<'a>>,
    diagnostics: Vec<Value>,
    surfaces: BTreeMap<&'a str, hull::Surface>,
    landmarks: Option<Vec<[f64; 3]>>,
    grounded: bool,
    axes: M,
}

fn fit_tracks(input: Fitting<'_>, axes: M) -> Solution<'_> {
    let Fitting {
        sparse,
        regions,
        cameras,
        request,
        inventory,
        catalog,
        unknown,
    } = input;
    let f = f64::from(sparse.focal_length_pixels);
    let obs: BTreeMap<_, _> = inventory.observations.iter().map(|o| (&o.id, o)).collect();
    let mut tracks = Vec::new();
    let mut diagnostics = Vec::new();

    let mut surfaces = BTreeMap::new();
    let mut landmarks = None;
    for t in &inventory.tracks {
        let spec = catalog.find(&t.label).unwrap_or(unknown);
        let model = V::from(spec.size);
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
        let partial_frames = if spec.fit == Mode::Hull {
            let mut clipped = hull::trim_partial_ends(&mut views);
            let confidence = |frame| {
                t.observations
                    .iter()
                    .map(|id| obs[id])
                    .find(|o| o.frame_index == frame)
                    .and_then(|o| o.mask_confidence)
                    .unwrap_or_default()
            };
            clipped.extend(hull::trim_weak_ends(&mut views, confidence));
            clipped.sort_unstable();
            clipped
        } else {
            vec![]
        };
        let middle = views.len() / 2;
        let mut masks = BTreeMap::new();
        let (held, free) = if spec.fit == Mode::Hull {
            let observations = t
                .observations
                .iter()
                .map(|id| obs[id])
                .map(|o| (o.frame_index, o))
                .collect();
            let points = landmarks.get_or_insert_with(|| {
                sparse
                    .points
                    .iter()
                    .map(|p| (axes * V::new(p.x as f64, p.y as f64, p.z as f64)).into())
                    .collect::<Vec<[f64; 3]>>()
            });
            match hull::carve(
                &views,
                &observations,
                points,
                regions,
                request,
                hull::Constraints {
                    inventory: Some(inventory),
                    ..Default::default()
                },
            ) {
                Ok((fit, surface)) => {
                    for v in &views {
                        if v.frame != views[middle].frame {
                            if let Some(mask) = &observations[&v.frame].mask {
                                masks.insert(v.frame, mask);
                            }
                        }
                    }
                    surfaces.insert(t.id.as_str(), surface);
                    (views.remove(middle), fit)
                }
                Err(reason) => {
                    diagnostics.push(json!({"track":t.id,"label":t.label,"reason":reason,"partial_frames":partial_frames}));
                    continue;
                }
            }
        } else {
            // Reserve an interior frame without reducing the temporal baseline.
            let held = views.remove(if views.len() > 10 {
                views.len() / 3
            } else {
                middle
            });
            let Some(free) = fit::fit(&views, model, None, 0.15) else {
                diagnostics.push(json!({"track":t.id,"label":t.label,"reason":"need three registered masks with independent constraints"}));
                continue;
            };
            (held, free)
        };
        tracks.push(Track {
            id: &t.id,
            label: &t.label,
            spec,
            masks,
            views,
            held,
            partial_frames,
            model,
            free,
        });
    }
    let spans = tracks
        .iter()
        .filter(|t| {
            surfaces
                .get(t.id)
                .and_then(|s| s.plane.as_ref())
                .is_some_and(|p| p.span.is_some())
        })
        .map(|t| t.free.clone())
        .collect::<Vec<_>>();
    if !spans.is_empty() {
        tracks.retain(|t| {
            let Some(s) = surfaces.get(t.id) else { return true; };
            if s.plane.is_none() && spans.iter().any(|span| level::straddles(&t.free,&s.vertices,span)) {
                diagnostics.push(json!({"track":t.id,"label":t.label,"reason":"Carved body crosses an independently fitted surface"}));
                surfaces.remove(t.id);
                return false;
            }
            true
        });
    }
    let mut grounded = false;
    if tracks.iter().all(|t| t.spec.fit == Mode::Hull) {
        let bases: Vec<_> = tracks
            .iter()
            .filter(|t| surfaces[t.id].plane.is_some())
            .map(|t| t.free.center.z - t.free.size.z * 0.5)
            .collect();
        let points = landmarks.as_deref().unwrap_or_default();
        if let Some(floor) = ground::estimate(points, &bases) {
            grounded = true;
            let mut candidates = BTreeMap::new();
            for track in &inventory.tracks {
                candidates.insert(track.id.as_str(), track);
            }
            let tops = tracks
                .iter()
                .filter(|t| {
                    surfaces[t.id].plane.as_ref().is_some_and(|p| p.axis == 2)
                        && t.free.size.z <= 0.15 * t.free.size.x.min(t.free.size.y)
                })
                .map(|t| t.free.clone())
                .collect::<Vec<_>>();
            tracks.retain_mut(|t| {
                let below = |fit: &Fit| fit.center.z - fit.size.z * 0.5 < floor - fit.size.z * 0.1;
                let contact = surfaces[t.id]
                    .plane
                    .as_ref()
                    .filter(|_| !surfaces[t.id].is_prism())
                    .and_then(|plane| hull::floor_contact(&t.free, plane, floor, &tops));
                if !below(&t.free) && contact.is_none() {
                    return true;
                }
                // Validate the new surface, including its original check frame.
                let mut views = t.views.clone();
                views.insert(views.len().div_ceil(2), t.held.clone());
                let observations = candidates[t.id]
                    .observations
                    .iter()
                    .map(|id| obs[id])
                    .map(|o| (o.frame_index, o))
                    .collect();
                let result = hull::carve(
                    &views,
                    &observations,
                    points,
                    regions,
                    request,
                    hull::Constraints {
                        floor: Some(floor),
                        inventory: Some(inventory),
                        contact,
                    },
                );
                let reason = match result {
                    Ok((fit, surface)) if !below(&fit) => {
                        t.free = fit;
                        surfaces.insert(t.id, surface);
                        return true;
                    }
                    _ if !below(&t.free) => return true,
                    Ok(_) => "shape still extends below the floor".to_string(),
                    Err(reason) => reason,
                };
                surfaces.remove(t.id);
                diagnostics.push(json!({"track":t.id,"label":t.label,
                    "reason":format!("Floor constraint failed. {reason}")}));
                false
            });
            let supports = tracks
                .iter()
                .filter(|t| {
                    surfaces[t.id]
                        .plane
                        .as_ref()
                        .is_some_and(|p| p.axis == 2 && p.front_sign > 0.)
                })
                .map(|t| t.free.clone())
                .collect::<Vec<_>>();
            for t in &mut tracks {
                if let Some(surface) = surfaces
                    .get_mut(t.id)
                    .filter(|s| matches!(s.profile, Some(hull::Profile::Sweep { .. })))
                {
                    let observations = candidates[t.id]
                        .observations
                        .iter()
                        .map(|id| obs[id])
                        .map(|o| (o.frame_index, o))
                        .collect();
                    hull::attach(t, surface, &supports, points, &observations);
                }
            }
        }
    }
    Solution {
        tracks,
        diagnostics,
        surfaces,
        landmarks,
        grounded,
        axes,
    }
}

#[cfg(test)]
mod tests;
