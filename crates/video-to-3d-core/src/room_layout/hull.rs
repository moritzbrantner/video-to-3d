//! No family or nominal dimensions required. Reuse the shared carving,
//! placement validation and held-out silhouette test in the registered gauge.
use super::*;
mod atlas;
mod planar;
#[cfg(test)]
mod tests;
use crate::{
    multi_view_objects as mv, object_identity::FrameCamera, placement_validation::PlacementVerdict,
    semantic_inventory::SemanticObservation,
};

#[derive(serde::Serialize)]
pub(super) struct Plane {
    pub axis: usize,
    pub front_sign: f64,
    pub landmarks: usize,
    pub back_landmarks: usize,
}

pub(super) struct Surface {
    pub vertices: Vec<[f64; 3]>,
    pub faces: Vec<[u32; 3]>,
    pub check: f64,
    pub colors: Vec<[u8; 3]>,
    pub atlas: Option<Value>,
    pub plane: Option<Plane>,
    pub origin: crate::EvidenceOrigin,
}

// Occluders or the image edge can leave only a strip at the beginning
// or end of a track. Keep the original reserved mask out of the decision.
// Never drop interior disagreements or choose a span by its validation score.
pub(super) fn trim_partial_ends(views: &mut Vec<View>) -> Vec<usize> {
    let held = views.remove(views.len() / 2);
    let aspect = |v: &View| {
        let [l, t, r, b] = v.bounds;
        ((r - l) / (b - t)).ln()
    };
    let mut ratios = views.iter().map(aspect).collect::<Vec<_>>();
    ratios.sort_unstable_by(f64::total_cmp);
    let median = ratios[ratios.len() / 2];
    let stable = |v: &View| (aspect(v) - median).abs() <= 1.9_f64.ln();
    let first = views.iter().position(stable).unwrap();
    let last = views.iter().rposition(stable).unwrap();
    let mut removed = vec![];
    if last >= first + 2 && views[first].frame < held.frame && views[last].frame > held.frame {
        removed.extend(views.drain(..first).map(|v| v.frame));
        removed.extend(views.drain(last + 1 - first..).map(|v| v.frame));
    }
    // Shared carving reserves the middle slot. The fitting sequence itself
    // stays in capture order when a different number was clipped at each end.
    views.insert(views.len().div_ceil(2), held);
    removed
}

pub(super) fn carve(
    views: &[View],
    observations: &BTreeMap<usize, &SemanticObservation>,
    points: &[[f64; 3]],
    regions: &[crate::SurfaceEvidenceRegion],
    request: &ReconstructionRequest,
    floor: Option<f64>,
) -> Result<(Fit, Surface), String> {
    let cameras: Vec<_> = views
        .iter()
        .map(|v| FrameCamera {
            frame_index: v.frame,
            rotation: std::array::from_fn(|i| v.rotation[(i / 3, i % 3)]),
            translation: (-v.rotation * v.eye).into(),
            principal_point: v.size.map(|x| x * 0.5),
            focal_pixels: v.f,
        })
        .collect();
    let masks: Vec<_> = cameras
        .iter()
        .map(|cam| {
            mv::View::new(cam, observations[&cam.frame_index]).ok_or("Missing registered mask")
        })
        .collect::<Result<_, _>>()?;
    let mut result = mv::HullOutcome {
        views: views.iter().map(|v| v.frame).collect(),
        ..Default::default()
    };
    let frames: Vec<_> = views
        .iter()
        .map(|v| {
            let f = &request.frames[v.frame];
            (
                v.frame,
                f.width as usize,
                f.height as usize,
                f.rgba.as_slice(),
            )
        })
        .collect();
    let checked: Vec<_> = cameras
        .iter()
        .map(|cam| (observations[&cam.frame_index], cam))
        .collect();
    let attempt = mv::reconstruct_one(
        &masks,
        points,
        false,
        &mut result,
        &frames,
        mv::Carving::Intersection { floor },
    );
    let original = result.mesh.take();
    let baseline = original
        .as_ref()
        .filter(|m| m.validation.verdict != PlacementVerdict::Contradicted)
        .map(|m| (m, training_iou(&masks, &m.vertices, &m.triangles)));
    let alternative = planar::fit_solid(views, &masks, &checked, points, regions, baseline);
    let textured = alternative.and_then(|(solid, mesh, score, check)| {
        let atlas = atlas::paint(&mesh.vertices, views, &cameras, &masks, request).ok()?;
        Some((solid, mesh, score, check, atlas))
    });
    let (mesh, score, plane, atlas) = if let Some((solid, mesh, score, check, atlas)) = textured {
        result.holdout_frame = Some(views[views.len() / 2].frame);
        result.holdout_mask_iou = Some(check);
        (
            mesh,
            score,
            Some(Plane {
                axis: solid.axis,
                front_sign: solid.front_sign,
                landmarks: solid.support,
                back_landmarks: solid.back_support,
            }),
            Some(atlas),
        )
    } else {
        attempt?;
        let original_score = baseline.map_or(0., |(_, q)| q);
        let mesh = original.ok_or("Empty silhouette surface")?;
        if mesh.validation.verdict == PlacementVerdict::Contradicted {
            let reasons = mesh
                .validation
                .views
                .iter()
                .filter(|v| v.verdict == crate::placement_validation::ViewVerdict::Contradicts)
                .map(|v| format!("{} {}", v.frame_index, v.reason))
                .collect::<Vec<_>>();
            return Err(format!("{} {}", result.reason, reasons.join(", ")));
        }
        (mesh, original_score, None, None)
    };
    let check = result.holdout_mask_iou.ok_or("Missing silhouette check")?;
    let sources = views
        .iter()
        .enumerate()
        .filter(|(i, _)| plane.is_none() && *i != masks.len() / 2)
        .map(|(_, v)| observations[&v.frame]);
    let (colored, _, origin) = mv::checked_surface(
        &mesh,
        &result,
        &frames,
        sources,
        &cameras,
        mv::ColorGaps::Interpolate,
    )?;
    let colors = colored.into_iter().map(|p| [p.r, p.g, p.b]).collect();
    let mut vertices = mesh.vertices;
    let faces = mesh.triangles;
    let mut lo = V::repeat(f64::INFINITY);
    let mut hi = -lo;
    for &p in &vertices {
        lo = lo.inf(&V::from(p));
        hi = hi.sup(&V::from(p));
    }
    let size = hi - lo;
    if size.min() <= 1e-8 || !size.iter().all(|n| n.is_finite()) {
        return Err("Degenerate silhouette surface".into());
    }
    let center = (hi + lo) * 0.5;
    for p in &mut vertices {
        *p = (V::from(*p) - center).component_div(&size).into();
    }
    Ok((
        Fit {
            center,
            size,
            scale: size.max(),
            score,
            angle: 0,
        },
        Surface {
            vertices,
            faces,
            colors,
            plane,
            atlas,
            origin,
            check,
        },
    ))
}

fn training_iou(masks: &[mv::View<'_>], vertices: &[[f64; 3]], faces: &[[u32; 3]]) -> f64 {
    masks
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != masks.len() / 2)
        .map(|(_, m)| mv::mask_iou(m, vertices, faces))
        .sum::<f64>()
        / (masks.len() - 1) as f64
}
