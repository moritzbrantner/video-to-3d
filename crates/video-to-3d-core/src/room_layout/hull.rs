//! No family or nominal dimensions required. Reuse the shared carving,
//! placement validation and held-out silhouette test in the registered gauge.
use super::*;
use crate::{
    multi_view_objects as mv, object_identity::FrameCamera, placement_validation::PlacementVerdict,
    semantic_inventory::SemanticObservation,
};

pub(super) struct Surface {
    pub vertices: Vec<[f64; 3]>,
    pub faces: Vec<[u32; 3]>,
    pub check: f64,
    pub colors: Vec<[u8; 3]>,
    pub origin: crate::EvidenceOrigin,
}

pub(super) fn carve(
    views: &[View],
    observations: &BTreeMap<usize, &SemanticObservation>,
    points: &[[f64; 3]],
    request: &ReconstructionRequest,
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
    mv::reconstruct_one(
        &masks,
        points,
        false,
        &mut result,
        &frames,
        mv::Carving::Intersection,
    )?;
    let mesh = result.mesh.take().ok_or("Empty silhouette surface")?;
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
    let check = result.holdout_mask_iou.ok_or("Missing silhouette check")?;
    let sources = views
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != masks.len() / 2)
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
    let score = masks
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != masks.len() / 2)
        .map(|(_, m)| mv::mask_iou(m, &vertices, &faces))
        .sum::<f64>()
        / (masks.len() - 1) as f64;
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
            origin,
            check,
        },
    ))
}
