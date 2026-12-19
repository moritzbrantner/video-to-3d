use super::*;
use crate::{object_catalog::review_shape, object_identity::ObservationIndex};

pub(super) fn colors(
    a: &Candidate,
    inventory: &SemanticInventoryArtifact,
    request: &ReconstructionRequest,
) -> Result<Value, String> {
    let (mut vertices, faces) = review_shape(&a.track.spec.builder)?;
    let track = inventory
        .tracks
        .iter()
        .find(|t| t.id == a.track.id)
        .ok_or("Missing source track")?;
    let mut samples = vec![None; vertices.len()];
    let center = a.base + V::z() * a.dims.z * 0.5;
    for v in &a.track.views {
        let Some(obs) = inventory
            .observations
            .iter()
            .find(|o| o.frame_index == v.frame && track.observations.contains(&o.id))
        else {
            continue;
        };
        let mask = ObservationIndex::new(obs);
        let image = &request.frames[v.frame];
        for (i, &vertex) in vertices.iter().enumerate() {
            let local = V::from(vertex);
            let world = center + local.component_mul(&a.dims);
            let incidence = local.normalize().dot(&(v.eye - world).normalize());
            if incidence < 0.12 {
                continue;
            }
            let p = v.rotation * (world - v.eye);
            if p.z <= 0. {
                continue;
            }
            let xy = [0, 1].map(|j| v.size[j] / 2. + p[j] * v.f / p.z);
            if !mask.contains(xy) {
                continue;
            }
            let j = 4 * (xy[1] as usize * image.width as usize + xy[0] as usize);
            let rgb: [u8; 3] = image.rgba[j..j + 3]
                .try_into()
                .map_err(|_| "Invalid color")?;
            if samples[i].is_none_or(|(weight, _)| incidence > weight) {
                samples[i] = Some((incidence, rgb));
            }
        }
    }
    let observed: Vec<_> = samples.iter().flatten().map(|(_, rgb)| *rgb).collect();
    if observed.is_empty() {
        return Err("No visible colors inside fitted masks".into());
    }
    let fallback = [0, 1, 2].map(|k| {
        (observed.iter().map(|c| usize::from(c[k])).sum::<usize>() / observed.len()) as u8
    });
    let colors: Vec<_> = samples
        .iter()
        .map(|s| s.map_or(fallback, |(_, rgb)| rgb))
        .collect();
    for p in &mut vertices {
        *p = (V::from(*p).component_mul(&a.dims) + V::z() * a.dims.z * 0.5).into();
    }
    Ok(json!({"vertices":vertices,"faces":faces,"colors":colors}))
}
