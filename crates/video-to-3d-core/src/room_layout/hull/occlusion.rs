//! A second segmented object can cover part of a solid. Require a separate
//! track and registered depth support in at least two fitting views.
use super::*;

pub(super) fn foreground(
    inventory: &SemanticInventoryArtifact,
    checked: &[(&SemanticObservation, &FrameCamera)],
    points: &[[f64; 3]],
    regions: &[crate::SurfaceEvidenceRegion],
    vertices: &[[f64; 3]],
    faces: &[[u32; 3]],
) -> BTreeMap<usize, Vec<bool>> {
    let tracks: BTreeMap<_, _> = inventory
        .tracks
        .iter()
        .flat_map(|t| t.observations.iter().map(move |id| (id, &t.id)))
        .collect();
    let mut candidates = BTreeMap::<_, Vec<_>>::new();
    for &(target, cam) in checked {
        let Some(main) = tracks.get(&target.id) else {
            continue;
        };
        let Some(view) = mv::View::new(cam, target) else {
            continue;
        };
        let depths = view.surface_depth(vertices, faces);
        for obs in inventory.observations.iter().filter(|o| {
            o.frame_index == cam.frame_index && o.mask_confidence.is_some_and(|c| c >= 0.8)
        }) {
            let Some(id) = tracks.get(&obs.id).filter(|id| *id != main) else {
                continue;
            };
            let Some(mask) = mv::View::new(cam, obs) else {
                continue;
            };
            if !mask.covers_part_of(&view, &depths) {
                continue;
            }
            let mut in_front = 0;
            let mut total = 0;
            for r in regions.iter().filter(|r| {
                r.origin == crate::EvidenceOrigin::GeometricMultiView
                    && (r.reference_frame == Some(cam.frame_index)
                        || r.source_frames.contains(&cam.frame_index))
            }) {
                let start = r.points.start;
                for &p in points
                    .get(start..start.saturating_add(r.points.count))
                    .unwrap_or_default()
                {
                    if let Some((observed, surface)) = mask.depth_pair(p, &depths) {
                        total += 1;
                        in_front += usize::from(observed <= surface * 1.03);
                    }
                }
            }
            if in_front >= 3 && in_front * 3 >= total * 2 {
                candidates
                    .entry(id)
                    .or_default()
                    .push((cam.frame_index, mask.into_mask()));
            }
        }
    }
    let mut hidden = BTreeMap::new();
    for masks in candidates.into_values() {
        if masks.iter().all(|(i, _)| *i == masks[0].0) {
            continue;
        }
        for (frame, mask) in masks {
            let entry = hidden
                .entry(frame)
                .or_insert_with(|| vec![false; mask.len()]);
            for (p, covered) in entry.iter_mut().zip(mask) {
                *p |= covered;
            }
        }
    }
    hidden
}
