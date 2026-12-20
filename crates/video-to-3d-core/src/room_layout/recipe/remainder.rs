//! Recover the visible difference between a rejected enclosing detection
//! and a retained object. Never replace the fitted object or its part masks.
use super::*;
use crate::{
    clean_plate::{decode, dilate, encode},
    semantic_inventory::SemanticObservation,
};

fn area(mask: &SemanticMask) -> u64 {
    mask.counts.iter().skip(1).step_by(2).sum()
}

fn nested(outer: &SemanticMask, inner: &SemanticMask) -> bool {
    if (outer.width, outer.height) != (inner.width, inner.height) {
        return false;
    }
    let inside = area(inner);
    let ratio = inside as f64 / area(outer) as f64;
    (0.4..=0.9).contains(&ratio)
        && catalog::intersection(outer, inner) as f64 >= 0.97 * inside as f64
}

// Opening suppresses slivers from registration or segmentation jitter.
// Refuse a result when most of the difference was boundary noise.
fn difference(outer: &SemanticMask, inner: &SemanticMask) -> Option<SemanticMask> {
    let [l, t, r, b] = outer.foreground_bounds()?;
    let radius = (0.02 * (r - l).min(b - t)).round().max(1.) as u32;
    let (w, h) = (outer.width, outer.height);
    let mut background = decode(outer);
    for (p, covered) in background.iter_mut().zip(decode(inner)) {
        *p = !*p || covered;
    }
    let before = background.iter().filter(|&&b| !b).count();
    let mut interior = dilate(w, h, &background, radius);
    for p in &mut interior {
        *p = !*p;
    }
    let mut opened = dilate(w, h, &interior, radius);
    for (p, outside) in opened.iter_mut().zip(background) {
        *p &= !outside;
    }
    let mask = encode(w, h, &opened);
    (before > 0 && area(&mask) * 4 >= before as u64 * 3).then_some(mask)
}

pub(super) struct Recovery<'a> {
    pub track: Track<'a>,
    pub surface: hull::Surface,
    pub inner: &'a str,
    pub sources: Vec<String>,
}

pub(super) fn recover<'a>(
    accepted: &[Candidate<'a>],
    inventory: &'a SemanticInventoryArtifact,
    evidence: &backing::Evidence,
    diagnostics: &mut [Value],
) -> Vec<Recovery<'a>> {
    let by_id: BTreeMap<_, _> = inventory.observations.iter().map(|o| (&o.id, o)).collect();
    let mut recovered = vec![];
    for track in &inventory.tracks {
        if accepted.iter().any(|a| a.track.id == track.id) {
            continue;
        }
        let outer: BTreeMap<_, _> = track
            .observations
            .iter()
            .map(|id| by_id[id])
            .filter(|o| o.mask_confidence.is_some_and(|c| c >= 0.5))
            .map(|o| (o.frame_index, o))
            .collect();
        let mut candidates = accepted.iter().filter(|a| {
            let mut count = 0;
            for (frame, inner) in &a.track.masks {
                if let Some(mask) = outer.get(frame).and_then(|o| o.mask.as_ref()) {
                    if !nested(mask, inner) {
                        return false;
                    }
                    count += 1;
                }
            }
            count >= 3
        });
        let Some(parent) = candidates.next() else {
            continue;
        };
        if candidates.next().is_some() {
            continue;
        }
        let inner = parent.track;
        let Some(row) = diagnostics.iter_mut().find(|d| d["track"] == track.id) else {
            continue;
        };
        let source = inventory.tracks.iter().find(|t| t.id == inner.id);
        let held = source
            .and_then(|t| {
                t.observations
                    .iter()
                    .map(|id| by_id[id])
                    .find(|o| o.frame_index == inner.held.frame)
            })
            .and_then(|o| o.mask.as_ref());
        let attempt = solve(track, &outer, inner, held, evidence, accepted);
        match attempt {
            Ok(extra) => {
                let candidate = hull_candidate(&extra.track, evidence.scale, extra.surface.check);
                if !candidate.supported()
                    || accepted.iter().any(|a| candidate.overlaps(a))
                    || recovered.iter().any(|prior: &Recovery| {
                        candidate.overlaps(&hull_candidate(
                            &prior.track,
                            evidence.scale,
                            prior.surface.check,
                        ))
                    })
                {
                    row["remainder_error"] = json!("Weak or overlapping mask difference");
                } else {
                    recovered.push(extra);
                }
            }
            Err(reason) => row["remainder_error"] = json!(reason),
        }
    }
    recovered
}

// A displaced copy can pass the 3D overlap check. Also reject a mask
// that another accepted track already explains in multiple fitting views.
fn already_seen<'a>(
    masks: impl Iterator<Item = (usize, &'a SemanticMask)>,
    other: &BTreeMap<usize, &SemanticMask>,
) -> bool {
    masks
        .filter(|(frame, mask)| {
            other
                .get(frame)
                .is_some_and(|seen| catalog::intersection(mask, seen) * 2 >= area(mask))
        })
        .take(2)
        .count()
        == 2
}

fn solve<'a>(
    track: &'a crate::semantic_inventory::SemanticTrack,
    outer: &BTreeMap<usize, &SemanticObservation>,
    inner: &'a Track<'a>,
    held: Option<&SemanticMask>,
    evidence: &backing::Evidence,
    accepted: &[Candidate],
) -> Result<Recovery<'a>, String> {
    let check = inner.held.frame;
    let held = held.ok_or("Missing check mask")?;
    if !outer.contains_key(&check) {
        return Err("No shared check camera".into());
    }
    let mut observations = Vec::new();
    let mut views = vec![];
    for v in inner.views.iter().chain([&inner.held]) {
        let Some(&o) = outer.get(&v.frame) else {
            continue;
        };
        let full = o.mask.as_ref().ok_or("Missing enclosing mask")?;
        let inside = if v.frame == check {
            held
        } else {
            *inner.masks.get(&v.frame).ok_or("Missing inner mask")?
        };
        if !nested(full, inside) {
            return Err("Inconsistent containment".into());
        }
        let mask = difference(full, inside).ok_or("Unstable mask difference")?;
        let bbox = mask.foreground_bounds().ok_or("Empty mask difference")?;
        observations.push(SemanticObservation {
            id: o.id.clone(),
            frame_index: v.frame,
            label: o.label.clone(),
            bbox,
            mask: Some(mask),
            detection_confidence: o.detection_confidence,
            mask_confidence: None,
        });
        views.push(View {
            bounds: bbox,
            ..v.clone()
        });
    }
    let held = views
        .pop()
        .filter(|v| v.frame == check)
        .ok_or("No shared check camera")?;

    for other in accepted.iter().filter(|a| a.track.id != inner.id) {
        let fit = observations
            .iter()
            .filter(|o| o.frame_index != check)
            .filter_map(|o| Some((o.frame_index, o.mask.as_ref()?)));
        if already_seen(fit, &other.track.masks) {
            return Err(format!(
                "Mask difference already covered by {}",
                other.track.id
            ));
        }
    }
    // Undo room normalization before entering the shared geometry checks.
    let mut registered = views.clone();
    registered.insert(views.len().div_ceil(2), held.clone());
    let offset = V::z() * evidence.floor;
    for v in &mut registered {
        v.eye = (v.eye + offset) * evidence.scale;
    }
    let observations: BTreeMap<_, _> = observations.iter().map(|o| (o.frame_index, o)).collect();
    let (mut free, surface) = hull::carve(
        &registered,
        &observations,
        evidence.landmarks,
        evidence.regions,
        evidence.request,
        Default::default(),
    )?;
    free.center -= offset * evidence.scale;
    // Keep the duplicate check conservative. Disjoint pixels alone
    // cannot license an overlapping second solid from the same masks.
    let track = Track {
        id: &track.id,
        label: &track.label,
        spec: inner.spec,
        model: inner.model,
        masks: BTreeMap::new(),
        views,
        held,
        partial_frames: vec![],
        free,
    };
    Ok(Recovery {
        track,
        surface,
        inner: inner.id,
        sources: observations.values().map(|o| o.id.clone()).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn mask(f: impl Fn(usize, usize) -> bool) -> SemanticMask {
        encode(
            120,
            100,
            &(0..12000).map(|i| f(i % 120, i / 120)).collect::<Vec<_>>(),
        )
    }

    #[test]
    fn keeps_an_adjacent_strip_and_a_curved_surround_without_copying_the_inside() {
        let outer = mask(|x, y| (10..110).contains(&x) && (10..90).contains(&y));
        let inner = mask(|x, y| (11..110).contains(&x) && (30..90).contains(&y));
        assert!(nested(&outer, &inner));
        let strip = difference(&outer, &inner).unwrap();
        assert_eq!(strip.foreground_bounds(), Some([10., 10., 110., 30.]));
        assert_eq!(area(&strip), 2000);
        let circle = |x: usize, y: usize| x.abs_diff(60).pow(2) + y.abs_diff(50).pow(2);
        let outer = mask(|x, y| circle(x, y) < 40 * 40);
        let inner = mask(|x, y| circle(x, y) < 30 * 30);
        assert!(nested(&outer, &inner));
        let ring = difference(&outer, &inner).unwrap();
        assert_eq!(catalog::intersection(&inner, &ring), 0);
        assert_eq!(catalog::intersection(&outer, &ring), area(&ring));
        assert!(area(&ring) > 2000);
    }

    #[test]
    fn rejects_displaced_and_near_duplicate_masks_and_boundary_noise() {
        let outer = mask(|x, y| (10..110).contains(&x) && (10..90).contains(&y));
        assert!(!nested(&outer, &outer));
        assert!(!nested(&outer, &mask(|x, y| x < 65 && y < 75)));
        let noisy = mask(|x, y| (10..110).contains(&x) && (10..90).contains(&y) && x % 5 != 0);
        assert!(nested(&outer, &noisy));
        assert!(difference(&outer, &noisy).is_none());
    }

    #[test]
    fn two_views_must_already_explain_the_remaining_pixels_to_veto_a_displaced_copy() {
        let part = mask(|x, _| x < 40);
        let other = mask(|x, _| x < 30);
        let adjacent = mask(|x, _| x >= 40);
        let previous = BTreeMap::from([(0, &other), (1, &adjacent), (3, &other)]);
        assert!(!already_seen(
            [(0, &part), (1, &part), (2, &part)].into_iter(),
            &previous
        ));
        assert!(already_seen(
            [(0, &part), (1, &part), (3, &part)].into_iter(),
            &previous
        ));
    }
}
