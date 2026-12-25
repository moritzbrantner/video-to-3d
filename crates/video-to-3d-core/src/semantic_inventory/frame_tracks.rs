//! Semantic inventory from per-frame detections (#214, Atlas 8.8).
//!
//! Some runtimes (the in-browser WebGPU provider) run Grounding DINO and the
//! SAM 2.1 image model per frame but have no SAM 2.1 video predictor to
//! propagate masks. They hand over only labelled boxes and masks; Rust links
//! them into candidate tracks by mask overlap between neighbouring analyzed
//! frames, records the same weak/missing gaps the sidecar does, and validates
//! the result with the shared [`SemanticInventoryArtifact`] rules. Tracks
//! remain fallible association evidence, never proof of one 3D object.
use super::*;

/// A link needs at least this mask IoU with the track's previous member.
pub const FRAME_TRACK_IOU: f64 = 0.5;
/// A track may skip at most this many analyzed frames between two members.
pub const FRAME_TRACK_MAX_GAP: usize = 2;
/// Masks whose predicted IoU is below this are kept but reported weak.
pub const FRAME_WEAK_MASK: f64 = 0.5;

/// What a per-frame runtime produced.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum FrameDetections {
    Available {
        models: Vec<SemanticModel>,
        runtime: SemanticRuntime,
        observations: Vec<SemanticObservation>,
        measurements: Option<SemanticMeasurements>,
    },
    Unavailable {
        reason: String,
    },
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameProvider {
    pub id: String,
    pub revision: String,
}

/// The offered frames, the vocabulary actually used and the runtime's answer.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameDetectionRequest {
    pub provider: FrameProvider,
    pub vocabulary: SemanticVocabulary,
    pub frames: Vec<SemanticFrame>,
    pub detections: FrameDetections,
}

impl SemanticMask {
    /// Row-major foreground pixels of a validated mask.
    fn foreground(&self) -> Vec<bool> {
        let mut pixels = Vec::with_capacity((self.width as usize) * (self.height as usize));
        for (index, &run) in self.counts.iter().enumerate() {
            pixels.extend(std::iter::repeat_n(index % 2 == 1, run as usize));
        }
        pixels
    }
}

fn iou(first: &[bool], second: &[bool]) -> f64 {
    let (mut both, mut either) = (0_u64, 0_u64);
    for (&a, &b) in first.iter().zip(second) {
        both += u64::from(a && b);
        either += u64::from(a || b);
    }
    if either == 0 {
        0.0
    } else {
        both as f64 / either as f64
    }
}

/// [`SemanticInventoryArtifact::from_frame_detections`] over JSON documents,
/// for the browser adapter.
pub fn frame_detections_document(request: &str) -> Result<String, String> {
    let request: FrameDetectionRequest = serde_json::from_str(request)
        .map_err(|error| format!("semantic frame detections: {error}"))?;
    SemanticInventoryArtifact::from_frame_detections(request).map(|artifact| artifact.to_json())
}

impl SemanticInventoryArtifact {
    /// Build and validate an inventory from per-frame detections.
    pub fn from_frame_detections(request: FrameDetectionRequest) -> Result<Self, String> {
        let FrameDetectionRequest {
            provider,
            vocabulary,
            frames,
            detections,
        } = request;
        let mut artifact = Self {
            schema_version: SEMANTIC_INVENTORY_SCHEMA_VERSION,
            status: SegmentationStatus::Unavailable,
            unavailable_reason: None,
            provider: SemanticProvider {
                id: provider.id,
                revision: provider.revision,
                models: Vec::new(),
                runtime: None,
            },
            vocabulary,
            frames,
            observations: Vec::new(),
            tracks: Vec::new(),
            uncertainties: Vec::new(),
            measurements: None,
            review: None,
        };
        match detections {
            FrameDetections::Unavailable { reason } => artifact.unavailable_reason = Some(reason),
            FrameDetections::Available {
                models,
                runtime,
                observations,
                measurements,
            } => {
                artifact.status = SegmentationStatus::Available;
                artifact.provider.models = models;
                artifact.provider.runtime = Some(runtime);
                artifact.observations = observations;
                artifact.measurements = measurements;
                // Masks must be valid before they are decoded for linking.
                artifact.validate()?;
                artifact.link_frame_tracks();
            }
        }
        artifact.validate()?;
        Ok(artifact)
    }

    /// Greedy, deterministic linking: the most confident unassigned masked
    /// detection seeds a track, which then extends forward and backward
    /// through analyzed frames to the best-overlapping unassigned detection
    /// of the same label, comparing against the track's nearest member.
    fn link_frame_tracks(&mut self) {
        let mut order: Vec<usize> = self.frames.iter().map(|f| f.frame_index).collect();
        order.sort_unstable();
        let position = |frame: usize| order.binary_search(&frame).ok();
        let masks: Vec<Option<Vec<bool>>> = self
            .observations
            .iter()
            .map(|o| o.mask.as_ref().map(SemanticMask::foreground))
            .collect();
        let mut seeds: Vec<usize> = (0..self.observations.len())
            .filter(|&i| masks[i].is_some())
            .collect();
        seeds.sort_by(|&a, &b| {
            let (a, b) = (&self.observations[a], &self.observations[b]);
            b.detection_confidence
                .total_cmp(&a.detection_confidence)
                .then_with(|| a.id.cmp(&b.id))
        });
        let mut assigned = vec![false; self.observations.len()];
        let mut tracks = Vec::new();
        for seed in seeds {
            if assigned[seed] {
                continue;
            }
            let Some(start) = position(self.observations[seed].frame_index) else {
                continue;
            };
            let label = &self.observations[seed].label;
            let mut members = vec![seed];
            let mut overlaps = Vec::new();
            assigned[seed] = true;
            for forward in [true, false] {
                let (mut end, mut at) = (seed, start);
                loop {
                    let mut best: Option<(f64, usize, usize)> = None;
                    for step in 1..=FRAME_TRACK_MAX_GAP + 1 {
                        let next = if forward {
                            at + step
                        } else if let Some(next) = at.checked_sub(step) {
                            next
                        } else {
                            break;
                        };
                        let Some(&frame) = order.get(next) else {
                            break;
                        };
                        for (other, observation) in self.observations.iter().enumerate() {
                            if assigned[other]
                                || observation.frame_index != frame
                                || observation.label != *label
                            {
                                continue;
                            }
                            let (Some(a), Some(b)) = (&masks[end], &masks[other]) else {
                                continue;
                            };
                            let overlap = iou(a, b);
                            if overlap >= FRAME_TRACK_IOU
                                && best.is_none_or(|(value, _, _)| overlap > value)
                            {
                                best = Some((overlap, other, next));
                            }
                        }
                        if best.is_some() {
                            break;
                        }
                    }
                    let Some((overlap, other, next)) = best else {
                        break;
                    };
                    assigned[other] = true;
                    members.push(other);
                    overlaps.push(overlap);
                    (end, at) = (other, next);
                }
            }
            if members.len() > 1 {
                members.sort_by_key(|&m| self.observations[m].frame_index);
                tracks.push((label.clone(), members, overlaps));
            }
        }

        for observation in &self.observations {
            let reason = match observation.mask_confidence {
                None => "SAM 2.1 produced no mask inside the detection box".to_owned(),
                Some(score) if score < FRAME_WEAK_MASK => {
                    format!("SAM 2.1 predicted mask IoU {score:.2} is below {FRAME_WEAK_MASK}")
                }
                Some(_) => continue,
            };
            self.uncertainties.push(SemanticUncertainty {
                kind: UncertaintyKind::Weak,
                frame_index: observation.frame_index,
                label: observation.label.clone(),
                observation: Some(observation.id.clone()),
                reason,
            });
        }
        for (number, (label, members, overlaps)) in tracks.into_iter().enumerate() {
            let id = format!("track-{number}");
            let seen: BTreeSet<usize> = members
                .iter()
                .map(|&m| self.observations[m].frame_index)
                .collect();
            let (first, last) = (
                position(*seen.first().unwrap_or(&0)).unwrap_or(0),
                position(*seen.last().unwrap_or(&0)).unwrap_or(0),
            );
            for &frame in &order[first..=last] {
                if !seen.contains(&frame) {
                    self.uncertainties.push(SemanticUncertainty {
                        kind: UncertaintyKind::Missing,
                        frame_index: frame,
                        label: label.clone(),
                        observation: None,
                        reason: format!("{id} has no linked detection in this frame"),
                    });
                }
            }
            self.tracks.push(SemanticTrack {
                id,
                label,
                observations: members
                    .iter()
                    .map(|&m| self.observations[m].id.clone())
                    .collect(),
                association_confidence: (overlaps.iter().sum::<f64>() / overlaps.len() as f64)
                    .clamp(0.0, 1.0),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const W: u32 = 8;
    const H: u32 = 4;

    /// A mask covering columns `x0..x1` of every row.
    fn columns(x0: u64, x1: u64) -> serde_json::Value {
        let mut counts = Vec::new();
        let mut background = 0;
        for _ in 0..H {
            counts.push(background + x0);
            counts.push(x1 - x0);
            background = u64::from(W) - x1;
        }
        counts.push(background);
        json!({"encoding": "rle_row_major", "width": W, "height": H, "counts": counts})
    }

    fn observation(
        id: &str,
        frame: usize,
        label: &str,
        x0: u64,
        x1: u64,
        score: f64,
    ) -> serde_json::Value {
        json!({"id": id, "frame_index": frame, "label": label,
            "bbox": [x0 as f64, 0.0, x1 as f64, f64::from(H)], "detection_confidence": score,
            "mask": columns(x0, x1), "mask_confidence": 0.9})
    }

    fn request(frames: &[usize], observations: Vec<serde_json::Value>) -> FrameDetectionRequest {
        let hash = ContentHash::of_bytes(&[0]);
        serde_json::from_value(json!({
            "provider": {"id": "grounded-sam", "revision": "1"},
            "vocabulary": {"source": "default", "terms": ["box", "toy"]},
            "frames": frames.iter().map(|&i| json!({"frame_index": i, "width": W, "height": H, "content_hash": hash})).collect::<Vec<_>>(),
            "detections": {"status": "available",
                "models": [{"role": "detector", "id": "d", "version": "1", "url": "https://example.invalid/d"}],
                "runtime": {"name": "transformers.js", "version": "4", "device": "webgpu", "device_name": null},
                "observations": observations, "measurements": {"elapsed_seconds": 1.0, "peak_gpu_memory_bytes": null}}
        }))
        .unwrap()
    }

    #[test]
    fn links_overlapping_same_label_masks_across_neighbouring_frames() {
        let artifact = SemanticInventoryArtifact::from_frame_detections(request(
            &[0, 1, 2],
            vec![
                observation("a0", 0, "box", 1, 4, 0.6),
                observation("a1", 1, "box", 1, 5, 0.9),
                observation("a2", 2, "box", 2, 5, 0.7),
                // Same place, other label: never linked.
                observation("t1", 1, "toy", 1, 5, 0.8),
                // Same label, no overlap: its own candidate.
                observation("b2", 2, "box", 6, 8, 0.5),
            ],
        ))
        .unwrap();
        assert_eq!(artifact.status, SegmentationStatus::Available);
        assert_eq!(artifact.tracks.len(), 1);
        let track = &artifact.tracks[0];
        assert_eq!(track.observations, ["a0", "a1", "a2"]);
        assert!((track.association_confidence - 0.75).abs() < 1e-9);
        assert!(artifact.uncertainties.is_empty());
    }

    #[test]
    fn bridges_short_gaps_and_records_them_missing() {
        let artifact = SemanticInventoryArtifact::from_frame_detections(request(
            &[0, 3, 5, 9, 12],
            vec![
                observation("a", 0, "box", 1, 4, 0.9),
                observation("b", 9, "box", 1, 4, 0.8),
                observation("c", 12, "box", 1, 4, 0.7),
            ],
        ))
        .unwrap();
        // 0 -> 9 skips two analyzed frames (3, 5): allowed and reported missing.
        assert_eq!(artifact.tracks[0].observations, ["a", "b", "c"]);
        let missing: Vec<usize> = artifact
            .uncertainties
            .iter()
            .filter(|u| u.kind == UncertaintyKind::Missing)
            .map(|u| u.frame_index)
            .collect();
        assert_eq!(missing, [3, 5]);
    }

    #[test]
    fn does_not_link_beyond_the_gap_limit() {
        let artifact = SemanticInventoryArtifact::from_frame_detections(request(
            &[0, 1, 2, 3, 4],
            vec![
                observation("a", 0, "box", 1, 4, 0.9),
                observation("b", 4, "box", 1, 4, 0.8),
            ],
        ))
        .unwrap();
        assert!(artifact.tracks.is_empty());
    }

    #[test]
    fn reports_weak_and_maskless_detections() {
        let mut weak = observation("w", 0, "toy", 1, 3, 0.9);
        weak["mask_confidence"] = json!(0.2);
        let mut bare = observation("n", 0, "box", 4, 6, 0.9);
        bare["mask"] = json!(null);
        bare["mask_confidence"] = json!(null);
        let artifact =
            SemanticInventoryArtifact::from_frame_detections(request(&[0], vec![weak, bare]))
                .unwrap();
        let weak: Vec<_> = artifact
            .uncertainties
            .iter()
            .map(|u| (u.kind, u.observation.as_deref().unwrap()))
            .collect();
        assert_eq!(
            weak,
            [(UncertaintyKind::Weak, "w"), (UncertaintyKind::Weak, "n")]
        );
    }

    #[test]
    fn records_honest_unavailability_and_rejects_invalid_evidence() {
        let mut unavailable = request(&[0], Vec::new());
        unavailable.detections = FrameDetections::Unavailable {
            reason: "WebGPU is not available in this browser".into(),
        };
        let artifact = SemanticInventoryArtifact::from_frame_detections(unavailable).unwrap();
        assert_eq!(artifact.status, SegmentationStatus::Unavailable);
        assert!(artifact.observations.is_empty());

        let mut outside = observation("o", 0, "box", 1, 4, 0.9);
        outside["bbox"] = json!([5.0, 0.0, 8.0, 4.0]);
        let error = SemanticInventoryArtifact::from_frame_detections(request(&[0], vec![outside]))
            .unwrap_err();
        assert!(error.contains("outside its box"), "{error}");
        let error = SemanticInventoryArtifact::from_frame_detections(request(
            &[0],
            vec![observation("o", 0, "chair", 1, 4, 0.9)],
        ))
        .unwrap_err();
        assert!(error.contains("not in the vocabulary"), "{error}");
    }
}
