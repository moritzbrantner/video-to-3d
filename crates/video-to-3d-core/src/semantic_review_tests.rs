use super::*;
use crate::semantic_inventory::{
    MaskEncoding, SemanticFrame, SemanticModel, SemanticModelRole, SemanticObservation,
    SemanticProvider, SemanticRuntime, SemanticUncertainty, SemanticVocabulary, UncertaintyKind,
    VocabularySource, SEMANTIC_INVENTORY_SCHEMA_VERSION,
};

const W: u32 = 8;
const H: u32 = 6;

/// Row-major RLE of the half-open pixel rectangle.
fn rect(x0: u32, y0: u32, x1: u32, y1: u32) -> SemanticMask {
    let mut counts = Vec::new();
    let mut run = 0u64;
    let mut foreground = false;
    for y in 0..H {
        for x in 0..W {
            let inside = x >= x0 && x < x1 && y >= y0 && y < y1;
            if inside != foreground {
                counts.push(run);
                run = 0;
                foreground = inside;
            }
            run += 1;
        }
    }
    counts.push(run);
    SemanticMask {
        encoding: MaskEncoding::RleRowMajor,
        width: W,
        height: H,
        counts,
    }
}

fn observation(id: &str, frame: usize, label: &str) -> SemanticObservation {
    SemanticObservation {
        id: id.into(),
        frame_index: frame,
        label: label.into(),
        bbox: [1.0, 1.0, 4.0, 4.0],
        detection_confidence: 0.6,
        mask: Some(rect(1, 1, 4, 4)),
        mask_confidence: Some(0.4),
    }
}

fn track(id: &str, label: &str, members: &[&str]) -> SemanticTrack {
    SemanticTrack {
        id: id.into(),
        label: label.into(),
        observations: members.iter().map(|m| m.to_string()).collect(),
        association_confidence: 0.5,
    }
}

fn inventory() -> SemanticInventoryArtifact {
    SemanticInventoryArtifact {
        schema_version: SEMANTIC_INVENTORY_SCHEMA_VERSION,
        status: SegmentationStatus::Available,
        unavailable_reason: None,
        provider: SemanticProvider {
            id: "double".into(),
            revision: "1".into(),
            models: vec![SemanticModel {
                role: SemanticModelRole::Detector,
                id: "d".into(),
                version: "1".into(),
                url: "https://example.invalid/d".into(),
            }],
            runtime: Some(SemanticRuntime {
                name: "double".into(),
                version: "1".into(),
                device: "cpu".into(),
                device_name: None,
            }),
        },
        vocabulary: SemanticVocabulary {
            source: VocabularySource::Project,
            terms: vec!["chair".into(), "table".into(), "toy".into()],
        },
        frames: (0..3)
            .map(|frame_index| SemanticFrame {
                frame_index,
                width: W,
                height: H,
                content_hash: ContentHash::of_bytes(&[frame_index as u8]),
            })
            .collect(),
        observations: vec![
            observation("a", 0, "chair"),
            observation("b", 1, "chair"),
            observation("c", 1, "table"),
            observation("d", 2, "table"),
            observation("e", 2, "toy"),
        ],
        tracks: vec![
            track("t1", "chair", &["a", "b"]),
            track("t2", "table", &["c", "d"]),
        ],
        uncertainties: vec![SemanticUncertainty {
            kind: UncertaintyKind::Ambiguous,
            frame_index: 1,
            label: "chair".into(),
            observation: Some("b".into()),
            reason: "two chairs overlap".into(),
        }],
        measurements: None,
        review: None,
    }
}

fn corrections(list: Vec<SemanticCorrection>) -> SemanticCorrections {
    SemanticCorrections {
        schema_version: SEMANTIC_CORRECTIONS_SCHEMA_VERSION,
        source_inventory: inventory_identity(&inventory()),
        corrections: list,
    }
}

fn get<'a>(inventory: &'a SemanticInventoryArtifact, id: &str) -> &'a SemanticObservation {
    inventory.observations.iter().find(|o| o.id == id).unwrap()
}

#[test]
fn no_corrections_pass_provider_evidence_through_unchanged() {
    let source = inventory();
    assert_eq!(
        apply_corrections(&source, &corrections(vec![])).unwrap(),
        source
    );
}

#[test]
fn identity_mask_and_association_corrections_keep_provenance() {
    let source = inventory();
    let reviewed = apply_corrections(
        &source,
        &corrections(vec![
            // The table track is really a chair...
            SemanticCorrection::Relabel {
                observation: "c".into(),
                label: "chair".into(),
            },
            // ...and frame 1's provider chair is that chair's partner, not `a`'s.
            SemanticCorrection::Detach {
                observation: "b".into(),
            },
            SemanticCorrection::ReplaceMask {
                observation: "a".into(),
                mask: rect(2, 1, 6, 5),
            },
            SemanticCorrection::Associate {
                observation: "a".into(),
                with: "c".into(),
            },
            SemanticCorrection::Reject {
                observation: "e".into(),
            },
        ]),
    )
    .unwrap();
    reviewed.validate().unwrap();
    // Identity: the whole table track became a chair.
    assert_eq!(get(&reviewed, "c").label, "chair");
    assert_eq!(get(&reviewed, "d").label, "chair");
    // Mask: replaced, box tightened, user-asserted.
    let a = get(&reviewed, "a");
    assert_eq!(a.mask, Some(rect(2, 1, 6, 5)));
    assert_eq!(a.bbox, [2.0, 1.0, 6.0, 5.0]);
    assert_eq!(a.mask_confidence, Some(USER_MASK_CONFIDENCE));
    // Association: `a` left t1 (now only `b`... which was detached, so t1 is
    // gone) and joined t2 in frame order.
    assert!(reviewed.tracks.iter().all(|t| t.id != "t1"));
    let t2 = reviewed.tracks.iter().find(|t| t.id == "t2").unwrap();
    assert_eq!(t2.observations, ["a", "c", "d"]);
    assert_eq!(t2.label, "chair");
    assert_eq!(t2.association_confidence, USER_ASSOCIATION_CONFIDENCE);
    // Rejected detection is gone with its own uncertainties; others stay,
    // so ambiguous evidence is never silently promoted.
    assert!(reviewed.observations.iter().all(|o| o.id != "e"));
    assert_eq!(reviewed.uncertainties, source.uncertainties);
    // Unrelated evidence is unchanged.
    assert_eq!(get(&reviewed, "b").mask, get(&source, "b").mask);
    assert_eq!(reviewed.frames, source.frames);
    let review = reviewed.review.as_ref().unwrap();
    assert_eq!(review.source_inventory, inventory_identity(&source));
    assert_eq!(review.corrected_observations, ["a", "b", "c", "d"]);
    assert_eq!(review.rejected_observations, ["e"]);
    assert_eq!(review.corrected_tracks, ["t2"]);
    // The provider inventory is never modified.
    assert_eq!(source, inventory());
}

#[test]
fn associating_untracked_observations_creates_a_review_track() {
    let reviewed = apply_corrections(
        &inventory(),
        &corrections(vec![SemanticCorrection::Associate {
            observation: "b".into(),
            with: "e".into(),
        }]),
    )
    .unwrap();
    let created = reviewed
        .tracks
        .iter()
        .find(|t| t.id == format!("{REVIEW_TRACK_PREFIX}e"))
        .unwrap();
    assert_eq!(created.observations, ["b", "e"]);
    assert_eq!(created.label, "toy");
    assert_eq!(get(&reviewed, "b").label, "toy");
    assert_eq!(
        reviewed
            .tracks
            .iter()
            .find(|t| t.id == "t1")
            .unwrap()
            .observations,
        ["a"]
    );
}

#[test]
fn applying_twice_is_deterministic() {
    let list = corrections(vec![
        SemanticCorrection::Associate {
            observation: "a".into(),
            with: "d".into(),
        },
        SemanticCorrection::Relabel {
            observation: "a".into(),
            label: "toy".into(),
        },
    ]);
    let first = apply_corrections(&inventory(), &list).unwrap().to_json();
    let second = apply_corrections(&inventory(), &list).unwrap().to_json();
    assert_eq!(first, second);
    let round_trip =
        SemanticCorrections::from_json(&serde_json::to_string(&list).unwrap()).unwrap();
    assert_eq!(round_trip, list);
}

#[test]
fn corrections_that_do_not_fit_the_evidence_fail_closed() {
    let refuse = |list: Vec<SemanticCorrection>, wanted: &str| {
        let error = apply_corrections(&inventory(), &corrections(list)).unwrap_err();
        assert!(error.contains(wanted), "{error}");
    };
    refuse(
        vec![SemanticCorrection::Relabel {
            observation: "zz".into(),
            label: "chair".into(),
        }],
        "unknown observation zz",
    );
    refuse(
        vec![SemanticCorrection::Relabel {
            observation: "a".into(),
            label: "sofa".into(),
        }],
        "not one of the detection vocabulary terms",
    );
    // `c` already holds frame 1 on t2.
    refuse(
        vec![
            SemanticCorrection::Associate {
                observation: "b".into(),
                with: "d".into(),
            },
            SemanticCorrection::Associate {
                observation: "c".into(),
                with: "b".into(),
            },
        ],
        "already has an object in frame 2",
    );
    let mut wrong_size = rect(1, 1, 2, 2);
    wrong_size.width = 4;
    refuse(
        vec![SemanticCorrection::ReplaceMask {
            observation: "a".into(),
            mask: wrong_size,
        }],
        "is 4x6 for a 8x6 frame",
    );
    refuse(
        vec![SemanticCorrection::ReplaceMask {
            observation: "a".into(),
            mask: SemanticMask {
                encoding: MaskEncoding::RleRowMajor,
                width: W,
                height: H,
                counts: vec![u64::from(W * H)],
            },
        }],
        "is empty",
    );
    refuse(
        vec![SemanticCorrection::Detach {
            observation: "e".into(),
        }],
        "is not on a track",
    );
    refuse(
        vec![
            SemanticCorrection::Reject {
                observation: "a".into(),
            },
            SemanticCorrection::Detach {
                observation: "a".into(),
            },
        ],
        "unknown observation a",
    );
    // Corrections of other evidence are never reinterpreted.
    let mut stale = corrections(vec![SemanticCorrection::Reject {
        observation: "a".into(),
    }]);
    stale.source_inventory = ContentHash::of_bytes(b"other detections");
    let error = apply_corrections(&inventory(), &stale).unwrap_err();
    assert!(error.contains("different object detections"), "{error}");
}

#[test]
fn unavailable_detection_has_nothing_to_correct() {
    let mut source = inventory();
    source.status = SegmentationStatus::Unavailable;
    source.unavailable_reason = Some("no CUDA GPU".into());
    source.observations.clear();
    source.tracks.clear();
    source.uncertainties.clear();
    let mut list = corrections(vec![SemanticCorrection::Reject {
        observation: "a".into(),
    }]);
    list.source_inventory = inventory_identity(&source);
    let error = apply_corrections(&source, &list).unwrap_err();
    assert!(error.contains("unavailable"), "{error}");
    list.corrections.clear();
    assert_eq!(apply_corrections(&source, &list).unwrap(), source);
}

#[test]
fn a_reviewed_inventory_names_only_present_evidence() {
    let mut reviewed = apply_corrections(
        &inventory(),
        &corrections(vec![SemanticCorrection::Reject {
            observation: "e".into(),
        }]),
    )
    .unwrap();
    reviewed.review.as_mut().unwrap().rejected_observations = vec!["a".into()];
    assert!(reviewed
        .validate()
        .unwrap_err()
        .contains("keeps rejected observation a"));
    // A reviewed inventory is not corrected again: review the provider evidence.
    let review = reviewed.clone();
    let mut list = corrections(vec![]);
    list.source_inventory = inventory_identity(&review);
    assert!(apply_corrections(&review, &list).is_err());
}
