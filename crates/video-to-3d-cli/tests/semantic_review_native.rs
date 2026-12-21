//! Optional corrections of object detections in sampled source frames (#72,
//! Decision Atlas 5.4.1) through the real CLI and project runner: a fully
//! automatic build, corrected identity, mask and cross-frame association,
//! save/reopen and resume that recompute only the consumers of the reviewed
//! detections, and corrections that do not fit the recorded evidence.
#![cfg(unix)]

use serde_json::{json, Value};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use video_to_3d_core::object_identity::{MotionClass, ObjectIdentityArtifact};
use video_to_3d_core::scene_artifacts::{write_keyframes_artifact, SampledFrame};
use video_to_3d_core::scene_project::{ContentHash, OperationKind, ProjectPath};
use video_to_3d_core::scene_runner::{
    AttemptOutcome, CancellationToken, OperationExecutor, OperationRequest, ProducedArtifact,
    RunOptions,
};
use video_to_3d_core::scene_store::{ProjectStore, Reproducibility};
use video_to_3d_core::semantic_inventory::SemanticInventoryArtifact;
use video_to_3d_core::semantic_review::inventory_identity;
use video_to_3d_core::ReconstructionRequest;

#[allow(dead_code)]
mod golden {
    pub fn request() -> ReconstructionRequest {
        let points = scene();
        ReconstructionRequest {
            frames: (0..FRAME_COUNT)
                .map(|frame| render_frame(frame, &points, Scenario::Lateral))
                .collect(),
            options: ReconstructionOptions::default(),
        }
    }

    include!("../../video-to-3d-core/examples/golden_fixture.rs");
}

fn request() -> &'static ReconstructionRequest {
    static REQUEST: OnceLock<ReconstructionRequest> = OnceLock::new();
    REQUEST.get_or_init(golden::request)
}

struct ImportFrames(PathBuf);
impl OperationExecutor for ImportFrames {
    fn execute(&self, operation: &OperationRequest, _: &CancellationToken) -> AttemptOutcome {
        if operation.operation.kind != OperationKind::IngestVideo {
            return AttemptOutcome::Unsupported("left to the real CLI".into());
        }
        let frames: Vec<_> = request()
            .frames
            .iter()
            .enumerate()
            .map(|(index, frame)| SampledFrame {
                frame_index: index,
                timestamp_seconds: index as f64 * 0.5,
                width: frame.width,
                height: frame.height,
                rgba: &frame.rgba,
            })
            .collect();
        let path = ProjectPath::new("artifacts/browser/keyframes.json").unwrap();
        let (_, hash) = write_keyframes_artifact(&self.0, &path, &frames).unwrap();
        AttemptOutcome::Succeeded(ProducedArtifact::new(
            path,
            hash,
            Reproducibility::Deterministic,
        ))
    }
}

fn project(response: &Value) -> (PathBuf, PathBuf) {
    let base = std::env::temp_dir().join(format!(
        "video-to-3d-semantic-review-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base);
    let root = base.join("project");
    fs::create_dir_all(root.join("media")).unwrap();
    let source: &[u8] = b"golden_fixture.rs/lateral";
    fs::write(root.join("media/source.txt"), source).unwrap();
    fs::write(base.join("response.json"), response.to_string()).unwrap();
    let sidecar = base.join("sidecar.sh");
    fs::write(
        &sidecar,
        format!(
            "#!/bin/sh\ncp '{}' \"$2\"\n",
            base.join("response.json").display()
        ),
    )
    .unwrap();
    fs::set_permissions(&sidecar, fs::Permissions::from_mode(0o755)).unwrap();
    // No review is declared: the normal build is fully automatic.
    fs::write(root.join("project.json"), json!({
        "schema_version": 1, "project_id": "semantic-review", "quality_mode": "standard",
        "inputs": [{"id": "clip", "path": "media/source.txt",
                    "content_hash": ContentHash::of_bytes(source).as_str(), "byte_length": source.len()}],
        "provider_policy": {"execution": "local_only", "providers": [{
            "id": "local-grounded-sam2", "location": "local", "capabilities": ["semantic_inventory"], "revision": "r1"}]},
        "operations": [
            {"id": "ingest", "kind": "ingest_video", "inputs": [{"media": "clip"}]},
            {"id": "sparse", "kind": "sparse_reconstruction", "inputs": [{"operation": "ingest"}]},
            {"id": "dense", "kind": "dense_reconstruction", "inputs": [{"operation": "ingest"}, {"operation": "sparse"}]},
            {"id": "mesh", "kind": "surface_mesh", "inputs": [{"operation": "dense"}]},
            {"id": "semantic", "kind": "semantic_inventory", "provider": "local-grounded-sam2",
             "vocabulary": ["toy", "wall"], "inputs": [{"operation": "ingest"}]},
            {"id": "objects", "kind": "object_identity",
             "inputs": [{"operation": "semantic"}, {"operation": "sparse"}, {"operation": "mesh"}]},
            {"id": "masks", "kind": "object_masks",
             "inputs": [{"operation": "semantic"}, {"operation": "objects"}, {"operation": "sparse"}, {"operation": "mesh"}]}
        ],
        "requested_outputs": ["object_identity", "object_masks"]
    }).to_string()).unwrap();
    let (store, mut manifest) = ProjectStore::open(&root.join("project.json")).unwrap();
    store
        .build(
            &mut manifest,
            &ImportFrames(root.clone()),
            RunOptions::default(),
            &CancellationToken::new(),
        )
        .unwrap();
    std::env::set_var("VIDEO_TO_3D_SEMANTIC_SIDECAR", &sidecar);
    (base, root)
}

fn cli(args: &[&std::ffi::OsStr]) -> (Value, i32) {
    let output = Command::new(env!("CARGO_BIN_EXE_video-to-3d"))
        .args(args)
        .output()
        .unwrap();
    (
        serde_json::from_slice(&output.stdout).unwrap(),
        output.status.code().unwrap(),
    )
}

fn build(root: &Path) -> Value {
    cli(&["build".as_ref(), root.join("project.json").as_os_str()]).0
}

fn artifact(root: &Path, operation: &str) -> (ContentHash, String) {
    let (_, manifest) = ProjectStore::open(&root.join("project.json")).unwrap();
    let record = manifest
        .artifacts
        .iter()
        .find(|a| a.produced_by == operation)
        .unwrap();
    (
        record.content_hash.clone(),
        fs::read_to_string(record.path.resolve(root)).unwrap(),
    )
}

/// Row-major RLE of a 640x480 frame with a foreground rectangle.
fn rect_mask(x0: u64, y0: u64, x1: u64, y1: u64) -> Value {
    let (width, height) = (640u64, 480u64);
    let mut counts = Vec::new();
    let mut background = y0 * width + x0;
    for _ in y0..y1 {
        counts.push(background);
        counts.push(x1 - x0);
        background = width - (x1 - x0);
    }
    counts.push(background - x0 + (height - y1) * width);
    json!({"encoding": "rle_row_major", "width": width, "height": height, "counts": counts})
}

#[test]
fn corrected_detections_resume_only_their_consumers() {
    let observation = |id: &str, frame: usize, label: &str, bbox: [f64; 4]| {
        json!({
            "id": id, "frame_index": frame, "label": label, "bbox": bbox,
            "detection_confidence": 0.7, "mask": null, "mask_confidence": null
        })
    };
    let response = json!({
        "protocol": "video-to-3d-semantic-sidecar/1", "status": "available",
        "models": [{"role": "detector", "id": "double", "version": "1", "url": "https://example.invalid/d"}],
        "runtime": {"name": "double", "version": "1", "device": "cpu", "device_name": null},
        "observations": [
            observation("obs-0", 0, "toy", [200.0, 150.0, 440.0, 330.0]),
            observation("obs-1", 1, "toy", [200.0, 150.0, 440.0, 330.0]),
            // The provider mistook the wall for a toy...
            observation("obs-2", 2, "toy", [0.0, 0.0, 640.0, 480.0]),
            // ...and saw a toy that is not there.
            observation("obs-3", 1, "toy", [10.0, 10.0, 40.0, 40.0])
        ],
        "tracks": [
            {"id": "track-0", "label": "toy", "observations": ["obs-0"], "association_confidence": 0.4},
            {"id": "track-1", "label": "toy", "observations": ["obs-1", "obs-2"], "association_confidence": 0.3}
        ],
        "uncertainties": [{"kind": "ambiguous", "frame_index": 1, "label": "toy",
                           "observation": "obs-1", "reason": "two toy candidates"}],
        "measurements": null
    });
    let (base, root) = project(&response);
    let manifest_path = root.join("project.json");

    // A normal fully automatic run with no correction.
    let automatic = build(&root);
    for operation in ["semantic", "objects", "masks"] {
        assert_eq!(
            automatic["operations"][operation]["state"], "succeeded",
            "{automatic}"
        );
    }
    let (_, objects) = artifact(&root, "objects");
    let objects = ObjectIdentityArtifact::from_json(&objects).unwrap();
    assert!(objects.objects.iter().all(|o| o.label != "wall"));
    let (detections_hash, detections) = artifact(&root, "semantic");
    let detections = SemanticInventoryArtifact::from_json(&detections).unwrap();
    assert_eq!(inventory_identity(&detections), detections_hash);

    // Corrections that do not fit the recorded evidence are refused and the
    // project is left as it was.
    let manifest_before = fs::read_to_string(&manifest_path).unwrap();
    let corrections = |source: &str| {
        json!({
            "schema_version": 1, "source_inventory": source,
            "corrections": [
                {"action": "detach", "observation": "obs-2"},
                {"action": "relabel", "observation": "obs-2", "label": "wall"},
                {"action": "replace_mask", "observation": "obs-0", "mask": rect_mask(220, 160, 420, 320)},
                {"action": "associate", "observation": "obs-1", "with": "obs-0"},
                {"action": "reject", "observation": "obs-3"}
            ]
        })
    };
    let path = base.join("corrections.json");
    fs::write(
        &path,
        corrections(ContentHash::of_bytes(b"other").as_str()).to_string(),
    )
    .unwrap();
    let (refused, exit) = cli(&[
        "review".as_ref(),
        manifest_path.as_os_str(),
        path.as_os_str(),
    ]);
    assert_eq!(exit, 2, "{refused}");
    assert!(
        refused["error"]
            .as_str()
            .unwrap()
            .contains("different object detections"),
        "{refused}"
    );
    assert_eq!(fs::read_to_string(&manifest_path).unwrap(), manifest_before);

    // Corrected identity, mask and association are recorded in the manifest.
    fs::write(&path, corrections(detections_hash.as_str()).to_string()).unwrap();
    let (reviewed, exit) = cli(&[
        "review".as_ref(),
        manifest_path.as_os_str(),
        path.as_os_str(),
    ]);
    assert_eq!(exit, 0, "{reviewed}");
    assert_eq!(reviewed["review_operation"], "semantic-review");
    assert_eq!(
        reviewed["invalidated_operations"],
        json!(["masks", "objects", "semantic-review"])
    );

    // Resume: detection and geometry are reused, only consumers recompute.
    let resumed = build(&root);
    for reused in ["ingest", "sparse", "dense", "mesh", "semantic"] {
        assert_eq!(
            resumed["operations"][reused]["state"], "reused",
            "{reused}: {resumed}"
        );
    }
    for rerun in ["semantic-review", "objects", "masks"] {
        assert_eq!(
            resumed["operations"][rerun]["state"], "succeeded",
            "{rerun}: {resumed}"
        );
    }
    let review = &resumed["operations"]["semantic-review"]["observations"];
    assert_eq!(review["corrections"], "5", "{resumed}");
    assert_eq!(review["rejected_observations"], "1", "{resumed}");

    // The provider evidence is untouched; the reviewed copy says what a user
    // asserted and keeps the provider's uncertainty.
    assert_eq!(artifact(&root, "semantic").0, detections_hash);
    let (_, corrected) = artifact(&root, "semantic-review");
    let corrected = SemanticInventoryArtifact::from_json(&corrected).unwrap();
    let provenance = corrected.review.as_ref().unwrap();
    assert_eq!(provenance.source_inventory, detections_hash);
    assert_eq!(
        provenance.corrected_observations,
        ["obs-0", "obs-1", "obs-2"]
    );
    assert_eq!(provenance.rejected_observations, ["obs-3"]);
    assert_eq!(corrected.uncertainties, detections.uncertainties);
    let toy = corrected.tracks.iter().find(|t| t.id == "track-0").unwrap();
    assert_eq!(toy.observations, ["obs-0", "obs-1"]);
    let masked = corrected
        .observations
        .iter()
        .find(|o| o.id == "obs-0")
        .unwrap();
    assert_eq!(masked.bbox, [220.0, 160.0, 420.0, 320.0]);

    // Downstream consumes the reviewed identities.
    let (_, objects) = artifact(&root, "objects");
    let objects = ObjectIdentityArtifact::from_json(&objects).unwrap();
    let wall = objects.objects.iter().find(|o| o.label == "wall").unwrap();
    assert_eq!(wall.motion, MotionClass::StaticStructure);
    assert!(objects
        .objects
        .iter()
        .all(|o| !o.observations.contains(&"obs-3".to_string())));
    let toy = objects.objects.iter().find(|o| o.label == "toy").unwrap();
    assert!(toy.source_tracks.contains(&"track-0".to_string()));
    assert_eq!(
        resumed["operations"]["masks"]["observations"]["missing_masks"], "2",
        "{resumed}"
    );

    // Save/reopen is deterministic: nothing recomputes.
    let reopened = build(&root);
    for operation in ["semantic", "semantic-review", "objects", "masks"] {
        assert_eq!(
            reopened["operations"][operation]["state"], "reused",
            "{operation}: {reopened}"
        );
    }
    let _ = fs::remove_dir_all(&base);
}
