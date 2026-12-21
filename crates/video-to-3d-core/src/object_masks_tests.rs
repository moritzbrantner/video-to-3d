use super::*;
use crate::object_identity::{
    IdentityStatus, MotionClass, ObjectCategory, SceneObject, OBJECT_IDENTITY_SCHEMA_VERSION,
};
use crate::semantic_inventory::{
    MaskEncoding, SemanticFrame, SemanticMask, SemanticModel, SemanticModelRole,
    SemanticObservation, SemanticProvider, SemanticRuntime, SemanticVocabulary, VocabularySource,
    SEMANTIC_INVENTORY_SCHEMA_VERSION,
};

const W: u32 = 320;
const H: u32 = 240;
const FOCAL: f64 = 300.0;

fn camera(frame: usize) -> FrameCamera {
    FrameCamera {
        frame_index: frame,
        rotation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        translation: [-(frame as f64) * 0.15, 0.0, 0.0],
        focal_pixels: FOCAL,
        principal_point: [f64::from(W) / 2.0, f64::from(H) / 2.0],
    }
}

fn grid(x: (f64, f64), y: (f64, f64), z: f64, step: f64) -> Vec<[f64; 3]> {
    let mut points = Vec::new();
    let mut px = x.0;
    while px <= x.1 + 1e-9 {
        let mut py = y.0;
        while py <= y.1 + 1e-9 {
            points.push([px, py, z]);
            py += step;
        }
        px += step;
    }
    points
}

fn pixel(frame: usize, point: [f64; 3]) -> [f64; 2] {
    project(&camera(frame), point).unwrap().0
}

/// A rectangular mask (and its box) around the projection of `points`.
fn mask_around(frame: usize, points: &[[f64; 3]]) -> ([f64; 4], SemanticMask) {
    let pixels: Vec<[f64; 2]> = points.iter().map(|p| pixel(frame, *p)).collect();
    let x0 = pixels
        .iter()
        .map(|p| p[0])
        .fold(f64::INFINITY, f64::min)
        .floor()
        .max(0.0) as u32;
    let y0 = pixels
        .iter()
        .map(|p| p[1])
        .fold(f64::INFINITY, f64::min)
        .floor()
        .max(0.0) as u32;
    let x1 = (pixels.iter().map(|p| p[0]).fold(0.0, f64::max).ceil() as u32 + 1).min(W);
    let y1 = (pixels.iter().map(|p| p[1]).fold(0.0, f64::max).ceil() as u32 + 1).min(H);
    let mut counts = Vec::new();
    let (mut current, mut run) = (false, 0_u64);
    for row in 0..H {
        for column in 0..W {
            let value = column >= x0 && column < x1 && row >= y0 && row < y1;
            if value != current {
                counts.push(run);
                (current, run) = (value, 0);
            }
            run += 1;
        }
    }
    counts.push(run);
    (
        [f64::from(x0), f64::from(y0), f64::from(x1), f64::from(y1)],
        SemanticMask {
            encoding: MaskEncoding::RleRowMajor,
            width: W,
            height: H,
            counts,
        },
    )
}

struct Case {
    inventory: SemanticInventoryArtifact,
    points: Vec<[f64; 3]>,
}

impl Case {
    fn new(points: Vec<[f64; 3]>) -> Self {
        Self {
            inventory: SemanticInventoryArtifact {
                schema_version: SEMANTIC_INVENTORY_SCHEMA_VERSION,
                status: SegmentationStatus::Available,
                unavailable_reason: None,
                provider: SemanticProvider {
                    id: "test".into(),
                    revision: "1".into(),
                    models: vec![SemanticModel {
                        role: SemanticModelRole::Segmenter,
                        id: "test/segmenter".into(),
                        version: "1".into(),
                        url: "https://example.invalid/segmenter".into(),
                    }],
                    runtime: Some(SemanticRuntime {
                        name: "test".into(),
                        version: "1".into(),
                        device: "cpu".into(),
                        device_name: None,
                    }),
                },
                vocabulary: SemanticVocabulary {
                    source: VocabularySource::Project,
                    terms: vec!["toy".into(), "pole".into()],
                },
                frames: (0..4)
                    .map(|frame| SemanticFrame {
                        frame_index: frame,
                        width: W,
                        height: H,
                        content_hash: ContentHash::of_bytes(format!("{frame}").as_bytes()),
                    })
                    .collect(),
                observations: Vec::new(),
                tracks: Vec::new(),
                uncertainties: Vec::new(),
                measurements: None,
                review: None,
            },
            points,
        }
    }

    fn observe(
        &mut self,
        label: &str,
        frame: usize,
        region: &[[f64; 3]],
        confidence: Option<f64>,
    ) -> String {
        let (bbox, mask) = mask_around(frame, region);
        let id = format!("obs-{}", self.inventory.observations.len());
        self.inventory.observations.push(SemanticObservation {
            id: id.clone(),
            frame_index: frame,
            label: label.into(),
            bbox,
            detection_confidence: 0.8,
            mask: confidence.map(|_| mask),
            mask_confidence: confidence,
        });
        id
    }

    fn check(&self, objects: &[(&str, Vec<String>)]) -> ObjectMasksArtifact {
        self.inventory.validate().unwrap();
        let identities = ObjectIdentityArtifact {
            schema_version: OBJECT_IDENTITY_SCHEMA_VERSION,
            status: IdentityStatus::Available,
            unavailable_reason: None,
            semantic_inventory: ContentHash::of_bytes(b"inventory"),
            objects: objects
                .iter()
                .enumerate()
                .map(|(index, (label, observations))| SceneObject {
                    id: format!("obj-{index}"),
                    label: (*label).into(),
                    category: ObjectCategory::Object,
                    observations: observations.clone(),
                    source_tracks: vec![format!("track-{index}")],
                    frames: Vec::new(),
                    locations: Vec::new(),
                    motion: MotionClass::Unknown,
                    motion_reason: "test".into(),
                    spread: None,
                })
                .collect(),
            ambiguities: Vec::new(),
        };
        let cameras: Vec<FrameCamera> = (0..4).map(camera).collect();
        let artifact = check_object_masks(
            &self.inventory,
            ContentHash::of_bytes(b"inventory"),
            &identities,
            ContentHash::of_bytes(b"identities"),
            &cameras,
            &self.points,
        );
        artifact.validate().unwrap();
        assert_eq!(
            ObjectMasksArtifact::from_json(&artifact.to_json()).unwrap(),
            artifact
        );
        artifact
    }
}

fn mask<'a>(artifact: &'a ObjectMasksArtifact, observation: &str) -> &'a ObjectMask {
    artifact
        .masks
        .iter()
        .find(|m| m.observation == observation)
        .unwrap()
}

#[test]
fn masks_that_agree_across_viewpoint_changes_are_consistent_and_keep_identity() {
    let toy = grid((0.0, 0.3), (0.0, 0.3), 3.0, 0.05);
    let mut case = Case::new(toy.clone());
    let ids: Vec<String> = (0..4)
        .map(|frame| case.observe("toy", frame, &toy, Some(0.9)))
        .collect();
    let artifact = case.check(&[("toy", ids.clone())]);
    for (frame, id) in ids.iter().enumerate() {
        let m = mask(&artifact, id);
        assert_eq!(m.consistency, MaskConsistency::Consistent, "{}", m.reason);
        assert_eq!(m.frame_index, frame);
        assert_eq!(m.frame_hash, case.inventory.frames[frame].content_hash);
        assert_eq!(m.object, "obj-0");
        assert_eq!(m.source_tracks, ["track-0"]);
        assert!(m.mask_hash.is_some());
        assert_eq!(m.quality, Some(MaskQuality::Confident));
    }
}

#[test]
fn a_mask_contradicting_the_other_views_is_diagnosed() {
    let toy = grid((0.0, 0.3), (0.0, 0.3), 3.0, 0.05);
    let elsewhere = grid((-0.9, -0.6), (-0.3, 0.0), 3.0, 0.05);
    let mut points = toy.clone();
    points.extend(elsewhere.clone());
    let mut case = Case::new(points);
    let mut ids: Vec<String> = (0..3)
        .map(|frame| case.observe("toy", frame, &toy, Some(0.9)))
        .collect();
    ids.push(case.observe("toy", 3, &elsewhere, Some(0.9)));
    let artifact = case.check(&[("toy", ids.clone())]);
    let wrong = mask(&artifact, &ids[3]);
    assert_eq!(
        wrong.consistency,
        MaskConsistency::Inconsistent,
        "{}",
        wrong.reason
    );
    assert!(wrong.support.unwrap() < MIN_MASK_SUPPORT);
}

#[test]
fn partial_occlusion_does_not_count_hidden_points_against_a_mask() {
    let toy = grid((0.0, 0.3), (0.0, 0.3), 3.0, 0.05);
    // An occluder hides all but the right edge of the toy in frame 3.
    let left: Vec<[f64; 3]> = toy.iter().copied().filter(|p| p[0] < 0.24).collect();
    let right: Vec<[f64; 3]> = toy.iter().copied().filter(|p| p[0] >= 0.24).collect();
    let camera3 = camera(3);
    let occluder: Vec<[f64; 3]> = left
        .iter()
        .map(|p| {
            // On the ray from camera 3 through p, at depth 1.5.
            let centre = [-camera3.translation[0], 0.0, 0.0];
            let t = 1.5 / p[2];
            [centre[0] + (p[0] - centre[0]) * t, p[1] * t, 1.5]
        })
        .collect();
    let mut points = toy.clone();
    points.extend(occluder);
    let mut case = Case::new(points);
    // The unoccluded reference view is frame 0 (the occluder lies outside it there).
    let ids = vec![
        case.observe("toy", 0, &toy, Some(0.9)),
        case.observe("toy", 3, &right, Some(0.9)),
    ];
    let artifact = case.check(&[("toy", ids.clone())]);
    let partial = mask(&artifact, &ids[1]);
    assert_eq!(
        partial.consistency,
        MaskConsistency::Consistent,
        "{}",
        partial.reason
    );
}

#[test]
fn thin_structures_weak_and_missing_masks_are_never_elevated() {
    let pole = grid((0.2, 0.2), (-0.4, 0.4), 3.0, 0.02);
    let mut case = Case::new(pole.clone());
    let a = case.observe("pole", 0, &pole, Some(0.9));
    let b = case.observe("pole", 1, &pole, Some(0.3));
    let c = case.observe("pole", 2, &pole, None);
    let artifact = case.check(&[("pole", vec![a.clone(), b.clone(), c.clone()])]);
    assert_eq!(
        mask(&artifact, &a).consistency,
        MaskConsistency::Consistent,
        "{}",
        mask(&artifact, &a).reason
    );
    let weak = mask(&artifact, &b);
    assert_eq!(weak.quality, Some(MaskQuality::Weak));
    let missing = mask(&artifact, &c);
    assert_eq!(missing.consistency, MaskConsistency::MissingMask);
    assert!(missing.mask_hash.is_none() && missing.quality.is_none());
}

#[test]
fn a_single_view_is_unverified_and_unavailable_semantics_propagate() {
    let toy = grid((0.0, 0.3), (0.0, 0.3), 3.0, 0.05);
    let mut case = Case::new(toy.clone());
    let only = case.observe("toy", 0, &toy, Some(0.9));
    let artifact = case.check(&[("toy", vec![only.clone()])]);
    assert_eq!(
        mask(&artifact, &only).consistency,
        MaskConsistency::Unverified
    );

    let mut unavailable = Case::new(Vec::new());
    unavailable.inventory.status = SegmentationStatus::Unavailable;
    unavailable.inventory.unavailable_reason = Some("no CUDA device".into());
    unavailable.inventory.provider.models.clear();
    unavailable.inventory.provider.runtime = None;
    let identities = ObjectIdentityArtifact {
        schema_version: OBJECT_IDENTITY_SCHEMA_VERSION,
        status: IdentityStatus::Unavailable,
        unavailable_reason: Some("no semantic evidence: no CUDA device".into()),
        semantic_inventory: ContentHash::of_bytes(b"x"),
        objects: Vec::new(),
        ambiguities: Vec::new(),
    };
    let artifact = check_object_masks(
        &unavailable.inventory,
        ContentHash::of_bytes(b"x"),
        &identities,
        ContentHash::of_bytes(b"y"),
        &[camera(0)],
        &[],
    );
    assert_eq!(artifact.status, MasksStatus::Unavailable);
    artifact.validate().unwrap();
}

#[test]
fn only_multi_view_mask_supported_front_faces_become_object_surfaces() {
    use crate::object_surface::partition_object_surfaces;
    use crate::semantic_inventory::SemanticTrack;
    use crate::{
        EvidenceCamera, EvidenceCameraAuthority, EvidenceOrigin, EvidenceRange, EvidenceScale,
        MeshTriangle, Point3, ReconstructionEvidenceView, ReconstructionProviderDescriptor,
        SurfaceEvidenceRegion,
    };

    let toy = [[0., 0., 3.], [0.2, 0., 3.], [0., 0.2, 3.]];
    let mut case = Case::new(toy.to_vec());
    let observations = (0..3)
        .map(|frame| {
            case.observe(
                "toy",
                frame,
                &[[-0.02, -0.02, 3.], [0.22, 0.22, 3.]],
                Some(0.95),
            )
        })
        .collect();
    case.inventory.tracks.push(SemanticTrack {
        id: "track".into(),
        label: "toy".into(),
        observations,
        association_confidence: 0.9,
    });
    case.inventory.validate().unwrap();
    let points: Vec<_> = toy
        .into_iter()
        .chain(toy.map(|[x, y, _]| [x, y, 6.]))
        .map(|[x, y, z]| Point3 {
            x: x as f32,
            y: y as f32,
            z: z as f32,
            confidence: 1.,
            r: 1,
            g: 2,
            b: 3,
        })
        .collect();
    let triangles = [
        MeshTriangle {
            a: 0,
            b: 1,
            c: 2,
            confidence: 1.,
        },
        MeshTriangle {
            a: 3,
            b: 4,
            c: 5,
            confidence: 1.,
        },
    ];
    let cameras = (0..3)
        .map(|i| {
            let c = camera(i);
            EvidenceCamera {
                frame_index: i,
                authority: EvidenceCameraAuthority::CalibratedSeed,
                rotation: c.rotation.map(|x| x as f32),
                translation: c.translation.map(|x| x as f32),
                confidence: Some(1.),
                median_reprojection_error_pixels: Some(0.),
            }
        })
        .collect();
    let evidence = ReconstructionEvidenceView::new(
        ReconstructionProviderDescriptor::classic(),
        EvidenceScale::ArbitraryMonocular,
        cameras,
        vec![SurfaceEvidenceRegion {
            origin: EvidenceOrigin::GeometricMultiView,
            reference_frame: Some(0),
            source_frames: vec![1, 2],
            points: EvidenceRange::new(0, 6),
        }],
        &points,
        &triangles,
    )
    .unwrap();
    let classify = |inventory: &SemanticInventoryArtifact| {
        partition_object_surfaces(
            &evidence,
            inventory,
            ContentHash::of_bytes(b"test"),
            [W, H],
            Some(FOCAL as f32),
        )
        .unwrap()
        .groups
    };
    assert_eq!(classify(&case.inventory), [Some(0), None]);
    for obs in &mut case.inventory.observations[1..] {
        obs.mask_confidence = Some(0.15);
    }
    assert_eq!(classify(&case.inventory), [None, None]);
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn catalog_review_preserves_the_original_surface_and_camera_authority() {
    use crate::colmap_surface::export_learned;
    use crate::semantic_inventory::SemanticTrack;
    use crate::{FrameInput, ReconstructionRequest};
    use serde_json::{json, Value};

    let mut case = Case::new(vec![]);
    let inventory = &mut case.inventory;
    inventory.vocabulary.terms.push("sign".into());
    inventory.frames.truncate(3);
    let observations = (0..3)
        .map(|i| case.observe("sign", i, &[[-0.4, -0.25, 3.], [0.4, 0.25, 3.]], Some(0.95)))
        .collect();
    case.inventory.tracks.push(SemanticTrack {
        id: "track".into(),
        label: "sign".into(),
        observations,
        association_confidence: 0.99,
    });
    let request = ReconstructionRequest {
        frames: (0..3)
            .map(|_| FrameInput {
                width: W,
                height: H,
                rgba: vec![120; (W * H * 4) as usize],
            })
            .collect(),
        options: Default::default(),
    };
    let run = |case: &mut Case, partial: bool| {
        let views: Vec<_> = case
            .inventory
            .frames
            .iter_mut()
            .enumerate()
            .map(|(i, f)| {
                f.content_hash = ContentHash::of_bytes(&request.frames[i].rgba);
                let cam = camera(i);
                // Parallel cameras see a plane. Remove the right side from every
                // depth map while keeping all three image masks complete.
                let depth: Vec<_> = (0..W * H / 16)
                    .map(|k| {
                        let x = (k % (W / 4)) * 4;
                        if partial && x + 15 * i as u32 > 165 {
                            0.
                        } else {
                            3.
                        }
                    })
                    .collect();
                json!({"frame":i,"content_hash":f.content_hash,"width":W,"height":H,
                "orientation":cam.rotation,"center":cam.translation.map(|v|-v),
                "focal_pixels":FOCAL,"depth":depth})
            })
            .collect();
        case.inventory.validate().unwrap();
        let data = json!({"version":1,"model":"synthetic","revision":"1","stride":4,"views":views});
        export_learned(
            &request,
            serde_json::from_value(data).unwrap(),
            None,
            Some((
                &case.inventory,
                ContentHash::of_bytes(case.inventory.to_json().as_bytes()),
            )),
        )
        .unwrap()
    };
    let (source, report) = run(&mut case, true);
    assert_eq!(report.catalog.len(), 1);
    let fit = &report.catalog[0];
    assert!(fit.proposed, "{}", serde_json::to_string(fit).unwrap());
    assert_eq!(fit.fitting_frames, [0, 2]);
    assert_eq!(fit.heldout_frame, Some(1));
    assert_eq!(fit.median_rgb_error, Some(0));
    assert!(fit.heldout_iou.unwrap() > 0.85);
    let read = |bytes: &[u8]| -> Value {
        gltf::Gltf::from_slice(bytes).unwrap();
        let size = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        serde_json::from_slice(&bytes[20..20 + size]).unwrap()
    };
    let original = read(&source);
    let outlines = read(
        report
            .outline_glb
            .as_deref()
            .unwrap_or_else(|| panic!("{}", serde_json::to_string(&report.outlines).unwrap())),
    );
    let meta = &outlines["asset"]["extras"]["video_to_3d"];
    assert_eq!(meta["provider"]["id"], "mask-depth-outline");
    assert_eq!(meta["geometry_origin"], "generative_completion");
    assert_eq!(
        meta["accepted_camera_evidence"],
        original["asset"]["extras"]["video_to_3d"]["accepted_camera_evidence"]
    );
    assert_eq!(outlines["scenes"][0]["nodes"], json!([0]));
    assert_eq!(outlines["nodes"][0]["children"], json!([1]));
    assert_eq!(outlines["meshes"][1]["primitives"][0]["mode"], 1);
    let shape = &outlines["nodes"][0]["extras"]["video_to_3d"]["outline"];
    assert_eq!(shape["object"], fit.object);
    assert_eq!(shape["checks"].as_array().unwrap().len(), 2);
    assert_eq!(shape["observations"].as_array().unwrap().len(), 3);
    assert_eq!(shape["triangles"], meta["triangles"]);
    let review = read(&report.catalog_glb.unwrap());
    let meta = &review["asset"]["extras"]["video_to_3d"];
    assert_eq!(meta["geometry_origin"], "mixed");
    let material_faces: u64 = review["materials"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["extras"]["video_to_3d"]["triangles"].as_u64().unwrap())
        .sum();
    assert_eq!(meta["triangles"], material_faces);
    assert_eq!(fit.review.as_ref().unwrap().camera.frame_index, 1);
    assert_eq!(
        meta["accepted_camera_evidence"],
        original["asset"]["extras"]["video_to_3d"]["accepted_camera_evidence"]
    );
    assert_eq!(
        original["nodes"][1]["extras"]["video_to_3d"]["role"],
        "learned_object_surface"
    );
    assert!(original["asset"]["extras"]["video_to_3d"]
        .get("catalog")
        .is_none());
    let node = &review["nodes"][1]["extras"]["video_to_3d"];
    assert_eq!(node["geometry_origin"], "generative_completion");
    assert_eq!(node["needs_review"], true);
    assert_eq!(node["object_id"], fit.object);
    assert_eq!(original["meshes"][0], review["meshes"][0]);
    // A tiny but consistently tracked detection must not become a detailed mesh.
    for obs in &mut case.inventory.observations {
        let (bbox, mask) = mask_around(obs.frame_index, &[[-0.09, -0.09, 3.], [0.09, 0.09, 3.]]);
        obs.bbox = bbox;
        obs.mask = Some(mask);
    }
    let (_, tiny) = run(&mut case, false);
    assert!(tiny.catalog_glb.is_none());
    assert!(tiny.catalog[0].reason.contains("image detail"));
}

#[test]
fn indexed_foreground_matches_the_original_at_run_and_box_boundaries() {
    let mut case = Case::new(vec![]);
    case.observe("toy", 0, &[[-2., -2., 3.], [0.2, 0.2, 3.]], Some(0.9));
    let observation = &case.inventory.observations[0];
    assert_eq!(observation.mask.as_ref().unwrap().counts[0], 0);
    let index = ObservationIndex::new(observation);
    for y in -1..=H as i32 {
        for x in -1..=W as i32 {
            let p = [x as f64 + 0.5, y as f64 + 0.5];
            assert_eq!(
                index.contains(p),
                crate::object_identity::inside(observation, p)
            );
        }
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn thin_outlines_need_depth_and_agreement_from_other_camera_positions() {
    use crate::multi_view_objects::outlines::extract;
    use crate::object_identity::identify_objects;

    let points = grid((-0.01, 0.01), (-0.25, 0.25), 3., 0.02);
    let mut case = Case::new(points.clone());
    case.observe("pole", 0, &points, Some(0.95));
    case.observe("pole", 1, &points, Some(0.95));
    case.observe("pole", 2, &[[0.6, -0.15, 3.], [0.61, 0.15, 3.]], Some(0.95));
    let cameras = [camera(0), camera(1), camera(2)];
    let observations = &case.inventory.observations;
    let identities = identify_objects(
        &case.inventory,
        ContentHash::of_bytes(b"test"),
        &cameras,
        &points,
    );
    let request = crate::ReconstructionRequest {
        frames: cameras
            .iter()
            .map(|_| crate::FrameInput {
                width: W,
                height: H,
                rgba: vec![120; (W * H * 4) as usize],
            })
            .collect(),
        options: Default::default(),
    };
    let run = |views: &[(&SemanticObservation, &FrameCamera)], samples: &[[f64; 3]]| {
        extract(&identities.objects[0], views, samples, &request)
    };
    let a = (&observations[0], &cameras[0]);
    let b = (&observations[1], &cameras[1]);
    let c = (&observations[2], &cameras[2]);
    // No assigned triangles or shape template are needed.
    let (report, shape) = run(&[a, b], &points);
    assert!(shape.is_some(), "{}", report.reason);
    assert!(report.checks[0].1 > 0.95);
    assert!(run(&[a, b], &points[..4]).1.is_none());
    let same_position = FrameCamera {
        frame_index: 1,
        ..cameras[0]
    };
    assert!(run(&[a, (&observations[1], &same_position)], &points)
        .1
        .is_none());
    let (report, shape) = run(&[a, b, b, c], &points);
    assert_eq!(report.checks.len(), 2);
    assert!(shape.is_none());
}
