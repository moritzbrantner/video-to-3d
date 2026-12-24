use super::*;

fn flat_request() -> ReconstructionRequest {
    let flat = FrameInput {
        width: 48,
        height: 32,
        rgba: [120, 120, 120, 255].repeat(48 * 32),
    };
    ReconstructionRequest {
        frames: vec![flat.clone(), flat],
        options: ReconstructionOptions::default(),
    }
}

#[test]
fn non_finite_options_are_rejected_before_any_artifact() {
    type Edit = (&'static str, fn(&mut ReconstructionOptions));
    let edits: [Edit; 6] = [
        ("max descriptor distance", |o| {
            o.max_descriptor_distance = f32::NAN
        }),
        ("max descriptor distance", |o| {
            o.max_descriptor_distance = f32::INFINITY
        }),
        ("max descriptor distance", |o| {
            o.max_descriptor_distance = f32::NEG_INFINITY
        }),
        ("ratio threshold", |o| o.ratio_threshold = f32::NAN),
        ("ratio threshold", |o| o.ratio_threshold = f32::INFINITY),
        ("focal length", |o| o.focal_length_pixels = Some(f32::NAN)),
    ];
    for (option, edit) in edits {
        let mut request = flat_request();
        edit(&mut request.options);
        let single = crate::reconstruct(&request).expect_err("the single call rejects it");
        assert!(
            single.contains(option) && single.contains("finite"),
            "{single}"
        );
        assert_eq!(
            reconstruct_cameras(&request).expect_err("the camera stage rejects it"),
            ReconstructionStageError::Reconstruction(single)
        );
    }
}

#[test]
fn artifacts_with_non_finite_values_are_refused_not_stored() {
    let request = flat_request();
    let cameras = reconstruct_cameras(&request).expect("camera stage");
    let dense = reconstruct_dense(&request, &cameras).expect("dense stage");
    let mesh = reconstruct_mesh(&cameras, &dense).expect("mesh stage");
    assert_eq!(finite::first_non_finite(&cameras), None);
    assert_eq!(finite::first_non_finite(&dense), None);
    assert_eq!(finite::first_non_finite(&mesh), None);

    let mut nan_cameras = cameras.clone();
    nan_cameras.sparse.pairs[0].median_motion = f32::NAN;
    // Why the guard exists: the stored document would not reload.
    assert!(CameraStageArtifact::from_json(&nan_cameras.to_json()).is_err());
    assert_eq!(
        nan_cameras.check_finite(),
        Err(ReconstructionStageError::NonFinite {
            artifact: ReconstructionStage::Cameras,
            field: "sparse.pairs.0.median_motion".into(),
        })
    );

    let mut infinite_dense = dense.clone();
    infinite_dense.dense.stats.median_photometric_error = Some(f32::INFINITY);
    assert_eq!(
        infinite_dense.check_finite(),
        Err(ReconstructionStageError::NonFinite {
            artifact: ReconstructionStage::Dense,
            field: "dense.stats.median_photometric_error".into(),
        })
    );

    let mut nan_mesh = mesh.clone();
    let point = Point3 {
        x: 0.0,
        y: 0.0,
        z: 1.0,
        confidence: 1.0,
        r: 0,
        g: 0,
        b: 0,
    };
    nan_mesh.mesh.consolidated_points = vec![
        ConsolidatedPoint { index: 0, point },
        ConsolidatedPoint {
            index: 1,
            point: Point3 {
                y: f32::NEG_INFINITY,
                ..point
            },
        },
    ];
    assert_eq!(
        nan_mesh.check_finite(),
        Err(ReconstructionStageError::NonFinite {
            artifact: ReconstructionStage::Mesh,
            field: "mesh.consolidated_points.1.point.y".into(),
        })
    );
    // f64 payloads are checked too.
    let mut nan_pose = cameras;
    nan_pose.sparse.dense_sparse_points = vec![[0.0, f64::NAN, 1.0]];
    assert!(matches!(
        nan_pose.check_finite(),
        Err(ReconstructionStageError::NonFinite { field, .. })
            if field == "sparse.dense_sparse_points.0.1"
    ));
}

mod canceled_serialization;
mod owned_mesh;
