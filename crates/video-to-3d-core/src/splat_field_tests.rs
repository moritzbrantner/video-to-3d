use super::*;
use serde_json::json;

fn ply(count: usize, sh_degree: u32, value: impl Fn(usize, usize) -> f32) -> Vec<u8> {
    let rest = 3 * ((sh_degree + 1).pow(2) - 1) as usize;
    let mut names: Vec<String> = ["y", "z", "x", "nx"].map(String::from).to_vec();
    names.extend(REQUIRED[3..].iter().map(|n| n.to_string()));
    names.extend((0..rest).map(|i| format!("f_rest_{i}")));
    let mut data =
        format!("ply\nformat binary_little_endian 1.0\nelement vertex {count}\n").into_bytes();
    for name in &names {
        writeln!(data, "property float {name}").unwrap();
    }
    data.extend_from_slice(b"end_header\n");
    for row in 0..count {
        for column in 0..names.len() {
            data.extend(value(row, column).to_le_bytes());
        }
    }
    data
}

fn registration(frames: &[usize]) -> String {
    let receipt = |f: &usize| json!({"frame_index": f, "content_hash": ContentHash::of_bytes(&f.to_le_bytes())});
    json!({
        "schema_version": 1, "provider": "colmap", "version": "4.2.1",
        "frames": frames.iter().map(receipt).collect::<Vec<_>>(),
        "cameras": frames.iter().rev().map(|f| json!({"frame_index": f, "rotation": [0, 0, 0, 0, 0, 0, 0, 0, 0], "translation": [0, 0, 0]})).collect::<Vec<_>>(),
        "landmarks": [{"xyz": [0, 0, 1]}, {"xyz": [1, 0, 1]}, {"xyz": [0, 1, 1]}],
    })
    .to_string()
}

fn scene(frames: &[usize]) -> String {
    json!(frames
        .iter()
        .map(|f| json!({"frame": f, "eye": [0, 0, 0]}))
        .collect::<Vec<_>>())
    .to_string()
}

fn optimizer() -> Optimizer {
    Optimizer {
        name: "brush".into(),
        version: Some("0.3.0".into()),
        executable_hash: ContentHash::of_bytes(b"brush"),
        settings: BTreeMap::from([("total_steps".into(), json!(4800))]),
    }
}

fn score(frames: &[usize]) -> Score {
    Score {
        frames: frames.len(),
        rgb_mse: 65.025,
        psnr_db: Some(30.),
        frame_mse: frames.iter().map(|&f| (image_name(f), 65.025)).collect(),
    }
}

fn completed(score: Option<Score>) -> Optimization {
    Optimization::Completed {
        optimizer: optimizer(),
        seconds: 120.5,
        devices: vec![Device {
            name: "test GPU".into(),
            memory_mib: 8192,
        }],
        score,
    }
}

#[test]
fn portable_export_round_trips_byte_for_byte_and_subsets_stay_readable() {
    for degree in [0, 2] {
        let bytes = ply(5, degree, |r, c| (r * 100 + c) as f32 * 0.5);
        let field = GaussianPly::parse(&bytes).unwrap();
        assert_eq!((field.len(), field.sh_degree()), (5, degree));
        assert_eq!(field.center(2), [101., 100., 100.5]);
        let mut all = Vec::new();
        field
            .write_subset(&mut all, &(0..5).collect::<Vec<_>>())
            .unwrap();
        assert_eq!(all, bytes);
        let mut part = Vec::new();
        field.write_subset(&mut part, &[4, 1]).unwrap();
        let subset = GaussianPly::parse(&part).unwrap();
        assert_eq!(subset.len(), 2);
        assert_eq!(subset.center(0), field.center(4));
        assert_eq!(subset.center(1), field.center(1));
    }
}

#[test]
fn malformed_fields_are_rejected() {
    // ASCII-only rows, so header edits keep the row bytes intact.
    let bytes = ply(3, 1, |_, _| f32::from_le_bytes(*b"0000"));
    assert!(GaussianPly::parse(&bytes[..bytes.len() - 1]).is_err());
    let nan = ply(3, 0, |r, c| if (r, c) == (2, 5) { f32::NAN } else { 0. });
    assert_eq!(GaussianPly::parse(&nan).err().unwrap(), "nonfinite splat 2");
    let text = String::from_utf8(bytes.clone()).unwrap();
    let dropped = text.replace("property float f_rest_8\n", "");
    let dropped = &dropped.as_bytes()[..dropped.len() - 3 * 4];
    assert_eq!(
        GaussianPly::parse(dropped).err().unwrap(),
        "unexpected spherical-harmonic coefficient count"
    );
    let renamed = text.replace("rot_3", "rot_9");
    assert!(GaussianPly::parse(renamed.as_bytes())
        .err()
        .unwrap()
        .contains("rot_3"));
    assert!(GaussianPly::parse(&ply(0, 0, |_, _| 0.)).is_err());
}

#[test]
fn optimized_field_records_accepted_identities_and_held_out_quality() {
    let frames: Vec<usize> = (3..20).collect();
    let held_out = [3, 11, 19];
    let bytes = ply(4, 2, |_, _| 0.25);
    let report = assess(
        &registration(&frames),
        &scene(&frames),
        completed(Some(score(&held_out))),
        Some(&bytes),
    )
    .unwrap();
    assert_eq!(report.status, Status::Optimized);
    assert_eq!(report.unavailable_reason, None);
    assert_eq!(report.training.cameras.len(), frames.len());
    assert_eq!(report.training.sparse_points, 3);
    let reserved: Vec<_> = report
        .training
        .cameras
        .iter()
        .filter(|c| c.held_out)
        .map(|c| c.frame_index)
        .collect();
    assert_eq!(reserved, held_out);
    assert_eq!(
        report.training.cameras[1].content_hash,
        ContentHash::of_bytes(&4usize.to_le_bytes())
    );
    let field = report.field.as_ref().unwrap();
    assert_eq!(
        (field.splats, field.sh_degree, field.bytes),
        (4, 2, bytes.len())
    );
    assert_eq!(field.format, PORTABLE_FORMAT);
    assert_eq!(report.quality.as_ref().unwrap().psnr_db, Some(30.));
    let text = serde_json::to_string(&report).unwrap();
    assert_eq!(
        serde_json::from_str::<SplatFieldReport>(&text).unwrap(),
        report
    );
}

#[test]
fn optimization_problems_only_mark_the_field_unavailable() {
    let frames: Vec<usize> = (0..9).collect();
    let (accepted, trained) = (registration(&frames), scene(&frames));
    let good = ply(2, 0, |_, _| 1.);
    let failed = Optimization::Failed {
        optimizer: optimizer(),
        seconds: 3.,
        devices: vec![],
        reason: "exit status 101".into(),
    };
    let cases = [
        (
            failed,
            Some(&good[..]),
            "optimization failed: exit status 101",
        ),
        (completed(None), None, "the optimizer produced no export"),
        (completed(None), Some(&good[..9]), "unusable splat export"),
        (Optimization::Supplied, Some(&good[..]), ""),
    ];
    for (optimization, field, reason) in cases {
        let report = assess(&accepted, &trained, optimization, field).unwrap();
        if reason.is_empty() {
            assert_eq!(report.status, Status::Optimized);
            assert_eq!(report.quality, None);
        } else {
            assert_eq!(report.status, Status::Unavailable);
            assert!(report.unavailable_reason.unwrap().starts_with(reason));
            assert_eq!(report.field, None);
        }
    }
    // A field trained on a camera outside the accepted registration is not shown.
    let extra = scene(&(0..10).collect::<Vec<_>>());
    let report = assess(&accepted, &extra, completed(None), Some(&good)).unwrap();
    assert_eq!(report.status, Status::Unavailable);
    assert_eq!(report.training.cameras.len(), 9);
    // So is a field missing an accepted camera.
    let report = assess(
        &accepted,
        &scene(&frames[1..]),
        completed(None),
        Some(&good),
    )
    .unwrap();
    assert_eq!(report.status, Status::Unavailable);
    // A score of other frames is discarded without hiding the field.
    let report = assess(
        &accepted,
        &trained,
        completed(Some(score(&[0, 7]))),
        Some(&good),
    )
    .unwrap();
    assert_eq!(report.status, Status::Optimized);
    assert_eq!(report.quality, None);
    assert!(report.quality_unavailable_reason.is_some());
    // Only the shared mesh inputs themselves can fail.
    assert!(assess("{}", &trained, completed(None), Some(&good)).is_err());
    assert!(assess(&accepted, "[{}]", completed(None), Some(&good)).is_err());
}

#[test]
fn comparison_counts_mesh_triangles_beside_splats_and_points() {
    let frames: Vec<usize> = (0..9).collect();
    let bytes = ply(6, 0, |_, _| 1.);
    let report = assess(
        &registration(&frames),
        &scene(&frames),
        completed(Some(score(&[0, 8]))),
        Some(&bytes),
    )
    .unwrap();
    let report = compare(report, &glb()).unwrap();
    let comparison = report.comparison.unwrap();
    assert_eq!(
        comparison.splats,
        Some(Representation {
            primitives: 6,
            bytes: Some(bytes.len())
        })
    );
    assert_eq!(comparison.held_out_psnr_db, Some(30.));
    assert_eq!(comparison.optimization_seconds, Some(120.5));
    assert_eq!(comparison.sparse_points.primitives, 3);
    assert_eq!(comparison.mesh_triangles.primitives, 3);
    assert_eq!(comparison.mesh_triangles.bytes, Some(glb().len()));
}

/// One indexed and one unindexed primitive: 2 + 1 triangles.
fn glb() -> Vec<u8> {
    let mut bin = Vec::new();
    for v in [[0f32, 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]] {
        bin.extend(v.iter().flat_map(|x| x.to_le_bytes()));
    }
    for i in [0u16, 1, 2, 1, 3, 2] {
        bin.extend(i.to_le_bytes());
    }
    let document = json!({
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [{"buffer": 0, "byteLength": 48}, {"buffer": 0, "byteOffset": 48, "byteLength": 12}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"}
        ],
        "meshes": [{"primitives": [
            {"attributes": {"POSITION": 0}, "indices": 2},
            {"attributes": {"POSITION": 1}}
        ]}]
    });
    let mut text = document.to_string().into_bytes();
    while !text.len().is_multiple_of(4) {
        text.push(b' ');
    }
    let mut out = Vec::new();
    out.extend(b"glTF");
    out.extend(2u32.to_le_bytes());
    out.extend(((12 + 8 + text.len() + 8 + bin.len()) as u32).to_le_bytes());
    out.extend((text.len() as u32).to_le_bytes());
    out.extend(b"JSON");
    out.extend(text);
    out.extend((bin.len() as u32).to_le_bytes());
    out.extend(b"BIN\0");
    out.extend(bin);
    out
}
