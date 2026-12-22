//! Controlled comparison of sampling density and camera height. Only RGB and
//! frame identities enter the provider. Evaluation poses and depths stay separate.
use super::*;
use video_to_3d_core::scene_project::ContentHash;

const SAMPLES: usize = 18;
const HEIGHT_CHANGE: f64 = 0.65;

fn position(progress: f64, drop: f64) -> Pose {
    let a = Vector3::from(PATH_START);
    let center = a + (Vector3::from(PATH_END) - a) * progress + Vector3::y() * drop;
    Pose::looking_at_scene(center)
}

fn route(drop: f64) -> Vec<Pose> {
    let mut poses = Vec::new();
    for i in 0..SAMPLES {
        poses.push(position(i as f64 / (SAMPLES - 1) as f64, 0.));
    }
    // Same return path and horizontal offsets for both arms. A short ramp
    // connects the passes instead of teleporting to the second height.
    for i in 0..SAMPLES {
        let fraction = (i as f64 + 0.5) / SAMPLES as f64;
        poses.push(position(
            1. - fraction,
            drop * ((i + 1) as f64 / 3.).min(1.),
        ));
    }
    poses
}

fn pose_json(pose: Pose) -> Value {
    json!({"center":pose.center.as_slice(),"rotation":row_major(&pose.rotation)})
}

pub(super) fn write(root: &Path) {
    fs::create_dir(root).expect("choose a new directory");
    let elements = scene(Variant::ControlledRoom);
    let lens = Intrinsics::for_plan(&sampling_plan());
    let (width, height) = (lens.width, lens.height);
    let truth = root.join("truth");
    fs::create_dir(&truth).unwrap();
    let mut paths = serde_json::Map::new();
    for (name, drop, count) in [
        ("single", 0., SAMPLES),
        ("level", 0., 2 * SAMPLES),
        ("lower", HEIGHT_CHANGE, 2 * SAMPLES),
    ] {
        let dir = root.join(name);
        fs::create_dir(&dir).unwrap();
        let mut frames = Vec::new();
        let mut poses = Vec::new();
        for (i, pose) in route(drop).into_iter().take(count).enumerate() {
            let pixels = format!("{i}.rgba");
            let path = dir.join(&pixels);
            let hash = if name != "single" && i < SAMPLES {
                let first = root.join("single").join(&pixels);
                fs::copy(&first, &path).unwrap();
                ContentHash::of_bytes(&fs::read(first).unwrap())
            } else {
                let frame = render(&elements, &lens, pose, SUPERSAMPLE).frame;
                fs::write(&path, &frame.rgba).unwrap();
                ContentHash::of_bytes(&frame.rgba)
            };
            frames.push(
                json!({"frame_index":i,"timestamp_seconds":i as f64 / FRAMES_PER_SECOND,
                "width":width,"height":height,"pixels":pixels,"content_hash":hash}),
            );
            poses.push(pose_json(pose));
        }
        paths.insert(name.into(), Value::Array(poses));
        fs::write(
            dir.join("keyframes.json"),
            json!({"schema_version":1,"frames":frames}).to_string(),
        )
        .unwrap();
    }
    let mut evaluation = Vec::new();
    for drop in [0., HEIGHT_CHANGE / 2., HEIGHT_CHANGE] {
        for i in 0..9 {
            let pose = position((i as f64 + 0.5) / 9., drop);
            let view = render(&elements, &lens, pose, SUPERSAMPLE);
            let id = evaluation.len();
            write_pfm(&truth.join(format!("{id}.pfm")), width, height, &view.depth);
            write_pgm(
                &truth.join(format!("{id}.pgm")),
                width,
                height,
                &view.instances,
            );
            evaluation.push(pose_json(pose));
        }
    }
    let objects: Vec<_> = elements
        .iter()
        .enumerate()
        .filter(|(_, e)| e.kind == Kind::Object)
        .map(|(i, _)| i + 1)
        .collect();
    fs::write(
        truth.join("study.json"),
        json!({"width":width,"height":height,"focal":lens.focal,
        "paths":paths,"evaluation":evaluation,"objects":objects})
        .to_string(),
    )
    .unwrap();
}

#[test]
fn return_pass_changes_only_height_and_keeps_cameras_outside_objects() {
    let elements = scene(Variant::ControlledRoom);
    for (i, (a, b)) in route(0.).into_iter().zip(route(HEIGHT_CHANGE)).enumerate() {
        assert_eq!(a.center.x, b.center.x);
        assert_eq!(a.center.z, b.center.z);
        assert_eq!(a.center.y == b.center.y, i < SAMPLES);
        for pose in [a, b] {
            assert!(elements
                .iter()
                .all(|e| !e.shape.contains(&e.local_point(&pose.center))));
        }
    }
}
