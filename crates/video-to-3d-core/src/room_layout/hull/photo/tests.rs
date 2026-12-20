use super::*;
use crate::room_layout::hull::tests::{rectangle, view};
use crate::{placement_validation::PlacementValidation, FrameInput};

fn example(held: u8, fitting: u8) -> Value {
    let views = (0..5).map(view).collect::<Vec<_>>();
    let observations = views.iter().map(rectangle).collect::<Vec<_>>();
    let cameras = views.iter().map(View::camera).collect::<Vec<_>>();
    let masks = cameras
        .iter()
        .zip(&observations)
        .map(|(camera, obs)| mv::View::new(camera, obs).unwrap())
        .collect::<Vec<_>>();
    let request = ReconstructionRequest {
        frames: (0..5)
            .map(|i| FrameInput {
                width: 96,
                height: 96,
                rgba: vec![
                    if i == 2 {
                        held
                    } else if i == 0 {
                        255
                    } else {
                        fitting
                    };
                    96 * 96 * 4
                ],
            })
            .collect(),
        options: Default::default(),
    };
    let mesh = mv::HullMesh {
        vertices: vec![
            [-0.54, -0.54, 4.],
            [0.54, -0.54, 4.],
            [0.54, 0.54, 4.],
            [-0.54, 0.54, 4.],
            [-0.1, -0.1, 5.],
            [0.1, -0.1, 5.],
            [0., 0.1, 5.],
        ],
        triangles: vec![[0, 1, 2], [0, 2, 3], [4, 5, 6]],
        validation: PlacementValidation {
            verdict: PlacementVerdict::Accepted,
            needs_review: false,
            views: vec![],
            reason: String::new(),
        },
    };
    let result = paint(&mesh, &[[40; 3]; 7], &cameras, &masks, &request).unwrap();
    let mut limited = mesh;
    limited.triangles.remove(1);
    // One of the two faces lacks a visible source. Keep vertex colors.
    assert!(paint(&limited, &[[40; 3]; 7], &cameras, &masks, &request).is_none());
    result
}

#[test]
fn occluded_faces_keep_fallback_and_held_pixels_cannot_supply_texture() {
    let result = example(255, 40);
    assert_eq!(result, example(0, 40));
    assert_ne!(result["png"], example(255, 65)["png"]);
    assert_eq!(result["uv"].as_array().unwrap().len(), 9);
    assert_eq!(result["projected"]["faces"], 2);
    assert_eq!(result["projected"]["total"], 3);
    let used = result["projected"]["frames"].as_object().unwrap();
    assert!(!used.contains_key("0") && !used.contains_key("2"));
}

#[test]
fn padded_texels_never_sample_outside_the_triangle() {
    for y in 0..TILE {
        for x in 0..TILE {
            let w = weights(x, y);
            assert!((w.iter().sum::<f64>() - 1.).abs() < 1e-10);
            assert!(w.iter().all(|&v| (0.0..=1.0).contains(&v)));
        }
    }
}

#[test]
fn subpixel_projections_cannot_displace_interpolated_colors() {
    let v = view(2);
    let obs = rectangle(&v);
    let camera = v.camera();
    let mask = mv::View::new(&camera, &obs).unwrap();
    let image = FrameInput {
        width: 96,
        height: 96,
        rgba: vec![128; 96 * 96 * 4],
    };
    let photo = Photo {
        camera: &camera,
        mask: &mask,
        image: &image,
    };
    let depth = vec![4.; 96 * 96];
    let triangle = |size| {
        [
            V::new(0., 0., 4.),
            V::new(size, 0., 4.),
            V::new(0., size, 4.),
        ]
    };
    assert!(photo.quality(triangle(0.25), &depth) > 0.);
    assert_eq!(photo.quality(triangle(0.01), &depth), 0.);
    assert_eq!(photo.quality(triangle(0.25), &vec![3.; 96 * 96]), 0.);
}
