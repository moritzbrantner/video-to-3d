use super::*;
use crate::{multi_view::RegisteredCamera, FrameInput};

// Analytic silhouettes of a box. World Y is depth and image rows run down.
fn observation(frame: usize, eye: V, c: V, d: V) -> View {
    let mut bounds = [640., 480., 0., 0.];
    for i in 0..8 {
        let v = c - eye
            + V::from_fn(|k, _| {
                if i & (1 << k) == 0 {
                    d[k] / 2.
                } else {
                    -d[k] / 2.
                }
            });
        for (k, x) in [320. + 420. * v.x / v.y, 240. - 420. * v.z / v.y]
            .into_iter()
            .enumerate()
        {
            let px = x.clamp(0., [640., 480.][k]);
            bounds[k] = f64::min(bounds[k], px);
            bounds[k + 2] = f64::max(bounds[k + 2], px);
        }
    }
    View {
        frame,
        eye,
        bounds,
        f: 420.,
        size: [640., 480.],
        rotation: M::new(1., 0., 0., 0., 0., -1., 0., 1., 0.),
    }
}

fn catalog_data() -> &'static Catalog {
    static DATA: std::sync::OnceLock<Catalog> = std::sync::OnceLock::new();
    DATA.get_or_init(|| Catalog::from_json(DEFAULT_CATALOG).unwrap())
}
fn dimensions(label: &str) -> Option<V> {
    catalog_data().find(label).map(|m| V::from(m.size))
}
fn fixture(label: &'static str, center: V, d: V) -> Track<'static> {
    let view = |i: usize, x: f64| observation(i, V::new(x, 0., 1.4), center, d);
    let views = vec![view(0, -1.2), view(1, -0.5), view(3, 0.3), view(4, 1.3)];
    let model = dimensions(label).unwrap();
    let free = fit::fit(&views, model, None, 0.15).unwrap();
    Track {
        partial_frames: vec![],
        id: "track-test",
        masks: BTreeMap::new(),
        label,
        spec: catalog_data().find(label).unwrap(),
        views,
        held: view(2, 0.),
        model,
        free,
    }
}

#[test]
fn fits_joint_scale_and_perpendicular_facades_with_a_clipped_view() {
    for (angle, model) in [
        (0, V::new(0.75, 0.055, 0.39)),
        (90, V::new(0.055, 0.75, 0.39)),
    ] {
        let center = V::new(-1., 3., 1.5);
        let t = fixture("microwave", center, model * 1.35);
        assert_eq!(t.free.angle, angle);
        assert!((t.free.center - center).norm() < 0.01);
        assert!((t.free.scale - 1.35).abs() < 0.01);
        assert!(t.free.score > 0.99);
        assert_eq!(t.views.last().unwrap().bounds[0], 0.);
    }
}

#[test]
fn rejects_zero_baseline_behind_camera_and_contradictory_check_view() {
    let mut t = fixture("oven", V::new(0., 3., 0.4575), dimensions("oven").unwrap());
    assert!(fit::fit(&vec![t.views[0].clone(); 4], t.model, None, 0.15).is_none());
    assert_eq!(t.held.iou(V::new(0., -3., 0.), t.model), 0.);
    let original = catalog::propose(&t, 1., 0.).unwrap();
    assert!(original.supported());
    let base = original.base;
    t.held.bounds = [0., 0., 50., 50.];
    let revised = catalog::propose(&t, 1., 0.).unwrap();
    assert_eq!(revised.base, base);
    assert!(!revised.supported());
}

#[test]
fn shared_seam_preserves_support_and_suppresses_duplicate_tracks() {
    let counter = |x| fixture("cabinet", V::new(x, 4., 0.4575), V::new(1., 0.05, 0.915));
    let a = counter(-0.56);
    let b = counter(0.56);
    let unit = |t| catalog::wall_run(t, 0., &[(0, 4.66)]).unwrap();
    let mut units = [unit(&a), unit(&b)];
    assert!(units[0].overlaps(&unit(&a)));
    assert!(!units[0].overlaps(&units[1]));
    catalog::reconcile(&mut units);
    let gap = units[1].bounds().0.x - units[0].bounds().1.x;
    assert!((gap - 0.004).abs() < 1e-5, "{gap}");
    assert!(units.iter().all(catalog::Candidate::supported));
}

fn camera(frame_index: usize) -> RegisteredCamera {
    RegisteredCamera {
        frame_index,
        rotation: M::identity(),
        translation: V::new(-(frame_index as f64), 0., 0.),
    }
}

#[test]
fn alignment_uses_every_registered_pose_and_fails_on_stale_appearance() {
    let cameras = [camera(0), camera(1), camera(2)];
    let mut poses: Vec<_> = (0..3)
        .map(|frame| AppearanceCamera {
            frame,
            eye: [10. + 2. * frame as f64, 1., 0.],
            rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        })
        .collect();
    poses.reverse();
    let basis = gauge(&poses, &cameras).unwrap();
    assert_eq!(basis.baseline, 2.);
    assert_eq!(basis.origin, V::new(10., 1., 0.));
    poses[0].eye[1] += 0.01;
    assert!(gauge(&poses, &cameras).is_err());
    poses[0].frame = 1;
    assert!(gauge(&poses, &cameras).is_err());
}

#[test]
fn axes_need_contrast_and_return_a_right_handed_basis() {
    let mut frames: Vec<_> = (0..3)
        .map(|_| FrameInput {
            width: 128,
            height: 128,
            rgba: vec![0; 128 * 128 * 4],
        })
        .collect();
    let cams = [camera(0), camera(1), camera(2)];
    assert!(axes::estimate(&cams, &frames, 100.).is_err());
    for image in &mut frames {
        for y in 0..128 {
            for x in 0..128 {
                let i = 4 * (y * 128 + x);
                image.rgba[i..i + 3].fill(if (x / 32 + y / 32) % 2 == 0 { 255 } else { 0 });
            }
        }
    }
    let r = axes::estimate(&cams, &frames, 100.).unwrap();
    assert!((r.determinant() - 1.).abs() < 1e-8);
    assert!((r * V::x() - V::x()).norm() < 0.05);
    assert!((r * (-V::y()) - V::z()).norm() < 0.05);
}

#[test]
fn passing_the_near_end_keeps_the_visible_counter_but_rejects_one_behind() {
    // At depth 2 the front-right edge projects to x=215. The left edge
    // and both vertical extents run out of frame as the camera passes.
    let mut view = observation(0, V::zeros(), V::y(), V::repeat(0.1));
    view.bounds = [0., 0., 215., 480.];
    let size = V::new(0.2, 3., 1.);
    assert!((view.iou(V::new(-0.6, 0.5, 0.), size) - 1.).abs() < 1e-8);
    assert_eq!(view.iou(V::new(-0.6, -2., 0.), size), 0.);
}

fn case_tracks(side: f64, pane: bool) -> Vec<Track<'static>> {
    let mut counter = fixture("cabinet", V::new(0., 4., 0.4575), V::new(1.4, 0.05, 0.915));
    counter.id = "worktop";
    let mut upper = fixture(
        "cabinet",
        V::new(-side * 0.2, 4.32, 1.76),
        V::new(1., 0.05, 0.86),
    );
    upper.id = "cupboard";
    let mut end = if pane {
        fixture(
            "window",
            V::new(side * 0.5, 4.25, 1.71),
            V::new(0.29, 0.02, 0.99),
        )
    } else {
        fixture(
            "cabinet",
            V::new(side * 0.5, 4.455, 1.59),
            V::new(0.4, 0.41, 1.34),
        )
    };
    end.id = "end";
    vec![counter, upper, end]
}

fn cabinet_surround(t: &Track, count: usize) -> SemanticInventoryArtifact {
    use crate::semantic_inventory::*;
    let observations: Vec<_> = t
        .views
        .iter()
        .take(count)
        .map(|v| {
            let [l, u, r, b] = v.bounds.map(|n| n as u64);
            let x = l - 6;
            let y = u - 6;
            let width = r + 6 - x;
            let height = b + 24 - y;
            let mut counts = vec![y * 640 + x, width];
            for _ in 1..height {
                counts.extend([640 - width, width]);
            }
            counts.push(640 * (481 - y - height) - x - width);
            SemanticObservation {
                id: format!("o{}", v.frame),
                label: "cabinet".into(),
                frame_index: v.frame,
                bbox: [x, y, x + width, y + height].map(|n| n as f64),
                detection_confidence: 0.9,
                mask_confidence: Some(0.95),
                mask: Some(SemanticMask {
                    encoding: MaskEncoding::RleRowMajor,
                    width: 640,
                    height: 480,
                    counts,
                }),
            }
        })
        .collect();
    let track = SemanticTrack {
        id: "outer".into(),
        label: "cabinet".into(),
        observations: observations.iter().map(|o| o.id.clone()).collect(),
        association_confidence: 0.9,
    };
    SemanticInventoryArtifact {
        schema_version: 1,
        status: SegmentationStatus::Available,
        unavailable_reason: None,
        provider: SemanticProvider {
            id: "fixture".into(),
            revision: "1".into(),
            models: vec![],
            runtime: None,
        },
        frames: vec![],
        vocabulary: SemanticVocabulary {
            source: VocabularySource::Project,
            terms: vec!["cabinet".into(), "window".into()],
        },
        observations,
        tracks: vec![track],
        uncertainties: vec![],
        measurements: None,
        review: None,
    }
}

fn recover_end(tracks: &[Track], count: usize) -> (Vec<String>, usize) {
    let mut units: Vec<_> = tracks[..2]
        .iter()
        .map(|t| catalog::wall_run(t, 0., &[(0, 4.66)]).unwrap())
        .collect();
    let t = &tracks[2];
    let mut windows: Vec<_> = catalog::propose(t, 1., 0.).into_iter().collect();
    let inventory = cabinet_surround(t, count);
    let links = relations::recover(
        tracks,
        &mut units,
        &mut windows,
        &inventory,
        &catalog_data().infill,
    );
    if let Some(end) = units.get(2) {
        assert_eq!(end.kind, "display_cabinet");
        assert_eq!(links["end"]["base"], "worktop");
        assert_eq!(links["end"]["neighbor"], "cupboard");
        assert_eq!(end.params["side"], units[0].params["end"]);
        assert!(end.held > 0.8);
        assert!(units[..2].iter().all(|a| !end.overlaps(a)));
    }
    (
        units.iter().map(|u| u.track.id.to_string()).collect(),
        windows.len(),
    )
}

#[test]
fn counter_standing_cabinets_need_space_and_a_consistent_check_view() {
    for side in [-1., 1.] {
        let mut tracks = case_tracks(side, false);
        assert_eq!(recover_end(&tracks, 0).0, ["worktop", "cupboard", "end"]);
        tracks[2].held.bounds = [5., 5., 12., 18.];
        assert_eq!(recover_end(&tracks, 0).0.len(), 2);
        let mut tracks = case_tracks(side, false);
        tracks[1] = fixture("cabinet", V::new(0., 4.32, 1.76), V::new(1.4, 0.05, 0.86));
        assert_eq!(recover_end(&tracks, 0).0.len(), 2);
    }
}

#[test]
fn window_requires_repeated_enclosing_cabinet_masks_before_becoming_a_pane() {
    let tracks = case_tracks(1., true);
    let (unchanged, openings) = recover_end(&tracks, 1);
    assert_eq!(unchanged.len(), 2);
    assert_eq!(openings, 1);
    let (recovered, openings) = recover_end(&tracks, 2);
    assert_eq!(recovered.len(), 3);
    assert_eq!(openings, 0);
}

#[test]
fn over_appliance_fit_accounts_for_depth_and_keeps_unrelated_cupboards() {
    let mut fridge = fixture(
        "refrigerator",
        V::new(0., 3.35, 0.885),
        dimensions("refrigerator").unwrap(),
    );
    fridge.id = "fridge";
    let appliance = catalog::propose(&fridge, 1., 0.).unwrap();
    let mut t = fixture("cabinet", V::new(0., 3.68, 2.02), V::new(0.9, 0.64, 0.48));
    t.id = "overhead";
    let mut wide = catalog::Candidate {
        track: &t,
        kind: "bridge",
        base: V::new(0., 3.61, 1.8),
        angle: 0,
        dims: V::new(1.7, 0.39, 0.39),
        params: json!({}),
        score: 0.6,
        held: 0.6,
    };
    let neighbors = [appliance];
    let actual = relations::stacked(&wide, &neighbors).unwrap();
    assert_eq!(actual.dims, V::new(0.9, 0.64, 0.48));
    assert!(actual.held > 0.97);
    wide.base.x = 1.5;
    assert!(relations::stacked(&wide, &neighbors).is_none());
}

#[test]
fn template_free_shape_uses_masks_and_rejects_a_disagreeing_reserved_view() {
    use crate::multi_view_objects::tests::{camera, sphere_mask};
    let cams = [-1., -0.5, 0., 0.5, 1.]
        .into_iter()
        .enumerate()
        .map(|(i, x)| camera(x, i))
        .collect::<Vec<_>>();
    let mut observations = cams.iter().map(|c| sphere_mask(c, 0)).collect::<Vec<_>>();
    let views = cams
        .iter()
        .zip(&observations)
        .map(|(c, o)| View {
            frame: c.frame_index,
            eye: -V::from(c.translation),
            rotation: M::identity(),
            f: c.focal_pixels,
            size: [96., 96.],
            bounds: o.bbox,
        })
        .collect::<Vec<_>>();
    let request = ReconstructionRequest {
        frames: (0..5)
            .map(|i| FrameInput {
                width: 96,
                height: 96,
                rgba: vec![if i == 2 { 255 } else { 37 }; 96 * 96 * 4],
            })
            .collect(),
        options: Default::default(),
    };
    let run = |obs: &[crate::semantic_inventory::SemanticObservation]| {
        let map = obs.iter().map(|o| (o.frame_index, o)).collect();
        hull::carve(&views, &map, &[], &[], &request, Default::default())
    };
    let (_, first) = run(&observations).unwrap();
    assert!(first.check > 0.75 && first.faces.len() > 100);
    assert!(
        !first.colors.contains(&[255; 3]),
        "check colors leaked into fit"
    );
    for o in &mut observations {
        o.label = "never-seen-before".into();
    }
    let (_, unlabeled) = run(&observations).unwrap();
    assert_eq!(unlabeled.vertices, first.vertices);
    assert_eq!(unlabeled.faces, first.faces);
    observations[2] = sphere_mask(&cams[2], 32);
    assert!(run(&observations).is_err());
}

#[test]
fn wall_runs_accept_new_labels_dimensions_and_builders_from_data() {
    let source = json!({"version":1,"prompts":{"studio":["acoustic panel"]},
        "models":[{"labels":["acoustic panel"],"size":[1.,0.05,1.2],"fit":"wall_run",
            "rows":[{"builder":"panel","name":"Acoustic panel","sections":[[0.8,1.2,0.12]]}]}]});
    let catalog = Catalog::from_json(&source.to_string()).unwrap();
    let mut t = fixture("cabinet", V::new(0., 3.88, 1.4), V::new(1., 0.05, 1.2));
    t.spec = catalog.find("acoustic panel").unwrap();
    t.label = "acoustic panel";
    let fitted = catalog::wall_run(&t, 0., &[(0, 4.)]).unwrap();
    assert_eq!(fitted.kind, "panel");
    assert_eq!(fitted.dims, V::new(1., 0.12, 1.2));
    assert!(fitted.held > 0.97);
    let mut bad = source;
    bad["models"][0]["rows"][0]["sections"][0][1] = json!(-1.);
    assert!(Catalog::from_json(&bad.to_string()).is_err());
    let mut repeated: Value = serde_json::from_str(DEFAULT_CATALOG).unwrap();
    repeated["models"][1]["labels"] = repeated["models"][0]["labels"].clone();
    assert!(Catalog::from_json(&repeated.to_string()).is_err());
}

#[test]
fn overlapping_hull_bounds_need_repeated_image_separation_to_keep_both() {
    fn object<'a>(track: &'a Track) -> catalog::Candidate<'a> {
        catalog::Candidate {
            track,
            kind: "sampled",
            base: V::zeros(),
            angle: 0,
            dims: V::repeat(1.),
            params: Value::Null,
            score: 0.9,
            held: 0.9,
        }
    }
    use crate::semantic_inventory::MaskEncoding;
    let shape = Model::unconstrained();
    // Two diagonals have identical bounding rectangles and disjoint pixels.
    let mask = |counts| SemanticMask {
        width: 2,
        height: 2,
        encoding: MaskEncoding::RleRowMajor,
        counts,
    };
    let first = mask(vec![0, 1, 2, 1]);
    let second = mask(vec![1, 2, 1]);
    let inset = mask(vec![0, 1, 3]);
    assert_eq!(first.foreground_bounds(), second.foreground_bounds());
    let mut a = fixture("globe", V::new(0., 4., 1.), V::repeat(0.28));
    let mut b = fixture("globe", V::new(0., 4., 1.), V::repeat(0.28));
    a.spec = &shape;
    b.spec = &shape;
    a.masks = BTreeMap::from([(0, &first), (1, &first)]);
    b.masks = a.masks.clone();
    assert!(object(&a).overlaps(&object(&b)));
    b.masks.insert(0, &second);
    b.masks.insert(1, &inset);
    assert!(object(&a).overlaps(&object(&b)));
    b.masks.insert(1, &second);
    assert!(!object(&a).overlaps(&object(&b)));
}

#[test]
fn primitive_aliases_are_data_and_unknown_shapes_fail_at_load_time() {
    let mut source = json!({"version":1,"prompts":{"props":["marble"]},
        "models":[{"labels":["marble"],"size":[0.02,0.02,0.02],"fit":"sampled","builder":"sphere"}]});
    let catalog = Catalog::from_json(&source.to_string()).unwrap();
    assert_eq!(catalog.find("marble").unwrap().builder, "sphere");
    source["models"][0]["builder"] = json!("unknown");
    assert!(Catalog::from_json(&source.to_string()).is_err());
}

#[test]
fn rejected_elongated_hull_does_not_lower_the_room() {
    let shape = Model::unconstrained();
    let mut tracks = vec![];
    let mut surfaces = BTreeMap::new();
    for (id, score, h) in [("fit", 0.9, 1.), ("duplicate", 0.7, 2.)] {
        let mut t = fixture("globe", V::new(0., 4., 1.), V::repeat(0.28));
        t.spec = &shape;
        t.id = id;
        t.free.center.z = 1.;
        t.free.size.z = h;
        t.free.scale = h;
        t.free.score = score;
        surfaces.insert(
            id,
            hull::Surface {
                vertices: vec![],
                faces: vec![],
                check: score,
                colors: vec![],
                atlas: None,
                plane: None,
                profile: None,
                removed_vertices: 0,
                origin: crate::EvidenceOrigin::RevalidatedCompletion,
            },
        );
        tracks.push(t);
    }
    let (anchor, floor) = recipe::relative_frame(&tracks, &surfaces).unwrap();
    assert_eq!(anchor.id, "fit");
    assert_eq!(floor, 0.5);
}
