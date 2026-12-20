//! Nested mask evidence. The sidecar proposes regions in individual frames.
//! Only the registered cameras and shared silhouette checks can give them depth.
use super::*;
use crate::{
    multi_view_objects as mv,
    object_identity::project,
    placement_validation::PlacementVerdict,
    semantic_inventory::{MaskEncoding, SemanticFrame, SemanticObservation},
};
mod alignment;
mod correspondence;
mod flat;
mod parallax;
mod temporal;

#[derive(Deserialize)]
struct Report {
    version: u32,
    model: String,
    revision: String,
    records: Vec<Record>,
    #[serde(default)]
    propagated: BTreeMap<String, temporal::Prediction>,
}
#[derive(Deserialize)]
struct Record {
    observation: String,
    content_hash: ContentHash,
    nodes: Vec<Node>,
}

#[derive(Deserialize)]
struct Node {
    #[serde(default)]
    contrast: bool,
    parent: Option<usize>,
    confidence: f64,
    counts: Vec<u64>,
}

struct Proposal {
    contrast: bool,
    obs: SemanticObservation,
    level: usize,
    parent: Option<usize>,
}

struct Crop<'a> {
    root: &'a SemanticObservation,
    nodes: Vec<Proposal>,
}

pub(super) struct Evidence<'a> {
    model: String,
    revision: String,
    by_track: BTreeMap<String, BTreeMap<usize, Crop<'a>>>,
    propagated: BTreeMap<String, temporal::Prediction>,
}

fn read_nodes(
    root: &SemanticObservation,
    frame: &SemanticFrame,
    nodes: Vec<Node>,
) -> Result<Vec<Proposal>, String> {
    let original = root.mask.as_ref().ok_or("Missing source mask")?;
    let mut proposals: Vec<Proposal> = vec![];
    if nodes.len() > 96 {
        return Err("Too many masks for one crop".into());
    }
    for (index, n) in nodes.into_iter().enumerate() {
        let (parent, level) = match n.parent {
            None => (original, 1),
            Some(i) => {
                let previous = proposals.get(i).ok_or("Invalid parent mask index")?;
                (previous.obs.mask.as_ref().unwrap(), previous.level + 1)
            }
        };
        if level > 4 || !(0.0..=1.).contains(&n.confidence) {
            return Err("Invalid segmentation depth or confidence".into());
        }
        let mask = SemanticMask {
            encoding: MaskEncoding::RleRowMajor,
            width: frame.width,
            height: frame.height,
            counts: n.counts,
        };
        let id = format!("{}/{}", root.id, index);
        mask.validate(frame, &root.bbox, &id)?;
        let area = |m: &SemanticMask| m.counts.iter().skip(1).step_by(2).sum::<u64>();
        if area(&mask) >= area(parent) || catalog::intersection(&mask, parent) != area(&mask) {
            return Err(format!("Mask {id} is not a strict subset of its parent"));
        }
        let bbox = mask.foreground_bounds().ok_or("Empty part mask")?;
        proposals.push(Proposal {
            contrast: n.contrast,
            level,
            parent: n.parent,
            obs: SemanticObservation {
                id,
                frame_index: root.frame_index,
                label: "part".into(),
                bbox,
                detection_confidence: root.detection_confidence,
                mask: Some(mask),
                mask_confidence: Some(n.confidence),
            },
        });
    }
    Ok(proposals)
}

impl<'a> Evidence<'a> {
    pub fn read(text: &str, inventory: &'a SemanticInventoryArtifact) -> Result<Self, String> {
        let report: Report = serde_json::from_str(text).map_err(|e| e.to_string())?;
        if report.version != 1 || report.model.is_empty() || report.revision.is_empty() {
            return Err("Invalid nested mask provider".into());
        }
        let tracks = inventory
            .tracks
            .iter()
            .flat_map(|t| t.observations.iter().map(|id| (id, &t.id)))
            .collect::<BTreeMap<_, _>>();
        let obs = inventory
            .observations
            .iter()
            .map(|o| (&o.id, o))
            .collect::<BTreeMap<_, _>>();
        let frames = inventory
            .frames
            .iter()
            .map(|f| (f.frame_index, f))
            .collect::<BTreeMap<_, _>>();
        let mut result = Self {
            model: report.model,
            revision: report.revision,
            by_track: BTreeMap::new(),
            propagated: report.propagated,
        };
        for record in report.records {
            let id = &record.observation;
            let track = tracks.get(id).ok_or("Missing parent track")?;
            let parent = obs.get(id).ok_or("Missing parent observation")?;
            let frame = frames[&parent.frame_index];
            if record.content_hash != frame.content_hash {
                return Err("Part masks belong to different pixels".into());
            }
            let checked = read_nodes(parent, frame, record.nodes)?;
            if result
                .by_track
                .entry((*track).clone())
                .or_default()
                .insert(
                    frame.frame_index,
                    Crop {
                        root: parent,
                        nodes: checked,
                    },
                )
                .is_some()
            {
                return Err("Duplicate part proposal frame".into());
            }
        }
        Ok(result)
    }

    pub fn reconstruct(
        &self,
        a: &catalog::Candidate,
        request: &ReconstructionRequest,
        surface: Option<&mut hull::Surface>,
    ) -> Option<Value> {
        let records = self.by_track.get(a.track.id)?;
        let mut groups = vec![];
        for v in a.track.views.iter().chain([&a.track.held]) {
            if let Some(Crop { nodes, .. }) = records.get(&v.frame) {
                groups.push(
                    nodes
                        .iter()
                        .map(|p| correspondence::Sample::new(p, v))
                        .collect::<Vec<_>>(),
                );
            }
        }
        groups.sort_by_key(|g| g.first().map(|s| s.view.frame));
        let tracks = correspondence::associate(&groups, a.bounds());
        let visible = groups.iter().filter_map(|g| g.first()).collect::<Vec<_>>();
        let middle = visible.get(visible.len() / 2).map(|s| s.view.frame);
        let mut local = 0;
        let parent = surface
            .as_deref()
            .map(|s| parallax::Parent::new(a, s, records));
        let mut meshes = vec![];
        let mut matched = vec![];
        let mut failures = BTreeMap::new();
        for observations in &tracks {
            match carve(
                observations,
                request,
                a.bounds(),
                parent.as_ref(),
                Some((&self.propagated, records)),
            ) {
                Ok(mut mesh) => {
                    if Some(observations[observations.len() / 2].view.frame) != middle {
                        mesh["local_window"] = json!(true);
                        local += 1;
                    }
                    let contrast = observations
                        .iter()
                        .filter(|s| s.contrast)
                        .map(|s| s.view.frame)
                        .collect::<Vec<_>>();
                    if !contrast.is_empty() {
                        mesh["contrast_frames"] = json!(contrast);
                    }
                    meshes.push(mesh);
                    matched.push(observations);
                }
                Err(why) => *failures.entry(why).or_insert(0usize) += 1,
            }
        }
        if let Some(atlas) = surface.and_then(|s| s.atlas.as_mut()) {
            for (mesh, samples) in meshes.iter_mut().zip(matched) {
                let Some(tile) = mesh["parallax"]["contact_tile"].as_u64() else {
                    continue;
                };
                let fitting = samples
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != samples.len() / 2)
                    .filter_map(|(_, s)| {
                        a.track.masks.get(&s.view.frame)?;
                        Some((s.view.camera(), s.obs, records.get(&s.view.frame)?.root))
                    })
                    .collect::<Vec<_>>();
                if let Some(receipt) = hull::detach(
                    atlas,
                    tile as usize,
                    a.bounds(),
                    &fitting,
                    request,
                    Some((
                        samples[samples.len() / 2].view.camera(),
                        samples[samples.len() / 2].obs,
                    )),
                ) {
                    mesh["attachment"] = receipt;
                }
            }
        }
        let masks = records.values().map(|c| c.nodes.len()).sum::<usize>();
        let nested = records
            .values()
            .flat_map(|c| &c.nodes)
            .filter(|n| n.level > 1)
            .count();
        let frames=records.iter().filter(|(_,c)|!c.nodes.is_empty()).map(|(&frame,Crop { nodes, .. })| {
            let regions = nodes.iter().map(|p| {
                let mut row = json!({"id":p.obs.id,"parent":p.parent,"level":p.level,
                    "confidence":p.obs.mask_confidence,"bounds":p.obs.bbox,"runs":p.obs.mask.as_ref().unwrap().counts});
                if p.contrast {
                    row["contrast"] = json!(true);
                }
                row
            }).collect::<Vec<_>>();
            json!({"frame":frame,"width":request.frames[frame].width,"height":request.frames[frame].height,"nodes":regions})
        }).collect::<Vec<_>>();
        Some(
            json!({"model":self.model,"revision":self.revision,"crops":records.len(),"masks":masks,"nested":nested,
        "tracks":tracks.len(),"local_matches":local,"rejected":failures,"frames":frames,"meshes":meshes}),
        )
    }
}

// Only a revalidated, depth-bounded mesh crossing the fitted parent face
// can extend past that face. Keep all other parent bounds unchanged.
fn within_parent(vertices: &[[f64; 3]], (lo, hi): (V, V), contact: Option<(usize, f64)>) -> bool {
    let padding = (hi - lo).max() * 0.06;
    let limit = |tile| {
        contact
            .filter(|&(face, _)| face == tile)
            .map_or(padding, |(_, depth)| depth.max(padding))
    };
    vertices.iter().all(|v| {
        (0..3).all(|axis| {
            v[axis] >= lo[axis] - limit(2 * axis) && v[axis] <= hi[axis] + limit(2 * axis + 1)
        })
    })
}

fn carve(
    samples: &[&correspondence::Sample],
    request: &ReconstructionRequest,
    bounds: (V, V),
    parent: Option<&parallax::Parent<'_>>,
    tracking: Option<temporal::Input<'_>>,
) -> Result<Value, &'static str> {
    let cameras = samples.iter().map(|s| s.view.camera()).collect::<Vec<_>>();
    let masks = samples
        .iter()
        .zip(&cameras)
        .map(|(s, c)| mv::View::new(c, s.obs).ok_or("missing mask"))
        .collect::<Result<Vec<_>, _>>()?;
    let mut outcome = mv::HullOutcome {
        views: cameras.iter().map(|c| c.frame_index).collect(),
        ..Default::default()
    };
    let frames = samples
        .iter()
        .map(|s| {
            let f = &request.frames[s.view.frame];
            (
                s.view.frame,
                f.width as usize,
                f.height as usize,
                f.rgba.as_slice(),
            )
        })
        .collect::<Vec<_>>();
    mv::reconstruct_one(
        &masks,
        &[],
        false,
        &mut outcome,
        &frames,
        mv::Carving::Intersection { clip: None },
    )?;
    let mut mesh = outcome.mesh.take().ok_or("no shared volume")?;
    // A raw intersection can extend well past the surface. Validate the
    // selected mesh after clipping it to the measured relief interval.
    let parallax = parent.map(|parent| parent.measure(samples, &masks, &frames, &mut mesh));
    let mut cleanup = connected(&masks, &frames, &mut mesh);
    if !parallax
        .as_ref()
        .is_some_and(|p| p["geometry"]["accepted"] == true)
    {
        let eyes = samples
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != samples.len() / 2)
            .map(|(_, sample)| sample.view.eye);
        let center =
            mesh.vertices.iter().map(|&v| V::from(v)).sum::<V>() / mesh.vertices.len() as f64;
        if mv::footprint::diverse(center, eyes) {
            let trial = refine_masks(&masks, &frames, &mut mesh, bounds);
            if trial["accepted"] == true {
                cleanup = json!({"status":"closed"});
            }
            cleanup["boundary"] = trial;
        } else {
            cleanup["boundary"] = json!({"accepted":false,"reason":"limited angles"});
        }
    }
    let mut temporal = Value::Null;
    if cleanup["boundary"].is_object() {
        if let Some(input) = tracking {
            let context = temporal::Context {
                input,
                samples,
                masks: &masks,
                frames: &frames,
                request,
                bounds,
            };
            temporal = context.retry(&mut mesh, parallax.as_ref());
            if temporal["accepted"] == true {
                cleanup = json!({"status":"closed"});
            }
        }
    }
    let alignment = if cleanup["status"] != "unresolved"
        && (cleanup["boundary"].is_object() || temporal["accepted"] == true)
    {
        alignment::adjust(samples, &cameras, &masks, bounds, &mut mesh)
    } else {
        Value::Null
    };
    let (check, outline) = mv::check_outline(&masks[samples.len() / 2], &mesh);
    if check < 0.55 {
        return Err("weak reserved silhouette");
    }
    if mesh.validation.verdict == PlacementVerdict::Contradicted {
        return Err("contradicted placement");
    }
    let contact = parallax.as_ref().and_then(|d| {
        Some((
            d["contact_tile"].as_u64()? as usize,
            d["offset"].as_f64()? + d["geometry"]["margin"].as_f64()? + d["step"].as_f64()?,
        ))
    });
    if !within_parent(&mesh.vertices, bounds, contact) {
        return Err("outside parent extent");
    }
    outcome.holdout_mask_iou = Some(check);
    let sources = samples
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != samples.len() / 2)
        .map(|(_, s)| s.obs);
    let (points, _, origin) = mv::checked_surface(
        &mesh,
        &outcome,
        &frames,
        sources,
        &cameras,
        mv::ColorGaps::Interpolate,
    )
    .map_err(|_| "invalid surface evidence")?;
    let colors = points.iter().map(|p| [p.r, p.g, p.b]).collect::<Vec<_>>();
    Ok(
        json!({"vertices":mesh.vertices,"faces":mesh.triangles,"colors":colors,"origin":origin,
        "topology":cleanup,"temporal":temporal,"alignment":alignment,"parallax":parallax,"flat":flat::compare(samples,&masks,&mesh.vertices),
        "held_frame":outcome.holdout_frame,"held_iou":check,"check_outline":outline,"views":outcome.views,
        "observations":samples.iter().map(|s|&s.obs.id).collect::<Vec<_>>()}),
    )
}

fn scores(masks: &[mv::View<'_>], m: &mv::HullMesh) -> [f64; 2] {
    [
        hull::training_iou(masks, &m.vertices, &m.triangles),
        mv::mask_iou(&masks[masks.len() / 2], &m.vertices, &m.triangles),
    ]
}

// This is still a silhouette hypothesis. Never replace a shape with
// measured relief, infer contact, or use the check mask to tune the filter.
fn refine_masks(
    masks: &[mv::View<'_>],
    frames: &[mv::FramePixels<'_>],
    mesh: &mut mv::HullMesh,
    bounds: (V, V),
) -> Value {
    let mut trial = mv::HullOutcome::default();
    if let Err(reason) = mv::reconstruct_one(
        masks,
        &[],
        false,
        &mut trial,
        frames,
        mv::Carving::SoftIntersection(None),
    ) {
        return json!({"accepted":false,"reason":reason});
    }
    let Some(candidate) = trial.mesh else {
        return json!({"accepted":false,"reason":"empty"});
    };
    let before = scores(masks, mesh);
    let after = scores(masks, &candidate);
    let closed = mv::component::single_surface(&candidate.triangles, candidate.vertices.len());
    let reason = if !closed {
        "open"
    } else if candidate.validation.verdict != PlacementVerdict::Accepted {
        "invalid"
    } else if !within_parent(&candidate.vertices, bounds, None) {
        "outside"
    } else if after[0] < 0.55 || after[0] <= before[0] {
        "fit"
    } else if after[1] < 0.55 || after[1] < before[1] {
        "check"
    } else {
        "improved"
    };
    let accepted = reason == "improved";
    let mut report = json!({"accepted":accepted,"reason":reason,"before":before,"after":after});
    if accepted {
        report["previous_outline"] = json!(mv::check_outline(&masks[masks.len() / 2], mesh).1);
        *mesh = candidate;
    }
    report
}

// Do not use topology cleanup as evidence of relief. The original mesh
// alone is tested for depth and attachment before this diagnostic pass.
fn connected(
    masks: &[mv::View<'_>],
    frames: &[mv::FramePixels<'_>],
    mesh: &mut mv::HullMesh,
) -> Value {
    if mv::component::single_surface(&mesh.triangles, mesh.vertices.len()) {
        return json!({"status":"closed"});
    }
    let mut trial = mv::HullOutcome::default();
    if let Err(reason) = mv::reconstruct_one(
        masks,
        &[],
        false,
        &mut trial,
        frames,
        mv::Carving::ConnectedIntersection,
    ) {
        return json!({"status":"unresolved","reason":reason});
    }
    let Some(candidate) = trial.mesh else {
        return json!({"status":"unresolved"});
    };
    let before = scores(masks, mesh);
    let after = scores(masks, &candidate);
    let closed = mv::component::single_surface(&candidate.triangles, candidate.vertices.len());
    let accepted = closed
        && candidate.validation.verdict == PlacementVerdict::Accepted
        && after
            .iter()
            .zip(before)
            .all(|(&new, old)| new >= 0.55 && new + 0.05 >= old);
    if accepted {
        *mesh = candidate;
    }
    json!({"status":if accepted {"repaired"} else {"unresolved"}, "closed":closed,"before":before,"after":after})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn relief_only_extends_the_measured_side_within_its_uncertainty() {
        let bounds = (-V::repeat(0.5), V::repeat(0.5));
        for face in 0..6 {
            let axis = face / 2;
            let sign = if face % 2 == 0 { -1. } else { 1. };
            let p = V::ith(axis, sign * 0.58);
            let accepted = |p: V, f| within_parent(&[p.into()], bounds, Some((f, 0.09)));
            assert!(!within_parent(&[p.into()], bounds, None));
            assert!(accepted(p, face));
            assert!(!accepted(p, face ^ 1));
            assert!(!accepted(p * 1.1, face));
            assert!(!accepted(p + V::ith((axis + 1) % 3, 0.59), face));
        }
    }

    fn source() -> (SemanticFrame, SemanticObservation) {
        let frame = SemanticFrame {
            frame_index: 7,
            width: 6,
            height: 2,
            content_hash: ContentHash::of_bytes(&[1; 48]),
        };
        let root = SemanticObservation {
            id: "source".into(),
            frame_index: 7,
            label: "item".into(),
            bbox: [0., 0., 6., 2.],
            detection_confidence: 0.9,
            mask_confidence: Some(0.9),
            mask: Some(SemanticMask {
                encoding: MaskEncoding::RleRowMajor,
                width: 6,
                height: 2,
                counts: vec![0, 5, 2, 5],
            }),
        };
        (frame, root)
    }
    fn node(parent: Option<usize>, counts: Vec<u64>) -> Node {
        Node {
            contrast: false,
            parent,
            counts,
            confidence: 0.91,
        }
    }
    #[test]
    fn smaller_masks_keep_full_frame_coordinates_and_parent_links() {
        let (frame, root) = source();
        let children = read_nodes(
            &root,
            &frame,
            vec![
                node(None, vec![1, 3, 4, 3, 1]),
                node(Some(0), vec![9, 2, 1]),
            ],
        )
        .unwrap();
        assert_eq!(children[1].obs.bbox, [3., 1., 5., 2.]);
        assert_eq!(children[1].level, 2);
        assert_eq!(children[1].obs.frame_index, 7);
    }

    #[test]
    fn reject_holes_repeated_masks_cycles_and_bad_rle() {
        let (frame, root) = source();
        for bad in [
            node(None, vec![5, 2, 5]),
            node(None, vec![0, 5, 2, 5]),
            node(Some(0), vec![1, 1, 10]),
            node(None, vec![1, u64::MAX]),
        ] {
            assert!(read_nodes(&root, &frame, vec![bad]).is_err());
        }
        // Inside the original mask, outside the intermediate mask.
        assert!(read_nodes(
            &root,
            &frame,
            vec![node(None, vec![1, 3, 8]), node(Some(0), vec![8, 1, 3])]
        )
        .is_err());
    }

    #[test]
    fn child_carving_uses_silhouettes_and_excludes_check_pixels() {
        use crate::multi_view_objects::tests::sphere_mask;
        let views = (0..5)
            .map(|frame| View {
                frame,
                eye: V::new((frame as f64 - 2.) * 0.4, 0., 0.),
                rotation: M::identity(),
                size: [96.; 2],
                f: 100.,
                bounds: [0.; 4],
            })
            .collect::<Vec<_>>();
        let request = ReconstructionRequest {
            frames: (0..5)
                .map(|i| crate::FrameInput {
                    width: 96,
                    height: 96,
                    rgba: vec![if i == 2 { 255 } else { 37 }; 96 * 96 * 4],
                })
                .collect(),
            options: Default::default(),
        };
        let check = |shift| {
            let nodes = views
                .iter()
                .map(|view| Proposal {
                    contrast: false,
                    obs: sphere_mask(&view.camera(), if view.frame == 2 { shift } else { 0 }),
                    level: 2,
                    parent: Some(0),
                })
                .collect::<Vec<_>>();
            let samples = nodes
                .iter()
                .zip(&views)
                .map(|(p, v)| correspondence::Sample::new(p, v))
                .collect::<Vec<_>>();
            carve(
                &samples.iter().collect::<Vec<_>>(),
                &request,
                (V::new(-1., -1., 1.), V::new(1., 1., 5.)),
                None,
                None,
            )
        };
        let mesh = check(0).unwrap();
        assert_eq!(mesh["held_frame"], 2);
        assert_eq!(mesh["flat"]["ambiguous"], true);
        assert_ne!(mesh["flat"]["source_frame"], 2);
        assert!(mesh["held_iou"].as_f64().unwrap() > 0.8);
        assert!(mesh["colors"]
            .as_array()
            .unwrap()
            .iter()
            .all(|c| c[0] == 37));
        assert!(check(24).is_err());
    }
}
