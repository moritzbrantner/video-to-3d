use super::*;
use crate::multi_view::RegisteredCamera;
use catalog::{depth, right, Candidate};

mod backing;
mod paint;
mod recess;
mod remainder;
mod shell;
mod uprights;
mod wall_patch;

pub(super) struct Scene<'a> {
    pub parts: Option<&'a parts::Evidence<'a>>,
    pub aligned_back: Option<&'a str>,
    pub regions: &'a [crate::SurfaceEvidenceRegion],
    pub landmarks: &'a [[f64; 3]],
    pub grounded: bool,
    pub axes: M,
    pub basis: &'a Basis,
    pub cameras: &'a [RegisteredCamera],
    pub request: &'a ReconstructionRequest,
    pub inventory: &'a SemanticInventoryArtifact,
    pub catalog: &'a Catalog,
    pub surfaces: BTreeMap<&'a str, hull::Surface>,
}

fn reliable_reference(t: &Track) -> bool {
    t.spec.rank > 0
        && t.spec.fit != Mode::Hull
        && t.free.score > 0.65
        && t.held.iou(t.free.center, t.free.size) >= 0.38
}

fn support_height(tracks: &[Track], scale: f64) -> f64 {
    let mut support = Vec::new();
    for t in tracks {
        if !reliable_reference(t) || t.free.score < 0.7 || t.views.len() < 4 {
            continue;
        }
        let Some(bottom) = t.spec.elevation else {
            continue;
        };
        let h = bottom + t.model.z * 0.5;
        support.push(t.free.center.z / scale - h);
    }
    support.sort_by(f64::total_cmp);
    support.get(support.len() / 2).copied().unwrap_or_else(|| {
        tracks
            .iter()
            .filter(|t| reliable_reference(t))
            .map(|t| (t.free.center.z - t.free.size.z * 0.5) / scale)
            .reduce(f64::min)
            .unwrap_or(-1.)
    })
}

fn diagnostic(t: &Track, reason: &str, candidate: Option<&Candidate>) -> Value {
    let mut value = json!({"track":t.id,"label":t.label,"reason":reason,"held_frame":t.held.frame,
        "fit_frames":t.views.iter().map(|v|v.frame).collect::<Vec<_>>()});
    if !t.partial_frames.is_empty() {
        value["partial_frames"] = json!(t.partial_frames);
    }
    if let Some(c) = candidate {
        value["fit_iou"] = json!(c.score);
        value["held_iou"] = json!(c.held);
    }
    value
}

fn choose<'a>(
    mut candidates: Vec<Candidate<'a>>,
    accepted: &mut Vec<Candidate<'a>>,
    diagnostics: &mut Vec<Value>,
) {
    candidates.sort_by(|a, b| b.quality().total_cmp(&a.quality()));
    for a in candidates {
        let reason = if !a.supported() {
            "weak projection or check view"
        } else if accepted.iter().any(|b| a.overlaps(b)) {
            "overlaps stronger placement"
        } else {
            "proposed"
        };
        diagnostics.push(diagnostic(a.track, reason, Some(&a)));
        if reason == "proposed" {
            accepted.push(a);
        }
    }
}

fn hull_candidate<'a>(t: &'a Track<'a>, scale: f64, held: f64) -> Candidate<'a> {
    let dims = t.free.size / scale;
    Candidate {
        track: t,
        kind: "sampled",
        base: t.free.center / scale - V::z() * dims.z * 0.5,
        angle: 0,
        dims,
        params: Value::Null,
        score: t.free.score,
        held,
    }
}

// A change of basis or a contact correction can shrink bounding boxes.
// Keep original duplicate decisions so this cannot resurrect a second
// reconstruction of the very same object.
pub(super) fn retain_selected(scene: &mut Solution) {
    let mut decisions = vec![];
    let mut accepted = vec![];
    choose(
        scene
            .tracks
            .iter()
            .map(|t| hull_candidate(t, 1., scene.surfaces[t.id].check))
            .collect(),
        &mut accepted,
        &mut decisions,
    );
    let ids = accepted
        .into_iter()
        .map(|c| c.track.id.to_owned())
        .collect::<std::collections::BTreeSet<_>>();
    scene
        .diagnostics
        .extend(decisions.into_iter().filter(|d| d["reason"] != "proposed"));
    scene.tracks.retain(|t| ids.contains(t.id));
    scene.surfaces.retain(|id, _| ids.contains(*id));
}

pub(super) fn selected_hulls<'a>(
    tracks: impl Iterator<Item = (&'a Track<'a>, f64)>,
    scale: f64,
) -> Vec<Candidate<'a>> {
    let candidates = tracks
        .map(|(t, held)| hull_candidate(t, scale, held))
        .collect();
    let mut accepted = vec![];
    choose(candidates, &mut accepted, &mut vec![]);
    accepted
}

// The floor and relative unit must both come from objects that survive
// duplicate suppression. Otherwise an invisible extrusion can set both.
pub(super) fn relative_frame<'a>(
    tracks: &'a [Track<'a>],
    surfaces: &BTreeMap<&str, hull::Surface>,
) -> Option<(&'a Track<'a>, f64)> {
    let hulls = tracks
        .iter()
        .filter(|t| t.spec.fit == Mode::Hull)
        .map(|t| (t, surfaces[t.id].check));
    let selected = selected_hulls(hulls, 1.);
    let anchor = selected
        .iter()
        .map(|a| a.track)
        .max_by(|a, b| a.free.scale.total_cmp(&b.free.scale))?;
    let floor = selected
        .iter()
        .map(|a| a.base.z / anchor.free.scale)
        .reduce(f64::min)?;
    Some((anchor, floor))
}

pub(super) fn assemble(
    mut tracks: Vec<Track>,
    mut diagnostics: Vec<Value>,
    scene: Scene,
) -> Result<Value, String> {
    let Scene {
        parts,
        aligned_back,
        regions,
        landmarks,
        grounded,
        axes,
        basis,
        cameras,
        request,
        inventory,
        catalog,
        mut surfaces,
    } = scene;
    let reference_model = tracks
        .iter()
        .filter(|t| reliable_reference(t))
        .max_by_key(|t| (t.spec.rank, (t.free.score * 100.) as usize));
    let relative_frame = reference_model
        .is_none()
        .then(|| relative_frame(&tracks, &surfaces))
        .flatten();
    let anchor = reference_model
        .or_else(|| relative_frame.map(|(t, _)| t))
        .ok_or_else(|| {
            format!(
                "No reliable reference or validated multi-view surface. {}",
                diagnostics
                    .first()
                    .and_then(|d| d["reason"].as_str())
                    .unwrap_or("Check the registered views.")
            )
        })?;
    let scale = anchor.free.scale;
    let focal = anchor.views[0].f;
    let reference = anchor.views[anchor.views.len() / 2].frame;
    let relative = reference_model.is_none();
    let (mut assumption, floor) = if !relative {
        (format!("Inferred catalog proposals. Scale assumes a nominal {} mm {}. Hidden faces, finishes and room limits are inferred.", (anchor.model.x*1000.).round(),anchor.label),support_height(&tracks,scale))
    } else {
        let (_, floor) = relative_frame.ok_or("No visible surface to anchor the room")?;
        (
            format!(
                "Relative units. The longest dimension of {} is one unit.",
                anchor.id
            ),
            floor,
        )
    };
    if !surfaces.is_empty() {
        assumption.push_str(" Mask-derived shapes use fitted planes, rotational profiles or carved volumes. Hidden depth and unseen colors are inferred.");
    }
    if grounded {
        assumption.push_str(
            " A low plane of registered points and several object bases constrain the floor.",
        );
    }
    let offset = V::z() * floor;
    for t in &mut tracks {
        for v in t.views.iter_mut().chain([&mut t.held]) {
            v.eye = v.eye / scale - offset;
        }
        t.free.center -= offset * scale;
    }
    let mut accepted = vec![];
    let mut independent = vec![];
    let mut windows = vec![];
    let mut dependent = vec![];
    let mut features = vec![];
    for t in &tracks {
        if relative && t.spec.fit != Mode::Hull {
            diagnostics.push(diagnostic(
                t,
                "metric placement requires a scale reference",
                None,
            ));
            continue;
        }
        match t.spec.fit {
            Mode::WallRun | Mode::Composite => dependent.push(t),
            Mode::Feature => {
                features.push(t);
                diagnostics.push(diagnostic(t, "supporting feature", None));
            }
            Mode::Hull => {
                independent.push(hull_candidate(t, scale, surfaces[t.id].check));
            }
            _ => match catalog::propose(t, scale, 0.) {
                Some(a) if t.spec.fit == Mode::Opening => windows.push(a),
                Some(a) => independent.push(a),
                None => diagnostics.push(diagnostic(t, "unsupported proportions", None)),
            },
        }
    }
    choose(independent, &mut accepted, &mut diagnostics);
    let mut walls = vec![];
    for a in &accepted {
        if a.track.spec.fit == Mode::Front {
            let plane = a.base.dot(&depth(a.angle)) + a.dims.y;
            if !walls.iter().any(|(angle, _)| *angle == a.angle) {
                walls.push((a.angle, plane));
            }
        }
    }
    let mut constrained = vec![];
    for t in dependent {
        let candidate = if t.spec.fit == Mode::WallRun {
            catalog::wall_run(t, 0., &walls)
        } else {
            catalog::composite(t, 0., scale, &features)
        };
        if let Some(a) = candidate {
            constrained.push(a);
        } else {
            diagnostics.push(diagnostic(t, "no supporting plane or feature", None));
        }
    }
    choose(constrained, &mut accepted, &mut diagnostics);
    if accepted.is_empty() {
        return Err("No placement survived independent mask checks".into());
    }
    let tabletop = accepted.iter().any(|a| a.track.spec.fit == Mode::Sampled)
        && accepted
            .iter()
            .all(|a| matches!(a.track.spec.fit, Mode::Sampled | Mode::Hull));
    if tabletop {
        assumption.push_str(" Display surface and risers are inferred because the supports were not recovered. Unseen colors use the mean visible color.");
    }
    catalog::reconcile(&mut accepted);
    let supports = relations::recover(
        &tracks,
        &mut accepted,
        &mut windows,
        inventory,
        &catalog.infill,
    );
    let mut objects = vec![];
    let evidence = backing::Evidence {
        landmarks,
        regions,
        scale,
        floor,
        request,
    };
    let cuts = if grounded {
        recess::infer(&accepted, &surfaces, &evidence, inventory)
    } else {
        Default::default()
    };
    if !cuts.is_empty() {
        assumption.push_str(
            " Recesses use visible depth only. Hidden bottoms and rim thickness are inferred.",
        );
    }
    let mut completion = if grounded {
        backing::infer(&accepted, &surfaces, &evidence, inventory)
    } else {
        Default::default()
    };
    if !completion.additions.is_empty() {
        assumption.push_str(" Inferred backing pieces move with the fitted fronts. Silhouette scores include the backing. The separate front score excludes it.");
    }
    let mut posts = if surfaces
        .values()
        .any(|s| s.plane.as_ref().is_some_and(|p| p.span.is_some()))
    {
        assumption.push_str(" Horizontal spans are inferred across gaps. Their thickness, upright sections and contact with the estimated floor are approximate.");
        let registered = cameras
            .iter()
            .map(|c| {
                let f = &request.frames[c.frame_index];
                View {
                    frame: c.frame_index,
                    eye: axes * c.camera_center() / scale - offset,
                    rotation: c.rotation * axes.transpose(),
                    size: [f.width as f64, f.height as f64],
                    f: focal,
                    bounds: [0.; 4],
                }
            })
            .collect::<Vec<_>>();
        uprights::infer(&accepted, &surfaces, &registered, request, inventory)
    } else {
        BTreeMap::new()
    };
    let recovered = if relative {
        remainder::recover(&accepted, inventory, &evidence, &mut diagnostics)
    } else {
        vec![]
    };
    let mut differences = BTreeMap::new();
    let mut extra_tracks = vec![];
    for extra in recovered {
        let id = extra.track.id;
        differences.insert(
            id,
            json!({"inner":extra.inner,"observations":extra.sources}),
        );
        surfaces.insert(id, extra.surface);
        extra_tracks.push(extra.track);
    }
    for t in &extra_tracks {
        accepted.push(hull_candidate(t, scale, surfaces[t.id].check));
    }
    let object_study = shell::object_study(accepted.iter().map(|a| a.track.spec.fit), grounded);
    if object_study {
        assumption.push_str(" One object was reconstructed without measured room boundaries. The neutral display surface is inferred.");
    } else if relative && !tabletop {
        assumption.push_str(" Room boundaries are inferred.");
    }
    let mut extents = vec![];
    let mut backs = vec![];
    let mut profiles = vec![];
    for a in &accepted {
        diagnostics.retain(|d| d["track"] != a.track.id);
        let mut row = diagnostic(a.track, "proposed", Some(a));
        if let Some(support) = supports.get(a.track.id) {
            row["support"] = support.clone();
        }
        let mut surface_detail = false;
        if let Some(plane) = surfaces.get(a.track.id).and_then(|s| s.plane.as_ref()) {
            surface_detail = plane.surface_detail;
            row["plane"] = json!(plane);
            if plane.axis != 2 && (plane.back_landmarks > 0 || plane.contour) {
                let mut outward = V::zeros();
                outward[plane.axis] = -plane.front_sign;
                let (lo, hi) = a.bounds();
                backs.push((
                    outward,
                    lo.dot(&outward).max(hi.dot(&outward)),
                    plane.back_landmarks > 0,
                ));
            }
        }
        if let Some(surface) = surfaces.get(a.track.id).filter(|s| s.removed_vertices > 0) {
            row["removed_vertices"] = json!(surface.removed_vertices);
        }
        match surfaces.get(a.track.id).and_then(|s| s.profile) {
            Some(hull::Profile::DepthFit(depth)) => {
                row["depth_fit"] = json!(depth);
            }
            Some(hull::Profile::Supported {
                posts,
                landmarks,
                previous_check,
            }) => {
                row["supported"] =
                    json!({"posts":posts,"landmarks":landmarks,"previous_check":previous_check});
            }
            Some(hull::Profile::Seated { previous_check }) => {
                row["seated"] = json!({"previous_check":previous_check});
            }
            Some(hull::Profile::Outline {
                sides,
                box_fit,
                box_check,
            }) => {
                row["outline"] = json!({"sides":sides,"box_fit":box_fit,"box_check":box_check});
            }
            Some(hull::Profile::Axial) => {
                row["axial"] = json!(true);
                profiles.push((a.base.z, a.base.z + a.dims.z));
            }
            Some(hull::Profile::Sweep { attached }) => {
                row["attached"] = json!(attached);
                row["swept"] = json!(true);
            }
            None => {}
        }
        if surfaces
            .get(a.track.id)
            .and_then(|s| s.atlas.as_ref())
            .is_some_and(|atlas| atlas["inferred_finish"] == true)
        {
            row["inferred_finish"] = json!(true);
        }
        if let Some(projection) = surfaces
            .get(a.track.id)
            .and_then(|s| s.atlas.as_ref())
            .and_then(|a| a.get("projected"))
        {
            row["projected"] = projection.clone();
        } else if surfaces
            .get(a.track.id)
            .is_some_and(|s| s.profile.is_none() && s.plane.is_none() && s.atlas.is_none())
        {
            row["vertex_colors"] = json!(true);
        }
        if let Some(corrections) = surfaces
            .get(a.track.id)
            .and_then(|s| s.atlas.as_ref())
            .and_then(|atlas| atlas["reduced_glare"].as_array())
            .filter(|items| !items.is_empty())
        {
            row["reduced_glare"] = json!(corrections);
        }
        let backing = completion.additions.remove(a.track.id);
        let cut = cuts.get(a.track.id);
        if let Some(cut) = cut {
            row["recess"] = cut.info.clone();
        }
        let uprights = posts.remove(a.track.id);
        let mut fit_iou = a.score;
        if let Some(hull::Profile::DepthFit(depth)) =
            surfaces.get(a.track.id).and_then(|s| s.profile)
        {
            fit_iou = depth.raw_fit;
            row["fit_iou"] = json!(fit_iou);
        }

        if let Some(span) = surfaces
            .get(a.track.id)
            .and_then(|s| s.plane.as_ref())
            .and_then(|p| p.span.as_ref())
        {
            fit_iou = span.raw_fit;
            row["fit_iou"] = json!(fit_iou);
        }
        let panel = surfaces
            .get(a.track.id)
            .and_then(|s| s.plane.as_ref())
            .and_then(|p| p.panel.as_ref());
        if let Some(panel) = panel {
            fit_iou = panel.raw_fit;
            row["fit_iou"] = json!(fit_iou);
        }
        let mut overlap = cut
            .and_then(|c| c.score)
            .unwrap_or_else(|| backing.as_ref().map_or(a.held, |b| b.overlap));
        if let Some(panel) = panel {
            overlap = panel.raw_check;
        }
        if let Some(s) = &uprights {
            row["uprights"] = json!(s.evidence);
            overlap = s.overlap;
        }
        row["held_iou"] = json!(overlap);
        if let Some(info) = completion.diagnostics.remove(a.track.id) {
            row["backing"] = info;
        }
        if let Some(info) = differences.remove(a.track.id) {
            row["remainder"] = info;
        } else if let Some(proposals) = parts {
            if let Some(report) = proposals.reconstruct(a, request, surfaces.get_mut(a.track.id)) {
                row["parts"] = report;
            }
        }
        diagnostics.push(row);
        let (lo, hi) = a.bounds();
        let pad = (hi - lo) * 0.035;
        let mut bounds = vec![[
            lo.x - pad.x,
            lo.y - pad.y,
            lo.z - pad.z,
            hi.x + pad.x,
            hi.y + pad.y,
            hi.z + pad.z,
        ]];
        let mut params = relations::finishes(a, &accepted);
        let origin = if let Some(mut surface) = surfaces.remove(a.track.id) {
            for p in &mut surface.vertices {
                *p = (V::from(*p).component_mul(&a.dims) + V::z() * a.dims.z * 0.5).into();
            }
            if let Some(cut) = cut {
                cut.apply(&mut surface, a.dims);
                bounds[0][2] += cut.bottom();
            }
            let smooth = surface
                .atlas
                .as_ref()
                .is_none_or(|a| a.get("projected").is_some())
                && !matches!(surface.profile, Some(hull::Profile::Supported { .. }));
            params = json!({"vertices":surface.vertices,"faces":surface.faces,"colors":surface.colors,"smooth":smooth});
            if let Some(atlas) = surface.atlas {
                params["atlas"] = atlas;
            }
            if let Some(s) = uprights {
                params["uprights"] = json!(s.meshes);
                bounds.extend(s.bounds);
            }
            if let Some(body) = backing {
                bounds.push(body.extent);
                params["backing"] = body.mesh;
            }
            surface.origin
        } else {
            if a.track.spec.fit == Mode::Sampled {
                params = paint::colors(a, inventory, request)?;
            }
            crate::EvidenceOrigin::GenerativeCompletion
        };
        extents.push(bounds.iter().skip(1).fold((lo, hi), |(p, q), b| {
            (
                p.inf(&V::from_row_slice(&b[..3])),
                q.sup(&V::from_row_slice(&b[3..])),
            )
        }));
        let mut label = a
            .track
            .spec
            .name
            .as_deref()
            .unwrap_or(a.track.label)
            .to_owned();
        if let Some(row) = a.row() {
            label = row.name.clone();
        }
        if let Some(rule) = catalog.infill.iter().find(|r| r.builder == a.kind) {
            let side = if a.params["side"] == "left" {
                "Left"
            } else {
                "Right"
            };
            label = format!("{side} {}", rule.name);
        }
        if surface_detail {
            label = "surface detail".into();
        }
        let metric = if a.track.spec.fit == Mode::Hull {
            "silhouette"
        } else if supports
            .get(a.track.id)
            .is_some_and(|s| s["surround"].is_string())
        {
            "inset"
        } else {
            "box"
        };
        objects.push(json!({"id":a.track.id,"geometry_origin":origin,"metric":metric,"label":label,"source_label":a.track.label,"kind":a.kind,"position":a.base.as_slice(),
            "angle":a.angle,"layer":"object","params":params,"bounds":bounds,
            "fit_iou":fit_iou,"held_iou":overlap,"held_frame":a.track.held.frame,"held_bounds":a.track.held.bounds}));
    }
    // Express all original Brush records in the room frame without transforming
    // the PLY buffers. The registration's first baseline has length one.
    let rotation = axes * basis.rotation;
    let origin = basis.origin + rotation.transpose() * offset * scale * basis.baseline;
    let transform = json!({"origin":origin.as_slice(),"rotation":[[rotation[(0,0)],rotation[(0,1)],rotation[(0,2)]],
        [rotation[(1,0)],rotation[(1,1)],rotation[(1,2)]],[rotation[(2,0)],rotation[(2,1)],rotation[(2,2)]]],"scale":1./(scale*basis.baseline)});
    let eyes = cameras
        .iter()
        .map(|c| (c.frame_index, axes * c.camera_center() / scale - offset))
        .collect();
    let cameras: Vec<_> = cameras
        .iter()
        .map(|c| {
            json!({"id":c.frame_index,"position":(axes*c.camera_center()/scale-offset).as_slice(),
        "forward":(axes*c.rotation.row(2).transpose()).as_slice()})
        })
        .collect();
    let mut views: Vec<_> = accepted.iter().flat_map(|a| &a.track.views).collect();
    views.sort_by_key(|v| v.frame);
    views.dedup_by_key(|v| v.frame);
    let (lights, views) = shell::build(
        &accepted,
        aligned_back,
        windows,
        &mut objects,
        &mut diagnostics,
        grounded.then_some(shell::WallEvidence {
            extents: &extents,
            backs: &backs,
            profiles: &profiles,
            landmarks,
            scale,
            floor,
        }),
        wall_patch::Projection {
            eyes,
            evidence: &evidence,
            barriers: &completion.barriers,
            views,
        },
    )?;
    if objects.iter().any(|o| o["aligned_tops"] == true) {
        assumption.push_str(" Ceiling height inferred from matching tops of suspended objects.");
    }
    if let Some(id) = objects
        .iter()
        .find_map(|o| o["inferred_from_panel"].as_str())
    {
        assumption.push_str(&format!(" Rear wall inferred from the outer edge of {id}."));
    }
    let illustrative = objects
        .iter()
        .filter(|o| o["illustrative"] == true)
        .filter_map(|o| o["id"].as_str())
        .collect::<Vec<_>>();
    if !illustrative.is_empty() {
        assumption.push_str(&format!(
            " Illustrative wall positions without measured support include {}.",
            illustrative.join(", ")
        ));
    }
    for wall in objects.iter().filter(|o| o["clearance"].is_object()) {
        let c = &wall["clearance"];
        assumption.push_str(&format!(" Moved {} outward to clear sightlines to {} of {} reserved landmarks. The wall itself remains unmeasured.", wall["id"].as_str().unwrap_or_default(),c["cleared"],c["checked"]));
    }
    let turns = objects
        .iter()
        .filter_map(|o| o["return_landmarks"].as_u64())
        .step_by(2)
        .collect::<Vec<_>>();
    if !turns.is_empty() {
        assumption.push_str(&format!(
            " {} recessed corners inferred from {} landmarks. Interior openings remain uncertain.",
            turns.len(),
            turns.iter().sum::<u64>()
        ));
    }
    for o in &objects {
        if let Some(views) = o["passage_views"].as_u64() {
            assumption.push_str(&format!(
                " Possible passage on {} inferred from {views} images and recessed features.",
                o["id"].as_str().unwrap_or_default()
            ));
        }
    }
    let patches = objects
        .iter()
        .filter(|o| o["params"].get("patch").is_some())
        .count();
    if patches > 0 {
        assumption.push_str(&format!(
            " {patches} exposed wall regions use projected photos with inferred edges."
        ));
    } else if grounded {
        assumption.push_str(" No exposed wall texture passed the coverage and color checks.");
    }
    Ok(
        json!({"version":1,"scene":if object_study {"Object study"}else if tabletop {"Tabletop study"}else{"Automatic room"},"source":format!("{} registered cameras · {} semantic tracks",cameras.len(),inventory.tracks.len()),
        "assumption":assumption,"reference":reference,"objects":objects,"transform":transform,"cameras":cameras,
        "diagnostics":diagnostics,"lights":lights,"views":views,"provenance":"Automatic reconstruction • inferred"}),
    )
}
