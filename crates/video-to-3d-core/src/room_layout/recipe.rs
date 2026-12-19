use super::*;
use crate::multi_view::RegisteredCamera;
use catalog::{depth, right, Candidate};

mod paint;
mod shell;

fn anchor_rank(label: &str) -> i32 {
    match label {
        "microwave" => 5,
        "oven" => 4,
        "refrigerator" => 3,
        "globe" => 2,
        "dice" | "die" => 1,
        _ => 0,
    }
}

fn reliable_reference(t: &Track) -> bool {
    anchor_rank(t.label) > 0
        && t.free.score > 0.65
        && t.held.iou(t.free.center, t.free.size) >= 0.38
}

fn support_height(tracks: &[Track], scale: f64) -> f64 {
    let mut support = Vec::new();
    for t in tracks {
        if !reliable_reference(t) || t.free.score < 0.7 || t.views.len() < 4 {
            continue;
        }
        let h = match t.label {
            "microwave" => 1.33 + 0.195,
            "oven" | "refrigerator" => t.model.z / 2.,
            _ => continue,
        };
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

pub(super) fn assemble(
    mut tracks: Vec<Track>,
    axes: M,
    basis: &Basis,
    cameras: &[RegisteredCamera],
    mut diagnostics: Vec<Value>,
    request: &ReconstructionRequest,
    inventory: &SemanticInventoryArtifact,
) -> Result<Value, String> {
    let anchor = tracks
        .iter()
        .filter(|t| reliable_reference(t))
        .max_by_key(|t| (anchor_rank(t.label), (t.free.score * 100.) as usize))
        .ok_or("No reliable multi-view object of known approximate size for scale")?;
    let scale = anchor.free.scale;
    let reference = anchor.views[anchor.views.len() / 2].frame;
    let mut assumption = format!(
        "Inferred catalog proposals. Scale assumes a nominal {} mm {}. Hidden faces, finishes and room limits are inferred.",
        (anchor.model.x * 1000.).round(), anchor.label
    );
    let floor = support_height(&tracks, scale);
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
    let mut sinks = vec![];
    for t in &tracks {
        match t.label {
            "cabinet" | "kitchen counter" | "kitchen island" => dependent.push(t),
            "sink" => {
                sinks.push(t);
                diagnostics.push(diagnostic(t, "supporting feature for island", None));
            }
            _ => match catalog::propose(t, scale, 0.) {
                Some(a) if a.kind == "casing" => windows.push(a),
                Some(a) => independent.push(a),
                None => diagnostics.push(diagnostic(t, "unsupported proportions", None)),
            },
        }
    }
    choose(independent, &mut accepted, &mut diagnostics);
    let mut walls = vec![];
    for a in &accepted {
        if matches!(a.kind, "microwave" | "range_cooker" | "refrigerator") {
            let plane = a.base.dot(&depth(a.angle)) + a.dims.y;
            if !walls.iter().any(|(angle, _)| *angle == a.angle) {
                walls.push((a.angle, plane));
            }
        }
    }
    let mut cabinets = vec![];
    for t in dependent {
        let candidate = if t.label == "cabinet" {
            catalog::cabinet(t, 0., &walls)
        } else {
            catalog::island(t, 0., scale, &sinks)
        };
        if let Some(a) = candidate {
            cabinets.push(a);
        } else {
            diagnostics.push(diagnostic(t, "no supporting wall or sink", None));
        }
    }
    choose(cabinets, &mut accepted, &mut diagnostics);
    if accepted.is_empty() {
        return Err("No catalog placement survived independent mask checks".into());
    }
    let tabletop = accepted.iter().all(|a| a.kind == "sampled");
    if tabletop {
        assumption.push_str(" Display surface and risers are inferred because the supports were not recovered. Unseen colors use the mean visible color.");
    }
    catalog::reconcile(&mut accepted);
    let mut objects = vec![];
    for a in &accepted {
        if let Some(row) = diagnostics.iter_mut().find(|r| r["track"] == a.track.id) {
            *row = diagnostic(a.track, "proposed", Some(a));
        }
        let (lo, hi) = a.bounds();
        let pad = (hi - lo) * 0.035;
        let mut params = a.params.clone();
        if a.kind == "sampled" {
            params = paint::colors(a, inventory, request)?;
        }
        let label = match a.kind {
            "counter" => "Base cabinets and worktop",
            "bridge" => "Wall cabinet",
            "range_cooker" => "Range",
            "island" => "Sink island",
            "pendant" => "Pendant light",
            "sampled" if a.track.label == "dice" => "Die",
            _ => a.track.label,
        };
        objects.push(json!({"id":a.track.id,"label":label,"source_label":a.track.label,"kind":a.kind,"position":a.base.as_slice(),
            "angle":a.angle,"layer":"object","params":params,"bounds":[[lo.x-pad.x,lo.y-pad.y,lo.z-pad.z,hi.x+pad.x,hi.y+pad.y,hi.z+pad.z]],
            "fit_iou":a.score,"held_iou":a.held,"held_frame":a.track.held.frame,"held_bounds":a.track.held.bounds}));
    }
    // Express all original Brush records in the room frame without transforming
    // the PLY buffers. The registration's first baseline has length one.
    let rotation = axes * basis.rotation;
    let origin = basis.origin + rotation.transpose() * offset * scale * basis.baseline;
    let transform = json!({"origin":origin.as_slice(),"rotation":[[rotation[(0,0)],rotation[(0,1)],rotation[(0,2)]],
        [rotation[(1,0)],rotation[(1,1)],rotation[(1,2)]],[rotation[(2,0)],rotation[(2,1)],rotation[(2,2)]]],"scale":1./(scale*basis.baseline)});
    let cameras: Vec<_> = cameras
        .iter()
        .map(|c| {
            json!({"id":c.frame_index,"position":(axes*c.camera_center()/scale-offset).as_slice(),
        "forward":(axes*c.rotation.row(2).transpose()).as_slice()})
        })
        .collect();
    let (lights, views) = shell::build(&accepted, windows, &mut objects, &mut diagnostics)?;
    Ok(
        json!({"version":1,"scene":if tabletop {"Tabletop study"}else{"Automatic room"},"source":format!("{} registered cameras · {} semantic tracks",cameras.len(),inventory.tracks.len()),
        "assumption":assumption,"reference":reference,"objects":objects,"transform":transform,"cameras":cameras,
        "diagnostics":diagnostics,"lights":lights,"views":views,"provenance":"Automatic catalog completion • inferred"}),
    )
}
