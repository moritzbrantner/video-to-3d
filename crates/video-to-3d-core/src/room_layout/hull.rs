//! No family or nominal dimensions required. Reuse the shared carving,
//! placement validation and held-out silhouette test in the registered gauge.
use super::*;
use crate::placement_validation::PlacedMesh;
mod atlas;
mod axial;
mod contact;
pub(super) use contact::seat_on_surface;
mod contour;
mod oblique;
mod occlusion;
mod panel;
pub(super) use panel::recover_panels;
mod photo;
mod planar;
mod prism;
mod span;
mod sweep;
pub(super) mod tangents;
type Mesh = (Vec<[f64; 3]>, Vec<[u32; 3]>);
pub(super) use atlas::{detach, tile_uv};
pub(super) use planar::Solid;
pub(super) use sweep::attach;
#[cfg(test)]
mod tests;
use crate::{
    multi_view_objects as mv, object_identity::FrameCamera, placement_validation::PlacementVerdict,
    semantic_inventory::SemanticObservation,
};

#[derive(serde::Serialize)]
pub(super) struct Plane {
    pub axis: usize,
    pub front_sign: f64,
    pub landmarks: usize,
    pub back_landmarks: usize,
    pub contour: bool,
    pub occluded_frames: Vec<usize>,
    pub floor_contact: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub surface_detail: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub span: Option<span::Span>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub panel: Option<panel::Panel>,
}

#[derive(Clone, Copy)]
pub(super) enum Profile {
    Outline {
        sides: Option<usize>,
        box_fit: f64,
        box_check: f64,
    },
    Axial,
    DepthFit(oblique::DepthFit),
    Seated {
        previous_check: f64,
    },
    Supported {
        posts: usize,
        landmarks: usize,
        previous_check: f64,
    },
    Sweep {
        attached: bool,
    },
}

pub(super) struct Surface {
    pub vertices: Vec<[f64; 3]>,
    pub faces: Vec<[u32; 3]>,
    pub check: f64,
    pub colors: Vec<[u8; 3]>,
    pub atlas: Option<Value>,
    pub plane: Option<Plane>,
    pub profile: Option<Profile>,
    pub removed_vertices: usize,
    pub origin: crate::EvidenceOrigin,
}

impl Surface {
    pub(super) fn is_prism(&self) -> bool {
        matches!(self.profile, Some(Profile::Outline { sides: Some(_), .. }))
    }
}

// Occluders or the image edge can leave only a strip at the beginning
// or end of a track. Keep the original reserved mask out of the decision.
// Never drop interior disagreements or choose a span by its validation score.
pub(super) fn trim_partial_ends(views: &mut Vec<View>) -> Vec<usize> {
    let held = views.remove(views.len() / 2);
    let aspect = |v: &View| {
        let [l, t, r, b] = v.bounds;
        ((r - l) / (b - t)).ln()
    };
    let mut ratios = views.iter().map(aspect).collect::<Vec<_>>();
    ratios.sort_unstable_by(f64::total_cmp);
    let median = ratios[ratios.len() / 2];
    let stable = |v: &View| (aspect(v) - median).abs() <= 1.9_f64.ln();
    let first = views.iter().position(stable).unwrap();
    let last = views.iter().rposition(stable).unwrap();
    let mut removed = vec![];
    if last >= first + 2 && views[first].frame < held.frame && views[last].frame > held.frame {
        removed.extend(views.drain(..first).map(|v| v.frame));
        removed.extend(views.drain(last + 1 - first..).map(|v| v.frame));
    }
    // Shared carving reserves the middle slot. The fitting sequence itself
    // stays in capture order when a different number was clipped at each end.
    views.insert(views.len().div_ceil(2), held);
    removed
}

// A detector may switch between the visible top and the supporting
// structure near a track boundary. Require repeated weak endpoint masks,
// and keep the original check view and every interior disagreement.
pub(super) fn trim_weak_ends(
    views: &mut Vec<View>,
    confidence: impl Fn(usize) -> f64,
) -> Vec<usize> {
    if views.len() < 10 {
        return vec![];
    }
    let held = views.remove(views.len() / 2);
    let weak = |v: &&View| confidence(v.frame) < 0.70;
    let run = |n: usize| if n >= 2 { n } else { 0 };
    let left = run(views.iter().take_while(weak).count());
    let right = run(views.iter().rev().take_while(weak).count());
    let mut removed = vec![];
    if left + right + 7 <= views.len()
        && views[left].frame < held.frame
        && views[views.len() - right - 1].frame > held.frame
    {
        removed.extend(views.drain(views.len() - right..).map(|v| v.frame));
        removed.extend(views.drain(..left).map(|v| v.frame));
    }
    views.insert(views.len().div_ceil(2), held);
    removed
}

#[derive(Default)]
pub(super) struct Constraints<'a> {
    pub inventory: Option<&'a SemanticInventoryArtifact>,
    pub floor: Option<f64>,
    pub contact: Option<Contact>,
}

pub(super) struct Contact {
    solid: planar::Solid,
    score: f64,
}

pub(super) fn floor_contact(fit: &Fit, plane: &Plane, floor: f64, tops: &[Fit]) -> Option<Contact> {
    let base = fit.center.z - fit.size.z * 0.5;
    if (base - floor).abs() > fit.size.z * 0.18 {
        return None;
    }
    let top = base + fit.size.z;
    // A thin, contained horizontal face can locate the top of the support.
    let top = tops
        .iter()
        .filter(|other| {
            (0..2).all(|k| {
                (other.center[k] - fit.center[k]).abs() + other.size[k] * 0.5 <= fit.size[k] * 0.5
            })
        })
        .map(|other| other.center.z - other.size.z * 0.5)
        .filter(|&z| z > top && z - top < fit.size.z * 0.10)
        .min_by(f64::total_cmp)
        .unwrap_or(top);
    let mut center = fit.center;
    let mut size = fit.size;
    center.z = (floor + top) * 0.5;
    size.z = top - floor;
    Some(Contact {
        solid: planar::Solid {
            center,
            size,
            axis: plane.axis,
            front_sign: plane.front_sign,
            support: plane.landmarks,
            back_support: plane.back_landmarks,
            contour: plane.contour,
        },
        score: fit.score,
    })
}

// Half-open outer row bounds of a validated foreground mask. A tangent
// can only touch the first or the last foreground pixel on a scanline.
fn outer_rows(mask: &SemanticMask) -> Vec<(u32, u32, u32)> {
    let width = u64::from(mask.width);
    let mut rows: Vec<(u32, u32, u32)> = vec![];
    let mut offset = 0;
    for (i, &count) in mask.counts.iter().enumerate() {
        let end = offset + count;
        if i % 2 == 1 {
            while offset < end {
                let row = offset / width;
                let next = end.min((row + 1) * width);
                let right = (next - row * width) as u32;
                if let Some(last) = rows.last_mut().filter(|r| r.0 == row as u32) {
                    last.2 = right;
                } else {
                    rows.push((row as u32, (offset % width) as u32, right));
                }
                offset = next;
            }
        }
        offset = end;
    }
    rows
}

pub(super) fn carve(
    views: &[View],
    observations: &BTreeMap<usize, &SemanticObservation>,
    points: &[[f64; 3]],
    regions: &[crate::SurfaceEvidenceRegion],
    request: &ReconstructionRequest,
    constraints: Constraints<'_>,
) -> Result<(Fit, Surface), String> {
    let cameras: Vec<_> = views.iter().map(View::camera).collect();
    let masks: Vec<_> = cameras
        .iter()
        .map(|cam| {
            mv::View::new(cam, observations[&cam.frame_index]).ok_or("Missing registered mask")
        })
        .collect::<Result<_, _>>()?;
    if mv::unbounded_surround(&masks) {
        return Err("The mask surrounds an opening and runs off at least three image edges in every fitting view. No bounded object was observed.".into());
    }
    let mut result = mv::HullOutcome {
        views: views.iter().map(|v| v.frame).collect(),
        ..Default::default()
    };
    let frames: Vec<_> = views
        .iter()
        .map(|v| {
            let f = &request.frames[v.frame];
            (
                v.frame,
                f.width as usize,
                f.height as usize,
                f.rgba.as_slice(),
            )
        })
        .collect();
    let checked: Vec<_> = cameras
        .iter()
        .map(|cam| (observations[&cam.frame_index], cam))
        .collect();
    let attempt = if constraints.contact.is_some() {
        // Only the adjusted solid is under test. The caller retains the
        // previous validated mesh if contact cannot be established.
        Err("Contact conflicts with registered views.")
    } else {
        mv::reconstruct_one(
            &masks,
            points,
            false,
            &mut result,
            &frames,
            mv::Carving::Intersection {
                clip: constraints.floor.map(|min| mv::DepthInterval {
                    normal: V::z(),
                    min,
                    max: f64::INFINITY,
                    taper: None,
                }),
            },
        )
    };
    let original = result.mesh.take();
    let baseline = original
        .as_ref()
        .filter(|m| m.validation.verdict != PlacementVerdict::Contradicted)
        .map(|m| (m, training_iou(&masks, &m.vertices, &m.triangles)));
    let alternative = planar::fit_solid(
        views,
        &masks,
        &checked,
        points,
        regions,
        baseline,
        &constraints,
    );
    let alternative = alternative.or_else(|| {
        if constraints.contact.is_none() && baseline.is_none() {
            span::fit(views, &masks, &checked, points, regions)
        } else {
            None
        }
    });
    // A validated planar proposal is only one possible explanation.
    // Test the other supported shapes before committing to its six faces.
    let curved = if constraints.contact.is_none() {
        let axial = axial::fit(
            views,
            &masks,
            &checked,
            points,
            baseline.map_or(0., |(_, q)| q),
        )
        .map(|fit| (fit, Profile::Axial));
        let swept = baseline
            .and_then(|b| sweep::fit(views, &masks, &checked, points, b))
            .map(|fit| (fit, Profile::Sweep { attached: false }));
        axial
            .into_iter()
            .chain(swept)
            .max_by(|((_, a, _), _), ((_, b, _), _)| a.total_cmp(b))
    } else {
        None
    };
    let mut profile = None;
    let textured = alternative.and_then(|mut candidate| {
        let refined = prism::fit(&candidate, views, &masks, &checked, points);
        let score = refined.as_ref().map_or(candidate.score, |fit| fit.score);
        if curved.as_ref().is_some_and(|((_, q, _), _)| *q > score) {
            return None;
        }
        let mut original = None;
        let mut selected = None;
        if let Some(fit) = refined {
            selected = Some(Profile::Outline {
                sides: fit.sides,
                box_fit: candidate.score,
                box_check: candidate.check,
            });
            if fit.sides.is_some() {
                original = Some(candidate.mesh.vertices);
            }
            candidate.mesh = fit.mesh;
            candidate.score = fit.score;
            candidate.check = fit.check;
        }
        let mut atlas = atlas::paint(
            original.as_ref().unwrap_or(&candidate.mesh.vertices),
            views,
            &cameras,
            &masks,
            request,
            candidate.plane.span.as_ref().map(|_| 2),
        )
        .ok()?;
        if let Some(corners) = original {
            atlas["uv"] = json!(atlas::project_tiles(&corners, &candidate.mesh));
        }
        profile = selected;
        Some((
            candidate.mesh,
            candidate.score,
            candidate.check,
            candidate.plane,
            atlas,
        ))
    });
    let (mesh, score, plane, mut atlas) = if let Some((mesh, score, check, plane, atlas)) = textured
    {
        result.holdout_frame = Some(views[views.len() / 2].frame);
        result.holdout_mask_iou = Some(check);
        (mesh, score, Some(plane), Some(atlas))
    } else if let Some(((mesh, score, check), kind)) = curved {
        profile = Some(kind);
        result.holdout_frame = Some(views[views.len() / 2].frame);
        result.holdout_mask_iou = Some(check);
        (mesh, score, None, None)
    } else {
        attempt?;
        let original_score = baseline.map_or(0., |(_, q)| q);
        let mesh = original.ok_or("Empty silhouette surface")?;
        if mesh.validation.verdict == PlacementVerdict::Contradicted {
            let reasons = mesh
                .validation
                .views
                .iter()
                .filter(|v| v.verdict == crate::placement_validation::ViewVerdict::Contradicts)
                .map(|v| format!("{} {}", v.frame_index, v.reason))
                .collect::<Vec<_>>();
            return Err(format!("{} {}", result.reason, reasons.join(", ")));
        }
        (mesh, original_score, None, None)
    };
    let mut removed_vertices = 0;
    let (mesh, score) = if plane.is_none() && profile.is_none() {
        if let Some((vertices, triangles)) =
            mv::component::dominant(&mesh.vertices, &mesh.triangles)
        {
            let removed = mesh.vertices.len() - vertices.len();
            if let Some((main, quality, check)) = validate_profile(
                views,
                &masks,
                &checked,
                points,
                score - 0.10,
                vertices,
                triangles,
            ) {
                removed_vertices = removed;
                result.holdout_mask_iou = Some(check);
                (main, quality)
            } else {
                (mesh, score)
            }
        } else {
            (mesh, score)
        }
    } else {
        (mesh, score)
    };
    let mut mesh = mesh;
    let mut score = score;
    if plane.is_none() && profile.is_none() {
        if let Some((candidate, quality, depth)) =
            oblique::fit(views, &masks, &checked, points, regions, (&mesh, score))
        {
            // A completed top has its own visibility and coverage checks.
            // A compressed body should retain its original silhouette.
            if depth.slab || depth.raw_check + 0.08 >= result.holdout_mask_iou.unwrap_or_default() {
                if depth.slab {
                    atlas = atlas::paint(
                        &candidate.vertices,
                        views,
                        &cameras,
                        &masks,
                        request,
                        Some(2),
                    )
                    .ok();
                }
                mesh = candidate;
                score = quality;
                profile = Some(Profile::DepthFit(depth));
                result.holdout_mask_iou = Some(depth.raw_check);
            }
        }
    }
    let check = result.holdout_mask_iou.ok_or("Missing silhouette check")?;
    let sources = views
        .iter()
        .enumerate()
        .filter(|(i, _)| atlas.is_none() && *i != masks.len() / 2)
        .map(|(_, v)| observations[&v.frame]);
    let (colored, _, origin) = mv::checked_surface(
        &mesh,
        &result,
        &frames,
        sources,
        &cameras,
        mv::ColorGaps::Interpolate,
    )?;
    let colors: Vec<_> = colored.into_iter().map(|p| [p.r, p.g, p.b]).collect();
    if plane.is_none() && profile.is_none() {
        atlas = photo::paint(&mesh, &colors, &cameras, &masks, request);
    }
    let mut vertices = mesh.vertices;
    let faces = mesh.triangles;
    let mut lo = V::repeat(f64::INFINITY);
    let mut hi = -lo;
    for &p in &vertices {
        lo = lo.inf(&V::from(p));
        hi = hi.sup(&V::from(p));
    }
    let size = hi - lo;
    if size.min() <= 1e-8 || !size.iter().all(|n| n.is_finite()) {
        return Err("Degenerate silhouette surface".into());
    }
    let center = (hi + lo) * 0.5;
    for p in &mut vertices {
        *p = (V::from(*p) - center).component_div(&size).into();
    }
    Ok((
        Fit {
            center,
            size,
            scale: size.max(),
            score,
            angle: 0,
        },
        Surface {
            vertices,
            faces,
            colors,
            removed_vertices,
            plane,
            profile,
            atlas,
            origin,
            check,
        },
    ))
}

pub(super) fn training_iou(
    masks: &[mv::View<'_>],
    vertices: &[[f64; 3]],
    faces: &[[u32; 3]],
) -> f64 {
    masks
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != masks.len() / 2)
        .map(|(_, m)| mv::mask_iou(m, vertices, faces))
        .sum::<f64>()
        / (masks.len() - 1) as f64
}

fn validate_profile(
    views: &[View],
    masks: &[mv::View<'_>],
    checked: &[(&SemanticObservation, &FrameCamera)],
    points: &[[f64; 3]],
    baseline: f64,
    vertices: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
) -> Option<(mv::HullMesh, f64, f64)> {
    let held = views.len() / 2;
    let score = training_iou(masks, &vertices, &triangles);
    let placed = PlacedMesh {
        rotation: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
        translation: [0.; 3],
        scale: 1.,
        vertices: &vertices,
        reference_frame: views[0].frame,
    };
    let validation = mv::validate_surface(&placed, &triangles, masks, checked, points, points);
    let check = mv::mask_iou(&masks[held], &vertices, &triangles);
    if score < 0.7
        || score < baseline
        || check < 0.55
        || validation.verdict != PlacementVerdict::Accepted
    {
        return None;
    }
    Some((
        mv::HullMesh {
            vertices,
            triangles,
            validation,
        },
        score,
        check,
    ))
}
