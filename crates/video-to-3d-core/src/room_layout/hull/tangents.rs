//! Refine the coordinate frame of an isolated planar reconstruction from
//! image-space silhouette tangents. Use the actual reconstructed vertices,
//! including nonrectangular profiles, and never the reserved mask.
use super::*;
use nalgebra::{Rotation3, SMatrix, SVector, Vector2};

pub(in crate::room_layout) mod similarity;

const COUNT: usize = 64;
type Limits = [f64; COUNT];

struct Outline<'a> {
    view: &'a View,
    limits: Limits,
}

fn directions() -> [Vector2<f64>; COUNT] {
    std::array::from_fn(|i| {
        let (s, c) = (std::f64::consts::TAU * i as f64 / COUNT as f64).sin_cos();
        Vector2::new(c, s)
    })
}

fn outline<'a>(view: &'a View, mask: &SemanticMask) -> Option<Outline<'a>> {
    outline_in(view, mask, view.bounds)
}

fn outline_in<'a>(
    view: &'a View,
    mask: &SemanticMask,
    [l, t, r, b]: [f64; 4],
) -> Option<Outline<'a>> {
    if l < 1. || t < 1. || r > view.size[0] - 1. || b > view.size[1] - 1. {
        return None;
    }
    let dirs = directions();
    let mut limits = [f64::NEG_INFINITY; COUNT];
    let center = Vector2::from(view.size) * 0.5;
    for (row, left, right) in outer_rows(mask) {
        for x in [left, right - 1] {
            let p = Vector2::new(x as f64 + 0.5, row as f64 + 0.5) - center;
            for (dst, d) in limits.iter_mut().zip(&dirs) {
                *dst = dst.max(d.dot(&p));
            }
        }
    }
    limits
        .iter()
        .all(|n| n.is_finite())
        .then_some(Outline { view, limits })
}

struct Shape {
    center: V,
    size: V,
    rotation: Rotation3<f64>,
}

// A small joint update for orientation, translation and size. Freeing the
// last two avoids interpreting an inaccurate silhouette extent as a tilt.
fn fit(outlines: &[&Outline<'_>], vertices: &[[f64; 3]], initial: &Fit) -> Option<Shape> {
    if outlines.len() < 3 {
        return None;
    }
    let scale = initial.size.max();
    let mut pose = Shape {
        center: initial.center,
        size: initial.size,
        rotation: Rotation3::identity(),
    };
    let dirs = directions();
    for _ in 0..15 {
        let mut lhs = SMatrix::<f64, 9, 9>::zeros();
        let mut rhs = SVector::<f64, 9>::zeros();
        for row in outlines {
            let v = row.view;
            let mut active = [(f64::NEG_INFINITY, 0); COUNT];
            for (j, &vertex) in vertices.iter().enumerate() {
                let p = v.rotation
                    * (pose.center - v.eye
                        + pose.rotation * pose.size.component_mul(&V::from(vertex)));
                if p.z <= 1e-8 {
                    return None;
                }
                let pixel = p.xy() * (v.f / p.z);
                for (d, best) in dirs.iter().zip(&mut active) {
                    let value = d.dot(&pixel);
                    if value > best.0 {
                        *best = (value, j);
                    }
                }
            }
            for ((d, (value, j)), limit) in dirs.iter().zip(active).zip(row.limits) {
                let vertex = V::from(vertices[j]);
                let delta = pose.rotation * pose.size.component_mul(&vertex);
                let z = (v.rotation * (pose.center + delta - v.eye)).z;
                let gradient = v.rotation.transpose() * V::new(d.x * v.f, d.y * v.f, -value) / z;
                let mut jac = SVector::<f64, 9>::zeros();
                jac.fixed_rows_mut::<3>(0).copy_from(&(gradient * scale));
                jac.fixed_rows_mut::<3>(3).copy_from(
                    &(vertex.component_mul(&(pose.rotation.inverse() * gradient)) * scale),
                );
                jac.fixed_rows_mut::<3>(6)
                    .copy_from(&delta.cross(&gradient));
                let error = limit - value;
                let weight = 1. / (1. + (error / 2.).powi(2)).sqrt();
                lhs += weight * jac * jac.transpose();
                rhs += weight * jac * error;
            }
        }
        let step = lhs.cholesky()?.solve(&rhs);
        if !step.iter().all(|s| s.is_finite()) || step.norm() > 0.35 {
            return None;
        }
        pose.center += step.fixed_rows::<3>(0) * scale;
        pose.size += step.fixed_rows::<3>(3) * scale;
        pose.rotation = Rotation3::new(step.fixed_rows::<3>(6).into_owned()) * pose.rotation;
        if pose.size.min() <= 0. || pose.rotation.angle().to_degrees() > 12. {
            return None;
        }
        if step.norm() < 1e-6 {
            break;
        }
    }
    Some(pose)
}

// Two disjoint sets must agree before fitting all the training outlines.
fn consensus(outlines: &[Outline<'_>], vertices: &[[f64; 3]], initial: &Fit) -> Option<Shape> {
    let estimate = |start, step| {
        fit(
            &outlines
                .iter()
                .skip(start)
                .step_by(step)
                .collect::<Vec<_>>(),
            vertices,
            initial,
        )
    };
    let a = estimate(0, 2)?;
    let b = estimate(1, 2)?;
    if a.rotation.angle_to(&b.rotation).to_degrees() > 1.5 {
        return None;
    }
    estimate(0, 1)
}

struct Proposal {
    pose: Shape,
    score: f64,
    check: f64,
    atlas: Value,
}

fn propose(
    track: &Track<'_>,
    surface: &Surface,
    plane: &Plane,
    inventory: &SemanticInventoryArtifact,
    request: &ReconstructionRequest,
    points: &[[f64; 3]],
    regions: &[crate::SurfaceEvidenceRegion],
) -> Option<Proposal> {
    let outlines = track
        .views
        .iter()
        .filter_map(|v| outline(v, track.masks.get(&v.frame)?))
        .collect::<Vec<_>>();
    let all = consensus(&outlines, &surface.vertices, &track.free)?;
    let degrees = all.rotation.angle().to_degrees();
    if degrees < 0.5
        || (all.size.component_div(&track.free.size) - V::repeat(1.))
            .abs()
            .max()
            > 0.2
    {
        return None;
    }
    let mut views = track.views.clone();
    views.insert(views.len().div_ceil(2), track.held.clone());
    let source = inventory.tracks.iter().find(|x| x.id == track.id)?;
    let records = inventory
        .observations
        .iter()
        .filter(|o| source.observations.contains(&o.id))
        .map(|o| (o.frame_index, o))
        .collect::<BTreeMap<_, _>>();
    let cameras = views.iter().map(View::camera).collect::<Vec<_>>();
    let checked = cameras
        .iter()
        .map(|cam| Some((*records.get(&cam.frame_index)?, cam)))
        .collect::<Option<Vec<_>>>()?;
    let masks = checked
        .iter()
        .map(|(obs, cam)| mv::View::new(cam, obs))
        .collect::<Option<Vec<_>>>()?;
    let place = |p: V| (all.center + all.rotation * p).into();
    let vertices = surface
        .vertices
        .iter()
        .map(|&v| place(all.size.component_mul(&V::from(v))))
        .collect::<Vec<[f64; 3]>>();
    let score = training_iou(&masks, &vertices, &surface.faces);
    let check = mv::mask_iou(&masks[masks.len() / 2], &vertices, &surface.faces);
    if score < track.free.score + 0.005 || check < surface.check {
        return None;
    }

    let support = planar::fitting_support(&views, &masks, points, regions)?;
    let placed = PlacedMesh {
        rotation: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
        translation: [0.; 3],
        scale: 1.,
        vertices: &vertices,
        reference_frame: views[0].frame,
    };
    let selected = if plane.contour {
        &support.observed
    } else {
        &support.support
    };
    let validation =
        mv::validate_surface(&placed, &surface.faces, &masks, &checked, points, selected);
    if validation.verdict != PlacementVerdict::Accepted {
        return None;
    }
    let corners = Solid::box_vertices(V::zeros(), all.size)
        .into_iter()
        .map(|v| place(V::from(v)))
        .collect::<Vec<_>>();
    let updated = atlas::paint(&corners, &views, &cameras, &masks, request, None).ok()?;
    Some(Proposal {
        pose: all,
        score,
        check,
        atlas: updated,
    })
}

pub(in crate::room_layout) enum Outcome {
    Unchanged,
    Adjusted {
        degrees: f64,
        previous_fit: f64,
        previous_check: f64,
    },
}

pub(in crate::room_layout) fn refine(
    solution: &mut Solution<'_>,
    inventory: &SemanticInventoryArtifact,
    request: &ReconstructionRequest,
    regions: &[crate::SurfaceEvidenceRegion],
) -> Option<Outcome> {
    let [track] = solution.tracks.as_mut_slice() else {
        return None;
    };
    if solution.grounded || track.spec.fit != Mode::Hull {
        return None;
    }
    let surface = solution.surfaces.get_mut(track.id)?;
    let plane = surface.plane.as_ref()?;
    if plane.span.is_some()
        || plane.panel.is_some()
        || plane.floor_contact
        || !plane.occluded_frames.is_empty()
        || surface.vertices.len() > 256
    {
        return None;
    }
    let Some(Proposal {
        pose: all,
        score,
        check,
        atlas: mut updated,
    }) = propose(
        track,
        surface,
        plane,
        inventory,
        request,
        solution.landmarks.as_deref()?,
        regions,
    )
    else {
        return Some(Outcome::Unchanged);
    };
    let previous = Outcome::Adjusted {
        degrees: all.rotation.angle().to_degrees(),
        previous_fit: track.free.score,
        previous_check: surface.check,
    };
    // Normalized vertices retain the same parameterization even for a
    // polygonal outline whose topology differs from the six image tiles.
    let old = surface.atlas.as_mut()?;
    updated["uv"] = old["uv"].take();
    surface.check = check;
    surface.atlas = Some(updated);
    let inverse = all.rotation.inverse().into_inner();
    track.free.center = inverse * all.center;
    track.free.size = all.size;
    track.free.scale = all.size.max();
    track.free.score = score;
    for v in track.views.iter_mut().chain([&mut track.held]) {
        v.eye = inverse * v.eye;
        v.rotation *= inverse.transpose();
    }
    solution.axes = inverse * solution.axes;
    if let Some(points) = solution.landmarks.as_mut() {
        for p in points {
            *p = (inverse * V::from(*p)).into();
        }
    }
    Some(previous)
}

#[cfg(test)]
mod tests;
