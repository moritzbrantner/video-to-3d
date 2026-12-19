//! A surface can rule out the part of a carved volume that extends
//! through it. Keep the exposed cap and recheck all original silhouettes.
use super::*;
mod parts;

fn seat(vertices: &mut [[f64; 3]], base: &Fit, eye: V) -> Option<()> {
    let top = base.center.z + base.size.z * 0.5;
    let low = vertices.iter().map(|p| p[2]).reduce(f64::min)?;
    let high = vertices.iter().map(|p| p[2]).reduce(f64::max)?;
    let height = high - low;
    if high <= top
        || low >= top
        || eye.z <= high
        || height > 0.4 * base.size.x.min(base.size.y)
        || (high - top) < height * 0.25
        || (top - low) < height * 0.1
    {
        return None;
    }
    let inside = |p: &[f64; 3]| (0..2).all(|k| (p[k] - base.center[k]).abs() <= 0.5 * base.size[k]);
    let buried = vertices.iter().filter(|p| p[2] < top && inside(p)).count();
    if buried * 10 < vertices.len() {
        return None;
    }
    // Compress only the lower portion, sliding points along viewing
    // rays rather than through the foreground silhouette.
    let cap = top + 0.22 * (high - top);
    for p in vertices.iter_mut() {
        if p[2] < cap {
            let z = top + (cap - top) * (p[2] - low) / (cap - low);
            let weight = (eye.z - z) / (eye.z - p[2]);
            *p = (eye + (V::from(*p) - eye) * weight).into();
        }
    }
    let near = vertices
        .iter()
        .filter(|p| inside(p) && p[2] <= top + height * 0.05)
        .count();
    (near * 50 >= vertices.len()
        && vertices.iter().filter(|p| inside(p)).count() * 2 >= vertices.len())
    .then_some(())
}

fn attempt(
    t: &Track,
    s: &Surface,
    base: &Fit,
    points: &[[f64; 3]],
    inventory: &SemanticInventoryArtifact,
    regions: &[crate::SurfaceEvidenceRegion],
) -> Option<(Fit, Surface)> {
    if t.views.len() < 4 || s.profile.is_some() || s.plane.is_some() {
        return None;
    }
    let eye = t.views.iter().map(|v| v.eye).sum::<V>() / t.views.len() as f64;
    let mut vertices = s
        .vertices
        .iter()
        .map(|p| (t.free.center + V::from(*p).component_mul(&t.free.size)).into())
        .collect::<Vec<[f64; 3]>>();

    let mut views = t.views.clone();
    views.insert(views.len().div_ceil(2), t.held.clone());
    let source = inventory.tracks.iter().find(|x| x.id == t.id)?;
    let obs = inventory
        .observations
        .iter()
        .filter(|o| source.observations.contains(&o.id))
        .map(|o| (o.frame_index, o))
        .collect::<BTreeMap<_, _>>();
    let cameras = views.iter().map(View::camera).collect::<Vec<_>>();
    let checked = cameras
        .iter()
        .map(|c| (obs[&c.frame_index], c))
        .collect::<Vec<_>>();
    let masks = checked
        .iter()
        .map(|&(o, c)| mv::View::new(c, o))
        .collect::<Option<Vec<_>>>()?;
    let previous_check = s.check;
    let (vertices, faces, profile, colors) = if seat(&mut vertices, base, eye).is_some() {
        (
            vertices,
            s.faces.clone(),
            Profile::Seated { previous_check },
            s.colors.clone(),
        )
    } else {
        let floor = base.center.z - base.size.z * 0.5;
        let samples = oblique::support(&views, &masks, points, regions)?;
        let landmarks = samples.len();
        let (mut v, f) = parts::infer(t, &views, &masks, floor, &samples)?;
        let data = samples
            .into_iter()
            .map(Into::into)
            .collect::<Vec<[f64; 3]>>();
        // A post can straddle the edge of its own block. Keep it clear of
        // the adjacent solid before validating the complete assembly.
        for k in 0..2 {
            let sign = (t.free.center[k] - base.center[k]).signum();
            let outer = base.center[k] * sign + 0.5 * base.size[k];
            if v[..8].iter().all(|p| p[k] * sign >= outer) {
                for p in &mut v[8..] {
                    p[k] = sign * (p[k] * sign).max(outer);
                }
            }
        }
        let error = |vs: &[[f64; 3]], faces: &[[u32; 3]]| {
            let mut residuals = vec![];
            for (i, m) in masks.iter().enumerate() {
                if i != masks.len() / 2 {
                    m.surface_errors(vs, faces, &data, &mut residuals);
                }
            }
            if residuals.is_empty() {
                return f64::INFINITY;
            }
            oblique::quantile(residuals, 50) / t.free.scale
        };
        let original = s
            .vertices
            .iter()
            .map(|p| (t.free.center + V::from(*p).component_mul(&t.free.size)).into())
            .collect::<Vec<_>>();
        let before = error(&original, &s.faces);
        let after = error(&v, &f);
        if !before.is_finite() || after > 0.5 * before || after > 0.15 {
            return None;
        }
        let posts = v.len() / 8 - 1;
        if s.colors.is_empty() {
            return None;
        }
        let color = std::array::from_fn(|k| {
            let mut channel = s.colors.iter().map(|c| c[k]).collect::<Vec<_>>();
            let mid = channel.len() / 2;
            *channel.select_nth_unstable(mid).1
        });
        let colors = vec![color; v.len()];
        (
            v,
            f,
            Profile::Supported {
                posts,
                landmarks,
                previous_check,
            },
            colors,
        )
    };
    let (mesh, score, check) = validate_profile(
        &views,
        &masks,
        &checked,
        points,
        if matches!(profile, Profile::Supported { .. }) {
            0.70
        } else {
            t.free.score - 0.08
        },
        vertices,
        faces,
    )?;
    if check < s.check - 0.08 {
        return None;
    }
    let mut fit = t.free.clone();
    fit.center = V::zeros();
    fit.size = V::repeat(1.);
    fit.score = score;
    fit = level::rotated_fit(&fit, &mesh.vertices, M::identity());
    let mut vertices = mesh.vertices;
    for p in &mut vertices {
        *p = (V::from(*p) - fit.center).component_div(&fit.size).into();
    }
    Some((
        fit,
        Surface {
            vertices,
            faces: mesh.triangles,
            colors,
            profile: Some(profile),
            atlas: None,
            plane: None,
            removed_vertices: s.removed_vertices,
            origin: crate::EvidenceOrigin::RevalidatedCompletion,
            check,
        },
    ))
}

pub(in crate::room_layout) fn seat_on_surface(
    scene: &mut Solution,
    top: &str,
    inventory: &SemanticInventoryArtifact,
    regions: &[crate::SurfaceEvidenceRegion],
) {
    let Some(points) = scene.landmarks.as_deref() else {
        return;
    };
    let Some(base) = scene
        .tracks
        .iter()
        .find(|t| t.id == top)
        .map(|t| t.free.clone())
    else {
        return;
    };
    for i in 0..scene.tracks.len() {
        let t = &scene.tracks[i];
        let id = t.id;
        let Some((fit, surface)) =
            attempt(t, &scene.surfaces[id], &base, points, inventory, regions)
        else {
            continue;
        };
        let old = std::mem::replace(&mut scene.tracks[i].free, fit);
        let selected = recipe::selected_hulls(
            scene.tracks.iter().map(|t| {
                (
                    t,
                    if t.id == id {
                        surface.check
                    } else {
                        scene.surfaces[t.id].check
                    },
                )
            }),
            1.,
        );
        if selected.len() != scene.tracks.len() {
            scene.tracks[i].free = old;
            continue;
        }
        *scene.surfaces.get_mut(id).unwrap() = surface;
    }
}

#[test]
fn contact_keeps_rays_and_exposed_cap_but_ignores_nearby_or_separate_objects() {
    for scale in [0.2, 5.] {
        let base = Fit {
            center: V::new(0., 0., -0.1) * scale,
            size: V::new(2., 1.5, 0.2) * scale,
            scale: 2. * scale,
            score: 1.,
            angle: 0,
        };
        let eye = V::new(0.1, -0.6, 1.8) * scale;
        let points = |x, z| Solid::box_vertices(V::new(x, 0., z) * scale, V::repeat(0.4 * scale));
        let original = points(0., 0.);
        let mut v = original.clone();
        seat(&mut v, &base, eye).unwrap();
        for (old, new) in original.into_iter().zip(v) {
            assert!((V::from(new) - eye).cross(&(V::from(old) - eye)).norm() < 1e-10);
            if old[2] > 0. {
                assert_eq!(new, old);
            } else {
                assert!(new[2].abs() < 1e-10);
            }
        }
        assert!(seat(&mut points(2., 0.), &base, eye).is_none());
        assert!(seat(&mut points(0., 0.4), &base, eye).is_none());
        assert!(seat(&mut points(0., -0.4), &base, eye).is_none());
        assert!(seat(&mut points(0., 0.), &base, -eye).is_none());
    }
}
