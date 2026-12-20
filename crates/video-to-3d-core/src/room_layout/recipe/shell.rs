//! Complete an open architectural section around the inferred contents.
use super::*;
mod clearance;
mod outline;
mod passage;

fn part(id: &str, kind: &str, pos: V, angle: i32, params: Value) -> Value {
    json!({"id":id,"label":id,"layer":"shell","kind":kind,"position":pos.as_slice(),"angle":angle,"params":params,"bounds":[]})
}

pub(super) struct WallEvidence<'a> {
    pub extents: &'a [(V, V)],
    pub profiles: &'a [(f64, f64)],
    pub backs: &'a [(V, f64, bool)],
    pub landmarks: &'a [[f64; 3]],
    pub scale: f64,
    pub floor: f64,
}

impl WallEvidence<'_> {
    fn supports(&self, outward: V, edge: f64, height: f64) -> bool {
        let mut aligned = 0;
        let mut measured = 0;
        for &(normal, position, has_rear_plane) in self.backs {
            if normal.dot(&outward) > 0.99 && (edge - position).abs() < height * 0.025 {
                aligned += 1;
                measured += usize::from(has_rear_plane);
            }
        }
        if measured >= 2 {
            return true;
        }
        if aligned == 0 {
            return false;
        }
        // A broad patch near a fitted exterior face can locate the wall.
        // Permit a narrower exposed strip between two aligned objects.
        let tangent = outward.cross(&V::z());
        let mut across = Vec::new();
        let mut up = Vec::new();
        for &p in self.landmarks {
            let p = V::from(p) / self.scale;
            let inset = (edge - p.dot(&outward)) / height;
            let z = (p.z - self.floor) / height;
            if (-0.02..=0.09).contains(&inset) && (0.0..=1.0).contains(&z) {
                across.push(tangent.dot(&p) / height);
                up.push(z);
            }
        }
        if up.len() < 30 {
            return false;
        }
        let span = |mut a: Vec<f64>| {
            a.sort_unstable_by(f64::total_cmp);
            a[a.len() * 9 / 10] - a[a.len() / 10]
        };
        let (width, rise) = (span(across), span(up));
        (width >= 0.5 && rise >= 0.35) || (aligned >= 2 && width >= 0.3 && rise >= 0.10)
    }
}

// Only infer a shared upper support when two separate suspended
// profiles end within a few pixels of the top of the scene.
fn ceiling(profiles: &[(f64, f64)], top: f64) -> Option<f64> {
    let mut ends = profiles.iter().filter_map(|&(base, end)| {
        (base > 0.25 * top && (end - top).abs() <= 0.002 * top).then_some(end)
    });
    let first = ends.next()?;
    let second = ends.next()?;
    Some(ends.fold(first.min(second), f64::min))
}

// Without a measured room, inferred walls can hide the only object
// from cameras that actually saw it. Keep a separate display surface.
pub(super) fn object_study(mut modes: impl Iterator<Item = Mode>, grounded: bool) -> bool {
    !grounded && modes.next() == Some(Mode::Hull) && modes.next().is_none()
}

pub(super) fn build(
    accepted: &[Candidate],
    aligned_back: Option<&str>,
    mut windows: Vec<Candidate>,
    objects: &mut Vec<Value>,
    diagnostics: &mut Vec<Value>,
    wall_evidence: Option<WallEvidence<'_>>,
    projection: wall_patch::Projection<'_>,
) -> Result<(Value, Value), String> {
    let grounded = wall_evidence.is_some();
    let mut lo = V::repeat(f64::INFINITY);
    let mut hi = -lo;
    for a in accepted {
        let (p, q) = a.bounds();
        lo = lo.inf(&p);
        hi = hi.sup(&q);
    }
    let small = accepted.iter().any(|a| a.track.spec.fit == Mode::Sampled)
        && accepted
            .iter()
            .all(|a| matches!(a.track.spec.fit, Mode::Sampled | Mode::Hull));
    let display = small || object_study(accepted.iter().map(|a| a.track.spec.fit), grounded);
    let padding = if small { 0.35 } else { 0.6 };
    let mut min = lo - V::new(padding, padding, 0.);
    let mut max = hi + V::new(padding, padding, 0.);
    let aligned = wall_evidence
        .as_ref()
        .and_then(|e| ceiling(e.profiles, hi.z));
    let height = if display {
        1.5
    } else if grounded {
        aligned.unwrap_or(hi.z * 1.08)
    } else {
        hi.z.max(2.6)
    };
    let mut openings = BTreeMap::new();
    windows.sort_by(|a, b| b.quality().total_cmp(&a.quality()));
    for a in windows {
        let y = depth(a.angle);
        let edge = lo.dot(&y).max(hi.dot(&y));
        let plane = a.base.dot(&y);
        let supported = a.supported()
            && plane > edge - 0.15
            && plane < edge + 2.
            && a.base.z > 0.
            && a.base.z + a.dims.z < height
            && !openings.contains_key(&a.angle);
        diagnostics.push(diagnostic(
            a.track,
            if supported {
                "opening"
            } else {
                "incompatible wall or weak window"
            },
            Some(&a),
        ));
        if supported {
            let (p, q) = a.bounds();
            min = min.inf(&(p - V::repeat(0.18)));
            max = max.sup(&(q + V::repeat(0.18)));
            openings.insert(a.angle, a);
        }
    }
    let initial = outline::Rect { lo: min, hi: max };
    let mut clearances = BTreeMap::new();
    let mut walls = vec![];
    for angle in [0, 90, -90, 180].into_iter().filter(|_| !display) {
        let y = depth(angle);
        let back = accepted
            .iter()
            .any(|a| a.angle == angle && a.wall_aligned());
        let edge = hi.dot(&y).max(lo.dot(&y));
        let fitted_wall = wall_evidence
            .as_ref()
            .is_some_and(|e| e.supports(y, edge, height));
        // A wide, thin upright can bound the illustrative shell when
        // it is the rear-most object and extends above the ground.
        let rear_panel = angle == 0
            && accepted.iter().any(|a| {
                Some(a.track.id) == aligned_back
                    && a.dims.y < 0.2 * a.dims.x
                    && a.dims.x >= 0.5 * (hi.x - lo.x)
                    && a.base.z > 0.
                    && (a.bounds().1.y - edge).abs() < 0.02 * a.dims.x
            });
        let plane = if let Some(window) = openings.get(&angle) {
            window.base.dot(&y).max(edge + 0.012)
        } else if rear_panel {
            edge
        } else if fitted_wall {
            edge + height * 0.001
        } else if back {
            edge + 0.012
        } else if angle == 0 || angle == 90 {
            let guess = min.dot(&y).max(max.dot(&y));
            // Test the initial span, independent of the order in which
            // neighboring edges are extended. Preserve fitted contacts.
            let (origin, width) = outline::segment(initial, angle, guess, &[]);
            if let Some(info) = clearance::find(&projection, origin, angle, width, height)
                .filter(|c| c.shift + initial.size().dot(&y).abs() <= 22.)
            {
                let plane = guess + info.shift;
                clearances.insert(angle, info);
                plane
            } else {
                guess
            }
        } else {
            continue;
        };
        if y.x > 0. {
            max.x = plane;
        } else if y.x < 0. {
            min.x = -plane;
        } else if y.y > 0. {
            max.y = plane;
        } else {
            min.y = -plane;
        }
        let inferred = rear_panel && !openings.contains_key(&angle);
        let illustrative = !inferred && !fitted_wall && !back && !openings.contains_key(&angle);
        walls.push((angle, plane, inferred, illustrative));
    }
    let projection = grounded.then_some(projection);
    min.z = 0.;
    max.z = 0.;
    let mid = (min + max) * 0.5;
    let size = max - min;
    if size.x < 0.25 || size.y < 0.25 || size.max() > 22. || height > 6. || lo.z < -0.25 {
        return Err("Object placements do not define a plausible room section".into());
    }
    let room = outline::Rect { lo: min, hi: max };
    let directions = walls
        .iter()
        .filter(|(angle, _, _, illustrative)| !illustrative && !openings.contains_key(angle))
        .map(|w| w.0)
        .collect::<Vec<_>>();
    let turns = wall_evidence
        .as_ref()
        .map(|e| outline::detect(room, &directions, accepted, e, height))
        .unwrap_or_default();
    let spans = outline::spans(room, &turns);
    let name = |s: &str, i: usize| {
        if i == 0 {
            s.to_owned()
        } else {
            format!("{s}-{i}")
        }
    };
    if display {
        // A tabletop has no measured room boundaries. Keep the display surface
        // and inferred risers separate from every movable, color-sampled prop.
        objects.push(part(
            "display-surface",
            "slab",
            mid - V::z() * 0.02,
            0,
            json!({"size":[size.x,size.y,0.04],"finish":"white"}),
        ));
        for a in accepted {
            if a.base.z > 0.005 {
                objects.push(part(
                    &format!("inferred-support-{}", a.track.id),
                    "slab",
                    a.base - V::z() * a.base.z * 0.5,
                    0,
                    json!({"size":[a.dims.x*1.25,a.dims.y*1.25,a.base.z],"finish":"white"}),
                ));
            }
        }
    } else {
        for (i, r) in spans.iter().enumerate() {
            objects.push(part(
                &name("floor", i),
                "floor",
                r.center(),
                0,
                json!({"width":r.size().x,"length":r.size().y}),
            ));
        }
    }
    let enclosed = walls.iter().any(|(angle, ..)| *angle == 180);
    for (i, (angle, plane, rear_panel, illustrative)) in walls.into_iter().enumerate() {
        let x = right(angle);
        let (origin, width) = outline::segment(room, angle, plane, &turns);
        let mut params = json!({"width":width,"height":height});
        if grounded {
            params["trim_scale"] = json!(height / 2.6);
            if let Some(patch) = projection
                .as_ref()
                .and_then(|projection| projection.paint(origin, angle, width, height))
            {
                params["patch"] = patch;
            }
        }
        if let Some(window) = openings.get(&angle) {
            let span = window.dims.x;
            let low = window.base.z;
            let high = low + window.dims.z;
            let u = (window.base - origin).dot(&x);
            if u.abs() + span * 0.5 < width * 0.5 {
                params["opening"] = json!([u, span, low, high]);
                objects.push(part(
                    window.track.id,
                    window.kind,
                    origin + x * u,
                    angle,
                    json!({"span":span,"low":low,"high":high,"window":true}),
                ));
            }
        }
        let mut wall = part(&format!("wall-{i}"), "wall", origin, angle, params);
        if rear_panel {
            wall["inferred_from_panel"] = json!(aligned_back);
        }
        if illustrative {
            wall["illustrative"] = json!(true);
            if let Some(info) = clearances.get(&angle) {
                wall["clearance"] = json!({"shift":info.shift,"fit":info.fitted,"checked":info.checked,"cleared":info.cleared});
            }
        }
        objects.push(wall);
    }
    for (i, t) in turns.iter().enumerate() {
        for (j, (angle, origin, width)) in t.returns().into_iter().enumerate() {
            let mut wall = part(
                &format!("return-{i}-{j}"),
                "wall",
                origin,
                angle,
                json!({"width":width,"height":height,"trim_scale":height/2.6}),
            );
            wall["return_landmarks"] = json!(t.landmarks);
            if let Some((opening, views)) = projection
                .as_ref()
                .and_then(|p| passage::find(p, angle, origin, width, height))
            {
                wall["params"]["opening"] = opening;
                wall["params"]["jamb"] = json!(height * 0.027);
                wall["passage_views"] = json!(views);
            }
            objects.push(wall);
        }
    }
    let area = spans.iter().map(|r| r.size().x * r.size().y).sum::<f64>();
    let mut lights = vec![];
    let mut light = |layer: &str, name: &str, p: V, t: V, power: f64, radius: f64| {
        lights.push(json!({"layer":layer,"light":{"name":name,"position":p.as_slice(),"target":t.as_slice(),"power":power,"size":radius,"tint":[1.,0.93,0.84]}}));
    };
    light(
        "shell",
        "Diffuse sky",
        mid + V::z() * (height - 0.035),
        mid,
        area * 12.,
        size.x.min(size.y) * 0.9,
    );
    light(
        "shell",
        "Fill",
        mid + V::new(size.x * 0.39, -size.y * 0.45, height * 0.72),
        mid,
        area * 6.,
        size.x * 0.52,
    );
    for a in accepted {
        if a.row()
            .and_then(|r| r.underlight_below)
            .is_some_and(|z| a.base.z < z)
        {
            let p = a.base + depth(a.angle) * 0.15;
            light(
                "object",
                "Task light",
                p - V::z() * 0.03,
                p - V::z() * 0.45,
                14. * a.dims.x,
                a.dims.x * 0.85,
            );
        }
        if a.track.spec.fit == Mode::Suspended {
            let p = a.base - V::z() * a.dims.z;
            light(
                "object",
                "Pendant light",
                p - V::z() * 0.02,
                p - V::z(),
                12.,
                0.18,
            );
        }
    }
    if !display {
        for (i, r) in spans.iter().enumerate() {
            let mut slab = part(
                &name("ceiling", i),
                "slab",
                r.center() + V::z() * (height + 0.03),
                0,
                json!({"size":[r.size().x,r.size().y,0.06],"finish":"ceiling"}),
            );
            if aligned.is_some() {
                slab["aligned_tops"] = json!(true);
            }
            objects.push(slab);
        }
    }
    if !grounded && accepted.iter().all(|a| a.track.spec.fit == Mode::Hull) {
        let view = |id: &str, direction: V| {
            let (eye, target) = frame_bounds(lo, hi, direction, 32.);
            json!({"id":id,"camera":{"position":eye.as_slice(),"target":target.as_slice(),"width":1440,"height":960,"lens":32}})
        };
        let mut views = vec![
            view("entry", V::new(1., -0.95, 0.65)),
            view("angle", V::new(1., -0.24, 1.05)),
        ];
        if let Some(axis) = diagnostics
            .iter()
            .find(|d| d["reason"] == "proposed" && d["plane"]["panel"].is_object())
            .and_then(|d| d["plane"]["axis"].as_u64())
        {
            // A tall intervening panel can completely hide the far side.
            // Widen the view to keep the camera inside the room shell.
            let direction = if axis == 0 {
                V::new(-1., 0.43, 0.9)
            } else {
                V::new(-0.43, 1., 0.9)
            };
            for lens in (12..=32).rev() {
                let (eye, target) = frame_bounds(lo, hi, direction, f64::from(lens));
                if eye.x > min.x + 0.05 && eye.y < max.y - 0.05 && eye.z < height - 0.05 {
                    views.push(json!({"id":"reverse","camera":{"position":eye.as_slice(),"target":target.as_slice(),"width":1440,"height":960,"lens":lens}}));
                    break;
                }
            }
        }
        return Ok((json!(lights), json!(views)));
    }
    let target = mid + V::z() * (if small || grounded { hi.z * 0.45 } else { 1.14 });
    let view = |id: &str, eye: V| json!({"id":id,"camera":{"position":eye.as_slice(),"target":target.as_slice(),"width":1440,"height":960,"lens":if small{26}else{21}}});
    let eye = mid
        + V::new(
            size.x * 0.37,
            -size.y
                * (if small {
                    0.72
                } else if enclosed {
                    0.44
                } else {
                    0.50
                }),
            if small {
                0.84
            } else if grounded {
                height * 0.68
            } else {
                1.62
            },
        );
    let entry = mid
        + V::new(
            -size.x * 0.18,
            -size.y
                * (if small {
                    0.79
                } else if enclosed {
                    0.44
                } else {
                    0.57
                }),
            if small {
                0.56
            } else if grounded {
                height * 0.6
            } else {
                1.49
            },
        );
    Ok((
        json!(lights),
        json!([view("entry", entry), view("angle", eye)]),
    ))
}

// Reserve a margin around the actual fitted geometry, even when a
// relative unit represents an entire table rather than a small object.
fn frame_bounds(lo: V, hi: V, direction: V, lens: f64) -> (V, V) {
    let target = (lo + hi) * 0.5;
    let back = direction.normalize();
    let right = V::z().cross(&back).normalize();
    let up = back.cross(&right);
    let distance = hull::Solid::box_vertices(V::zeros(), hi - lo)
        .into_iter()
        .map(|p| {
            let p = V::from(p);
            p.dot(&back) + 1.08 * lens * (p.dot(&right).abs() / 18.).max(p.dot(&up).abs() / 12.)
        })
        .fold(0., f64::max);
    (target + back * distance, target)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_lone_unanchored_hull_is_an_object_study() {
        assert!(object_study([Mode::Hull].into_iter(), false));
        assert!(!object_study([Mode::Hull].into_iter(), true));
        assert!(!object_study([Mode::Hull, Mode::Hull].into_iter(), false));
        assert!(!object_study([Mode::Front].into_iter(), false));
    }

    #[test]
    fn ceiling_requires_repeated_elevated_endpoints() {
        assert_eq!(ceiling(&[(0.6, 1.), (0.5, 0.999)], 1.), Some(0.999));
        assert_eq!(ceiling(&[(0.6, 1.), (0., 1.)], 1.), None);
        assert_eq!(ceiling(&[(0.6, 1.), (0.5, 0.98)], 1.), None);
    }

    #[test]
    fn side_boundary_needs_an_aligned_back_and_distributed_support() {
        for scale in [0.1, 5.] {
            let backs = [(V::x(), 2., false), (V::x(), 1.99, false)];
            let points = |rise: f64| {
                (0..100)
                    .map(|i| {
                        [
                            1.94 * scale,
                            f64::from(i % 10) * 0.1 * scale,
                            (f64::from(i / 10) * rise + 2.) * scale,
                        ]
                    })
                    .collect::<Vec<_>>()
            };
            let supports = |rise, count| {
                WallEvidence {
                    extents: &[],
                    backs: &backs[..count],
                    profiles: &[],
                    landmarks: &points(rise),
                    scale,
                    floor: 2.,
                }
                .supports(V::x(), 2., 1.)
            };
            assert!(supports(0.1, 1));
            assert!(!supports(0.1, 0));
            assert!(!supports(0.02, 1));
            assert!(supports(0.02, 2));
            assert!(!supports(0.001, 2));
        }
    }

    #[test]
    fn overview_keeps_arbitrary_relative_scales_in_the_frame() {
        for size in [V::new(1., 0.2, 0.1), V::new(0.1, 2., 4.)] {
            let lo = V::new(5., -1., 0.);
            let (eye, target) = frame_bounds(lo, lo + size, V::new(1., -0.95, 0.65), 32.);
            let forward = (target - eye).normalize();
            let right = forward.cross(&V::z()).normalize();
            let up = right.cross(&forward);
            for corner in hull::Solid::box_vertices(target, size) {
                let ray = V::from(corner) - eye;
                assert!(ray.dot(&forward) > 0.);
                assert!(ray.dot(&right).abs() * 32. < ray.dot(&forward) * 18.);
                assert!(ray.dot(&up).abs() * 32. < ray.dot(&forward) * 12.);
            }
        }
    }
}
