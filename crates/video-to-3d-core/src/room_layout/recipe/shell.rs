//! Complete an open architectural section around the inferred contents.
use super::*;

fn part(id: &str, kind: &str, pos: V, angle: i32, params: Value) -> Value {
    json!({"id":id,"label":id,"layer":"shell","kind":kind,"position":pos.as_slice(),"angle":angle,"params":params,"bounds":[]})
}

pub(super) fn build(
    accepted: &[Candidate],
    mut windows: Vec<Candidate>,
    objects: &mut Vec<Value>,
    diagnostics: &mut Vec<Value>,
    wall_evidence: Option<&[(V, f64)]>,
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
    let padding = if small { 0.35 } else { 0.6 };
    let mut min = lo - V::new(padding, padding, 0.);
    let mut max = hi + V::new(padding, padding, 0.);
    let height = if small {
        1.5
    } else if grounded {
        hi.z * 1.08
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
    let mut walls = vec![];
    for angle in [0, 90, -90, 180].into_iter().filter(|_| !small) {
        let y = depth(angle);
        let back = accepted
            .iter()
            .any(|a| a.angle == angle && a.wall_aligned());
        let edge = hi.dot(&y).max(lo.dot(&y));
        // Two independently supported backs at the outer edge locate
        // a wall more closely than the default display margin.
        let fitted_wall = wall_evidence.is_some_and(|backs| {
            backs
                .iter()
                .filter(|(normal, position)| {
                    normal.dot(&y) > 0.99 && (edge - position).abs() < height * 0.025
                })
                .count()
                >= 2
        });
        let plane = if let Some(window) = openings.get(&angle) {
            window.base.dot(&y).max(edge + 0.012)
        } else if back || fitted_wall {
            edge + 0.012
        } else if angle == 0 || angle == 90 {
            min.dot(&y).max(max.dot(&y))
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
        walls.push((angle, plane));
    }
    min.z = 0.;
    max.z = 0.;
    let mid = (min + max) * 0.5;
    let size = max - min;
    if size.x < 0.25 || size.y < 0.25 || size.max() > 22. || height > 6. || lo.z < -0.25 {
        return Err("Object placements do not define a plausible room section".into());
    }
    if small {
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
        objects.push(part(
            "floor",
            "floor",
            mid,
            0,
            json!({"width":size.x,"length":size.y}),
        ));
    }
    let enclosed = walls.iter().any(|(angle, _)| *angle == 180);
    for (i, (angle, plane)) in walls.into_iter().enumerate() {
        let x = right(angle);
        let origin = x * mid.dot(&x) + depth(angle) * plane;
        let width = size.dot(&x.abs());
        let mut params = json!({"width":width,"height":height});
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
        objects.push(part(&format!("wall-{i}"), "wall", origin, angle, params));
    }
    let area = size.x * size.y;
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
    if !small {
        objects.push(part(
            "ceiling",
            "slab",
            mid + V::z() * (height + 0.03),
            0,
            json!({"size":[size.x,size.y,0.06],"finish":"ceiling"}),
        ));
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
