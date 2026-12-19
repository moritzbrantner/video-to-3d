//! Convert detections into catalog hypotheses in a common metric gauge.
use super::*;
pub(super) fn right(angle: i32) -> V {
    match angle {
        90 => V::y(),
        -90 => -V::y(),
        180 => -V::x(),
        _ => V::x(),
    }
}

pub(super) fn depth(angle: i32) -> V {
    V::z().cross(&right(angle))
}

#[derive(Clone)]
pub(super) struct Candidate<'a> {
    pub track: &'a Track<'a>,
    pub kind: &'static str,
    pub base: V,
    pub angle: i32,
    pub dims: V,
    pub params: Value,
    pub score: f64,
    pub held: f64,
}
impl Candidate<'_> {
    pub fn score(&mut self, c: V, d: V) {
        self.score = fit::quality(&self.track.views, c, d);
        self.held = self.track.held.iou(c, d);
    }
    pub fn bounds(&self) -> (V, V) {
        let x = right(self.angle);
        let y = depth(self.angle);
        let (w, d, h) = (self.dims.x, self.dims.y, self.dims.z);
        let center = match self.kind {
            "pendant" => self.base - V::z() * h * 0.5,
            "island" => self.base + x * 0.335 + y * 0.61 + V::z() * h * 0.5,
            "sampled" => self.base + V::z() * h * 0.5,
            _ => self.base + y * d * 0.5 + V::z() * h * 0.5,
        };
        let half = (x.abs() * w + y.abs() * d + V::z() * h) * 0.5;
        (center - half, center + half)
    }
    pub fn overlaps(&self, other: &Self) -> bool {
        let (a, b) = self.bounds();
        let (u, v) = other.bounds();
        let extent = b.inf(&v) - a.sup(&u);
        let volume = |s: V| s.x * s.y * s.z;
        extent.min() > 0. && volume(extent) > 0.12 * volume(b - a).min(volume(v - u))
    }
    pub fn quality(&self) -> f64 {
        self.score + 0.07 * (self.track.views.len() as f64).ln()
    }
    pub fn supported(&self) -> bool {
        // Islands also need a separately tracked basin and tend to run out
        // of frame. These are selection heuristics, not accuracy guarantees.
        let minimum = if self.kind == "island" { 0.45 } else { 0.53 };
        self.score >= minimum && self.held >= 0.38
    }
}

pub(super) fn propose<'a>(t: &'a Track, scale: f64, floor: f64) -> Option<Candidate<'a>> {
    let p = fit::fit(
        &t.views,
        t.model,
        Some(1.),
        if matches!(t.label, "cabinet" | "window") {
            0.72
        } else {
            0.25
        },
    )?;
    let mut a = Candidate {
        track: t,
        kind: "",
        base: p.center,
        angle: p.angle,
        dims: t.model,
        params: json!({}),
        score: p.score,
        held: t.held.iou(p.center, p.size),
    };
    let y = depth(p.angle);
    match t.label {
        "microwave" | "oven" | "refrigerator" => {
            let (kind, d) = match t.label {
                "microwave" => ("microwave", 0.39),
                "oven" => ("range_cooker", 0.65),
                _ => ("refrigerator", 0.72),
            };
            a.kind = kind;
            a.dims.y = d;
            a.base -= y * t.model.y * 0.5 + V::z() * t.model.z * 0.5;
            if kind != "microwave" {
                a.base.z = floor;
            }
            let mut center = a.base + y * t.model.y * 0.5 + V::z() * t.model.z * 0.5;
            let size = right(p.angle).abs() * t.model.x + y.abs() * t.model.y + V::z() * t.model.z;
            refine_xy(&t.views, &mut center, size);
            a.base.x = center.x - y.x * t.model.y * 0.5;
            a.base.y = center.y - y.y * t.model.y * 0.5;
            a.score(center, size);
        }
        "pendant light" => {
            if t.views
                .iter()
                .filter(|v| v.bounds[3] - v.bounds[1] > 2. * (v.bounds[2] - v.bounds[0]))
                .count()
                * 2
                < t.views.len()
            {
                return None;
            }
            let h = (p.center.z - floor + p.size.z * 0.5).clamp(2.4, 3.);
            let height = (h + floor - p.center.z + p.size.z * 0.5).clamp(0.35, 1.3);
            a.kind = "pendant";
            a.dims = V::new(0.192, 0.192, height);
            a.params = json!({"drop":height-0.118});
            a.base.z = h + floor;
            let mut center = a.base - V::z() * height * 0.5;
            refine_xy(&t.views, &mut center, a.dims);
            a.base = center + V::z() * height * 0.5;
            a.score(center, a.dims);
        }
        "globe" | "dice" | "die" => {
            let side = t.model.x * (t.free.scale / scale).clamp(0.5, 1.6);
            a.kind = "sampled";
            a.dims = V::repeat(side);
            a.base = t.free.center / scale - V::z() * side * 0.5;
            a.angle = 0;
            a.score(t.free.center / scale, a.dims);
        }
        "window" => {
            a.kind = "casing";
            let w = p.size.dot(&right(p.angle).abs());
            a.dims = V::new(w, 0.12, p.size.z);
            a.base.z -= p.size.z / 2.;
        }
        _ => return None,
    }
    Some(a)
}

pub(super) fn refine_xy(views: &[View], c: &mut V, d: V) {
    for step in [0.32, 0.16, 0.08, 0.04, 0.02, 0.01] {
        for _ in 0..3 {
            for axis in [V::x(), V::y()] {
                for sign in [-1., 1.] {
                    let p = *c + axis * step * sign;
                    if fit::quality(views, p, d) > fit::quality(views, *c, d) {
                        *c = p;
                    }
                }
            }
        }
    }
}

// Use the observed front of an appliance as a plane constraint. Search possible
// horizontal spans along that wall, with separate base and upper cupboard heights.
pub(super) fn cabinet<'a>(t: &'a Track, floor: f64, walls: &[(i32, f64)]) -> Option<Candidate<'a>> {
    let mut best = None;
    let mut max = 0.;
    for &(angle, wall) in walls {
        let x = right(angle);
        let y = depth(angle);
        for (z, h, d, kind) in [
            (0., 0.915, 0.66, "counter"),
            (1.33, 0.86, 0.34, "bridge"),
            (1.74, 0.45, 0.39, "bridge"),
            (1.8, 0.39, 0.64, "bridge"),
        ] {
            let origin = y * (wall - d) + V::z() * (floor + z);
            let mut centers = vec![];
            for v in &t.views {
                let [l, u, r, b] = v.bounds;
                let ray = v.rotation.transpose()
                    * V::new((l + r - v.size[0]) * 0.5, (u + b - v.size[1]) * 0.5, v.f);
                let distance = (origin - v.eye).dot(&y) / ray.dot(&y);
                if distance > 0. && distance.is_finite() {
                    centers.push((v.eye + ray * distance).dot(&x));
                }
            }
            if centers.is_empty() {
                continue;
            }
            centers.sort_by(f64::total_cmp);
            let mid = centers[centers.len() / 2];
            for j in -9..=9 {
                let base = origin + x * (mid + 0.06 * f64::from(j));
                if (base - t.views[0].eye).norm() > 15. {
                    continue;
                }
                for k in 4..=22 {
                    let w = 0.1 * f64::from(k);
                    let c = base + V::z() * (h / 2.);
                    let size = x.abs() * w + y.abs() * 0.05 + V::z() * h;
                    let score = fit::quality(&t.views, c, size);
                    if score > max {
                        max = score;
                        let params = if kind == "counter" {
                            json!({"width":w})
                        } else {
                            json!({"width":w,"height":h,"depth":d})
                        };
                        best = Some(Candidate {
                            track: t,
                            kind,
                            base,
                            angle,
                            dims: V::new(w, d, h),
                            params,
                            score,
                            held: t.held.iou(c, size),
                        });
                    }
                }
            }
        }
    }
    best
}

pub(super) fn island<'a>(
    t: &'a Track,
    floor: f64,
    scale: f64,
    sinks: &[&Track],
) -> Option<Candidate<'a>> {
    let mut best = None;
    let mut max = 0.;
    for angle in [0, 90, -90, 180] {
        let x = right(angle);
        let y = depth(angle);
        let dims = V::new(2.68, 1.32, 0.915);
        let size = x.abs() * dims.x + y.abs() * dims.y + V::z() * dims.z;
        let mut c = t.free.center / scale;
        c.z = floor + size.z * 0.5;
        refine_xy(&t.views, &mut c, size);
        let sink_size = x.abs() * 0.85 + y.abs() * 0.45 + V::z() * 0.035;
        let target = |c: V| {
            let basin = c - x * 0.42 - y * 0.30 + V::z() * 0.45;
            let sink = sinks
                .iter()
                .map(|s| fit::quality(&s.views, basin, sink_size))
                .fold(0., f64::max);
            (fit::quality(&t.views, c, size), sink)
        };
        let joint = |p: V| {
            let (a, b) = target(p);
            a + b * 0.7
        };
        for step in [0.4, 0.2, 0.1, 0.05, 0.025] {
            for i in -2..=2 {
                for j in -2..=2 {
                    let p = c + V::new(i as f64, j as f64, 0.) * step;
                    if joint(p) > joint(c) {
                        c = p;
                    }
                }
            }
        }
        let (score, sink) = target(c);
        if joint(c) > max && sink > 0.32 {
            max = joint(c);
            best = Some(Candidate {
                track: t,
                kind: "island",
                base: c - x * 0.335 - y * 0.61 - V::z() * size.z * 0.5,
                angle,
                dims,
                params: json!({}),
                score,
                held: t.held.iou(c, size),
            });
        }
    }
    best
}

// Reconcile seams only between neighbors in the same run. Reproject the
// adjusted front before retaining it. A stove or other rigid unit never stretches.
pub(super) fn reconcile(units: &mut [Candidate]) {
    let ceiling = units.iter().map(|u| u.bounds().1.z).fold(2.6, f64::max);
    for unit in units.iter_mut().filter(|u| u.kind == "pendant") {
        let extra = ceiling - unit.base.z;
        let mut revised = unit.clone();
        revised.base.z = ceiling;
        revised.dims.z += extra;
        revised.params["drop"] = json!(revised.dims.z - 0.118);
        revised.score(revised.base - V::z() * revised.dims.z * 0.5, revised.dims);
        if revised.supported() {
            *unit = revised;
        }
    }
    for i in 0..units.len() {
        let a = &units[i];
        if !matches!(a.kind, "bridge" | "counter") {
            continue;
        }
        let x = right(a.angle);
        let y = depth(a.angle);
        let mid = a.base.dot(&x);
        let mut edges = [mid - a.dims.x / 2., mid + a.dims.x / 2.];
        let mut revised = a.clone();
        let mut nearest = [f64::INFINITY; 2];
        for (j, b) in units.iter().enumerate() {
            if i == j
                || a.angle != b.angle
                || !matches!(
                    b.kind,
                    "counter" | "bridge" | "range_cooker" | "refrigerator" | "microwave"
                )
            {
                continue;
            }
            if (a.base.dot(&y) + a.dims.y - b.base.dot(&y) - b.dims.y).abs() > 0.18 {
                continue;
            }
            let delta = b.base.dot(&x) - mid;
            if a.kind == "bridge"
                && matches!(b.kind, "refrigerator" | "microwave")
                && delta.abs() < b.dims.x * 0.4
                && a.base.z > b.dims.z + b.base.z - 0.09
            {
                let top = b.base.z + b.dims.z + 0.01;
                if (a.base.z - top).abs() < 0.1 {
                    revised.dims.z += a.base.z - top;
                    revised.base.z = top;
                    revised.params["height"] = json!(revised.dims.z);
                }
                continue;
            }
            if (a.base.z + a.dims.z).min(b.base.z + b.dims.z) - a.base.z.max(b.base.z) < 0.15 {
                continue;
            }
            let k = usize::from(delta > 0.);
            let edge = b.base.dot(&x) - delta.signum() * (b.dims.x / 2. + 0.004);
            let gap = edge - edges[k];
            if gap.abs() < 0.18 && delta.abs() < nearest[k] {
                edges[k] = edge;
                nearest[k] = delta.abs();
            }
        }
        let width = edges[1] - edges[0];
        if width < 0.32 || (width - a.dims.x).abs() > 0.28 {
            continue;
        }
        revised.base += x * ((edges[0] + edges[1]) / 2. - mid);
        revised.dims.x = width;
        revised.params["width"] = json!(width);
        let h = revised.dims.z;
        revised.score(
            revised.base + V::z() * (h / 2.),
            x.abs() * width + y.abs() * 0.05 + V::z() * h,
        );
        if revised.supported() && revised.score + 0.13 >= a.score {
            units[i] = revised;
        }
    }
}
