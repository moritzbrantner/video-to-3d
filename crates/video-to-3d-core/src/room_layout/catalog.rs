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

// Merge foreground runs in image order without unpacking either mask.
// Use the smaller region as denominator so a nested duplicate stays nested.
fn separate_masks(a: &SemanticMask, b: &SemanticMask) -> bool {
    if (a.width, a.height) != (b.width, b.height) {
        return false;
    }
    let area = |mask: &SemanticMask| mask.counts.iter().skip(1).step_by(2).sum::<u64>();
    (intersection(a, b) as f64) < 0.06 * area(a).min(area(b)) as f64
}

pub(super) fn intersection(a: &SemanticMask, b: &SemanticMask) -> u64 {
    fn runs(mask: &SemanticMask) -> impl Iterator<Item = (u64, u64)> + '_ {
        mask.counts.as_chunks::<2>().0.iter().scan(0, |end, pair| {
            let start = *end + pair[0];
            *end = start + pair[1];
            Some((start, *end))
        })
    }
    let (mut left, mut right) = (runs(a).peekable(), runs(b).peekable());
    let mut intersection = 0;
    while let (Some(&(l, r)), Some(&(x, y))) = (left.peek(), right.peek()) {
        intersection += r.min(y).saturating_sub(l.max(x));
        if r <= y {
            left.next();
        }
        if y <= r {
            right.next();
        }
    }
    intersection
}

#[derive(Clone)]
pub(super) struct Candidate<'a> {
    pub track: &'a Track<'a>,
    pub kind: &'a str,
    pub base: V,
    pub angle: i32,
    pub dims: V,
    pub params: Value,
    pub score: f64,
    pub held: f64,
}
impl Candidate<'_> {
    pub fn row(&self) -> Option<&profile::Row> {
        self.track.spec.rows.iter().find(|r| r.builder == self.kind)
    }
    pub fn wall_aligned(&self) -> bool {
        self.track.spec.fit == Mode::Front || self.row().is_some()
    }
    pub fn score(&mut self, c: V, d: V) {
        self.score = fit::quality(&self.track.views, c, d);
        self.held = self.track.held.iou(c, d);
    }
    pub fn bounds(&self) -> (V, V) {
        let x = right(self.angle);
        let y = depth(self.angle);
        let (w, d, h) = (self.dims.x, self.dims.y, self.dims.z);
        let center = match self.track.spec.fit {
            Mode::Suspended => self.base - V::z() * h * 0.5,
            Mode::Composite => {
                let [u, v] = self
                    .track
                    .spec
                    .assembly
                    .as_ref()
                    .map_or([0., 0.], |a| a.center);
                self.base + x * u + y * v + V::z() * h * 0.5
            }
            Mode::Sampled | Mode::Hull => self.base + V::z() * h * 0.5,
            _ => self.base + y * d * 0.5 + V::z() * h * 0.5,
        };
        let half = (x.abs() * w + y.abs() * d + V::z() * h) * 0.5;
        (center - half, center + half)
    }
    // Free-form silhouettes can be concave. Their bounding boxes alone
    // cannot merge two objects seen side by side in several fitting views.
    fn distinct_silhouettes(&self, other: &Self) -> bool {
        if self.track.spec.fit != Mode::Hull || other.track.spec.fit != Mode::Hull {
            return false;
        }
        self.track
            .masks
            .iter()
            .filter(|(frame, mask)| {
                other
                    .track
                    .masks
                    .get(frame)
                    .is_some_and(|other| separate_masks(mask, other))
            })
            .take(2)
            .count()
            == 2
    }
    pub fn overlaps(&self, other: &Self) -> bool {
        let (a, b) = self.bounds();
        let (u, v) = other.bounds();
        let extent = b.inf(&v) - a.sup(&u);
        let volume = |s: V| s.x * s.y * s.z;
        extent.min() > 0.
            && volume(extent) > 0.12 * volume(b - a).min(volume(v - u))
            && !self.distinct_silhouettes(other)
    }
    pub fn quality(&self) -> f64 {
        self.score + 0.07 * (self.track.views.len() as f64).ln()
    }
    pub fn supported(&self) -> bool {
        // Composites also need a separately tracked feature and tend to run out
        // of frame. These are selection heuristics, not accuracy guarantees.
        let minimum = if self.track.spec.fit == Mode::Composite {
            0.45
        } else {
            0.53
        };
        self.score >= minimum && self.held >= 0.38
    }
}

pub(super) fn propose<'a>(t: &'a Track, scale: f64, floor: f64) -> Option<Candidate<'a>> {
    let p = fit::fit(
        &t.views,
        t.model,
        Some(1.),
        if t.spec.fit == Mode::Opening {
            0.72
        } else {
            0.25
        },
    )?;
    let mut a = Candidate {
        track: t,
        kind: &t.spec.builder,
        base: p.center,
        angle: p.angle,
        dims: t.model,
        params: json!({}),
        score: p.score,
        held: t.held.iou(p.center, p.size),
    };
    let y = depth(p.angle);
    match t.spec.fit {
        Mode::Front => {
            a.dims.y = t.spec.depth;
            a.base -= y * t.model.y * 0.5 + V::z() * t.model.z * 0.5;
            if t.spec.elevation == Some(0.) {
                a.base.z = floor;
            }
            let mut center = a.base + y * t.model.y * 0.5 + V::z() * t.model.z * 0.5;
            let size = right(p.angle).abs() * t.model.x + y.abs() * t.model.y + V::z() * t.model.z;
            refine_xy(&t.views, &mut center, size);
            a.base.x = center.x - y.x * t.model.y * 0.5;
            a.base.y = center.y - y.y * t.model.y * 0.5;
            a.score(center, size);
        }
        Mode::Suspended => {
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

            a.dims = V::new(t.spec.diameter, t.spec.diameter, height);
            a.params = json!({"drop":height-t.spec.cap});
            a.base.z = h + floor;
            let mut center = a.base - V::z() * height * 0.5;
            refine_xy(&t.views, &mut center, a.dims);
            a.base = center + V::z() * height * 0.5;
            a.score(center, a.dims);
        }
        Mode::Sampled => {
            let side = t.model.x * (t.free.scale / scale).clamp(0.5, 1.6);
            a.kind = "sampled";
            a.dims = V::repeat(side);
            a.base = t.free.center / scale - V::z() * side * 0.5;
            a.angle = 0;
            a.score(t.free.center / scale, a.dims);
        }
        Mode::Opening => {
            let w = p.size.dot(&right(p.angle).abs());
            a.dims = V::new(w, t.spec.depth, p.size.z);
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

// Search wall-parallel spans in each of the model's permissible sections.
pub(super) fn wall_run<'a>(
    t: &'a Track,
    floor: f64,
    walls: &[(i32, f64)],
) -> Option<Candidate<'a>> {
    let mut best = None;
    let mut max = 0.;
    for &(angle, wall) in walls {
        let x = right(angle);
        let y = depth(angle);
        for (row, [z, h, d]) in t
            .spec
            .rows
            .iter()
            .flat_map(|r| r.sections.iter().map(move |s| (r, *s)))
        {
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
                        let params = json!({"width":w,"height":h,"depth":d});
                        best = Some(Candidate {
                            track: t,
                            kind: &row.builder,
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

pub(super) fn composite<'a>(
    t: &'a Track,
    floor: f64,
    scale: f64,
    features: &[&Track],
) -> Option<Candidate<'a>> {
    let mut best = None;
    let mut max = 0.;
    let assembly = t.spec.assembly.as_ref()?;
    let features: Vec<_> = features
        .iter()
        .filter(|s| s.label == assembly.feature)
        .collect();
    let feature = features.first()?.model;
    for angle in [0, 90, -90, 180] {
        let x = right(angle);
        let y = depth(angle);
        let dims = V::from(assembly.size);
        let size = x.abs() * dims.x + y.abs() * dims.y + V::z() * dims.z;
        let mut c = t.free.center / scale;
        c.z = floor + size.z * 0.5;
        refine_xy(&t.views, &mut c, size);
        let feature_size = x.abs() * feature.x + y.abs() * feature.y + V::z() * feature.z;
        let target = |c: V| {
            let [u, v, w] = assembly.offset;
            let part = c + x * u + y * v + V::z() * w;
            let support = features
                .iter()
                .map(|s| fit::quality(&s.views, part, feature_size))
                .fold(0., f64::max);
            (fit::quality(&t.views, c, size), support)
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
        let (score, support) = target(c);
        if joint(c) > max && support > 0.32 {
            max = joint(c);
            best = Some(Candidate {
                track: t,
                kind: &t.spec.builder,
                base: c - x * assembly.center[0] - y * assembly.center[1] - V::z() * size.z * 0.5,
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
// adjusted front before retaining it. A rigid unit never stretches.
pub(super) fn reconcile(units: &mut [Candidate]) {
    let ceiling = units.iter().map(|u| u.bounds().1.z).fold(2.6, f64::max);
    for unit in units
        .iter_mut()
        .filter(|u| u.track.spec.fit == Mode::Suspended)
    {
        let extra = ceiling - unit.base.z;
        let mut revised = unit.clone();
        revised.base.z = ceiling;
        revised.dims.z += extra;
        revised.params["drop"] = json!(revised.dims.z - unit.track.spec.cap);
        revised.score(revised.base - V::z() * revised.dims.z * 0.5, revised.dims);
        if revised.supported() {
            *unit = revised;
        }
    }
    // Resolve stacked spans first so adjacent doors meet their
    // true edges and do not inherit an apparent width from an oblique view.
    let mut fixed = vec![false; units.len()];
    for i in 0..units.len() {
        if let Some(a) = relations::stacked(&units[i], units) {
            units[i] = a;
            fixed[i] = true;
        }
    }
    for i in 0..units.len() {
        if fixed[i] {
            continue;
        }
        let a = &units[i];
        if a.row().is_none() {
            continue;
        }
        let x = right(a.angle);
        let y = depth(a.angle);
        let mid = a.base.dot(&x);
        let mut edges = [mid - a.dims.x / 2., mid + a.dims.x / 2.];
        let mut revised = a.clone();
        let mut nearest = [f64::INFINITY; 2];
        for (j, b) in units.iter().enumerate() {
            if i == j || a.angle != b.angle || !b.wall_aligned() {
                continue;
            }
            if (a.base.dot(&y) + a.dims.y - b.base.dot(&y) - b.dims.y).abs() > 0.18 {
                continue;
            }
            let delta = b.base.dot(&x) - mid;
            if a.row()
                .and_then(|r| r.stack.as_ref())
                .is_some_and(|s| s.supports.iter().any(|k| k == b.kind))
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
