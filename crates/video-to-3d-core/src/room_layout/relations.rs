//! Constraints shared by wall-aligned assemblies. The catalog defines which
//! pieces can stack, meet at a seam, or occupy an evidenced end gap.
use super::{
    catalog::{depth, right, Candidate},
    *,
};

fn encloses(inset: &profile::Inset, outer: [f64; 4], inner: [f64; 4]) -> bool {
    let [l, t, r, b] = outer;
    let [x, y, u, v] = inner;
    let width = u - x;
    let height = v - y;
    width < height * inset.max_aspect
        && r - l < width * inset.max_width_ratio
        && b - t > height * inset.height_ratio[0]
        && b - t < height * inset.height_ratio[1]
        && (r.min(u) - l.max(x)).max(0.) * (b.min(v) - t.max(y)).max(0.) > 0.9 * width * height
}

fn surround<'a>(
    pane: &Track,
    inset: &profile::Inset,
    label: &str,
    inventory: &'a SemanticInventoryArtifact,
) -> Option<&'a str> {
    let frames: BTreeMap<_, _> = pane.views.iter().map(|v| (v.frame, v.bounds)).collect();
    let nested: std::collections::BTreeSet<_> = inventory
        .observations
        .iter()
        .filter(|o| {
            o.label == label
                && o.mask_confidence.is_some_and(|s| s >= 0.5)
                && frames.get(&o.frame_index).is_some_and(|inner| {
                    o.mask
                        .as_ref()
                        .and_then(|m| m.foreground_bounds())
                        .is_some_and(|outer| encloses(inset, outer, *inner))
                })
        })
        .map(|o| &o.id)
        .collect();
    inventory
        .tracks
        .iter()
        .find(|t| {
            t.label == label
                && t.observations
                    .iter()
                    .filter(|id| nested.contains(*id))
                    .count()
                    >= 2
        })
        .map(|t| t.id.as_str())
}

fn infill<'a>(
    rule: &'a profile::Infill,
    t: &'a Track,
    support: &Candidate,
    neighbor: &Candidate,
) -> Option<Candidate<'a>> {
    let angle = support.angle;
    let x = right(angle);
    let y = depth(angle);
    let back = |a: &Candidate| a.base.dot(&y) + a.dims.y;
    if neighbor.angle != angle
        || (back(support) - back(neighbor)).abs() > 0.04
        || neighbor.base.z > rule.max_elevation
    {
        return None;
    }
    let side = (support.base - neighbor.base).dot(&x).signum();
    let outside = support.base.dot(&x) + side * support.dims.x * 0.5;
    let inside = neighbor.base.dot(&x) + side * (neighbor.dims.x * 0.5 + 0.004);
    let width = (outside - inside) * side;
    if !(rule.width[0]..=rule.width[1]).contains(&width) || width > support.dims.x {
        return None;
    }
    let bottom = support.base.z + support.dims.z + rule.clearance;
    let height = neighbor.base.z + neighbor.dims.z + rule.rise - bottom;
    let depth = neighbor.dims.y + rule.projection;
    if !(rule.height[0]..=rule.height[1]).contains(&height)
        || depth <= 0.
        || depth >= support.dims.y
    {
        return None;
    }
    let base = x * ((outside + inside) * 0.5) + y * (back(support) - depth) + V::z() * bottom;
    let dims = V::new(width, depth, height);
    // A track may describe just a visible inset within the full assembly.
    let (center, size) = if let Some(inset) = rule.inset.as_ref().filter(|i| i.label == t.label) {
        (
            base + V::z() * (height * 0.5 + inset.lift),
            x.abs() * (width - inset.trim[0])
                + y.abs() * inset.depth
                + V::z() * (height - inset.trim[1]),
        )
    } else {
        (
            base + y * (depth * 0.5) + V::z() * (height * 0.5),
            x.abs() * width + y.abs() * depth + V::z() * height,
        )
    };
    Some(Candidate {
        track: t,
        kind: &rule.builder,
        base,
        angle,
        dims,
        params: json!({"width":width,"height":height,"depth":depth,"side":if side<0. {"left"}else{"right"}}),
        score: fit::quality(&t.views, center, size),
        held: t.held.iou(center, size),
    })
}

// From a grazing angle the side of a deep object occupies most of the
// mask. Compare complete boxes here, including the sides of the old fit.
pub(super) fn stacked<'a>(unit: &Candidate<'a>, units: &[Candidate]) -> Option<Candidate<'a>> {
    let stack = unit.row()?.stack.as_ref()?;
    let x = right(unit.angle);
    let y = depth(unit.angle);
    let (lo, hi) = unit.bounds();
    let mut best = None;
    let mut score = fit::quality(&unit.track.views, (lo + hi) * 0.5, hi - lo);
    for b in units
        .iter()
        .filter(|b| b.angle == unit.angle && stack.supports.iter().any(|k| k == b.kind))
    {
        let bottom = b.base.z + b.dims.z + 0.01;
        let delta = unit.base - b.base;
        if delta.dot(&x).abs() > b.dims.x * 0.4
            || (unit.base.z - bottom).abs() > 0.1
            || (delta.dot(&y) + unit.dims.y - b.dims.y).abs() > 0.18
        {
            continue;
        }
        let width = b.dims.x;
        for &depth in &stack.depths {
            if depth > b.dims.y + 0.08 {
                continue;
            }
            for &height in &stack.heights {
                let mut a = unit.clone();
                a.base = b.base + y * (b.dims.y - depth);
                a.base.z = bottom;
                a.dims = V::new(width, depth, height);
                let (p, q) = a.bounds();
                a.score((p + q) * 0.5, q - p);
                if a.score > score
                    && !units
                        .iter()
                        .any(|other| other.track.id != unit.track.id && a.overlaps(other))
                {
                    score = a.score;
                    a.params = json!({"width":width,"height":height,"depth":depth});
                    best = Some(a);
                }
            }
        }
    }
    best.filter(Candidate::supported)
}

// A clipped end can bias the initial grid search. Refine one end at a time
// without moving a shared seam or stretching a rigid neighbor.
fn refine_ends(units: &mut [Candidate]) {
    for i in 0..units.len() {
        let a = &units[i];
        if !a.row().is_some_and(|r| r.extend) {
            continue;
        }
        let x = right(a.angle);
        let y = depth(a.angle);
        let mut best = a.clone();
        for sign in [-1., 1.] {
            let end = a.base.dot(&x) + sign * a.dims.x * 0.5;
            if units.iter().any(|b| {
                b.angle == a.angle
                    && b.wall_aligned()
                    && (b.base.z - a.base.z).abs() < 0.1
                    && ((b.base.dot(&x) - end) * sign - b.dims.x * 0.5).abs() < 0.02
            }) {
                continue;
            }
            for step in 1..=7 {
                let extra = f64::from(step) * 0.02;
                let width = a.dims.x + extra;
                let base = a.base + x * (sign * extra * 0.5);
                let center = base + V::z() * (a.dims.z * 0.5);
                let size = x.abs() * width + y.abs() * 0.05 + V::z() * a.dims.z;
                let score = fit::quality(&a.track.views, center, size);
                if score > best.score {
                    let mut candidate = a.clone();
                    candidate.base = base;
                    candidate.dims.x = width;
                    candidate.params["width"] = json!(width);
                    candidate.score(center, size);
                    if !units
                        .iter()
                        .enumerate()
                        .any(|(j, b)| j != i && candidate.overlaps(b))
                    {
                        best = candidate;
                    }
                }
            }
        }
        if best.supported() {
            units[i] = best;
        }
    }
}

pub(super) fn finishes(a: &Candidate, units: &[Candidate]) -> Value {
    let mut params = a.params.clone();
    if let Some(join) = a.row().and_then(|r| r.join.as_deref()) {
        let x = right(a.angle);
        let y = depth(a.angle);
        for b in units
            .iter()
            .filter(|b| b.kind == join && b.angle == a.angle)
        {
            let delta = (b.base - a.base).dot(&x);
            if (delta.abs() - (a.dims.x + b.dims.x) * 0.5).abs() < 0.02
                && (b.base - a.base).dot(&y).abs() < 0.1
            {
                params["extension"] = json!(delta - delta.signum() * a.dims.x * 0.5);
            }
        }
    }
    params
}

pub(super) fn recover<'a>(
    tracks: &'a [Track],
    units: &mut Vec<Candidate<'a>>,
    windows: &mut Vec<Candidate<'a>>,
    inventory: &SemanticInventoryArtifact,
    rules: &'a [profile::Infill],
) -> BTreeMap<&'a str, Value> {
    refine_ends(units);
    let mut supports = BTreeMap::new();
    let mut proposals = Vec::new();
    for rule in rules {
        for t in tracks {
            if units.iter().any(|a| a.track.id == t.id) {
                continue;
            }
            let enclosing = if t.label == rule.label {
                None
            } else if let Some(inset) = rule.inset.as_ref().filter(|i| i.label == t.label) {
                let Some(id) = surround(t, inset, &rule.label, inventory) else {
                    continue;
                };
                Some(id)
            } else {
                continue;
            };
            for (i, base) in units
                .iter()
                .enumerate()
                .filter(|(_, a)| a.kind == rule.support)
            {
                for neighbor in units.iter().filter(|a| a.kind == rule.neighbor) {
                    if let Some(a) = infill(rule, t, base, neighbor) {
                        if a.score >= 0.62 && a.supported() {
                            proposals.push((a, enclosing, i, neighbor.track.id));
                        }
                    }
                }
            }
        }
    }
    proposals.sort_by(|a, b| b.0.quality().total_cmp(&a.0.quality()));
    for (a, enclosing, i, neighbor) in proposals {
        if units
            .iter()
            .any(|b| b.track.id == a.track.id || a.overlaps(b))
        {
            continue;
        }
        windows.retain(|b| b.track.id != a.track.id);
        let base = &mut units[i];
        base.params["end"] = a.params["side"].clone();
        supports.insert(
            a.track.id,
            json!({"base":base.track.id,"neighbor":neighbor,"surround":enclosing}),
        );
        units.push(a);
    }
    supports
}
