//! Recover a broad horizontal surface when different cameras see disjoint
//! patches around clutter. Distinguish the raw mask from the inferred span.
use super::*;
use crate::object_identity::project;

#[derive(serde::Serialize)]
pub(in crate::room_layout) struct Span {
    #[serde(skip)]
    pub grade: Option<(usize, f64)>,
    pub raw_fit: f64,
    pub raw_check: f64,
    pub coverage: f64,
    pub check: f64,
}

pub(super) fn bounds(v: &View, mask: &SemanticMask, z: f64) -> Option<(V, V)> {
    let mut samples = [Vec::new(), Vec::new()];
    let step = (mask.width.max(mask.height) / 160).max(1) as usize;
    let mut start = 0;
    for (n, &count) in mask.counts.iter().enumerate() {
        let end = start + count;
        if n % 2 == 1 {
            for i in (start..end).step_by(step * step) {
                let w = u64::from(mask.width);
                let x = (i % w) as f64 + 0.5;
                let y = (i / w) as f64 + 0.5;
                let ray =
                    v.rotation.transpose() * V::new(x - v.size[0] * 0.5, y - v.size[1] * 0.5, v.f);
                if ray.z > -v.f * 0.10 {
                    continue;
                }
                let p = v.eye + ray * ((z - v.eye.z) / ray.z);
                for k in 0..2 {
                    samples[k].push(p[k]);
                }
            }
        }
        start = end;
    }
    if samples[0].len() < 64 {
        return None;
    }
    for s in &mut samples {
        s.sort_unstable_by(f64::total_cmp);
    }
    let n = samples[0].len();
    let at = |i| V::new(samples[0][i], samples[1][i], z);
    Some((at(n / 100), at(n - 1 - n / 100)))
}

// Scan-convert the outer convex envelope of the observed pixel centers.
// Outside it only clusters of nearer registered landmarks can explain a gap.
fn envelope(mask: &SemanticMask) -> Vec<bool> {
    let rows = outer_rows(mask);
    let mut result = vec![false; mask.width as usize * mask.height as usize];
    let chain = |sign: f64| {
        let mut line = Vec::<(usize, f64)>::new();
        for &(row, l, r) in &rows {
            let y = row as usize;
            let x = if sign > 0. {
                f64::from(l)
            } else {
                -f64::from(r - 1)
            };
            while line.len() >= 2 {
                let (a, b) = line[line.len() - 2];
                let (c, d) = line[line.len() - 1];
                if (d - b) * ((y - c) as f64) < (x - d) * (c - a) as f64 {
                    break;
                }
                line.pop();
            }
            line.push((y, x));
        }
        let mut edge = vec![0; mask.height as usize];
        for pair in line.windows(2) {
            let [(a, b), (c, d)] = [pair[0], pair[1]];
            for (j, p) in edge[a..=c].iter_mut().enumerate() {
                *p = (sign * (b + (d - b) * j as f64 / (c - a) as f64)).round() as usize;
            }
        }
        edge
    };
    if rows.len() > 1 {
        let left = chain(1.);
        let right = chain(-1.);
        for y in rows[0].0 as usize..=rows.last().unwrap().0 as usize {
            let offset = y * mask.width as usize;
            result[offset + left[y]..=offset + right[y]].fill(true);
        }
    }
    result
}

struct Estimate {
    solid: planar::Solid,
    face: Vec<[f64; 3]>,
    grade: Option<(usize, f64)>,
}

// The median slope of well separated pairs tolerates a minority of
// features on the objects resting on the surface. Bound the sample count.
fn grade(points: &[[f64; 3]], center: V, size: V) -> Option<(usize, f64)> {
    let long = usize::from(size.y > size.x);
    let width = size[1 - long];
    if size[long] < 1.8 * width {
        return None;
    }
    let close = points
        .iter()
        .filter(|p| {
            (p[2] - center.z).abs() <= width * 0.10
                && (0..2).all(|k| (p[k] - center[k]).abs() <= size[k] * 0.55)
        })
        .collect::<Vec<_>>();
    if close.len() < 30 {
        return None;
    }
    let sample = close
        .iter()
        .step_by(close.len().div_ceil(128))
        .collect::<Vec<_>>();
    let mut slopes = vec![];
    for (i, p) in sample.iter().enumerate() {
        for q in &sample[..i] {
            let d = p[long] - q[long];
            if d.abs() >= 0.30 * size[long] {
                slopes.push((p[2] - q[2]) / d);
            }
        }
    }
    if slopes.len() < 40 {
        return None;
    }
    slopes.sort_unstable_by(f64::total_cmp);
    Some((long, slopes[slopes.len() / 2]))
}

fn estimate(
    views: &[View],
    masks: &[mv::View<'_>],
    checked: &[(&SemanticObservation, &FrameCamera)],
    points: &[[f64; 3]],
    regions: &[crate::SurfaceEvidenceRegion],
) -> Option<Estimate> {
    if views.len() < 8 {
        return None;
    }
    let held = views.len() / 2;
    let fitting = || (0..views.len()).filter(|&i| i != held);
    let mut support = vec![];
    for region in regions
        .iter()
        .filter(|r| r.origin == crate::EvidenceOrigin::GeometricMultiView)
    {
        let start = region.points.start;
        for &p in points.get(start..start.checked_add(region.points.count)?)? {
            if fitting()
                .filter(|&i| {
                    let f = views[i].frame;
                    (region.reference_frame == Some(f) || region.source_frames.contains(&f))
                        && masks[i].contains(p)
                })
                .take(2)
                .count()
                == 2
            {
                support.push(p);
            }
        }
    }
    if support.len() < 20 {
        return None;
    }
    support.sort_unstable_by(|a, b| a[2].total_cmp(&b[2]));
    // A few foreground features leak into masks. Bias the initial height
    // below the median, then require a distributed cluster on that plane.
    let z = support[support.len() * 3 / 10][2];
    let samples = fitting()
        .filter_map(|i| bounds(&views[i], checked[i].0.mask.as_ref()?, z))
        .collect::<Vec<_>>();
    if samples.len() * 5 < (views.len() - 1) * 4 {
        return None;
    }
    // A close camera can crop a long panel at both ends. The narrow
    // dimension is usually visible together, so prefer repeated edges.
    let extent = |k: usize, divisor: usize| {
        let n = samples.len() / divisor;
        let mut lows = samples.iter().map(|(l, _)| l[k]).collect::<Vec<_>>();
        let mut highs = samples.iter().map(|(_, h)| h[k]).collect::<Vec<_>>();
        lows.sort_unstable_by(f64::total_cmp);
        highs.sort_unstable_by(f64::total_cmp);
        (lows[n], highs[highs.len() - 1 - n])
    };
    let mut limits = [extent(0, 10), extent(1, 10)];
    for k in 0..2 {
        if limits[k].1 - limits[k].0 < (limits[1 - k].1 - limits[1 - k].0) * 0.6 {
            limits[k] = extent(k, 4);
        }
    }
    let lo = V::new(limits[0].0, limits[1].0, z);
    let hi = V::new(limits[0].1, limits[1].1, z);
    let width = (hi.x - lo.x).min(hi.y - lo.y);
    if width <= 1e-8 || (hi - lo).max() > width * 6. || views.iter().any(|v| v.eye.z <= z) {
        return None;
    }
    let thickness = width * 0.025;
    let mut size = hi - lo;
    size.z = thickness;
    let center = (hi + lo) * 0.5 - V::z() * thickness * 0.5;
    let grade = grade(&support, center, size);
    let count = support.len();
    support.retain(|p| {
        (p[2] - z).abs() < width * 0.03 && (0..2).all(|k| p[k] >= lo[k] && p[k] <= hi[k])
    });
    if support.len() < 12 || support.len() * 3 < count {
        return None;
    }
    for k in 0..2 {
        let min = support.iter().map(|p| p[k]).reduce(f64::min)?;
        let max = support.iter().map(|p| p[k]).reduce(f64::max)?;
        if max - min < size[k] * 0.35 {
            return None;
        }
    }
    mv::camera_separation(center, fitting().map(|i| views[i].eye)).ok()?;
    let solid = planar::Solid {
        size,
        center,
        axis: 2,
        front_sign: 1.,
        support: support.len(),
        back_support: 0,
        contour: false,
    };
    let face = support
        .iter()
        .copied()
        .filter(|p| (p[2] - z).abs() < thickness * 0.25)
        .collect::<Vec<_>>();

    Some(Estimate { solid, face, grade })
}

pub(super) struct Visibility<'a> {
    pub view: &'a View,
    pub mask: &'a mv::View<'a>,
    pub camera: &'a FrameCamera,
    pub points: &'a [[f64; 3]],
    pub regions: &'a [crate::SurfaceEvidenceRegion],
}

impl Visibility<'_> {
    pub fn score(
        &self,
        mask: &SemanticMask,
        depths: Vec<f64>,
        use_envelope: bool,
        hidden: &mut BTreeMap<usize, Vec<bool>>,
    ) -> Option<[f64; 3]> {
        let mut blocked = if use_envelope {
            envelope(mask)
        } else {
            vec![false; depths.len()]
        };

        let mut start = 0;
        let mut intersection = 0;
        let mut area = 0;
        for (n, &c) in mask.counts.iter().enumerate() {
            let end = start + c as usize;
            if n % 2 == 1 {
                area += end - start;
                blocked[start..end].fill(false);
                intersection += depths[start..end].iter().filter(|d| d.is_finite()).count();
            }
            start = end;
        }
        let mut near = 0;
        let mut total = 0;
        let mut closer = 0;
        // Only real feature observations in this view can establish an
        // occlusion. Other nearer projections can locate its margins.
        let mut patches = vec![];
        for region in self
            .regions
            .iter()
            .filter(|r| r.origin == crate::EvidenceOrigin::GeometricMultiView)
        {
            let start = region.points.start;
            for &p in self
                .points
                .get(start..start.checked_add(region.points.count)?)?
            {
                let Some(([x, y], depth)) = project(self.camera, p) else {
                    continue;
                };
                if x < 0. || y < 0. || x >= self.view.size[0] || y >= self.view.size[1] {
                    continue;
                }
                let j = y as usize * mask.width as usize + x as usize;
                if depths[j].is_finite() && depth < depths[j] * 0.96 && !self.mask.contains(p) {
                    patches.push((x as usize, y as usize));
                }
                if (blocked[j] || (!use_envelope && !self.mask.contains(p)))
                    && depths[j].is_finite()
                    && (region.reference_frame == Some(self.view.frame)
                        || region.source_frames.contains(&self.view.frame))
                {
                    total += 1;
                    near += usize::from(depth < depths[j] * 1.03);
                    closer += usize::from(depth < depths[j]);
                }
            }
        }
        let projected = depths.iter().filter(|d| d.is_finite()).count();
        let excluded = if closer >= 3 && near * 3 >= total * 2 {
            let w = mask.width as usize;
            let h = mask.height as usize;
            let radius = w.min(h) / 14;
            let mut covered = vec![0u8; blocked.len()];
            for (x, y) in patches {
                for row in y.saturating_sub(radius)..(y + radius + 1).min(h) {
                    for p in &mut covered
                        [row * w + x.saturating_sub(radius)..row * w + (x + radius + 1).min(w)]
                    {
                        *p = p.saturating_add(1);
                    }
                }
            }
            for (b, c) in blocked.iter_mut().zip(covered) {
                *b |= c >= 3;
            }
            let mut offset = 0;
            for (n, &c) in mask.counts.iter().enumerate() {
                if n % 2 == 1 {
                    blocked[offset..offset + c as usize].fill(false);
                }
                offset += c as usize;
            }
            let n = blocked
                .iter()
                .zip(&depths)
                .filter(|(b, d)| **b && d.is_finite())
                .count();
            hidden.insert(self.view.frame, blocked);
            n
        } else {
            0
        };
        let union = area + projected - intersection;
        if area == 0 || union <= excluded {
            return None;
        }
        Some([
            intersection as f64 / union as f64,
            intersection as f64 / (union - excluded) as f64,
            intersection as f64 / area as f64,
        ])
    }
}

pub(super) fn fit(
    views: &[View],
    masks: &[mv::View<'_>],
    checked: &[(&SemanticObservation, &FrameCamera)],
    points: &[[f64; 3]],
    regions: &[crate::SurfaceEvidenceRegion],
) -> Option<planar::Candidate> {
    let Estimate { solid, face, grade } = estimate(views, masks, checked, points, regions)?;
    let held = views.len() / 2;
    let fitting = || (0..views.len()).filter(|&i| i != held);
    let vertices = solid.corners();
    let triangles = planar::Solid::triangles();
    let mut hidden = BTreeMap::new();
    let mut scores = vec![];
    for (i, &(obs, cam)) in checked.iter().enumerate() {
        let visibility = Visibility {
            view: &views[i],
            mask: &masks[i],
            camera: cam,
            points,
            regions,
        };
        let depths = masks[i].surface_depth(&vertices, &triangles);
        scores.push(visibility.score(obs.mask.as_ref()?, depths, true, &mut hidden)?);
    }
    let mean = |k: usize| fitting().map(|i| scores[i][k]).sum::<f64>() / (views.len() - 1) as f64;
    let validation = solid.validate(masks, checked, points, &face, &hidden);

    if face.len() < 6
        || validation.verdict != PlacementVerdict::Accepted
        || mean(0) < 0.40
        || mean(1) < 0.70
        || mean(2) < 0.85
        || scores[held][0] < 0.38
        || scores[held][1] < 0.55
        || scores[held][2] < 0.80
    {
        return None;
    }
    Some(planar::Candidate {
        mesh: mv::HullMesh {
            vertices,
            triangles,
            validation,
        },
        score: mean(1),
        check: scores[held][1],
        plane: Plane {
            axis: 2,
            front_sign: 1.,
            landmarks: solid.support,
            back_landmarks: 0,
            contour: false,
            floor_contact: false,
            surface_detail: false,
            occluded_frames: hidden.into_keys().collect(),
            panel: None,
            span: Some(Span {
                grade,
                raw_fit: mean(0),
                raw_check: scores[held][0],
                coverage: scores[held][2],
                check: scores[held][1],
            }),
        },
    })
}
