//! Look for aligned upright edges below an inferred surface. The location
//! search uses fitting cameras only. Another camera must see the same line.
use super::*;
use crate::multi_view_objects as mv;

#[derive(Clone, Copy)]
struct Top {
    lo: V,
    hi: V,
}

impl Top {
    fn hides(self, eye: V, p: V) -> bool {
        if eye.z <= self.hi.z || p.z >= self.hi.z {
            return false;
        }
        let hit = eye + (p - eye) * ((self.hi.z - eye.z) / (p.z - eye.z));
        (0..2).all(|k| hit[k] >= self.lo[k] && hit[k] <= self.hi[k])
    }
}

struct Post {
    center: V,
    size: V,
    score: usize,
    color: [u8; 3],
    fit: [usize; 2],
    check: usize,
    checked: usize,
}

struct Measure {
    count: usize,
    color: [u8; 3],
}

fn stripe(view: &View, p: V, width: f64, request: &ReconstructionRequest, tops: &[Top]) -> Measure {
    let image = &request.frames[view.frame];
    let mut colors = vec![];
    for i in 0..16 {
        let q = V::new(p.x, p.y, p.z * (0.08 + 0.84 * f64::from(i) / 15.));
        let local = view.rotation * (q - view.eye);
        if local.z <= 0. {
            continue;
        }
        let scale = view.f / local.z;
        let x = local.x * scale + view.size[0] * 0.5;
        let y = local.y * scale + view.size[1] * 0.5;
        let side = width * scale * 0.09;
        if x < side
            || x + side >= view.size[0]
            || y < 0.
            || y >= view.size[1]
            || side < 2.
            || tops.iter().any(|t| t.hides(view.eye, q))
        {
            continue;
        }
        let pixel = |u: f64| {
            let index = (y as usize * image.width as usize + u as usize) * 4;
            [
                image.rgba[index],
                image.rgba[index + 1],
                image.rgba[index + 2],
            ]
        };
        let light = |rgb: [u8; 3]| rgb.into_iter().map(i32::from).sum::<i32>();
        let mid = pixel(x);
        let a = light(pixel(x - side)) - light(mid);
        let b = light(pixel(x + side)) - light(mid);
        if a.min(b) > 45 || a.max(b) < -45 {
            colors.push(mid);
        }
    }
    Measure {
        count: colors.len(),
        color: if colors.is_empty() {
            [0; 3]
        } else {
            backing::median(&colors)
        },
    }
}

fn peaks(
    p: V,
    width: f64,
    views: &[View],
    request: &ReconstructionRequest,
    tops: &[Top],
) -> Option<Post> {
    let mut best = vec![];
    for v in views {
        let s = stripe(v, p, width, request, tops);
        if s.count >= 9 {
            best.push((v, s));
        }
    }
    if best.len() < 2 {
        return None;
    }
    best.sort_by_key(|(_, m)| std::cmp::Reverse(m.count));
    let (a, b) = (&best[0], &best[1]);
    let center = V::new(p.x, p.y, p.z * 0.5);
    mv::camera_separation(center, [a.0.eye, b.0.eye]).ok()?;
    let score = a.1.count + b.1.count;
    if score < 22 {
        return None;
    }
    let color = [0, 1, 2].map(|i| a.1.color[i].midpoint(b.1.color[i]));
    Some(Post {
        center,
        size: V::new(width * 0.06, width * 0.06, p.z),
        color,
        score,
        fit: [a.0.frame, b.0.frame],
        check: 0,
        checked: 0,
    })
}

fn search(
    top: Top,
    views: &[View],
    checks: &[View],
    request: &ReconstructionRequest,
    tops: &[Top],
) -> Vec<Post> {
    let size = top.hi - top.lo;
    let width = size.x.min(size.y);
    let long = usize::from(size.y > size.x);
    let short = 1 - long;
    if top.lo.z < width * 0.3 || top.lo.z > width * 2. {
        return vec![];
    }
    // Scan the whole perimeter, including mid-edge supports. Nonmaximum
    // suppression prevents a single wide edge from making many uprights.
    let mut candidates = vec![];
    let n = (size[long] / width * 50.).ceil() as usize;
    for i in 0..n {
        for j in 0..48 {
            let mut p = top.lo;
            p[short] += width * (0.03 + 0.02 * f64::from(j));
            p[long] += width * (0.03 + 0.02 * i as f64);
            let d = (top.hi - p).inf(&(p - top.lo));
            if d[long] < width * 0.029 || d[long].min(d[short]) > width * 0.20 {
                continue;
            }
            if let Some(post) = peaks(p, width, views, request, tops) {
                candidates.push(post);
            }
        }
    }
    candidates.sort_by_key(|c| std::cmp::Reverse(c.score));
    let mut selected = Vec::<Post>::new();
    for mut c in candidates {
        if selected
            .iter()
            .any(|x| (x.center - c.center).norm() < width * 0.22)
        {
            continue;
        }
        let p = V::new(c.center.x, c.center.y, top.lo.z);
        let check = checks
            .iter()
            .map(|v| (v, stripe(v, p, width, request, tops)))
            .max_by_key(|(_, s)| s.count);
        let Some((v, result)) = check else {
            continue;
        };
        if result.count < 8
            || (0..3)
                .map(|k| u32::from(result.color[k].abs_diff(c.color[k])))
                .sum::<u32>()
                > 150
        {
            continue;
        }
        c.check = v.frame;
        c.checked = result.count;
        selected.push(c);
    }
    aligned_pairs(selected, size, long)
}

fn aligned_pairs(selected: Vec<Post>, size: V, long: usize) -> Vec<Post> {
    let short = 1 - long;
    let width = size[short];
    let aligned = |a: &Post, b: &Post| {
        let d = (a.center - b.center).abs();
        d[long] > 0.60 * size[long] && d[short] < width * 0.12
    };
    // Prefer a widely spaced pair with strong repeated edge support.
    // Nearby parallel edges compete for one position on the short axis.
    let mut pairs = vec![];
    for (i, a) in selected.iter().enumerate() {
        for (j, b) in selected[..i].iter().enumerate() {
            if aligned(a, b) {
                let length = (a.center[long] - b.center[long]).abs();
                let score = length * (a.score + b.score) as f64;
                pairs.push((i, j, score, (a.center[short] + b.center[short]) * 0.5));
            }
        }
    }
    pairs.sort_by(|a, b| b.2.total_cmp(&a.2));
    let mut positions = Vec::<f64>::new();
    let mut keep = vec![false; selected.len()];
    for (i, j, _, pos) in pairs {
        if !keep[i]
            && !keep[j]
            && positions
                .iter()
                .all(|other| (pos - other).abs() > width * 0.35)
        {
            positions.push(pos);
            keep[i] = true;
            keep[j] = true;
        }
    }
    selected
        .into_iter()
        .zip(keep)
        .filter_map(|(p, ok)| ok.then_some(p))
        .collect()
}

pub(super) struct Supports {
    pub meshes: Vec<Value>,
    pub bounds: Vec<[f64; 6]>,
    pub evidence: Vec<Value>,
    pub overlap: f64,
}

pub(super) fn infer(
    accepted: &[Candidate],
    surfaces: &BTreeMap<&str, hull::Surface>,
    views: &[View],
    request: &ReconstructionRequest,
    inventory: &SemanticInventoryArtifact,
) -> BTreeMap<String, Supports> {
    let mut out = BTreeMap::new();
    let panels = accepted
        .iter()
        .filter(|a| {
            surfaces
                .get(a.track.id)
                .and_then(|s| s.plane.as_ref())
                .is_some_and(|p| p.span.is_some())
        })
        .collect::<Vec<_>>();
    let tops = panels
        .iter()
        .map(|a| {
            let (lo, hi) = a.bounds();
            Top { lo, hi }
        })
        .collect::<Vec<_>>();
    for (a, top) in panels.iter().zip(&tops) {
        let held = &a.track.held;
        // Split by camera order so a uniformly subsampled input does
        // not assign all cameras to the same set. Reserve the object's
        // original held view for the final assembly silhouette.
        let mut training = vec![];
        let mut checks = vec![];
        for (index, v) in views.iter().enumerate() {
            if v.frame == held.frame {
                continue;
            }
            if index % 3 == 0 {
                checks.push(v.clone());
            } else {
                training.push(v.clone());
            }
        }
        let posts = search(*top, &training, &checks, request, &tops);
        let camera = held.camera();
        let Some(obs) = inventory
            .tracks
            .iter()
            .find(|t| t.id == a.track.id)
            .and_then(|t| {
                inventory
                    .observations
                    .iter()
                    .find(|o| o.frame_index == held.frame && t.observations.contains(&o.id))
            })
        else {
            continue;
        };
        let Some(mask) = mv::View::new(&camera, obs) else {
            continue;
        };
        let mut vertices = hull::Solid::box_vertices((top.lo + top.hi) * 0.5, a.dims);
        let faces = hull::Solid::triangles();
        let mut triangles = faces.clone();
        let mut meshes = vec![];
        let mut evidence = vec![];
        let mut bounds = vec![];
        for post in posts {
            let lo = post.center - post.size * 0.5;
            let hi = post.center + post.size * 0.5;
            let offset = vertices.len() as u32;
            vertices.extend(hull::Solid::box_vertices(post.center, post.size));
            triangles.extend(faces.iter().map(|f| f.map(|i| i + offset)));
            meshes.push(json!({"vertices":hull::Solid::box_vertices(post.center-a.base,post.size),"faces":faces,"colors":vec![post.color;8],"origin":crate::EvidenceOrigin::RevalidatedCompletion}));
            bounds.push([lo.x, lo.y, lo.z, hi.x, hi.y, hi.z]);
            evidence.push(
                json!({"fit_frames":post.fit,"check_frame":post.check,"matched":post.checked}),
            );
        }
        let overlap = mv::mask_iou(&mask, &vertices, &triangles);
        out.insert(
            a.track.id.to_string(),
            Supports {
                meshes,
                evidence,
                bounds,
                overlap,
            },
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn competing_edges_cannot_duplicate_supports_on_either_axis() {
        for long in [0, 1] {
            let mut size = V::new(1., 1., 0.03);
            size[long] = 3.;
            let mut posts = vec![];
            for x in [0.06, 0.32, 0.92] {
                for y in [0.1, 2.9] {
                    let mut center = V::zeros();
                    center[long] = y;
                    center[1 - long] = x;
                    posts.push(Post {
                        center,
                        size,
                        score: if x == 0.32 { 22 } else { 30 },
                        color: [0; 3],
                        fit: [1, 2],
                        check: 3,
                        checked: 12,
                    });
                }
            }
            let kept = aligned_pairs(posts, size, long);
            assert_eq!(kept.len(), 4);
            assert!(kept.iter().all(|p| p.score == 30));
        }
    }

    #[test]
    fn edges_require_parallax_and_an_independent_camera() {
        let p = V::new(0., 0., 1.);
        let views = (0..4)
            .map(|frame| View {
                eye: V::new((frame as f64 - 1.5) * 0.1, -2., 0.5),
                frame,
                rotation: M::new(1., 0., 0., 0., 0., -1., 0., 1., 0.),
                size: [100., 100.],
                f: 100.,
                bounds: [0.; 4],
            })
            .collect::<Vec<_>>();
        let mut request = ReconstructionRequest {
            frames: views
                .iter()
                .map(|v| {
                    let mut rgba = vec![200; 100 * 100 * 4];
                    let x = (50. - 50. * v.eye.x) as usize;
                    for y in 25..75 {
                        let start = 4 * (100 * y + x - 1);
                        rgba[start..start + 12].fill(40);
                    }
                    crate::FrameInput {
                        width: 100,
                        height: 100,
                        rgba,
                    }
                })
                .collect(),
            options: Default::default(),
        };
        let candidate = peaks(p, 1., &views[1..3], &request, &[]).unwrap();
        assert_eq!(candidate.fit, [1, 2]);
        assert_eq!(candidate.color, [40; 3]);
        assert_eq!(stripe(&views[0], p, 1., &request, &[]).count, 16);
        request.frames[1].rgba.fill(100);
        assert!(peaks(p, 1., &views[1..3], &request, &[]).is_none());
        let roof = Top {
            lo: V::new(-1., -1., 0.99),
            hi: V::new(1., 1., 1.),
        };
        assert!(roof.hides(V::new(0., -1., 2.), V::zeros()));
        assert!(!roof.hides(V::new(0., -3., 2.), V::zeros()));
    }
}
