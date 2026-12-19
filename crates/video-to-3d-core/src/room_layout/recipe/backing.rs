//! Complete the space behind thin fronts only when other fitted objects and
//! registered images support it. Keep the original mask mesh and score intact.
use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct Block {
    lo: V,
    hi: V,
}

impl Block {
    fn from_object(a: &Candidate) -> Self {
        let (lo, hi) = a.bounds();
        Self { lo, hi }
    }

    // First intersection on the segment from a camera to a surface sample.
    fn entry(self, eye: V, p: V) -> Option<f64> {
        let mut start = 0_f64;
        let mut end = 1_f64;
        for k in 0..3 {
            let d = p[k] - eye[k];
            if d.abs() < 1e-10 {
                if eye[k] < self.lo[k] || eye[k] > self.hi[k] {
                    return None;
                }
                continue;
            }
            let a = (self.lo[k] - eye[k]) / d;
            let b = (self.hi[k] - eye[k]) / d;
            start = start.max(a.min(b));
            end = end.min(a.max(b));
            if start >= end {
                return None;
            }
        }
        Some(start)
    }

    fn center(self) -> V {
        (self.lo + self.hi) * 0.5
    }
    fn size(self) -> V {
        self.hi - self.lo
    }

    fn trim(&mut self, other: Self, axis: usize) -> bool {
        let overlap = self.hi.inf(&other.hi) - self.lo.sup(&other.lo);
        if overlap.min() <= 1e-8 {
            return true;
        }
        let across = 1 - axis;
        // A fitting error at a shared edge may be trimmed away. Never
        // consume an existing object or split a proposed support in two.
        if overlap[across] > 0.15 * self.size()[across] {
            return false;
        }
        if other.lo[across] <= self.lo[across] {
            self.lo[across] = other.hi[across];
        } else if other.hi[across] >= self.hi[across] {
            self.hi[across] = other.lo[across];
        } else {
            return false;
        }
        true
    }
}

fn propose(front: Block, axis: usize, sign: f64, wall: f64, barriers: &[Block]) -> Option<Block> {
    let size = front.size();
    let span = size[1 - axis].max(size.z);
    let rear = front.center()[axis] - sign * size[axis] * 0.5;
    let gap = (rear - wall) * sign;
    if gap < span * 0.05 || gap > span * 0.95 || size[axis] > span * 0.48 {
        return None;
    }
    let mut support = front;
    support.lo[axis] = wall.min(rear);
    support.hi[axis] = wall.max(rear);
    if front.lo.z > 0. && front.lo.z < size.z * 0.18 {
        support.lo.z = 0.;
    }
    for &other in barriers {
        if !support.trim(other, axis) {
            return None;
        }
    }
    (support.size()[1 - axis] >= size[1 - axis] * 0.8).then_some(support)
}

pub(super) fn color(
    v: &View,
    p: V,
    normal: V,
    blocks: &[Block],
    request: &ReconstructionRequest,
) -> Option<[u8; 3]> {
    let ray = p - v.eye;
    if normal.dot(&ray) >= -0.10 * ray.norm() {
        return None;
    }
    let q = v.rotation * ray;
    if q.z <= 0. {
        return None;
    }
    let [x, y] = [0, 1].map(|i| v.size[i] * 0.5 + q[i] * v.f / q.z);
    let frame = &request.frames[v.frame];
    if x < 0. || y < 0. || x >= frame.width as f64 || y >= frame.height as f64 {
        return None;
    }
    if blocks
        .iter()
        .any(|b| b.entry(v.eye, p).is_some_and(|t| t < 0.999))
    {
        return None;
    }
    let pos = (y as usize * frame.width as usize + x as usize) * 4;
    frame.rgba.get(pos..pos + 3)?.try_into().ok()
}

pub(super) fn median(samples: &[[u8; 3]]) -> [u8; 3] {
    [0, 1, 2].map(|k| {
        let mut values: Vec<_> = samples.iter().map(|rgb| rgb[k]).collect();
        *values.select_nth_unstable(samples.len() / 2).1
    })
}

struct Check {
    atlas: Value,
    pixels: usize,
    matching: usize,
}

fn check(
    block: Block,
    barriers: &[Block],
    fitting: &[View],
    held: &View,
    request: &ReconstructionRequest,
) -> Option<Check> {
    const N: usize = 32;
    const TILE: usize = N + 2;
    let vertices = hull::Solid::box_vertices(block.center(), block.size());
    let mut tiles = vec![[0u8; 4]; 6 * TILE * TILE];
    let mut uv = Vec::new();
    let mut colors = vec![];
    let mut pixels = 0;
    let mut matching = 0;
    for (tile, [a, b, _, d]) in hull::Solid::sides().enumerate() {
        let a = V::from(vertices[a as usize]);
        let u = V::from(vertices[b as usize]) - a;
        let v = V::from(vertices[d as usize]) - a;
        let normal = u.cross(&v).normalize();
        uv.extend(hull::tile_uv(tile, TILE, 1));
        let offset = |x: usize, y: usize| (tile / 3 * TILE + y) * 3 * TILE + tile % 3 * TILE + x;
        let start = colors.len();
        for x in 0..N {
            for y in 0..N {
                let p = a + u * ((x as f64 + 0.5) / N as f64) + v * ((y as f64 + 0.5) / N as f64);
                let mut eyes = vec![];
                let mut samples = vec![];
                for view in fitting {
                    if let Some(rgb) = color(view, p, normal, barriers, request) {
                        eyes.push(view.eye);
                        samples.push(rgb);
                    }
                }
                if crate::multi_view_objects::camera_separation(p, eyes).is_err() {
                    continue;
                }
                let rgb = median(&samples);
                colors.push(rgb);
                tiles[offset(x + 1, y + 1)] = [rgb[0], rgb[1], rgb[2], 255];
                if let Some(check) = color(held, p, normal, barriers, request) {
                    pixels += 1;
                    let error = (0..3)
                        .map(|k| u32::from(rgb[k].abs_diff(check[k])))
                        .sum::<u32>();
                    matching += usize::from(error <= 3 * 35);
                }
            }
        }
        if colors.len() > start {
            let face = median(&colors[start..]);
            for y in 0..TILE {
                for x in 0..TILE {
                    let i = offset(x, y);
                    let source = tiles[offset(x.clamp(1, N), y.clamp(1, N))];
                    tiles[i] = if source[3] == 0 {
                        [face[0], face[1], face[2], 255]
                    } else {
                        source
                    };
                }
            }
        }
    }
    if colors.is_empty() {
        return None;
    }
    let fill = median(&colors);
    for p in &mut tiles {
        if p[3] == 0 {
            *p = [fill[0], fill[1], fill[2], 255];
        }
    }
    let png = crate::textured_glb::encode_png_rgb(
        (TILE * 3) as u32,
        (TILE * 2) as u32,
        tiles.as_flattened(),
    )
    .ok()?;
    Some(Check {
        atlas: json!({"uv":uv,"png":png}),
        pixels,
        matching,
    })
}

pub(super) struct Evidence<'a> {
    pub landmarks: &'a [[f64; 3]],
    pub regions: &'a [crate::SurfaceEvidenceRegion],
    pub scale: f64,
    pub floor: f64,
    pub request: &'a ReconstructionRequest,
}

impl Evidence<'_> {
    // Reject a support that would hide a cluster of features actually seen
    // by this camera. A reprojection of a point from another view is insufficient.
    fn cuts_sightlines(&self, block: Block, barriers: &[Block], view: &View) -> bool {
        let mut conflicts = 0;
        for r in self.regions.iter().filter(|r| {
            r.origin == crate::EvidenceOrigin::GeometricMultiView
                && (r.reference_frame == Some(view.frame) || r.source_frames.contains(&view.frame))
        }) {
            let start = r.points.start;
            for &p in self
                .landmarks
                .get(start..start.saturating_add(r.points.count))
                .unwrap_or_default()
            {
                let p = V::from(p) / self.scale - V::z() * self.floor;
                if let Some(t) = block.entry(view.eye, p) {
                    if t < 0.93
                        && !barriers
                            .iter()
                            .any(|b| b.entry(view.eye, p).is_some_and(|s| s < t))
                    {
                        conflicts += 1;
                        if conflicts >= 3 {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
}

// Score both pieces together. A side that matches the photographed color
// can extend well outside a detector's mask of the front.
fn combined_iou(
    front: Block,
    body: Block,
    held: &View,
    observation: &crate::semantic_inventory::SemanticObservation,
) -> Option<f64> {
    let camera = held.camera();
    let mask = crate::multi_view_objects::View::new(&camera, observation)?;
    let mut vertices = hull::Solid::box_vertices(front.center(), front.size());
    let mut faces = hull::Solid::triangles();
    let offset = vertices.len() as u32;
    vertices.extend(hull::Solid::box_vertices(body.center(), body.size()));
    faces.extend(
        hull::Solid::triangles()
            .into_iter()
            .map(|t| t.map(|i| i + offset)),
    );
    Some(crate::multi_view_objects::mask_iou(
        &mask, &vertices, &faces,
    ))
}

pub(super) struct Addition {
    pub mesh: Value,
    pub extent: [f64; 6],
    pub overlap: f64,
}

#[derive(Default)]
pub(super) struct Completion {
    pub additions: BTreeMap<String, Addition>,
    pub diagnostics: BTreeMap<String, Value>,
    pub barriers: Vec<Block>,
}

pub(super) fn infer(
    accepted: &[Candidate],
    surfaces: &BTreeMap<&str, hull::Surface>,
    evidence: &Evidence,
    inventory: &SemanticInventoryArtifact,
) -> Completion {
    let mut out = Completion::default();
    let mut barriers = accepted
        .iter()
        .filter(|a| surfaces[a.track.id].plane.is_some())
        .map(Block::from_object)
        .collect::<Vec<_>>();
    for a in accepted {
        let Some(plane) = &surfaces[a.track.id].plane else {
            continue;
        };
        let axis = plane.axis;
        if axis == 2 || plane.back_landmarks > 0 || surfaces[a.track.id].is_prism() {
            continue;
        }
        let sign = plane.front_sign;
        let front = Block::from_object(a);
        let mut backs = vec![];
        for b in accepted {
            let Some(other) = &surfaces[b.track.id].plane else {
                continue;
            };
            if other.axis != axis || other.front_sign != sign || b.track.id == a.track.id {
                continue;
            }
            let bounds = Block::from_object(b);
            let back = bounds.center()[axis] - sign * b.dims[axis] * 0.5;
            backs.push((back, other.back_landmarks));
        }
        let Some(wall) = backs
            .iter()
            .filter(|(_, count)| *count > 0)
            .map(|(pos, _)| *pos)
            .min_by(|x, y| (x * sign).total_cmp(&(y * sign)))
        else {
            continue;
        };
        let neighbors = backs
            .iter()
            .filter(|(pos, _)| (pos - wall).abs() < a.dims.max() * 0.05)
            .count();
        if neighbors < 2 {
            continue;
        }
        let Some(block) = propose(front, axis, sign, wall, &barriers) else {
            continue;
        };
        let id = a.track.id.to_string();
        if a.track
            .views
            .iter()
            .chain([&a.track.held])
            .any(|v| evidence.cuts_sightlines(block, &barriers, v))
        {
            out.diagnostics.insert(
                id,
                json!({"reason":"Backing would hide registered features"}),
            );
            continue;
        }
        let Some(check) = check(
            block,
            &barriers,
            &a.track.views,
            &a.track.held,
            evidence.request,
        ) else {
            out.diagnostics
                .insert(id, json!({"reason":"Backing lacks shared views"}));
            continue;
        };
        let matching = check.matching;
        let checked = check.pixels;
        if checked < 48 || matching * 3 < checked * 2 {
            out.diagnostics.insert(id,json!({"reason":"Backing lacks color agreement","checked":checked,"matching":matching}));
            continue;
        }
        let held = &a.track.held;
        let observation = inventory
            .tracks
            .iter()
            .find(|t| t.id == a.track.id)
            .and_then(|t| {
                inventory
                    .observations
                    .iter()
                    .find(|o| o.frame_index == held.frame && t.observations.contains(&o.id))
            });
        let Some(overlap) = observation.and_then(|obs| combined_iou(front, block, held, obs))
        else {
            continue;
        };
        let center = block.center() - a.base;
        let extent = [
            block.lo.x, block.lo.y, block.lo.z, block.hi.x, block.hi.y, block.hi.z,
        ];
        out.diagnostics.insert(
            id.clone(),
            json!({"front_iou":a.held,"neighbors":neighbors,"checked":checked,"matching":matching,
            "floor_contact":block.lo.z.abs()<1e-8}),
        );
        out.additions.insert(
            id,
            Addition {
                mesh: json!({
                    "vertices":hull::Solid::box_vertices(center,block.size()),"faces":hull::Solid::triangles(),"atlas":check.atlas,
                    "checked":checked,"matching":matching,
                    "origin":crate::EvidenceOrigin::RevalidatedCompletion,
                }),
                extent, overlap,
            },
        );
        barriers.push(block);
    }
    out.barriers = barriers;
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EvidenceOrigin, EvidenceRange, FrameInput, SurfaceEvidenceRegion};

    #[test]
    fn back_meets_support_plane_and_floor_without_crossing_neighbors() {
        for scale in [0.2, 3.] {
            let front = Block {
                lo: V::new(0., 2., 0.1) * scale,
                hi: V::new(1., 2.1, 1.) * scale,
            };
            let other = Block {
                lo: V::new(-1., 2., 0.) * scale,
                hi: V::new(0.08, 2.7, 1.) * scale,
            };
            let body = propose(front, 1, -1., 2.6 * scale, &[front, other]).unwrap();
            assert!((body.lo / scale - V::new(0.08, 2.1, 0.)).norm() < 1e-8);
            assert!((body.hi / scale - V::new(1., 2.6, 1.)).norm() < 1e-8);
            assert!(propose(front, 1, 1., 2.6 * scale, &[]).is_none());
            assert!(propose(front, 1, -1., 2.6 * scale, &[body]).is_none());
        }
    }

    fn view(frame: usize, x: f64) -> View {
        View {
            frame,
            eye: V::new(x, 0., 0.),
            rotation: M::identity(),
            f: 70.,
            size: [64., 64.],
            bounds: [0., 0., 64., 64.],
        }
    }

    fn images(held: u8) -> ReconstructionRequest {
        ReconstructionRequest {
            frames: [55, 55, held]
                .map(|b| FrameInput {
                    width: 64,
                    height: 64,
                    rgba: vec![b; 4 * 64 * 64],
                })
                .into(),
            options: Default::default(),
        }
    }

    #[test]
    fn check_camera_can_reject_but_never_paint_a_backing() {
        let block = Block {
            lo: V::new(-0.5, -0.5, 3.),
            hi: V::new(0.5, 0.5, 3.8),
        };
        let fit = [view(0, -0.4), view(1, 0.4)];
        let held = view(2, 0.);
        let ok = check(block, &[], &fit, &held, &images(55)).unwrap();
        let bad = check(block, &[], &fit, &held, &images(245)).unwrap();
        assert_eq!(ok.atlas, bad.atlas);
        assert!(ok.matching >= 48 && bad.matching == 0);
        assert!(check(block, &[], &fit[..1], &held, &images(55)).is_none());
        let near = Block {
            lo: V::new(-1., -1., 1.),
            hi: V::new(1., 1., 2.),
        };
        assert!(check(block, &[near], &fit, &held, &images(55)).is_none());
    }

    #[test]
    fn held_overlap_counts_the_whole_object_once() {
        let v = view(0, 0.);
        let front = Block {
            lo: V::new(-1., -1., 7.),
            hi: V::new(1., 1., 7.1),
        };
        let mut counts = vec![22 * 64 + 22, 20];
        for _ in 1..20 {
            counts.extend([44, 20]);
        }
        counts.push(64 * 64 - counts.iter().sum::<u64>());
        let obs = crate::semantic_inventory::SemanticObservation {
            id: "panel".into(),
            frame_index: 0,
            label: "unknown".into(),
            bbox: [22., 22., 42., 42.],
            detection_confidence: 1.,
            mask_confidence: Some(1.),
            mask: Some(SemanticMask {
                encoding: crate::semantic_inventory::MaskEncoding::RleRowMajor,
                width: 64,
                height: 64,
                counts,
            }),
        };
        let rear = Block {
            lo: V::new(-1., -1., 7.1),
            hi: V::new(1., 1., 8.),
        };
        assert_eq!(combined_iou(front, rear, &v, &obs), Some(1.));
        let wide = Block {
            hi: V::new(2., 1., 8.),
            ..rear
        };
        assert!(combined_iou(front, wide, &v, &obs).unwrap() < 0.75);
    }

    #[test]
    fn directly_seen_features_behind_a_proposal_veto_it() {
        let block = Block {
            lo: V::new(-0.5, -0.5, 3.),
            hi: V::new(0.5, 0.5, 3.8),
        };
        let points = [[-0.2, 0., 5.], [0.2, 0., 5.], [0., 0.1, 5.]];
        let regions = [SurfaceEvidenceRegion {
            origin: EvidenceOrigin::GeometricMultiView,
            reference_frame: Some(0),
            source_frames: vec![1],
            points: EvidenceRange::new(0, points.len()),
        }];
        let evidence = Evidence {
            landmarks: &points,
            regions: &regions,
            scale: 1.,
            floor: 0.,
            request: &images(55),
        };
        assert!(evidence.cuts_sightlines(block, &[], &view(0, 0.)));
        assert!(evidence.cuts_sightlines(block, &[], &view(1, 0.)));
        assert!(!evidence.cuts_sightlines(block, &[], &view(2, 0.)));
        assert!(!evidence.cuts_sightlines(block, &[], &view(0, 3.)));
    }
}
