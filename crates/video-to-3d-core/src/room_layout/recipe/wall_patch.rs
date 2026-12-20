//! Rectify exposed, feature-rich wall regions. Do not copy entire camera
//! images into the shell, which would leave furniture in the empty scene.
use super::*;
use backing::{color, median, Block, Evidence};

struct Patch {
    left: f64,
    right: f64,
    low: f64,
    high: f64,
    plane: f64,
    count: usize,
}

fn locate(mut points: Vec<V>, width: f64, height: f64) -> Option<Patch> {
    if points.len() < 60 {
        return None;
    }
    points.sort_unstable_by(|a, b| a.z.total_cmp(&b.z));
    let n = points.len();
    let low = (points[n / 20].z - height * 0.008).max(0.);
    let high = (points[n * 19 / 20].z + height * 0.008).min(height);
    if high - low < 0.07 * height || high - low > 0.4 * height {
        return None;
    }
    points.retain(|p| p.z >= low && p.z <= high);
    points.sort_unstable_by(|a, b| a.x.total_cmp(&b.x));
    let n = points.len();
    if n < 48 {
        return None;
    }
    let left = (points[n / 50].x - height * 0.012).max(-width * 0.5);
    let right = (points[n * 49 / 50].x + height * 0.012).min(width * 0.5);
    if right - left < height * 0.3 {
        return None;
    }
    let mut occupied = [[false; 3]; 8];
    for p in &points {
        let x = 8. * (p.x - left) / (right - left);
        let y = 3. * (p.z - low) / (high - low);
        if (0.0..8.).contains(&x) && (0.0..3.).contains(&y) {
            occupied[x as usize][y as usize] = true;
        }
    }
    if occupied.iter().flatten().filter(|&&b| b).count() < 16 {
        return None;
    }
    points.sort_unstable_by(|a, b| a.y.total_cmp(&b.y));
    Some(Patch {
        left,
        right,
        low,
        high,
        plane: points[n / 2].y,
        count: n,
    })
}

pub(super) struct Projection<'a> {
    pub eyes: BTreeMap<usize, V>,
    pub evidence: &'a Evidence<'a>,
    pub barriers: &'a [Block],
    pub views: Vec<&'a View>,
}

impl Projection<'_> {
    pub fn paint(&self, origin: V, angle: i32, width: f64, height: f64) -> Option<Value> {
        let x = right(angle);
        let y = depth(angle);
        let evidence = self.evidence;
        let points = evidence
            .landmarks
            .iter()
            .filter_map(|&p| {
                let p = V::from(p) / evidence.scale - V::z() * evidence.floor - origin;
                let local = V::new(x.dot(&p), y.dot(&p), p.z);
                (local.y.abs() < height * 0.025
                    && local.x.abs() < width * 0.5
                    && (0.0..height).contains(&local.z))
                .then_some(local)
            })
            .collect();
        let patch = locate(points, width, height)?;
        let point = |u: f64, v: f64| {
            origin
                + x * (patch.left + u * (patch.right - patch.left))
                + y * patch.plane
                + V::z() * (patch.high - v * (patch.high - patch.low))
        };
        let sample = |v: &View, p: V| color(v, p, -y, self.barriers, evidence.request);
        // Rank by visible coverage before magnification. Reserve a
        // well-covered camera before sampling any texture colors.
        let mut views = vec![];
        for &v in &self.views {
            let mut visible = 0;
            for i in 0..16 {
                for j in 0..6 {
                    visible += usize::from(
                        sample(
                            v,
                            point((f64::from(i) + 0.5) / 16., (f64::from(j) + 0.5) / 6.),
                        )
                        .is_some(),
                    );
                }
            }
            if visible >= 12 {
                let ray = point(0.5, 0.5) - v.eye;
                let quality =
                    (visible as f64 / 96.).powi(2) * y.dot(&ray) * v.f / ray.norm_squared();
                views.push((quality, v));
            }
        }
        if views.len() < 3 {
            return None;
        }
        views.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (_, held) = views.remove(1);
        let w = (((patch.right - patch.left) / height * 720.) as usize).clamp(128, 1024);
        let h = ((w as f64 * (patch.high - patch.low) / (patch.right - patch.left)) as usize)
            .clamp(32, 512);
        let mut pixels = vec![[0u8; 4]; w * h];
        let mut checked = 0;
        let mut matching = 0;
        let mut covered = 0;
        let mut samples = Vec::new();
        let mut eyes = Vec::new();
        for row in 0..h {
            for col in 0..w {
                let p = point((col as f64 + 0.5) / w as f64, (row as f64 + 0.5) / h as f64);
                samples.clear();
                eyes.clear();
                for &(_, v) in &views {
                    if let Some(rgb) = sample(v, p) {
                        samples.push(rgb);
                        eyes.push(v.eye);
                        // Avoid blurring an unobstructed close-up with distant,
                        // glancing images taken under different exposure.
                        if samples.len() >= 3
                            && crate::multi_view_objects::camera_separation(p, eyes.iter().copied())
                                .is_ok()
                        {
                            break;
                        }
                    }
                }
                if crate::multi_view_objects::camera_separation(p, eyes.iter().copied()).is_err() {
                    continue;
                }
                let rgb = median(&samples);
                pixels[row * w + col] = [rgb[0], rgb[1], rgb[2], 255];
                covered += 1;
                if let Some(check) = sample(held, p) {
                    checked += 1;
                    matching += usize::from(
                        (0..3)
                            .map(|k| u32::from(rgb[k].abs_diff(check[k])))
                            .sum::<u32>()
                            <= 3 * 35,
                    );
                }
            }
        }
        if covered * 10 < w * h * 7 || checked * 4 < w * h || matching * 3 < checked * 2 {
            return None;
        }
        fill(&mut pixels, w);
        let png =
            crate::textured_glb::encode_png_rgb(w as u32, h as u32, pixels.as_flattened()).ok()?;
        let (l, r, b, t) = (patch.left, patch.right, patch.low, patch.high);
        let inset = -0.001 * height;
        Some(json!({
            "vertices":[[l,inset,b],[r,inset,b],[r,inset,t],[l,inset,t]],
            "faces":[[0,1,2],[0,2,3]],"colors":[],
            "atlas":{"uv":[[0,1],[1,1],[1,0],[0,1],[1,0],[0,0]],"png":png},
            "landmarks":patch.count,"covered":covered,"total":w*h,"checked":checked,"matching":matching,
            "held_frame":held.frame,"origin":crate::EvidenceOrigin::RevalidatedCompletion
        }))
    }
}

fn fill(pixels: &mut [[u8; 4]], width: usize) {
    // Propagate from the nearest observed texel. Keep the coverage count
    // separate so filled border pixels do not contribute evidence.
    let mut queue = std::collections::VecDeque::new();
    for (i, p) in pixels.iter().enumerate() {
        if p[3] != 0 {
            queue.push_back(i);
        }
    }
    while let Some(i) = queue.pop_front() {
        for j in [i.wrapping_sub(width), i + width, i.wrapping_sub(1), i + 1] {
            if j < pixels.len()
                && (i.abs_diff(j) == width || i / width == j / width)
                && pixels[j][3] == 0
            {
                pixels[j] = pixels[i];
                queue.push_back(j);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FrameInput;

    #[test]
    fn wall_needs_distributed_evidence_and_an_independent_color_check() {
        let points: Vec<_> = (0..100)
            .map(|i| {
                [
                    -0.4 + f64::from(i % 10) * 0.09,
                    0.,
                    0.35 + f64::from(i / 10) * 0.02,
                ]
            })
            .collect();
        let views: Vec<_> = [0., 0.1, -0.3]
            .into_iter()
            .enumerate()
            .map(|(frame, x)| View {
                frame,
                eye: V::new(x, -2., 0.45),
                rotation: M::new(1., 0., 0., 0., 0., -1., 0., 1., 0.),
                f: 70.,
                size: [64.; 2],
                bounds: [0., 0., 64., 64.],
            })
            .collect();
        let project = |held, landmarks: &[[f64; 3]]| {
            let request = ReconstructionRequest {
                frames: [55, held, 55]
                    .map(|b| FrameInput {
                        width: 64,
                        height: 64,
                        rgba: vec![b; 4 * 64 * 64],
                    })
                    .into(),
                options: Default::default(),
            };
            let evidence = Evidence {
                landmarks,
                regions: &[],
                scale: 1.,
                floor: 0.,
                request: &request,
            };
            Projection {
                eyes: BTreeMap::new(),
                evidence: &evidence,
                barriers: &[],
                views: views.iter().collect(),
            }
            .paint(V::zeros(), 0, 2., 1.)
        };
        let observed = project(55, &points).unwrap();
        assert_eq!(observed["held_frame"], 1);
        assert_eq!(observed["atlas"], project(80, &points).unwrap()["atlas"]);
        assert!(project(245, &points).is_none());
        assert!(project(55, &[points[0]; 100]).is_none());
    }

    #[test]
    fn missing_pixels_do_not_wrap_around_row_edges() {
        let a = [11; 4];
        let b = [22; 4];
        let mut pixels = [a, a, a, [0; 4], b, b];
        fill(&mut pixels, 3);
        assert_eq!(pixels[3], a);
        let mut pixels = [[0; 4], [0; 4], a, [0; 4], b, b];
        fill(&mut pixels, 3);
        assert_eq!(pixels[3], b);
    }
}
