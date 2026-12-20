//! Search a common stack of planes for the mask and a disjoint ring
//! around it. Compare zero-mean patches so exposure alone is not a match.
use super::*;
use crate::object_identity::FrameCamera;

pub(super) struct Image<'a> {
    pub camera: FrameCamera,
    pub eye: V,
    pub frame: &'a mv::FramePixels<'a>,
    pub parent: &'a ObservationIndex<'a>,
    pub mask: &'a [bool],
    pub bounds: [f64; 4],
}

struct Tap {
    base: V,
    step: V,
    value: f64,
}

impl Image<'_> {
    fn patches(&self, plane: Plane) -> [Vec<Tap>; 2] {
        let [x, y, r, b] = self.bounds.map(|v| v as usize);
        let (_, w, h, _) = *self.frame;
        let outer = ((r - x).min(b - y) / 2).clamp(12, 24);
        let (x0, y0) = (x.saturating_sub(outer), y.saturating_sub(outer));
        let (cols, rows) = ((r + outer).min(w) - x0, (b + outer).min(h) - y0);
        // Integral mask over the crop. Query two square neighbourhoods
        // without expanding the whole frame for every candidate depth.
        let stride = cols + 1;
        let mut sums = vec![0usize; stride * (rows + 1)];
        for j in 0..rows {
            let mut row = 0;
            for i in 0..cols {
                row += usize::from(self.mask[(y0 + j) * w + x0 + i]);
                sums[(j + 1) * stride + i + 1] = sums[j * stride + i + 1] + row;
            }
        }
        let mut patches = [vec![], vec![]];
        for j in 0..rows {
            for i in 0..cols {
                let near = |d: usize| {
                    let (l, r) = (i.saturating_sub(d), (i + d + 1).min(cols));
                    let (t, b) = (j.saturating_sub(d) * stride, (j + d + 1).min(rows) * stride);
                    sums[t + l] + sums[b + r] > sums[t + r] + sums[b + l]
                };
                let group = if near(1) {
                    0
                } else if !near(outer / 3) && near(outer) {
                    1
                } else {
                    continue;
                };
                let uv = [(x0 + i) as f64 + 0.5, (y0 + j) as f64 + 0.5];
                if !self.parent.contains(uv) {
                    continue;
                }
                let Some(value) = mv::stereo::sample(self.frame, uv) else {
                    continue;
                };
                let ray = mv::ray_at(&self.camera, uv);
                let denom = ray.dot(&plane.n);
                if denom >= -0.1 {
                    continue;
                }
                let step = ray / denom;
                let base = self.eye + step * plane.n.dot(&(plane.origin - self.eye));
                patches[group].push(Tap { base, step, value });
            }
        }
        patches
    }

    fn correlation(&self, patch: &[Tap], offset: f64) -> Option<f64> {
        let (mut x, mut y, mut xx, mut yy, mut xy, mut count) = (0., 0., 0., 0., 0., 0usize);
        let stride = patch.len().div_ceil(480).max(1);
        for tap in patch.iter().step_by(stride) {
            let Some((uv, _)) = project(&self.camera, (tap.base + tap.step * offset).into()) else {
                continue;
            };
            if !self.parent.contains(uv) {
                continue;
            }
            let Some(b) = mv::stereo::sample(self.frame, uv) else {
                continue;
            };
            let a = tap.value;
            x += a;
            y += b;
            xx += a * a;
            yy += b * b;
            xy += a * b;
            count += 1;
        }
        if count < 20 || count * 5 < patch.len().div_ceil(stride) * 4 {
            return None;
        }
        let n = count as f64;
        let (u, v) = (xx - x * x / n, yy - y * y / n);
        if u.min(v) < n * 9. {
            return None;
        }
        Some(((xy - x * y / n) / (u * v).sqrt()).clamp(-1., 1.))
    }
}

const STEPS: usize = 65;
#[derive(Default)]
struct Scores {
    curves: Vec<[[f64; STEPS]; 2]>,
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    (values[(values.len() - 1) / 2] + values[values.len() / 2]) * 0.5
}

impl Scores {
    fn best(&self) -> Option<([usize; 2], [[f64; STEPS]; 2])> {
        if self.curves.len() < 2 {
            return None;
        }
        let curves = std::array::from_fn(|g| {
            std::array::from_fn(|i| {
                let mut v = self.curves.iter().map(|c| c[g][i]).collect::<Vec<_>>();
                median(&mut v)
            })
        });
        let indices = curves.map(|line| {
            (0..STEPS)
                .max_by(|&a, &b| line[a].total_cmp(&line[b]))
                .unwrap()
        });
        Some((indices, curves))
    }
}

pub(super) struct Band {
    pub heights: [f64; 2],
    pub tolerance: f64,
}

pub(super) struct Result {
    pub report: Value,
    pub raised: Option<Band>,
}

fn shift(a: &Image, b: &Image, plane: Plane, center: V, h: [f64; 2]) -> Option<f64> {
    let dir = center - a.eye;
    let xy = |offset: f64| {
        let p = a.eye + dir * ((offset + plane.n.dot(&(plane.origin - a.eye))) / plane.n.dot(&dir));
        let (uv, _) = project(&b.camera, p.into())?;
        Some(nalgebra::Vector2::from(uv))
    };
    Some((xy(h[0])? - xy(h[1])?).norm())
}

pub(super) fn measure(
    images: &[Image],
    plane: Plane,
    center: V,
    radius: f64,
    held: usize,
) -> Result {
    let middle = (center - plane.origin).dot(&plane.n);
    let extent = (radius * 1.5).max(middle.abs() + radius);
    let depth = |i: usize| middle + extent * (2. * i as f64 / (STEPS - 1) as f64 - 1.);
    let mut pairs = [vec![], vec![]];
    let mut fit = Scores::default();
    let mut check = Scores::default();
    for (i, a) in images.iter().enumerate() {
        if i == held {
            continue;
        }
        let patches = a.patches(plane);
        for (j, b) in images.iter().enumerate() {
            if i == j {
                continue;
            }
            let angle = (center - a.eye)
                .normalize()
                .cross(&(center - b.eye).normalize())
                .norm();
            if angle < 2f64.to_radians().sin() {
                continue;
            }
            pairs[usize::from(j == held)].push((i, j));
            let lines = std::array::from_fn(|g| {
                std::array::from_fn(|k| b.correlation(&patches[g], depth(k)).unwrap_or(-1.))
            });
            if j == held {
                check.curves.push(lines);
            } else {
                fit.curves.push(lines);
            }
        }
    }
    // Both directions of a single baseline are only two cameras.
    let fit_peak = (pairs[0].len() >= 4).then(|| fit.best()).flatten();
    let (Some(([p, q], f)), Some(([r, s], c))) = (fit_peak, check.best()) else {
        return Result {
            report: json!({"status":"limited baseline"}),
            raised: None,
        };
    };
    let heights = [depth(p), depth(q)];
    let movement = |pair: &[(usize, usize)], h: [f64; 2]| {
        let mut values = pair
            .iter()
            .filter_map(|&(i, j)| shift(&images[i], &images[j], plane, center, h))
            .collect::<Vec<_>>();
        if values.is_empty() {
            0.
        } else {
            median(&mut values)
        }
    };
    let motion = pairs.each_ref().map(|g| movement(g, heights));
    let residual = [
        movement(&pairs[1], [depth(p), depth(r)]),
        movement(&pairs[1], [depth(q), depth(s)]),
    ];
    let gains = [
        f[0][p] - f[0][q],
        f[1][q] - f[1][p],
        c[0][p] - c[0][q],
        c[1][q] - c[1][p],
    ];
    let fit_score = [f[0][p], f[1][q]];
    let check_score = [c[0][p], c[1][q]];
    // Score the *fitted* offsets in the reserved view. Its own maxima
    // can veto a fit but never adjust a vertex.
    let supported = fit_score.into_iter().chain(check_score).all(|x| x >= 0.45);
    let status = if !supported {
        "weak texture match"
    } else if [p, q, r, s].iter().any(|&i| i == 0 || i == STEPS - 1) {
        "search boundary"
    } else if (0..2).any(|g| fit_score[g] - check_score[g] > 0.1)
        || residual.iter().any(|&x| x > 1.)
        || gains.iter().any(|&x| x < -0.02)
    {
        "check disagrees"
    } else if motion.iter().all(|&x| x < 0.5) && movement(&pairs[1], [depth(r), depth(s)]) < 0.5 {
        "shared depth"
    } else if motion.iter().any(|&x| x < 0.75) || gains.iter().any(|&x| x < 0.01) {
        "weak separation"
    } else if p < q && r < s {
        "behind surrounding pixels"
    } else if p > q && r > s {
        "raised"
    } else {
        "check disagrees"
    };
    Result {
        // Include the half-pixel quantization error in the fitting images.
        // No check image contributes to the depth interval.
        raised: (status == "raised").then(|| Band {
            heights,
            tolerance: (heights[0] - heights[1]) * 0.5 / motion[0],
        }),
        report: json!({"status":status,"offset":depth(p),"base":depth(q),"check_offset":depth(r),"check_base":depth(s),
            "step":depth(1)-depth(0),"fit":fit_score,"check":check_score,"shift":motion,
            "check_error":residual,"gain":gains, "pairs":pairs.each_ref().map(|g|g.len())}),
    }
}
