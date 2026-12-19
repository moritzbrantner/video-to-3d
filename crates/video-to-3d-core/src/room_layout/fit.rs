//! Fit a catalog envelope to the supporting planes of the tracked silhouettes.
//! Edges truncated by the image boundary are inequalities, never measurements.
use super::{M, V};
use nalgebra::{Matrix4, Vector4};

#[derive(Clone, Debug)]
pub(super) struct View {
    pub frame: usize,
    pub eye: V,
    pub rotation: M,
    pub f: f64,
    pub size: [f64; 2],
    pub bounds: [f64; 4],
}

#[derive(Clone, Debug)]
pub(super) struct Fit {
    pub center: V,
    pub size: V,
    pub scale: f64,
    pub score: f64,
    pub angle: i32,
}

impl View {
    pub fn camera(&self) -> crate::object_identity::FrameCamera {
        crate::object_identity::FrameCamera {
            frame_index: self.frame,
            rotation: std::array::from_fn(|i| self.rotation[(i / 3, i % 3)]),
            translation: (-self.rotation * self.eye).into(),
            principal_point: self.size.map(|x| x * 0.5),
            focal_pixels: self.f,
        }
    }

    fn constraints(&self) -> Vec<V> {
        let mut planes = vec![];
        for (i, p) in self.bounds.iter().enumerate() {
            let k = i % 2;
            if *p < 2. || *p > self.size[k] - 2. {
                continue;
            }
            let mut n = V::new(0., 0., self.size[k] / 2. - p);
            n[k] = self.f;
            planes.push(self.rotation.transpose() * n.normalize() * if i < 2 { -1. } else { 1. });
        }
        planes
    }

    pub fn iou(&self, center: V, size: V) -> f64 {
        let mut rect = [self.size[0], self.size[1], 0., 0.];
        let q = self.rotation * (center - self.eye);
        let corner = |i: usize| {
            q + self.rotation
                * V::from_fn(|k, _| size[k] * if i & (1 << k) == 0 { -0.5 } else { 0.5 })
        };
        let mut include = |p: V| {
            for k in 0..2 {
                let v = (self.size[k] * 0.5 + self.f * p[k] / p.z).clamp(0., self.size[k]);
                rect[k] = rect[k].min(v);
                rect[k + 2] = rect[k + 2].max(v);
            }
        };
        // A camera moving past a long object can see its far end even
        // after passing the near one. Clip crossing edges before dividing.
        const NEAR: f64 = 1e-6;
        for i in 0..8 {
            let p = corner(i);
            if p.z >= NEAR {
                include(p);
            } else {
                for edge in [1, 2, 4] {
                    let end = corner(i ^ edge);
                    if end.z >= NEAR {
                        include(p + (end - p) * ((NEAR - p.z) / (end.z - p.z)));
                    }
                }
            }
        }
        let area = |b: [f64; 4]| (b[2] - b[0]).max(0.) * (b[3] - b[1]).max(0.);
        let overlap = area(std::array::from_fn(|k| {
            if k < 2 {
                rect[k].max(self.bounds[k])
            } else {
                rect[k].min(self.bounds[k])
            }
        }));
        overlap / (area(rect) + area(self.bounds) - overlap).max(1.)
    }
}

pub(super) fn quality(views: &[View], c: V, size: V) -> f64 {
    views.iter().map(|v| v.iou(c, size)).sum::<f64>() / views.len() as f64
}

pub(super) fn fit(
    views: &[View],
    nominal: V,
    fixed_scale: Option<f64>,
    stretch: f64,
) -> Option<Fit> {
    if views.len() < 3 {
        return None;
    }
    let planes: Vec<_> = views.iter().map(View::constraints).collect();
    let mut best = None;
    for swap in [false, true] {
        let model = if swap {
            V::new(nominal.y, nominal.x, nominal.z)
        } else {
            nominal
        };
        let mut seed = None;
        let mut max_score = 0.;
        // Score pair hypotheses across the track to tolerate partial views and drift.
        let solve = |indices: &[usize]| {
            let mut a = Matrix4::zeros();
            let mut b = Vector4::zeros();
            for &i in indices {
                for n in &planes[i] {
                    let row = Vector4::new(n.x, n.y, n.z, 0.5 * n.abs().dot(&model));
                    a += row * row.transpose();
                    b += row * n.dot(&views[i].eye);
                }
            }
            if let Some(scale) = fixed_scale {
                a[(3, 3)] += 1000.;
                b[3] += 1000. * scale;
            }
            let p = a.lu().solve(&b)?;
            let c = V::new(p.x, p.y, p.z);
            let scale = fixed_scale.unwrap_or(p.w);
            (scale > 1e-6 && scale < 1e5 && c.iter().all(|n| n.is_finite())).then_some((c, scale))
        };
        let stride = views.len().div_ceil(22);
        for i in (0..views.len()).step_by(stride) {
            for j in (i + 1..views.len()).step_by(stride) {
                if (views[i].eye - views[j].eye).norm() < 1e-5 {
                    continue;
                }
                let Some((c, s)) = solve(&[i, j]) else {
                    continue;
                };
                let q = quality(views, c, model * s);
                if q > max_score {
                    max_score = q;
                    seed = Some((c, s));
                }
            }
        }
        let Some((mut c, s)) = seed else { continue };
        let mut size = model * s;
        // Refine against actual clipped projections, keeping shape ambiguity bounded.
        let score = |c: V, d: V| {
            let drift = (d.component_div(&(model * s)) - V::repeat(1.)).norm_squared();
            quality(views, c, d) - 0.055 * drift
        };
        for step in [0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625] {
            for _ in 0..4 {
                for k in 0..6 {
                    for sign in [-1., 1.] {
                        let j = k % 3;
                        let mut p = c;
                        let mut d = size;
                        let delta = sign * step * model[j] * s;
                        if k < 3 {
                            p[j] += delta;
                        } else {
                            d[j] += delta;
                            if (d[j] / (model[j] * s) - 1.).abs() > stretch {
                                continue;
                            }
                        }
                        if score(p, d) > score(c, size) {
                            c = p;
                            size = d;
                        }
                    }
                }
            }
        }
        let score = quality(views, c, size);
        let side = views.iter().map(|v| v.eye - c).sum::<V>();
        let angle = if swap {
            if side.x > 0. {
                90
            } else {
                -90
            }
        } else if side.y > 0. {
            180
        } else {
            0
        };
        if best.as_ref().is_none_or(|b: &Fit| score > b.score) {
            best = Some(Fit {
                center: c,
                size,
                scale: s,
                score,
                angle,
            });
        }
    }
    best
}
