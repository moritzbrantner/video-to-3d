//! Compare raised curves with a flush line in the original fitting views.
//! The contact span and width come from the rectified signal. Both the
//! plane and raised hypotheses can move to compensate for parallax.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct Profile {
    pub rise: f64,
    pub rounded_bar: bool,
    pub offset: P,
}

impl Profile {
    pub fn prior(r: &Ridge) -> Self {
        let span = r.length * 0.5 - r.radius;
        Self {
            rise: (1.4 * span * r.radius).sqrt(),
            rounded_bar: false,
            offset: P::zeros(),
        }
    }

    pub fn arc(self, r: &Ridge, t: f64) -> V {
        let span = r.length * 0.5 - r.radius;
        let (s, c) = (std::f64::consts::PI * t).sin_cos();
        // Keep the quarter-circle bends tangent to the central grip.
        let (x, y) = if self.rounded_bar {
            let b = self.rise;
            let turn = std::f64::consts::FRAC_PI_2 * b;
            let d = t.min(1. - t) * (2. * (turn + span - b));
            let (x, y) = if d < turn {
                let (s, c) = (d / b).sin_cos();
                (span - b + b * c, b * s)
            } else {
                (span - b - (d - turn), b)
            };
            (if t < 0.5 { -x } else { x }, y)
        } else {
            (-span * c, self.rise * s)
        };
        V::new(x, y, r.radius)
    }

    pub fn point(self, face: &Face, r: &Ridge, t: f64) -> V {
        let p = self.arc(r, t);
        face.point(r.center + self.offset + r.axis * p.x) + face.normal * (face.step * p.y)
    }

    // Sample at equal longitudinal positions, so a curve does not win by
    // concentrating its samples at one bright attachment.
    fn signal(self, face: &Face, r: &Ridge, eye: V, scores: &[u8]) -> f64 {
        let span = r.length * 0.5 - r.radius;
        let mut response = 0.;
        for i in -5..=5 {
            let u = f64::from(i) / 6.;
            let x = span * u;
            let height = if self.rounded_bar {
                let dx = (x.abs() - span + self.rise).max(0.);
                (self.rise.powi(2) - dx * dx).max(0.).sqrt()
            } else {
                self.rise * (1. - u * u).sqrt()
            };
            let p = face.point(r.center + self.offset + r.axis * x)
                + face.normal * (face.step * height);
            let Some(q) = face.rectify(eye, p) else {
                return 0.;
            };
            let v = face.interpolate(scores, q).min(60.);
            response += v;
        }
        response / 11.
    }
}

impl Face {
    pub(super) fn rectify(&self, eye: V, p: V) -> Option<P> {
        let ray = eye - p;
        let depth = ray.dot(&self.normal);
        if depth <= 0. {
            return None;
        }
        let q = p - self.origin;
        let q = (q - ray * (q.dot(&self.normal) / depth)) / self.step;
        Some(P::new(q.dot(&self.x), q.dot(&self.y)))
    }

    fn interpolate(&self, scores: &[u8], q: P) -> f64 {
        let p = q - P::repeat(0.5);
        if p.x < 0. || p.y < 0. || p.x >= self.width as f64 - 1. || p.y >= self.height as f64 - 1. {
            return 0.;
        }
        let k = p.y as usize * self.width + p.x as usize;
        let row = |i: usize| {
            f64::from(scores[i]) * (1. - p.x.fract()) + f64::from(scores[i + 1]) * p.x.fract()
        };
        row(k) * (1. - p.y.fract()) + row(k + self.width) * p.y.fract()
    }
}

pub(super) struct Fit {
    pub profile: Profile,
    pub gain: f64,
    pub held_gain: f64,
    pub parallax: f64,
}

pub(super) fn estimate(
    face: &Face,
    r: &Ridge,
    views: &[&View],
    scores: &[Vec<u8>],
    held: &View,
    check: &[u8],
) -> Option<Fit> {
    let prior = Profile::prior(r);
    let span = r.length * 0.5 - r.radius;
    let across = P::new(-r.axis.y, r.axis.x);
    let score = |hypothesis: Profile| {
        r.support
            .iter()
            .map(|&j| hypothesis.signal(face, r, views[j].eye, &scores[j]))
            .sum::<f64>()
            / r.support.len() as f64
    };
    let mut flat = (0., Profile { rise: 0., ..prior });
    let mut best = (0., prior);
    for a in -3..=3 {
        for b in -3..=3 {
            let offset = (r.axis * f64::from(a) + across * f64::from(b)) * (0.5 * r.radius);
            let line = Profile {
                rise: 0.,
                offset,
                ..prior
            };
            let response = score(line);
            if response > flat.0 {
                flat = (response, line);
            }
            for i in 0..=8 {
                for rounded_bar in [false, true] {
                    let min = if rounded_bar {
                        1.5 * r.radius
                    } else {
                        prior.rise
                    };
                    let rise = min + (span - min) * f64::from(i) / 8.;
                    let profile = Profile {
                        rise,
                        rounded_bar,
                        offset,
                    };
                    let response = score(profile);
                    if response > best.0 {
                        best = (response, profile);
                    }
                }
            }
        }
    }
    // A view change along the stroke cannot constrain stand-off. Require
    // measurable motion across it between supporting views.
    let profile = best.1;
    let p = profile.point(face, r, 0.5);
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut wins = 0;
    for &j in &r.support {
        let eye = views[j].eye;
        let across = face.rectify(eye, p)?.dot(&across);
        lo = lo.min(across);
        hi = hi.max(across);
        wins += usize::from(
            profile.signal(face, r, eye, &scores[j]) > flat.1.signal(face, r, eye, &scores[j]),
        );
    }
    let gain = best.0 - flat.0;
    let held_gain =
        profile.signal(face, r, held.eye, check) - flat.1.signal(face, r, held.eye, check);
    if hi - lo < 1. || gain < 1. || wins * 2 <= r.support.len() || held_gain <= 0. {
        return None;
    }
    Some(Fit {
        profile,
        gain,
        held_gain,
        parallax: hi - lo,
    })
}
