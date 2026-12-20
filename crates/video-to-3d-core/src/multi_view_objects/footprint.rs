//! A small error at the edge of any one mask can cut a deep notch in a
//! visual hull. Bound the correction in every image, including oblique ones.
use super::{project, View};
use nalgebra::Vector3;

// For a one-pixel error the triangulation uncertainty along a ray grows
// as 1/sin(angle). Require three independent directions with at most 2x
// amplification. Two dense clusters can otherwise pass a baseline check.
pub(crate) fn diverse(center: Vector3<f64>, eyes: impl Iterator<Item = Vector3<f64>>) -> bool {
    let rays = eyes
        .filter_map(|eye| (center - eye).try_normalize(1e-9))
        .collect::<Vec<_>>();
    let separated = |a: &Vector3<f64>, b: &Vector3<f64>| a.cross(b).norm_squared() >= 0.25;
    rays.iter().enumerate().any(|(i, a)| {
        rays[..i].iter().enumerate().any(|(j, b)| {
            separated(a, b) && rays[..j].iter().any(|c| separated(b, c) && separated(a, c))
        })
    })
}

// Separable binomial footprint centered at each source pixel.
pub(super) struct Footprint<'a> {
    view: &'a View<'a>,
    rect: [usize; 4],
    weights: Vec<u8>,
}
impl<'a> Footprint<'a> {
    pub(super) fn new(view: &'a View<'a>) -> Self {
        let [l, t, r, b] = view.obs.bbox;
        let x = (l as usize).saturating_sub(2);
        let y = (t as usize).saturating_sub(2);
        let w = (r.ceil() as usize + 2).min(view.width) - x;
        let h = (b.ceil() as usize + 2).min(view.height) - y;
        let mut weights = vec![0; w * h];
        for j in 1..h - 1 {
            for i in 1..w - 1 {
                let k = (y + j) * view.width + x + i;
                let row = |k: usize| {
                    u8::from(view.mask[k - 1])
                        + 2 * u8::from(view.mask[k])
                        + u8::from(view.mask[k + 1])
                };
                weights[j * w + i] = row(k - view.width) + 2 * row(k) + row(k + view.width);
            }
        }
        Self {
            view,
            rect: [x, y, w, h],
            weights,
        }
    }
    fn coverage(&self, point: [f64; 3]) -> f64 {
        let Some(([u, v], _)) = project(self.view.cam, point) else {
            return 0.;
        };
        let [l, t, w, h] = self.rect;
        let (x, y) = (u - 0.5 - l as f64, v - 0.5 - t as f64);
        if x < 0. || y < 0. || x >= (w - 1) as f64 || y >= (h - 1) as f64 {
            return 0.;
        }
        let i = y as usize * w + x as usize;
        let (u, v) = (x.fract(), y.fract());
        let row =
            |j: usize| (1. - u) * f64::from(self.weights[j]) + u * f64::from(self.weights[j + 1]);
        ((1. - v) * row(i) + v * row(i + w)) / 16.
    }
}

pub(super) fn supported(views: &[Footprint], point: [f64; 3]) -> bool {
    let mut low = 1.;
    let mut next = 1.;
    for view in views {
        let c = view.coverage(point);
        // One eighth is half the response one pixel beyond a straight edge.
        if c < 0.125 {
            return false;
        }
        if c < low {
            next = low;
            low = c;
        } else if c < next {
            next = c;
        }
    }
    // The two weakest views together must support at least as much
    // foreground as one straight edge pixel. Extra cameras cannot outvote them.
    low + next >= 0.75
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multi_view_objects::{
        component::single_surface,
        reconstruct_one,
        tests::{camera, sphere_mask},
        Carving, HullOutcome,
    };

    #[test]
    fn two_clusters_and_an_opposite_ray_cannot_replace_three_angles() {
        let eligible = |degrees: &[f64]| {
            diverse(
                Vector3::zeros(),
                degrees.iter().map(|d| {
                    let (s, c) = d.to_radians().sin_cos();
                    Vector3::new(s, 0., c)
                }),
            )
        };
        assert!(!eligible(&[1., 2., 3., 88., 89., 90., 180.]));
        assert!(!eligible(&[0., 10., 20., 29.]));
        assert!(eligible(&[0., 40., 85.]));
    }

    #[test]
    fn a_single_uncertain_pixel_is_recoverable_but_two_disagreements_veto_it() {
        let cam = camera(0., 0);
        let full = sphere_mask(&cam, 0);
        let shifted = sphere_mask(&cam, -1);
        let a = View::new(&cam, &full).unwrap();
        let b = View::new(&cam, &shifted).unwrap();
        let weights = [Footprint::new(&a), Footprint::new(&a), Footprint::new(&b)];
        let xyz = |u: f64| [(u - 48.) * 0.03, 0., 3.];
        assert!(!b.contains(xyz(62.5)));
        assert!(supported(&weights, xyz(62.5)));
        assert!(!supported(&weights, xyz(63.5)));
        assert!(!supported(&weights, xyz(82.5)));
        assert!(!supported(
            &[Footprint::new(&a), Footprint::new(&b), Footprint::new(&b)],
            xyz(62.5)
        ));
        assert!((weights[0].coverage(xyz(63.)) - 0.5).abs() < 1e-8);
        assert!(!supported(&weights, [0., 0., -3.]));
    }

    #[test]
    fn check_mask_only_scores_the_filtered_volume() {
        let cameras = [-0.9, -0.5, 0., 0.5, 0.9]
            .into_iter()
            .enumerate()
            .map(|(i, x)| camera(x, i))
            .collect::<Vec<_>>();
        let solve = |shift| {
            let obs = cameras
                .iter()
                .map(|cam| sphere_mask(cam, if cam.frame_index == 2 { shift } else { 0 }))
                .collect::<Vec<_>>();
            let masks = cameras
                .iter()
                .zip(&obs)
                .map(|(c, o)| View::new(c, o).unwrap())
                .collect::<Vec<_>>();
            let mut out = HullOutcome::default();
            reconstruct_one(
                &masks,
                &[],
                false,
                &mut out,
                &[],
                Carving::SoftIntersection(None),
            )
            .unwrap();
            let mesh = out.mesh.unwrap();
            let check = &masks[2];
            let (iou, runs) = crate::multi_view_objects::check_outline(check, &mesh);
            let coverage = check.surface_depth(&mesh.vertices, &mesh.triangles);
            let decoded = runs
                .iter()
                .enumerate()
                .flat_map(|(i, &n)| std::iter::repeat_n(i % 2 == 1, n));
            assert!(decoded.eq(coverage.iter().map(|z| z.is_finite())));
            assert_eq!(iou, out.holdout_mask_iou.unwrap());
            (mesh, iou)
        };
        let (original, good) = solve(0);
        let (altered, bad) = solve(18);
        assert!(single_surface(&original.triangles, original.vertices.len()));
        assert!(good > 0.85 && bad < 0.4, "{good} {bad}");
        assert_eq!(original.vertices, altered.vertices);
        assert_eq!(original.triangles, altered.triangles);
    }
}
