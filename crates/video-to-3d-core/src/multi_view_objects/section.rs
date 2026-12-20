//! A compactness prior for depth-bounded parts seen at a grazing angle.
use super::*;

#[derive(Clone, Copy)]
pub(crate) struct Taper {
    tangent: Vector3<f64>,
    center: Vector3<f64>,
}

impl Taper {
    // When all observations look along the surface from a narrow arc,
    // a cone intersection stretches far along the viewing direction.
    pub fn oblique(views: &[View<'_>], center: Vector3<f64>, normal: Vector3<f64>) -> Option<Self> {
        let eyes = views
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != views.len() / 2)
            .map(|(_, v)| camera_center(v.cam));
        if camera_separation(center, eyes.clone()).ok()? > 30. {
            return None;
        }
        let ray = eyes
            .map(|eye| (center - eye).normalize())
            .sum::<Vector3<f64>>()
            .try_normalize(1e-9)?;
        let tangent = ray - normal * normal.dot(&ray);
        (tangent.norm_squared() > 0.5).then(|| Self {
            tangent: tangent.normalize(),
            center,
        })
    }

    // Compactness prior, not a measured back. Require more clearance
    // inside each silhouette as distance from the central section grows.
    pub(super) fn contains(&self, point: [f64; 3], views: &[&View<'_>]) -> bool {
        let radius = (Vector3::from(point) - self.center)
            .dot(&self.tangent)
            .abs();
        let support = views
            .iter()
            .filter(|v| {
                let Some(([x, y], z)) = project(v.cam, point) else {
                    return false;
                };
                // Do not erode the measured half pixel on either side of a mask sample.
                let r = (radius * v.cam.focal_pixels / z - 0.5).max(0.);
                [[x, y], [x - r, y], [x + r, y], [x, y - r], [x, y + r]]
                    .into_iter()
                    .all(|[u, w]| {
                        u >= 0.
                            && w >= 0.
                            && u < v.width as f64
                            && w < v.height as f64
                            && v.mask[w as usize * v.width + u as usize]
                    })
            })
            .count();
        support * 4 >= views.len() * 3
    }
}

// Reduce isolated pixel stair steps and diagonal contacts on oversampled
// narrow sections. Keep the empty border used by surface nets.
pub(super) fn smooth_section(field: &mut [bool], n: usize) {
    let source = field.to_vec();
    for z in 1..n - 1 {
        for y in 1..n - 1 {
            for x in 1..n - 1 {
                let mut count = 0;
                for k in z - 1..=z + 1 {
                    for j in y - 1..=y + 1 {
                        let i = x + n * (j + n * k);
                        count += source[i - 1..=i + 1].iter().filter(|&&b| b).count();
                    }
                }
                field[x + n * (y + n * z)] = count >= 14;
            }
        }
    }

    bridge_contacts(field, &source, n);
}

pub(super) fn bridge_contacts(field: &mut [bool], source: &[bool], n: usize) {
    // A checkerboard on a lattice face would give one surface-net edge
    // four incident triangles. Bridge it on the side with more neighbors.
    // Revisit adjacent faces and reject any residual defect at validation.
    let stride = [1, n, n * n];
    let support = |i: usize| {
        stride
            .iter()
            .map(|&s| usize::from(source[i - s]) + usize::from(source[i + s]))
            .sum::<usize>()
    };
    for _ in 0..3 {
        let mut changed = false;
        for z in 1..n - 2 {
            for y in 1..n - 2 {
                for x in 1..n - 2 {
                    let i = x + n * (y + n * z);
                    for (a, b) in [(1, n), (1, n * n), (n, n * n)] {
                        if field[i] == field[i + a + b]
                            && field[i] != field[i + a]
                            && field[i + a] == field[i + b]
                        {
                            let [j, k] = if field[i] {
                                [i + a, i + b]
                            } else {
                                [i, i + a + b]
                            };
                            field[if support(j) > support(k) { j } else { k }] = true;
                            changed = true;
                        }
                    }
                    // Opposite occupied (or empty) corners alone give two
                    // disjoint fans at one vertex. Bridge the diagonal.
                    let corners = [
                        i,
                        i + 1,
                        i + n,
                        i + n + 1,
                        i + n * n,
                        i + n * n + 1,
                        i + n * n + n,
                        i + n * n + n + 1,
                    ];
                    let bits = corners.map(|j| field[j]);
                    let count = bits.iter().filter(|&&b| b).count();
                    if count == 2 || count == 6 {
                        let minority = count == 2;
                        if let Some(k) =
                            (0..4).find(|&k| bits[k] == minority && bits[7 - k] == minority)
                        {
                            if minority {
                                field[corners[k ^ 1]] = true;
                                field[corners[k ^ 3]] = true;
                            } else {
                                field[corners[k]] = true;
                            }
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
}

#[test]
fn remove_face_and_body_diagonals_without_changing_the_outer_border() {
    let n = 8;
    let i = 2 * (1 + n + n * n);
    for delta in [1 + n, 1 + n * n, n + n * n, 1 + n + n * n] {
        let mut occupied = vec![false; n * n * n];
        occupied[i] = true;
        occupied[i + delta] = true;
        let test = |field: &[bool]| {
            let (vertices, faces) = surface_nets(field, n, |p| p);
            // Euler characteristic of one closed genus-zero surface.
            let edges = faces
                .iter()
                .flat_map(|&[a, b, c]| [(a, b), (b, c), (c, a)])
                .map(|(a, b)| (a.min(b), a.max(b)))
                .collect::<BTreeSet<_>>();
            (vertices.len() + faces.len()) as isize - edges.len() as isize
        };
        assert_ne!(test(&occupied), 2);
        let source = occupied.clone();
        bridge_contacts(&mut occupied, &source, n);
        assert_eq!(test(&occupied), 2);
        assert!(occupied
            .iter()
            .enumerate()
            .all(|(index, &hit)| !hit || (i..=i + delta).contains(&index)));
    }
}

pub(super) struct Grid {
    center: Vector3<f64>,
    axes: nalgebra::Matrix3<f64>,
}

impl Grid {
    pub(super) fn point(&self, point: [f64; 3], offset: f64) -> [f64; 3] {
        (self.center + self.axes * (Vector3::from(point) - Vector3::repeat(offset))).into()
    }
}

// Backproject fitting masks onto the measured slab. Allocate samples along
// each local axis independently so long narrow masks retain depth resolution.
pub(super) fn grid(fit: &[&View<'_>], band: DepthInterval, resolution: usize) -> Option<Grid> {
    let n = band.normal;
    let [a, b, _] = camera_axes(fit.iter().max_by_key(|v| v.area)?.cam);
    let tangent = |d: Vector3<f64>| d - n * n.dot(&d);
    let u = tangent(a)
        .try_normalize(1e-8)
        .or_else(|| tangent(b).try_normalize(1e-8))?;
    let v = n.cross(&u);
    let basis = nalgebra::Matrix3::from_columns(&[u, v, n]);
    let mut bounds = vec![];
    for view in fit {
        let eye = camera_center(view.cam);
        let mut lo = Vector3::repeat(f64::INFINITY);
        let mut hi = -lo;
        let [x, y, r, b] = view.obs.bbox;
        for uv in [[x, y], [r, y], [x, b], [r, b]] {
            let ray = ray_at(view.cam, uv);
            if n.dot(&ray) >= -0.1 {
                return None;
            }
            for z in [band.min, band.max] {
                let t = (z - n.dot(&eye)) / n.dot(&ray);
                if t <= 0. {
                    return None;
                }
                let p = basis.transpose() * (eye + ray * t);
                lo = lo.inf(&p);
                hi = hi.sup(&p);
            }
        }
        bounds.push((lo, hi));
    }
    let misses = fit.len() / 5;
    let low = Vector3::from_fn(|k, _| {
        bounds.sort_by(|a, b| b.0[k].total_cmp(&a.0[k]));
        bounds[misses].0[k]
    });
    let high = Vector3::from_fn(|k, _| {
        bounds.sort_by(|a, b| a.1[k].total_cmp(&b.1[k]));
        bounds[misses].1[k]
    });
    let size = high - low;
    if size.min() <= 0. {
        return None;
    }
    Some(Grid {
        center: basis * ((low + high) * 0.5),
        axes: basis * nalgebra::Matrix3::from_diagonal(&(size / (resolution as f64 - 3.))),
    })
}

#[test]
fn thin_slab_allocates_resolution_per_axis_and_resists_one_inconsistent_view() {
    use super::tests::{camera, sphere_mask};
    let cameras = (0..5).map(|i| camera(0., i)).collect::<Vec<_>>();
    let clip = DepthInterval {
        normal: -Vector3::z(),
        min: -3.,
        max: -2.98,
        taper: None,
    };
    for vertical in [true, false] {
        let obs = cameras
            .iter()
            .map(|camera| {
                let mut o = sphere_mask(camera, 0);
                let mut bbox = if vertical {
                    [46., 22., 50., 74.]
                } else {
                    [22., 46., 74., 50.]
                };
                if camera.frame_index == 4 {
                    bbox[0] += 14.;
                    bbox[2] += 14.;
                }
                o.bbox = bbox;
                o
            })
            .collect::<Vec<_>>();
        let views = cameras
            .iter()
            .zip(&obs)
            .map(|(c, o)| View::new(c, o).unwrap())
            .collect::<Vec<_>>();
        let refs = views.iter().collect::<Vec<_>>();
        let grid = grid(&refs, clip, 83).unwrap();
        let lo = Vector3::from(grid.point([1.; 3], 41.));
        let hi = Vector3::from(grid.point([81.; 3], 41.));
        let span = (hi - lo).abs();
        assert!((span.z - 0.02).abs() < 1e-8);
        assert!(span[usize::from(vertical)] > 1.5);
        assert!(span[usize::from(!vertical)] < 0.13);
        assert!((lo + hi).xy().norm() < 1e-8);
    }
}
