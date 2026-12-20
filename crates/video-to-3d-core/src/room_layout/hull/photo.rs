//! Preserve source detail inside curved triangles without changing topology.
//! Each patch uses a single fitting view. Unseen regions retain the original
//! interpolated vertex colors with corrections at shared corners.
use super::*;
use crate::object_identity::project;

const TILE: usize = 10;
const SIDE: f64 = (TILE - 3) as f64;

struct Photo<'a> {
    camera: &'a FrameCamera,
    mask: &'a mv::View<'a>,
    image: &'a crate::FrameInput,
}

impl Photo<'_> {
    fn quality(&self, points: [V; 3], depth: &[f64]) -> f64 {
        let [a, b, c] = points;
        let center = (a + b + c) / 3.;
        let visible = |p: V| {
            self.mask
                .depth_pair(p.into(), depth)
                .is_some_and(|(z, nearest)| (z - nearest).abs() <= 0.005 * nearest)
        };
        if !visible(center) || !points.into_iter().all(visible) {
            return 0.;
        }
        // A projected triangle smaller than one image pixel has no
        // detail inside it to add over interpolated vertex colors.
        let [Some((pa, _)), Some((pb, _)), Some((pc, _))] =
            points.map(|p| project(self.camera, p.into()))
        else {
            return 0.;
        };
        let pixels =
            ((pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])).abs() * 0.5;
        if pixels < 1. {
            return 0.;
        }
        let Some(([x, y], z)) = project(self.camera, center.into()) else {
            return 0.;
        };
        let [u, v] = self.camera.principal_point;
        let f = self.camera.focal_pixels;
        let ray = V::new(x - u, y - v, f).normalize();
        let normal = (b - a).cross(&(c - a));
        let rotation = M::from_row_slice(&self.camera.rotation);
        let incidence = (rotation * normal).dot(&ray).abs() / normal.norm().max(1e-14);
        if incidence < 0.20 {
            return 0.;
        }
        incidence * f / z
    }

    fn sample(&self, p: V) -> Option<[u8; 3]> {
        let ([x, y], _) = project(self.camera, p.into())?;
        let (w, h) = (self.image.width as usize, self.image.height as usize);
        if x < 0.5 || y < 0.5 || x >= w as f64 - 0.5 || y >= h as f64 - 0.5 {
            return None;
        }
        let (x, y) = (x - 0.5, y - 0.5);
        let i = y as usize * w + x as usize;
        let indices = [i, i + 1, i + w, i + w + 1];
        if !indices.iter().all(|&j| self.mask.pixels()[j]) {
            return None;
        }
        let (u, v) = (x.fract(), y.fract());
        let weights = [(1. - u) * (1. - v), u * (1. - v), (1. - u) * v, u * v];
        Some(std::array::from_fn(|channel| {
            indices
                .into_iter()
                .zip(weights)
                .map(|(j, t)| f64::from(self.image.rgba[j * 4 + channel]) * t)
                .sum::<f64>()
                .round() as u8
        }))
    }
}

fn sources(
    vertices: &[[f64; 3]],
    faces: &[[u32; 3]],
    colors: &[[u8; 3]],
    photos: &[Photo<'_>],
) -> Vec<Option<usize>> {
    let mut best = vec![(0., None); faces.len()];
    for (index, photo) in photos.iter().enumerate() {
        let depth = photo.mask.surface_depth(vertices, faces);
        let mut votes = vec![(0., 0usize); vertices.len()];
        let scores = faces
            .iter()
            .map(|face| {
                let points = face.map(|i| V::from(vertices[i as usize]));
                let quality = photo.quality(points, &depth);
                if quality == 0. {
                    return 0.;
                }
                // Suppress highlights and projections that disagree with the
                // visibility-filtered colors already measured across views.
                let mut error = 0.;
                for (&j, p) in face.iter().zip(points) {
                    let Some(rgb) = photo.sample(p) else {
                        return 0.;
                    };
                    for (observed, expected) in rgb.into_iter().zip(colors[j as usize]) {
                        error += f64::from(observed.abs_diff(expected));
                    }
                }
                let score = quality / (1. + (error / (9. * 24.)).powi(2));
                for &j in face {
                    let (sum, n) = &mut votes[j as usize];
                    *sum += score;
                    *n += 1;
                }
                score
            })
            .collect::<Vec<_>>();
        // Encourage a common source across adjacent triangles. Never extend
        // a camera across a visibility or silhouette boundary.
        for ((face, current), quality) in faces.iter().zip(&mut best).zip(scores) {
            if quality == 0. {
                continue;
            }
            let neighborhood = face
                .iter()
                .map(|&j| {
                    let (sum, n) = votes[j as usize];
                    sum / n as f64
                })
                .sum::<f64>()
                / 3.;
            let score = quality + neighborhood;
            if score > current.0 {
                *current = (score, Some(index));
            }
        }
    }
    best.into_iter().map(|(_, source)| source).collect()
}

// Average the selected observations at shared corners. Preserve detail
// inside each face by interpolating only the correction to this common color.
fn shared_colors(
    mesh: &mv::HullMesh,
    colors: &[[u8; 3]],
    photos: &[Photo<'_>],
    chosen: &[Option<usize>],
) -> Vec<V> {
    let mut samples = colors
        .iter()
        .map(|rgb| (V::from(rgb.map(f64::from)), 1.))
        .collect::<Vec<_>>();
    for (face, &source) in mesh.triangles.iter().zip(chosen) {
        for &index in face {
            let i = index as usize;
            let (sum, n) = &mut samples[i];
            let rgb = source
                .and_then(|j| photos[j].sample(V::from(mesh.vertices[i])))
                .unwrap_or(colors[i]);
            *sum += V::from(rgb.map(f64::from));
            *n += 1.;
        }
    }
    samples.into_iter().map(|(sum, n)| sum / n).collect()
}

fn interpolate(corners: [V; 3], w: [f64; 3]) -> V {
    corners[0] * w[0] + corners[1] * w[1] + corners[2] * w[2]
}

fn weights(x: usize, y: usize) -> [f64; 3] {
    // Extend the closest edge through the gutter for bilinear filtering.
    let u = (x.saturating_sub(1) as f64 / SIDE).min(1.);
    let v = (y.saturating_sub(1) as f64 / SIDE).min(1.);
    let extra = (u + v - 1.).max(0.) * 0.5;
    [(1. - u - v).max(0.), u - extra, v - extra]
}

pub(super) fn paint(
    mesh: &mv::HullMesh,
    colors: &[[u8; 3]],
    cameras: &[FrameCamera],
    masks: &[mv::View<'_>],
    request: &ReconstructionRequest,
) -> Option<Value> {
    let count = mesh.triangles.len();
    let columns = (count as f64).sqrt().ceil() as usize;
    let width = columns * TILE;
    if width == 0 || width > 2048 {
        return None;
    }
    let photos = cameras
        .iter()
        .zip(masks)
        .enumerate()
        .filter(|(i, _)| *i != masks.len() / 2)
        .map(|(_, (camera, mask))| Photo {
            camera,
            mask,
            image: &request.frames[camera.frame_index],
        })
        .collect::<Vec<_>>();
    let chosen = sources(&mesh.vertices, &mesh.triangles, colors, &photos);
    let supported = chosen.iter().flatten().count();
    // Every face, even a fallback, needs UVs and padded texels. Keep the
    // smaller vertex-color material when most triangles lack photo detail.
    if supported * 2 <= count {
        return None;
    }
    let shared = shared_colors(mesh, colors, &photos, &chosen);
    let mut pixels = vec![[0u8; 4]; width * width];
    let mut uv = Vec::with_capacity(count * 3);
    let mut frames = BTreeMap::<usize, usize>::new();
    for (i, (face, source)) in mesh.triangles.iter().zip(chosen).enumerate() {
        let x0 = i % columns * TILE;
        let y0 = i / columns * TILE;
        for (u, v) in [(0., 0.), (SIDE, 0.), (0., SIDE)] {
            uv.push([
                (x0 as f64 + 1.5 + u) / width as f64,
                1. - (y0 as f64 + 1.5 + v) / width as f64,
            ]);
        }
        let photo = source.map(|j| &photos[j]);
        if let Some(p) = photo {
            *frames.entry(p.camera.frame_index).or_default() += 1;
        }
        let points = face.map(|j| V::from(mesh.vertices[j as usize]));
        let target = face.map(|j| shared[j as usize]);
        let correction = std::array::from_fn(|j| {
            photo
                .and_then(|p| p.sample(points[j]))
                .map_or_else(V::zeros, |rgb| target[j] - V::from(rgb.map(f64::from)))
        });
        for y in 0..TILE {
            for x in 0..TILE {
                let w = weights(x, y);
                let rgb = photo
                    .and_then(|p| p.sample(interpolate(points, w)))
                    .map_or_else(
                        || interpolate(target, w),
                        |rgb| V::from(rgb.map(f64::from)) + interpolate(correction, w),
                    )
                    .map(|x| x.round() as u8);
                pixels[(y0 + y) * width + x0 + x] = [rgb[0], rgb[1], rgb[2], 255];
            }
        }
    }
    let png =
        crate::textured_glb::encode_png_rgb(width as u32, width as u32, pixels.as_flattened())
            .ok()?;
    Some(json!({"uv":uv,"png":png,"projected":{"frames":frames,"faces":supported,"total":count}}))
}

#[cfg(test)]
mod tests;
