//! Rectify the best-supported view of each planar face into a padded UV
//! tile. Keep a single source across a face to avoid smearing narrow details.
use super::{planar::Solid, *};
use crate::object_identity::project;

const TILE: usize = 256;
const BORDER: usize = 4;
const WIDTH: usize = TILE * 3;
const HEIGHT: usize = TILE * 2;

struct Source<'a> {
    view: &'a View,
    camera: &'a FrameCamera,
    mask: &'a mv::View<'a>,
    image: &'a crate::FrameInput,
}

impl Source<'_> {
    fn color(&self, p: V) -> Option<[u8; 3]> {
        if !self.mask.contains(p.into()) {
            return None;
        }
        let ([x, y], _) = project(self.camera, p.into())?;
        let i = 4 * (y as usize * self.image.width as usize + x as usize);
        self.image.rgba.get(i..i + 3)?.try_into().ok()
    }
    fn quality(&self, a: V, u: V, v: V) -> f64 {
        let ray = self.view.eye - (a + (u + v) * 0.5);
        let incidence = u.cross(&v).normalize().dot(&ray.normalize());
        if incidence < 0.085 {
            return 0.;
        }
        let mut hits = 0;
        for i in 0..10 {
            for j in 0..10 {
                let p = a + u * ((f64::from(i) + 0.5) / 10.) + v * ((f64::from(j) + 0.5) / 10.);
                hits += usize::from(self.mask.contains(p.into()));
            }
        }
        let coverage = hits as f64 / 100.;
        // Penalize clipped and grazing views before rewarding magnification.
        if coverage < 0.24 {
            return 0.;
        }
        let weight = if incidence < 0.18 || coverage < 0.45 {
            0.05
        } else {
            1.
        };
        weight * coverage.powi(3) * incidence * self.view.f / ray.norm()
    }
}

pub(in crate::room_layout) fn tile_uv(tile: usize, size: usize, border: usize) -> [[f64; 2]; 6] {
    let (x0, y0) = (tile % 3 * size, tile / 3 * size);
    let side = (size - 2 * border) as f64;
    [(0., 0.), (1., 0.), (1., 1.), (0., 0.), (1., 1.), (0., 1.)].map(|(x, y)| {
        [
            ((x0 + border) as f64 + x * side) / (3 * size) as f64,
            1. - ((y0 + border) as f64 + y * side) / (2 * size) as f64,
        ]
    })
}

pub(super) fn paint(
    vertices: &[[f64; 3]],
    views: &[View],
    cameras: &[FrameCamera],
    masks: &[mv::View<'_>],
    request: &ReconstructionRequest,
) -> Result<Value, String> {
    let sources: Vec<_> = views
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != views.len() / 2)
        .map(|(i, view)| Source {
            view,
            camera: &cameras[i],
            mask: &masks[i],
            image: &request.frames[view.frame],
        })
        .collect();
    let mut pixels = vec![[0u8; 4]; WIDTH * HEIGHT];
    let mut uv = vec![];
    let mut source_frames = vec![];
    let mut sums = [0usize; 3];
    let mut observed = 0usize;
    for (tile, [a, b, _, d]) in Solid::sides().enumerate() {
        let a = V::from(vertices[a as usize]);
        let (u, v) = (
            V::from(vertices[b as usize]) - a,
            V::from(vertices[d as usize]) - a,
        );
        let (x0, y0) = (tile % 3 * TILE, tile / 3 * TILE);
        let side = (TILE - 2 * BORDER) as f64;
        uv.extend(tile_uv(tile, TILE, BORDER));
        let mut ranked: Vec<_> = sources
            .iter()
            .map(|s| (s.quality(a, u, v), s))
            .filter(|(q, _)| *q > 0.)
            .collect();
        ranked.sort_by(|x, y| y.0.total_cmp(&x.0));
        source_frames.push(ranked.first().map(|(_, s)| s.view.frame));
        if ranked.is_empty() {
            continue;
        }
        let coord = |i: usize| ((i as f64 + 0.5 - BORDER as f64) / side).clamp(0.001, 0.999);
        for y in 0..TILE {
            for x in 0..TILE {
                let p = a + u * coord(x) + v * coord(y);
                if let Some(rgb) = ranked.iter().find_map(|(_, s)| s.color(p)) {
                    pixels[(y0 + y) * WIDTH + x0 + x] = [rgb[0], rgb[1], rgb[2], 255];
                    for i in 0..3 {
                        sums[i] += usize::from(rgb[i]);
                    }
                    observed += 1;
                }
            }
        }
    }
    if observed == 0 {
        return Err("No visible face inside fitting masks".into());
    }
    let mean = sums.map(|v| (v / observed) as u8);
    for p in &mut pixels {
        if p[3] == 0 {
            *p = [mean[0], mean[1], mean[2], 255];
        }
    }
    let png =
        crate::textured_glb::encode_png_rgb(WIDTH as u32, HEIGHT as u32, pixels.as_flattened())?;
    Ok(json!({"uv":uv,"png":png,"primary_frames":source_frames}))
}
