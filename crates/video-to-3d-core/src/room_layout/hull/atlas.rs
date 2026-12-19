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

// Spread color only within this face. At coarser scales, larger gaps
// inherit the surrounding tones without copying isolated sharp details.
// Alpha records whether a texel has a source at the current resolution.
fn fill_gaps(tile: &mut [[u8; 4]], side: usize) {
    if side <= 1 || tile.iter().all(|p| p[3] != 0) {
        return;
    }
    let half = side / 2;
    let mut coarse = vec![[0u8; 4]; half * half];
    for y in 0..half {
        for x in 0..half {
            let i = 2 * (y * side + x);
            let mut sum = [0usize; 3];
            let mut count = 0;
            for j in [i, i + 1, i + side, i + side + 1] {
                if tile[j][3] > 0 {
                    for (dst, src) in sum.iter_mut().zip(tile[j]) {
                        *dst += usize::from(src);
                    }
                    count += 1;
                }
            }
            if count != 0 {
                let rgb = sum.map(|c| (c / count) as u8);
                coarse[y * half + x] = [rgb[0], rgb[1], rgb[2], 255];
            }
        }
    }
    fill_gaps(&mut coarse, half);
    for (i, p) in tile.iter_mut().enumerate() {
        if p[3] != 0 {
            continue;
        }
        let (x, y) = (i % side, i / side);
        let adjacent = |v: usize| {
            if v.is_multiple_of(2) {
                (v / 2).saturating_sub(1)
            } else {
                (v / 2 + 1).min(half - 1)
            }
        };
        let base = coarse[y / 2 * half + x / 2];
        let right = coarse[y / 2 * half + adjacent(x)];
        let below = coarse[adjacent(y) * half + x / 2];
        let corner = coarse[adjacent(y) * half + adjacent(x)];
        for k in 0..4 {
            p[k] = ((9 * u16::from(base[k])
                + 3 * u16::from(right[k])
                + 3 * u16::from(below[k])
                + u16::from(corner[k])
                + 8)
                / 16) as u8;
        }
    }
}

pub(super) fn paint(
    vertices: &[[f64; 3]],
    views: &[View],
    cameras: &[FrameCamera],
    masks: &[mv::View<'_>],
    request: &ReconstructionRequest,
    partial_axis: Option<usize>,
) -> Result<Value, String> {
    let partial = partial_axis.is_some();
    let upright = partial_axis.is_some_and(|k| k != 2);
    let source = |i: usize| Source {
        view: &views[i],
        camera: &cameras[i],
        mask: &masks[i],
        image: &request.frames[views[i].frame],
    };
    let held = source(views.len() / 2);
    let sources: Vec<_> = (0..views.len())
        .filter(|&i| i != views.len() / 2)
        .map(source)
        .collect();
    let mut corrections = vec![];
    let mut inferred = None;
    let mut filled = false;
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
        let glancing = |s: &Source<'_>| {
            let ray = s.view.eye - (a + (u + v) * 0.5);
            u.cross(&v).normalize().dot(&ray.normalize()) < 0.4
        };
        let top = partial_axis == Some(2) && u.cross(&v).normalize().z > 0.95;
        let compare = !partial
            && u.cross(&v).normalize().z > 0.95
            && ranked.len() >= 3
            && glancing(ranked[0].1)
            && held.quality(a, u, v) > 0.;
        let mut comparison = Comparison::default();
        let mut samples = Vec::new();
        let mut tile_pixels = vec![];
        for y in 0..TILE {
            for x in 0..TILE {
                let p = a + u * coord(x) + v * coord(y);
                samples.clear();
                for &(_, s) in &ranked {
                    if let Some(rgb) = s.color(p) {
                        samples.push(rgb);
                        if !compare && !top && !upright {
                            break;
                        }
                    }
                }
                let Some(&original) = samples.first() else {
                    continue;
                };
                if upright {
                    if let Some(tone) = agreement(&samples) {
                        tile_pixels.push(((y0 + y) * WIDTH + x0 + x, tone, original));
                    }
                    continue;
                }
                if top {
                    // Ignore a lone glimpse at a silhouette edge. Keep
                    // channel values together when choosing a median.
                    if samples.len() >= 2 {
                        samples.sort_by_key(|s| s.iter().map(|&x| u16::from(x)).sum::<u16>());
                        tile_pixels.push((
                            (y0 + y) * WIDTH + x0 + x,
                            samples[samples.len() / 2],
                            original,
                        ));
                    }
                    continue;
                }
                let mut proposed = original;
                if samples.len() >= 2 {
                    proposed = diffuse(&mut samples);
                    if (BORDER..TILE - BORDER).contains(&x) && (BORDER..TILE - BORDER).contains(&y)
                    {
                        if let Some(check) = held.color(p) {
                            comparison.record(original, proposed, check);
                        }
                    }
                }
                tile_pixels.push(((y0 + y) * WIDTH + x0 + x, original, proposed));
            }
        }
        if upright {
            // Very sparse agreement is insufficient to identify markings.
            // Use the common fallback for the entire unknown face.
            let Some(tone) = dominant(&tile_pixels) else {
                continue;
            };
            for pixel in &mut tile_pixels {
                for (channel, mid) in pixel.1.iter_mut().zip(tone) {
                    *channel = (*channel).clamp(mid.saturating_sub(14), mid.saturating_add(14));
                }
            }
            for row in y0..y0 + TILE {
                pixels[row * WIDTH + x0..row * WIDTH + x0 + TILE]
                    .fill([tone[0], tone[1], tone[2], 255]);
            }
        }
        if top {
            inferred = uniform_finish(&tile_pixels);
        }
        let improve = comparison.improves();
        if improve {
            corrections.push(json!({"face":tile,"checked":comparison.checked,
                "before":comparison.before as f64/(3*comparison.checked) as f64,
                "after":comparison.after as f64/(3*comparison.checked) as f64}));
        }
        for (index, original, proposed) in tile_pixels {
            let rgb = if improve { proposed } else { original };
            pixels[index] = [rgb[0], rgb[1], rgb[2], 255];
            for i in 0..3 {
                sums[i] += usize::from(rgb[i]);
            }
            observed += 1;
        }
        if top && inferred.is_none() {
            let rows = || (y0..y0 + TILE).map(|row| row * WIDTH + x0..row * WIDTH + x0 + TILE);
            let mut tile = rows()
                .flat_map(|r| pixels[r].iter().copied())
                .collect::<Vec<_>>();
            let known = tile.iter().filter(|p| p[3] > 0).count();
            if (TILE * TILE / 8..TILE * TILE).contains(&known) {
                fill_gaps(&mut tile, TILE);
                for (range, row) in rows().zip(tile.as_chunks::<TILE>().0) {
                    pixels[range].copy_from_slice(row);
                }
                filled = true;
            }
        }
    }
    if observed == 0 {
        return Err("No visible face inside fitting masks".into());
    }
    let mean = inferred.unwrap_or_else(|| sums.map(|v| (v / observed) as u8));
    for p in &mut pixels {
        if p[3] == 0 {
            *p = [mean[0], mean[1], mean[2], 255];
        } else if let Some(tone) = inferred {
            for k in 0..3 {
                p[k] = p[k].clamp(tone[k].saturating_sub(20), tone[k].saturating_add(20));
            }
        }
    }
    let png =
        crate::textured_glb::encode_png_rgb(WIDTH as u32, HEIGHT as u32, pixels.as_flattened())?;
    let mut result =
        json!({"uv":uv,"png":png,"primary_frames":source_frames,"reduced_glare":corrections});
    if partial {
        result["inferred_finish"] = json!(upright || filled || inferred.is_some());
    }
    Ok(result)
}

// A second view must agree before a texel on an inferred panel
// can be painted. A single foreground leak must not paint the back.
fn agreement(samples: &[[u8; 3]]) -> Option<[u8; 3]> {
    let mut best = None;
    let mut count = 1;
    for rgb in samples {
        let n = samples
            .iter()
            .filter(|other| (0..3).all(|k| rgb[k].abs_diff(other[k]) <= 22))
            .count();
        if n > count {
            best = Some(*rgb);
            count = n;
        }
    }
    best
}

fn dominant(samples: &[(usize, [u8; 3], [u8; 3])]) -> Option<[u8; 3]> {
    if samples.len() < TILE * TILE / 32 {
        return None;
    }
    Some([0, 1, 2].map(|k| {
        let mut channel = samples.iter().map(|s| s.1[k]).collect::<Vec<_>>();
        let i = channel.len() / 2;
        *channel.select_nth_unstable(i).1
    }))
}

// A mostly uniform surface can be completed through small gaps
// without copying the foreground objects onto its edges and underside.
fn uniform_finish(samples: &[(usize, [u8; 3], [u8; 3])]) -> Option<[u8; 3]> {
    let n = samples.len();
    if n < TILE * TILE / 8 {
        return None;
    }
    let mut tone = [0; 3];
    for k in 0..3 {
        let mut channel = samples.iter().map(|s| s.1[k]).collect::<Vec<_>>();
        channel.sort_unstable();
        // Median absolute deviation tolerates one-sided contamination
        // from shadows without flattening a two-tone surface.
        let median = channel[n / 2];
        let close = channel.iter().filter(|v| v.abs_diff(median) <= 24).count();
        if close <= n / 2 {
            return None;
        }
        tone[k] = median;
    }
    Some(tone)
}

// A reflected window moves across a polished face as the camera moves.
// Estimate the diffuse color from the darker fitting samples, keeping RGB
// together. The reserved image may veto the candidate but never paints it.
fn diffuse(samples: &mut [[u8; 3]]) -> [u8; 3] {
    samples.sort_by_key(|rgb| rgb.iter().map(|&x| u16::from(x)).sum::<u16>());
    samples[samples.len() / 5]
}

#[derive(Default)]
struct Comparison {
    checked: usize,
    before: u64,
    after: u64,
}

impl Comparison {
    fn record(&mut self, original: [u8; 3], proposed: [u8; 3], reference: [u8; 3]) {
        let error = |rgb: [u8; 3]| {
            (0..3)
                .map(|i| u64::from(rgb[i].abs_diff(reference[i])))
                .sum::<u64>()
        };
        self.checked += 1;
        self.before += error(original);
        self.after += error(proposed);
    }
    fn improves(&self) -> bool {
        self.checked >= TILE * TILE / 5
            && self.after * 10 < self.before * 9
            && self.after + 3 * (self.checked as u64) < self.before
    }
}

// Reuse the six rectified views after clipping the face outline. A bevel
// projects onto the tile whose normal is closest to its physical normal.
pub(super) fn project_tiles(corners: &[[f64; 3]], mesh: &mv::HullMesh) -> Vec<[f64; 2]> {
    let lo = V::from(corners[0]);
    let size = V::from(corners[7]) - lo;
    let mut uv = vec![];
    for face in &mesh.triangles {
        let [a, b, c] = face.map(|i| V::from(mesh.vertices[i as usize]));
        let n = (b - a).cross(&(c - a));
        let k = n.iamax();
        let tile = k * 2 + usize::from(n[k] > 0.);
        let coords = tile_uv(tile, TILE, BORDER);
        let (u, v) = ((k + 1) % 3, (k + 2) % 3);
        for p in [a, b, c] {
            let q = (p - lo).component_div(&size);
            let xy = if n[k] > 0. {
                [q[u], q[v]]
            } else {
                [q[v], q[u]]
            };
            uv.push(std::array::from_fn(|i| {
                coords[0][i] + xy[i].clamp(0., 1.) * (coords[2][i] - coords[0][i])
            }));
        }
    }
    uv
}

// Transfer the original face highlight to its own editable child. Fill
// its footprint from the two flanks in the same rectified tile so moving
// the child does not expose a baked duplicate. Source frames stay intact.
pub(in crate::room_layout) fn separate(
    atlas: &mut Value,
    tile: usize,
    mut edit: impl FnMut(usize, &mut [[u8; 3]]),
) -> Option<()> {
    atlas["primary_frames"].get(tile)?.as_u64()?;
    let bytes = atlas["png"]
        .as_array()?
        .iter()
        .map(|n| u8::try_from(n.as_u64()?).ok())
        .collect::<Option<Vec<_>>>()?;
    let mut rgb = crate::scene_artifacts::decode_png_rgb8_with_cancel(
        &bytes,
        WIDTH as u32,
        HEIGHT as u32,
        || false,
    )
    .ok()?;
    let (data, _) = rgb.as_chunks_mut::<3>();
    let side = TILE - 2 * BORDER;
    let offset = (tile / 3 * TILE + BORDER) * WIDTH + tile % 3 * TILE + BORDER;
    let rows = || (0..side).map(|y| offset + y * WIDTH..offset + y * WIDTH + side);
    let mut face = rows()
        .flat_map(|row| data[row].iter().copied())
        .collect::<Vec<_>>();
    edit(side, &mut face);
    for (row, src) in rows().zip(face.chunks_exact(side)) {
        data[row].copy_from_slice(src);
    }
    let rgba = data
        .iter()
        .map(|&[r, g, b]| [r, g, b, 255])
        .collect::<Vec<_>>();
    atlas["png"] = json!(crate::textured_glb::encode_png_rgb(
        WIDTH as u32,
        HEIGHT as u32,
        rgba.as_flattened()
    )
    .ok()?);
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn color_pyramid_only_completes_unknown_pixels() {
        let mut tile = [[0; 4]; 64];
        fill_gaps(&mut tile, 8);
        assert!(tile.iter().all(|p| p[3] == 0));
        tile[0] = [255, 0, 0, 255];
        tile[63] = [0, 0, 255, 255];
        fill_gaps(&mut tile, 8);
        assert_eq!(tile[0], [255, 0, 0, 255]);
        assert_eq!(tile[63], [0, 0, 255, 255]);
        assert!(tile.iter().all(|p| p[3] == 255 && p[1] == 0));
        assert!(tile[1][0] > tile[62][0]);
    }

    #[test]
    fn a_single_foreground_color_cannot_paint_a_panel() {
        assert_eq!(agreement(&[[0; 3], [200; 3]]), None);
        assert_eq!(agreement(&[[12; 3], [170; 3], [175; 3]]), Some([170; 3]));
    }

    #[test]
    fn uniform_tone_requires_a_visible_majority() {
        let n = TILE * TILE / 8;
        let mut pixels = vec![(0, [180, 190, 200], [0; 3]); n];
        assert_eq!(uniform_finish(&pixels[..n - 1]), None);
        pixels[..n / 3].fill((0, [10, 20, 30], [0; 3]));
        assert_eq!(uniform_finish(&pixels), Some([180, 190, 200]));
        pixels[..n / 2].fill((0, [10, 20, 30], [0; 3]));
        assert_eq!(uniform_finish(&pixels), None);
    }

    #[test]
    fn changing_highlights_need_independent_improvement_over_enough_area() {
        let mut samples = [
            [250, 245, 240],
            [40, 30, 20],
            [55, 38, 33],
            [43, 37, 35],
            [210, 202, 240],
        ];
        let original = samples[0];
        let proposed = diffuse(&mut samples);
        assert_eq!(proposed, [43, 37, 35]);
        let mut comparison = Comparison::default();
        comparison.record(original, proposed, [44, 35, 34]);
        assert!(!comparison.improves());
        for _ in 0..TILE * TILE / 5 {
            comparison.record(original, proposed, [44, 35, 34]);
        }
        assert!(comparison.improves());
        for _ in 0..TILE * TILE / 2 {
            comparison.record(original, proposed, original);
        }
        assert!(!comparison.improves());
    }
}
