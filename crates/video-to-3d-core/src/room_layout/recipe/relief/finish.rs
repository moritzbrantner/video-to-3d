use super::*;

// Use the actual UV orientation of the face. The two tangents exchange
// roles on the negative side of an axis.
pub(super) fn separate(
    size: P,
    swap: bool,
    side: usize,
    pixels: &mut [[u8; 3]],
    r: &Ridge,
) -> [u8; 3] {
    let scale = size / (side as f64);
    let orient = |p: P| if swap { P::new(p.y, p.x) } else { p };
    let normal = P::new(-r.axis.y, r.axis.x);
    let half_width = r.radius * 1.6 + 0.5;
    let mut samples = vec![];
    let mut updates = vec![];
    for (i, &rgb) in pixels.iter().enumerate() {
        let pos =
            orient(P::new((i % side) as f64 + 0.5, (i / side) as f64 + 0.5)).component_mul(&scale);
        let d = pos - r.center;
        let along = d.dot(&r.axis);
        let across = d.dot(&normal);
        if along.abs() > r.length * 0.5 + 1. || across.abs() > half_width {
            continue;
        }
        let sample = |sign: f64| {
            let p = pos + normal * (sign * (half_width + 1.) - across);
            let xy = orient(p.component_div(&scale));
            let x = (xy.x as usize).min(side - 1);
            let y = (xy.y as usize).min(side - 1);
            pixels[y * side + x]
        };
        let (a, b) = (sample(-1.), sample(1.));
        let t = 0.5 + across / (2. * (half_width + 1.));
        let fill = std::array::from_fn(|k| {
            (f64::from(a[k]) * (1. - t) + f64::from(b[k]) * t).round() as u8
        });
        let brightness = |color: [u8; 3]| color.into_iter().map(u16::from).sum::<u16>();
        if brightness(rgb) > brightness(fill) + 24 {
            samples.push(rgb);
        }
        updates.push((i, fill));
    }
    for (i, fill) in updates {
        pixels[i] = fill;
    }
    samples.sort_by_key(|c| c.iter().map(|&v| u16::from(v)).sum::<u16>());
    samples
        .get(samples.len() * 4 / 5)
        .copied()
        .unwrap_or([128; 3])
}

#[test]
fn separates_only_the_highlight_in_both_uv_orientations() {
    let r = Ridge {
        center: P::new(32., 12.),
        axis: P::x(),
        length: 16.,
        radius: 1.,
        support: vec![0, 1, 2],
    };
    for swap in [false, true] {
        let index = |x: usize, y: usize| if swap { x * 64 + y } else { y * 64 + x };
        let mut pixels = vec![[34, 48, 16]; 64 * 64];
        pixels[index(12, 32)] = [254; 3];
        let background = pixels.clone();
        for x in 24..40 {
            pixels[index(x, 24)] = [170, 179, 201];
        }
        let tone = separate(P::new(64., 32.), swap, 64, &mut pixels, &r);
        assert_eq!(tone, [170, 179, 201]);
        assert_eq!(pixels, background);
    }
}
