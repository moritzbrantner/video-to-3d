//! When an editable layer leaves the original photo, recover the exposed
//! surface from other fitting images. Infer missing colour within that tile.
use super::*;
use crate::object_identity::ObservationIndex;

pub(in crate::room_layout) fn detach(
    atlas: &mut Value,
    tile: usize,
    (lo, hi): (V, V),
    fitting: &[(FrameCamera, &SemanticObservation, &SemanticObservation)],
    request: &ReconstructionRequest,
) -> Option<Value> {
    let primary = atlas["primary_frames"].get(tile)?.as_u64()? as usize;
    let (cam, obs, _) = fitting.iter().find(|(c, _, _)| c.frame_index == primary)?;
    let region = ObservationIndex::new(obs);
    let [a, b, _, d] = Solid::sides().nth(tile)?;
    let corners = Solid::box_vertices((hi + lo) * 0.5, hi - lo);
    let a = V::from(corners[a as usize]);
    let u = V::from(corners[b as usize]) - a;
    let v = V::from(corners[d as usize]) - a;
    let mut others = vec![];
    for (camera, part, root) in fitting.iter().filter(|(c, _, _)| c.frame_index != primary) {
        others.push((
            camera,
            ObservationIndex::new(part),
            ObservationIndex::new(root),
        ));
    }
    let png = atlas["png"]
        .as_array()?
        .iter()
        .map(|v| u8::try_from(v.as_u64()?).ok())
        .collect::<Option<Vec<_>>>()?;
    let rgb = crate::scene_artifacts::decode_png_rgb8_with_cancel(
        &png,
        WIDTH as u32,
        HEIGHT as u32,
        || false,
    )
    .ok()?;
    let mut pixels = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .map(|&[r, g, b]| [r, g, b, 255])
        .collect::<Vec<_>>();
    let (x0, y0) = (tile % 3 * TILE, tile / 3 * TILE);
    let rows = || (y0..y0 + TILE).map(|row| row * WIDTH + x0..row * WIDTH + x0 + TILE);
    let mut face = rows()
        .flat_map(|r| pixels[r].iter().copied())
        .collect::<Vec<_>>();
    let mut removed = 0;
    let mut matched = 0;
    let mut samples = vec![];
    for (i, pixel) in face.iter_mut().enumerate() {
        let point = (a + u * tile_coord(i % TILE) + v * tile_coord(i / TILE)).into();
        if !project(cam, point).is_some_and(|(uv, _)| region.contains(uv)) {
            continue;
        }
        removed += 1;
        samples.clear();
        for (c, part, root) in &others {
            let Some((uv, _)) = project(c, point) else {
                continue;
            };
            let image = &request.frames[c.frame_index];
            let [x, y] = uv;
            if x < 0.
                || y < 0.
                || x >= image.width as f64
                || y >= image.height as f64
                || part.contains(uv)
            {
                continue;
            }
            let k = y as usize * image.width as usize + x as usize;
            if !root.contains(uv) {
                continue;
            }
            samples.push(image.rgba[k * 4..k * 4 + 3].try_into().ok()?);
        }
        if let Some([r, g, b]) = agreement(&samples) {
            *pixel = [r, g, b, 255];
            matched += 1;
        } else {
            pixel[3] = 0;
        }
    }
    if removed == 0 || removed * 4 > face.len() {
        return None;
    }
    fill_gaps(&mut face, TILE);
    for (range, row) in rows().zip(face.as_chunks::<TILE>().0) {
        pixels[range].copy_from_slice(row);
    }
    let encoded =
        crate::textured_glb::encode_png_rgb(WIDTH as u32, HEIGHT as u32, pixels.as_flattened())
            .ok()?;
    atlas["png"] = json!(encoded);
    Some(
        json!({"frame":primary,"tile":tile,"matched_texels":matched,"inferred_texels":removed-matched}),
    )
}

#[test]
fn repair_only_the_selected_region_and_require_two_matching_views() {
    use crate::multi_view_objects::tests::{camera, sphere_mask};
    let obs = sphere_mask(&camera(0., 0), 0);
    let hidden = sphere_mask(&camera(0., 1), 34);
    let mut root = obs.clone();
    root.bbox = [0., 0., 96., 96.];
    root.mask = None;
    let fitting = [
        (camera(0., 0), &obs, &root),
        (camera(0., 1), &hidden, &root),
        (camera(0., 2), &hidden, &root),
    ];
    let request = ReconstructionRequest {
        frames: (0..3)
            .map(|_| crate::FrameInput {
                width: 96,
                height: 96,
                rgba: vec![55; 96 * 96 * 4],
            })
            .collect(),
        options: Default::default(),
    };
    let bounds = (V::new(-1., -1., 3.), V::new(1., 1., 3.2));
    let png = crate::textured_glb::encode_png_rgb(
        WIDTH as u32,
        HEIGHT as u32,
        vec![[80u8, 100, 120, 255]; WIDTH * HEIGHT].as_flattened(),
    )
    .unwrap();
    let mut atlas = json!({"primary_frames":[null,null,null,null,0,null],"png":png});
    assert!(detach(&mut atlas, 4, bounds, &fitting[1..], &request).is_none());
    for views in [2, 3] {
        let receipt = detach(&mut atlas, 4, bounds, &fitting[..views], &request).unwrap();
        let data: Vec<u8> = serde_json::from_value(atlas["png"].clone()).unwrap();
        let rgb = crate::scene_artifacts::decode_png_rgb8_with_cancel(
            &data,
            WIDTH as u32,
            HEIGHT as u32,
            || false,
        )
        .unwrap();
        let pixel = |x: usize, y: usize| &rgb[3 * (y * WIDTH + x)..3 * (y * WIDTH + x + 1)];
        let center = 3 * TILE / 2;
        assert_eq!(
            pixel(center, center),
            if views == 3 {
                &[55; 3]
            } else {
                &[80, 100, 120]
            }
        );
        assert_eq!(receipt["matched_texels"].as_u64().unwrap() > 0, views == 3);
        assert_eq!(receipt["inferred_texels"].as_u64().unwrap() > 0, views == 2);
        assert_eq!(pixel(center, TILE + 5), &[80, 100, 120]);
        assert_eq!(pixel(center, TILE / 2), &[80, 100, 120]);
    }
}
