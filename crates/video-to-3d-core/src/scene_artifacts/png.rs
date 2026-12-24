//! Reading a texture sidecar: a complete 8-bit RGB PNG and nothing that renders
//! differently.

use super::surface_textures::MAX_TEXTURE_PIXELS;

/// Check that `png` is a complete, decodable 8-bit RGB, non-interlaced PNG of
/// `width` × `height`: signature, a single IHDR first, every chunk CRC, at
/// most one PLTE before the pixel data, no unknown critical chunks, no
/// ancillary chunk outside the textual and timestamp ones in
/// [`TRUSTED_ANCILLARY_PNG_CHUNKS`] (any other, known or unknown, may change
/// how the RGB samples render), contiguous IDAT chunks of at most [`max_encoded_png_data`] bytes in total, IEND last, and a zlib
/// stream inflating to exactly one filter byte (0..=4) plus `3 · width` bytes
/// per row.
pub fn validate_png_rgb8(png: &[u8], width: u32, height: u32) -> Result<(), String> {
    decode_png_rgb8_with_cancel(png, width, height, || false).map(drop)
}

/// [`validate_png_rgb8`] that also returns the decoded, unfiltered RGB
/// pixels (row-major, `3 · width` bytes per row), inflating in bounded chunks
/// and polling `is_canceled` between them.
pub(crate) fn decode_png_rgb8_with_cancel(
    png: &[u8],
    width: u32,
    height: u32,
    mut is_canceled: impl FnMut() -> bool,
) -> Result<Vec<u8>, String> {
    if u64::from(width) * u64::from(height) > MAX_TEXTURE_PIXELS {
        return Err(format!(
            "a {width}x{height} texture exceeds the {MAX_TEXTURE_PIXELS}-pixel limit"
        ));
    }
    if !is_png_rgb8(png, width, height) {
        return Err(format!("not a {width}x{height} 8-bit RGB PNG"));
    }
    let row = (width as usize)
        .checked_mul(3)
        .and_then(|bytes| bytes.checked_add(1))
        .ok_or("PNG row size overflows")?;
    let expected = row
        .checked_mul(height as usize)
        .ok_or("PNG image size overflows")?;
    let encoded_limit = max_encoded_png_data(expected);
    let mut cursor = 8;
    // IDAT chunks are contiguous, so they span one byte range of the file;
    // inflation streams their payloads from there instead of copying them.
    let mut idat_span: Option<(usize, usize)> = None;
    let mut idat_bytes = 0_usize;
    let mut seen_idat = false;
    let mut idat_ended = false;
    let mut first = true;
    let mut seen_plte = false;
    loop {
        let header = png.get(cursor..cursor + 8).ok_or("PNG ends before IEND")?;
        let length = u32::from_be_bytes(header[..4].try_into().unwrap()) as usize;
        let kind = &header[4..8];
        let end = cursor
            .checked_add(12)
            .and_then(|end| end.checked_add(length))
            .filter(|end| *end <= png.len())
            .ok_or("PNG chunk exceeds the file")?;
        let data = &png[cursor + 8..cursor + 8 + length];
        let crc = u32::from_be_bytes(png[end - 4..end].try_into().unwrap());
        if crc32fast::hash(&png[cursor + 4..cursor + 8 + length]) != crc {
            return Err(format!(
                "PNG chunk {} has a wrong CRC",
                String::from_utf8_lossy(kind)
            ));
        }
        if first != (kind == b"IHDR") {
            return Err(if first {
                "PNG does not start with IHDR".into()
            } else {
                "PNG repeats IHDR".into()
            });
        }
        first = false;
        match kind {
            b"IHDR" => {}
            b"PLTE" => {
                // A suggested palette is allowed for truecolour images, once
                // and before the pixel data.
                if seen_plte || seen_idat {
                    return Err("PNG PLTE is repeated or follows IDAT".into());
                }
                if data.is_empty() || !data.len().is_multiple_of(3) || data.len() > 256 * 3 {
                    return Err("PNG PLTE must hold 1 to 256 RGB entries".into());
                }
                seen_plte = true;
            }
            b"IDAT" => {
                if idat_ended {
                    return Err("PNG IDAT chunks are not contiguous".into());
                }
                seen_idat = true;
                idat_bytes = idat_bytes.saturating_add(length);
                if idat_bytes > encoded_limit {
                    return Err(format!(
                        "PNG pixel data exceeds the {encoded_limit}-byte encoded limit of a {width}x{height} image"
                    ));
                }
                let start = idat_span.map_or(cursor, |(start, _)| start);
                idat_span = Some((start, end));
            }
            b"IEND" => {
                if !data.is_empty() {
                    return Err("PNG IEND carries data".into());
                }
                if end != png.len() {
                    return Err("PNG has data after IEND".into());
                }
                break;
            }
            _ if kind[0].is_ascii_uppercase() => {
                return Err(format!(
                    "PNG has an unknown critical chunk {}",
                    String::from_utf8_lossy(kind)
                ));
            }
            _ if !TRUSTED_ANCILLARY_PNG_CHUNKS.contains(&kind) => {
                return Err(format!(
                    "PNG has a {} chunk, which may change how its RGB samples render",
                    String::from_utf8_lossy(kind)
                ));
            }
            _ => {
                if seen_idat {
                    idat_ended = true;
                }
            }
        }
        cursor = end;
    }
    let (idat_start, idat_end) = idat_span.ok_or("PNG has no IDAT chunk")?;
    let raw = inflate_zlib_exact(
        png_chunk_payloads(&png[idat_start..idat_end]),
        expected,
        &mut is_canceled,
    )?;
    if raw.chunks_exact(row).any(|line| line[0] > 4) {
        return Err("PNG pixel stream does not match the declared image".into());
    }
    // Undo the per-row filters (3 bytes per pixel).
    let stride = row - 1;
    let mut pixels = vec![0_u8; stride * height as usize];
    for (y, line) in raw.chunks_exact(row).enumerate() {
        if is_canceled() {
            return Err("PNG decoding was canceled".into());
        }
        let (done, rest) = pixels.split_at_mut(y * stride);
        let previous = (y > 0).then(|| &done[(y - 1) * stride..]);
        let current = &mut rest[..stride];
        for x in 0..stride {
            let left = if x >= 3 { current[x - 3] } else { 0 };
            let up = previous.map_or(0, |previous| previous[x]);
            let up_left = match previous {
                Some(previous) if x >= 3 => previous[x - 3],
                _ => 0,
            };
            let predictor = match line[0] {
                0 => 0,
                1 => left,
                2 => up,
                3 => ((u16::from(left) + u16::from(up)) / 2) as u8,
                _ => paeth(left, up, up_left),
            };
            current[x] = line[x + 1].wrapping_add(predictor);
        }
    }
    Ok(pixels)
}

/// The only ancillary chunks a texture sidecar may carry: textual metadata
/// and the modification time, which never change how the samples render.
/// Every other ancillary chunk, known or unknown, is rejected: transparency,
/// color management, EXIF orientation, background, significant bits, APNG
/// animation (extra frames that replace the IDAT image on display) and
/// whatever later extensions define may all render the same RGB samples
/// differently, so a PNG carrying one is not proven equal to another by
/// equal decoded IDAT.
const TRUSTED_ANCILLARY_PNG_CHUNKS: [&[u8]; 4] = [b"tEXt", b"zTXt", b"iTXt", b"tIME"];

/// Largest total IDAT payload accepted for an image whose zlib stream must
/// inflate to `decoded` bytes: zlib's conservative deflate bound (worst-case
/// expansion of stored or fixed-Huffman blocks plus the zlib wrapper) and
/// 1 KiB of slack, so uncompressed encodings of real images still pass.
fn max_encoded_png_data(decoded: usize) -> usize {
    decoded
        .saturating_add(decoded.div_ceil(8))
        .saturating_add(decoded.div_ceil(64))
        .saturating_add(11 + 1024)
}

/// Payloads of the consecutive, already validated chunks in `chunks`.
fn png_chunk_payloads(mut chunks: &[u8]) -> impl Iterator<Item = &[u8]> {
    std::iter::from_fn(move || {
        let length = u32::from_be_bytes(chunks.get(..4)?.try_into().ok()?) as usize;
        let data = chunks.get(8..8 + length)?;
        chunks = &chunks[12 + length..];
        Some(data)
    })
}

fn paeth(left: u8, up: u8, up_left: u8) -> u8 {
    let estimate = i16::from(left) + i16::from(up) - i16::from(up_left);
    let (a, b, c) = (
        (estimate - i16::from(left)).abs(),
        (estimate - i16::from(up)).abs(),
        (estimate - i16::from(up_left)).abs(),
    );
    if a <= b && a <= c {
        left
    } else if b <= c {
        up
    } else {
        up_left
    }
}

/// Inflate a zlib stream, split across `parts` (the IDAT payloads, borrowed
/// in place), that must produce exactly `expected` bytes, feeding it in
/// bounded chunks and polling `is_canceled` between them.
fn inflate_zlib_exact<'a>(
    parts: impl Iterator<Item = &'a [u8]>,
    expected: usize,
    is_canceled: &mut impl FnMut() -> bool,
) -> Result<Vec<u8>, String> {
    use miniz_oxide::inflate::stream::{inflate, InflateState};
    use miniz_oxide::{DataFormat, MZFlush, MZStatus};
    const CHUNK: usize = 1 << 16;
    let mismatch = || "PNG pixel stream does not inflate to the declared size".to_owned();
    let mut state = InflateState::new_boxed(DataFormat::Zlib);
    // Output grows with what actually inflates (never from the declared size
    // alone), one scratch chunk at a time.
    let mut out = Vec::new();
    let mut scratch = vec![0_u8; CHUNK];
    let mut pieces = parts.flat_map(|part| part.chunks(CHUNK));
    let mut input = pieces.next().unwrap_or_default();
    loop {
        if is_canceled() {
            return Err("PNG decoding was canceled".into());
        }
        // Finish on the first call requires the entire output to fit in
        // scratch, even when a tiny IDAT expands to many chunks. Stream
        // until the decoder reports the end of the zlib stream instead.
        let result = inflate(&mut state, input, &mut scratch, MZFlush::None);
        input = &input[result.bytes_consumed..];
        if out.len() + result.bytes_written > expected {
            return Err(mismatch());
        }
        out.extend_from_slice(&scratch[..result.bytes_written]);
        match result.status {
            Ok(MZStatus::StreamEnd) => break,
            Ok(_) if result.bytes_consumed > 0 || result.bytes_written > 0 => {}
            _ => return Err(mismatch()),
        }
        if input.is_empty() {
            input = pieces.next().unwrap_or_default();
        }
    }
    // Exactly one complete zlib stream: no trailing data after it.
    if out.len() != expected || !input.is_empty() || pieces.next().is_some() {
        return Err(mismatch());
    }
    Ok(out)
}

/// Whether `header` (at least the first 33 bytes of a file) starts a PNG
/// whose IHDR declares an 8-bit RGB, non-interlaced image of these dimensions.
pub fn is_png_rgb8(header: &[u8], width: u32, height: u32) -> bool {
    width > 0
        && height > 0
        && header.len() >= 33
        && header.starts_with(b"\x89PNG\r\n\x1a\n")
        && header[8..12] == 13_u32.to_be_bytes()
        && &header[12..16] == b"IHDR"
        && header[16..20] == width.to_be_bytes()
        && header[20..24] == height.to_be_bytes()
        && header[24..29] == [8, 2, 0, 0, 0]
}
