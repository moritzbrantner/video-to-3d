import { loadReconstructionWasm } from "./reconstruction";

/** Row-major run lengths alternating background/foreground (Rust `SemanticMask`). */
export type RleMask = { encoding?: "rle_row_major"; width: number; height: number; counts: number[] };

/** One user correction of provider detections; mirrors Rust `SemanticCorrection` (#72). */
export type DetectionCorrection =
  | { action: "relabel"; observation: string; label: string }
  | { action: "replace_mask"; observation: string; mask: RleMask }
  | { action: "associate"; observation: string; with: string }
  | { action: "detach"; observation: string }
  | { action: "reject"; observation: string };

/** Brush radius as a share of the shorter frame side. */
export const BRUSH_SHARE = 0.025;

export function decodeMask(mask: RleMask): Uint8Array {
  const pixels = new Uint8Array(mask.width * mask.height);
  let offset = 0;
  for (const [index, count] of mask.counts.entries()) {
    if (index % 2 === 1) { pixels.fill(1, offset, offset + count); }
    offset += count;
  }
  return pixels;
}

export function encodeMask(pixels: Uint8Array, width: number, height: number): RleMask {
  const counts: number[] = [];
  let value = 0;
  let run = 0;
  for (const pixel of pixels) {
    if (pixel !== value) {
      counts.push(run);
      run = 0;
      value = pixel;
    }
    run++;
  }
  counts.push(run);
  return { encoding: "rle_row_major", width, height, counts };
}

/** Pixels of the box, for observations the provider gave no mask. */
export function boxMask([x0, y0, x1, y1]: [number, number, number, number], width: number, height: number): Uint8Array {
  const pixels = new Uint8Array(width * height);
  for (let y = Math.max(0, Math.floor(y0)); y < Math.min(height, Math.ceil(y1)); y++) {
    pixels.fill(1, y * width + Math.max(0, Math.floor(x0)), y * width + Math.min(width, Math.ceil(x1)));
  }
  return pixels;
}

export function paint(pixels: Uint8Array, width: number, height: number, x: number, y: number, radius: number, value: 0 | 1) {
  for (let row = Math.max(0, Math.floor(y - radius)); row <= Math.min(height - 1, Math.ceil(y + radius)); row++) {
    for (let column = Math.max(0, Math.floor(x - radius)); column <= Math.min(width - 1, Math.ceil(x + radius)); column++) {
      if ((column - x) ** 2 + (row - y) ** 2 <= radius * radius) { pixels[row * width + column] = value; }
    }
  }
}

/**
 * Applies the corrections to the provider detections with the Rust review
 * semantics. Returns the versioned corrections document (for `video-to-3d
 * review`) and the reviewed detections; the provider document is unchanged.
 */
export async function reviewDetections(provider: string, corrections: DetectionCorrection[]) {
  const wasm = await loadReconstructionWasm();
  const [document, inventory] = wasm.review_semantic_inventory(provider, JSON.stringify(corrections));
  return { document, inventory };
}
