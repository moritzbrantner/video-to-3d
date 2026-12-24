import { loadReconstructionWasm, type SampledFrame } from "./reconstruction";

/**
 * In-browser Grounding DINO + SAM 2.1 object detection (#214, Atlas 8.8).
 *
 * Runs the pinned ONNX exports with Transformers.js on WebGPU over the locally
 * decoded frames; frames never leave the device. Weights are fetched on first
 * need from the pinned Hugging Face revision and kept in the browser cache, so
 * later runs reuse them. The browser has no SAM 2.1 video predictor, so it
 * hands per-frame boxes and masks to Rust, which links tracks, records gaps
 * and validates the versioned semantic inventory. Without WebGPU the result
 * is an honest `unavailable` inventory, never invented detections.
 */
export const BROWSER_OBJECT_PROVIDER = { id: "grounded-sam-browser", revision: "1" } as const;
export const BROWSER_OBJECT_MODELS = {
  detector: {
    id: "onnx-community/grounding-dino-tiny-ONNX",
    revision: "ff690b0a8050566c290287545bd059350f3e9096",
    dtype: "fp32",
  },
  segmenter: {
    id: "onnx-community/sam2.1-hiera-small-ONNX",
    revision: "e0218acf80c8609ba2c7e53ef9666927653193fa",
    dtype: "fp32",
  },
} as const;
/** Same thresholds as the native sidecar. */
const BOX_THRESHOLD = 0.3;
const TEXT_THRESHOLD = 0.25;
/** Approximate first-use download, shown before the user starts detection. */
export const BROWSER_OBJECT_DOWNLOAD_MB = 900;

type Tensor = { data: ArrayLike<number | bigint | boolean>; dims: number[]; tolist(): unknown };
type Processor = ((...args: unknown[]) => Promise<Record<string, unknown>>) & {
  post_process_grounded_object_detection(
    outputs: unknown,
    inputIds: unknown,
    options: { box_threshold: number; text_threshold: number; target_sizes: number[][] },
  ): { scores: number[]; boxes: number[][]; labels: string[] }[];
  post_process_masks(masks: unknown, originalSizes: unknown, reshapedSizes: unknown): Promise<Tensor[]>;
};
type Model = ((inputs: Record<string, unknown>) => Promise<Record<string, Tensor>>) & {
  dispose(): Promise<unknown>;
};
type Segmenter = Model & {
  get_image_embeddings(inputs: Record<string, unknown>): Promise<Record<string, Tensor>>;
};
type Loader<T> = { from_pretrained(id: string, options: Record<string, unknown>): Promise<T> };
type Transformers = {
  env: { version: string; allowLocalModels: boolean; useBrowserCache: boolean };
  RawImage: new (data: Uint8Array | Uint8ClampedArray, width: number, height: number, channels: 4) => unknown;
  AutoProcessor: Loader<Processor>;
  AutoModelForZeroShotObjectDetection: Loader<Model>;
  Sam2Model: Loader<Segmenter>;
};

type Mask = { encoding: "rle_row_major"; width: number; height: number; counts: number[] };
type Observation = {
  id: string;
  frame_index: number;
  label: string;
  bbox: [number, number, number, number];
  detection_confidence: number;
  mask: Mask | null;
  mask_confidence: number | null;
};

/** Map a detector phrase back to the vocabulary term it came from (as the sidecar does). */
export function labelFor(phrase: string, terms: string[]): string | null {
  const text = phrase.trim().toLowerCase();
  if (!text) { return null; }
  const exact = terms.find((term) => term.toLowerCase() === text);
  if (exact) { return exact; }
  const contained = terms.filter((term) => term.toLowerCase().includes(text) || text.includes(term.toLowerCase()));
  return contained.reduce<string | null>((best, term) => (best === null || term.length > best.length ? term : best), null);
}

/**
 * Row-major run lengths alternating background/foreground, background
 * first, keeping only foreground pixels that intersect `box`. Null when
 * nothing remains.
 */
export function clippedRle(
  mask: ArrayLike<number | boolean>, width: number, height: number, box: [number, number, number, number],
): Mask | null {
  const [x0, y0, x1, y1] = box;
  const counts: number[] = [];
  let foreground = false;
  let run = 0;
  let any = false;
  for (let row = 0; row < height; row++) {
    const rowInside = row + 1 > y0 && row < y1;
    for (let column = 0; column < width; column++) {
      const on = rowInside && column + 1 > x0 && column < x1 && Boolean(mask[row * width + column]);
      if (on !== foreground) {
        counts.push(run);
        foreground = on;
        run = 0;
      }
      any ||= on;
      run++;
    }
  }
  counts.push(run);
  return any ? { encoding: "rle_row_major", width, height, counts } : null;
}

type AdapterInfo = { vendor?: string; architecture?: string; description?: string; isFallbackAdapter?: boolean };

type FrameIdentity = { width: number; height: number; contentHash: string | null };

/**
 * Detection decodes the video a second time, and a browser can present another
 * frame for the same seek. Check this before any model is downloaded or run:
 * detections of other pixels cannot be matched to the run afterwards.
 */
export function assertSameFrames(decoded: FrameIdentity[], sampled: FrameIdentity[]): void {
  if (decoded.length !== sampled.length) {
    throw new Error(`The video now decodes to ${decoded.length} sampled frames instead of ${sampled.length}. Open the video again.`);
  }
  const changed = decoded.findIndex((frame, index) => frame.width !== sampled[index].width ||
    frame.height !== sampled[index].height || frame.contentHash !== sampled[index].contentHash);
  if (changed >= 0) {
    throw new Error(`Sampled frame ${changed + 1} was decoded differently this time, so detections would not match it. Try again.`);
  }
}

/** A hardware WebGPU adapter; software fallbacks (SwiftShader) do not count. */
async function webGpuAdapter(): Promise<{ info?: AdapterInfo } | null> {
  const gpu = (globalThis.navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } } | undefined)?.gpu;
  if (!gpu) { return null; }
  try {
    const adapter = (await gpu.requestAdapter()) as { info?: AdapterInfo; isFallbackAdapter?: boolean } | null;
    const software = adapter?.isFallbackAdapter || adapter?.info?.isFallbackAdapter ||
      adapter?.info?.architecture === "swiftshader";
    return adapter && !software ? adapter : null;
  } catch {
    return null;
  }
}

/**
 * Detect objects in the sampled frames on this device. `hashes` are the
 * frames' SHA-256 content identities (`previewFrames`). Returns the validated
 * semantic inventory JSON; an unavailable result when WebGPU is missing.
 * `vocabulary` overrides the default room terms and is recorded as such.
 */
export async function detectInBrowser(
  frames: SampledFrame[],
  hashes: (string | null)[],
  onStatus: (message: string) => void = () => {},
  vocabulary?: string[],
): Promise<string> {
  if (hashes.some((hash) => hash === null)) {
    throw new Error("Open the app on localhost or HTTPS to identify the sampled frames.");
  }
  const wasm = await loadReconstructionWasm();
  const terms = vocabulary ?? wasm.default_semantic_vocabulary();
  const request = (detections: unknown) => JSON.stringify({
    provider: BROWSER_OBJECT_PROVIDER,
    vocabulary: { source: vocabulary ? "project" : "default", terms },
    frames: frames.map((frame, index) => ({
      frame_index: index, width: frame.width, height: frame.height, content_hash: hashes[index],
    })),
    detections,
  });

  const adapter = await webGpuAdapter();
  if (!adapter) {
    return wasm.semantic_inventory_from_frame_detections(request({
      status: "unavailable",
      reason: "No hardware WebGPU adapter is available in this browser, so object detection cannot run on this device. " +
        "The reconstruction continues without object detections.",
    }));
  }
  const started = performance.now();
  const tf = (await import("@huggingface/transformers")) as unknown as Transformers;
  tf.env.allowLocalModels = false;
  tf.env.useBrowserCache = true;
  const { detector: detectorModel, segmenter: segmenterModel } = BROWSER_OBJECT_MODELS;
  const images = frames.map((frame) => new tf.RawImage(frame.rgba, frame.width, frame.height, 4));

  onStatus("Loading the object detector (downloaded once, then cached)…");
  const detections: { frame: number; label: string; box: [number, number, number, number]; score: number }[] = [];
  const detectorProcessor = await tf.AutoProcessor.from_pretrained(detectorModel.id, { revision: detectorModel.revision });
  const detector = await tf.AutoModelForZeroShotObjectDetection.from_pretrained(detectorModel.id, {
    revision: detectorModel.revision, device: "webgpu", dtype: detectorModel.dtype,
  });
  const prompt = terms.map((term) => term.toLowerCase()).join(". ") + ".";
  try {
    for (const [index, image] of images.entries()) {
      onStatus(`Detecting objects in frame ${index + 1} of ${frames.length}…`);
      const { width, height } = frames[index];
      const inputs = await detectorProcessor(image, prompt);
      const outputs = await detector(inputs);
      const [result] = detectorProcessor.post_process_grounded_object_detection(outputs, inputs.input_ids, {
        box_threshold: BOX_THRESHOLD, text_threshold: TEXT_THRESHOLD, target_sizes: [[height, width]],
      });
      result.boxes.forEach((box, slot) => {
        const label = labelFor(String(result.labels[slot]), terms);
        const clipped: [number, number, number, number] = [
          Math.max(0, box[0]), Math.max(0, box[1]), Math.min(width, box[2]), Math.min(height, box[3]),
        ];
        if (label === null || !(clipped[0] < clipped[2] && clipped[1] < clipped[3])) { return; }
        detections.push({ frame: index, label, box: clipped, score: Math.min(Math.max(result.scores[slot], 0), 1) });
      });
    }
  } finally {
    await detector.dispose();
  }

  onStatus("Loading the segmenter (downloaded once, then cached)…");
  const masks: (Mask | null)[] = detections.map(() => null);
  const maskScores: (number | null)[] = detections.map(() => null);
  const segmenterProcessor = await tf.AutoProcessor.from_pretrained(segmenterModel.id, { revision: segmenterModel.revision });
  const segmenter = await tf.Sam2Model.from_pretrained(segmenterModel.id, {
    revision: segmenterModel.revision, device: "webgpu", dtype: segmenterModel.dtype,
  });
  try {
    for (const [index, image] of images.entries()) {
      const members = detections.flatMap((item, slot) => (item.frame === index ? [slot] : []));
      if (members.length === 0) { continue; }
      onStatus(`Segmenting objects in frame ${index + 1} of ${frames.length}…`);
      const { width, height } = frames[index];
      // The ONNX export decodes one box prompt per call; encode the frame once.
      const embeddings = await segmenter.get_image_embeddings(await segmenterProcessor(image));
      for (const slot of members) {
        const inputs = await segmenterProcessor(image, { input_boxes: [[detections[slot].box]] });
        const outputs = await segmenter({ ...embeddings, input_boxes: inputs.input_boxes });
        const [predicted] = await segmenterProcessor.post_process_masks(
          outputs.pred_masks, inputs.original_sizes, inputs.reshaped_input_sizes,
        );
        // predicted: [1, candidates, height, width]; iou_scores: [1, 1, candidates].
        const candidates = predicted.dims[1];
        const plane = width * height;
        const scores = Array.from(outputs.iou_scores.data, Number);
        let best = 0;
        for (let candidate = 1; candidate < candidates; candidate++) {
          if (scores[candidate] > scores[best]) { best = candidate; }
        }
        const pixels = Array.prototype.slice.call(predicted.data, best * plane, (best + 1) * plane) as (number | boolean)[];
        const mask = clippedRle(pixels, width, height, detections[slot].box);
        if (mask) {
          masks[slot] = mask;
          maskScores[slot] = Math.min(Math.max(scores[best], 0), 1);
        }
      }
    }
  } finally {
    await segmenter.dispose();
  }

  const observations: Observation[] = detections.map((item, slot) => ({
    id: `obs-${slot}`,
    frame_index: item.frame,
    label: item.label,
    bbox: item.box,
    detection_confidence: item.score,
    mask: masks[slot],
    mask_confidence: maskScores[slot],
  }));
  const info = adapter.info;
  const deviceName = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(" ").trim();
  return wasm.semantic_inventory_from_frame_detections(request({
    status: "available",
    models: [
      { role: "detector", id: detectorModel.id, version: detectorModel.revision, url: `https://huggingface.co/${detectorModel.id}` },
      { role: "segmenter", id: segmenterModel.id, version: segmenterModel.revision, url: `https://huggingface.co/${segmenterModel.id}` },
    ],
    runtime: { name: "transformers.js", version: tf.env.version, device: "webgpu", device_name: deviceName || null },
    observations,
    measurements: { elapsed_seconds: (performance.now() - started) / 1000, peak_gpu_memory_bytes: null },
  }));
}
