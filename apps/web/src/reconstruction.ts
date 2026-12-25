/** Runs the Rust/WASM reconstruction on sampled frames. */
import { normalizeWasmReconstruction } from "./reconstruction/buffers";
import { assertReconstructionContract } from "./reconstruction/contract";
import type { ReconstructionResult } from "./reconstruction/result";

export type SampledFrame = {
  width: number;
  height: number;
  rgba: Uint8Array<ArrayBuffer>;
  thumbnail: string;
  /** Requested sample time in seconds. */
  time: number;
  /** Time the decoder actually presented after seeking, in seconds. */
  presentedTime: number;
  /** True when `presentedTime` is the decoder's media timestamp, false for a seek position. */
  presentedTimeDecoded: boolean;
};

type WasmModule = {
  default: () => Promise<unknown>;
  reconstruct_sequence: (request: unknown) => unknown;
  reconstruct_sequence_with_registered_geometry: (request: unknown, geometry: unknown) => unknown;
  validate_semantic_inventory: (inventory: unknown) => void;
  review_semantic_inventory: (inventory: string, corrections: string) => string[];
  default_semantic_vocabulary: () => string[];
  semantic_inventory_from_frame_detections: (request: string) => string;
  bake_textured_surface: (request: unknown) => unknown;
};

let wasmPromise: Promise<WasmModule> | null = null;

export async function loadReconstructionWasm(): Promise<WasmModule> {
  if (!wasmPromise) {
    const basePath = process.env.NEXT_PUBLIC_BASE_PATH ?? "";
    const moduleUrl = `${basePath}/wasm/video_to_3d_wasm.js`;
    const importModule = new Function("url", "return import(url)") as (
      url: string,
    ) => Promise<WasmModule>;
    wasmPromise = importModule(moduleUrl).then(async (module) => {
      await module.default();
      return module;
    });
  }
  return wasmPromise;
}

export async function reconstructFrames(frames: SampledFrame[], registeredGeometry?: unknown): Promise<ReconstructionResult> {
  const wasm = await loadReconstructionWasm();
  const request = {
    frames: frames.map(({ width, height, rgba }) => ({ width, height, rgba })),
    options: {
      max_features: 320,
      min_feature_distance: 7,
      descriptor_radius: 3,
      match_radius: 42,
      max_descriptor_distance: 36,
      ratio_threshold: 0.82,
      max_dense_working_set_bytes: 256 * 1024 * 1024,
    },
  };
  const raw = registeredGeometry === undefined
    ? wasm.reconstruct_sequence(request)
    : wasm.reconstruct_sequence_with_registered_geometry(request, registeredGeometry);
  const result = normalizeWasmReconstruction(raw);
  assertReconstructionContract(result, frames.length);
  return result;
}
