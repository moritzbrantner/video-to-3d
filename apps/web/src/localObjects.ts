import { sourceCameraView } from "./sourceView";
import { reconstructFrames, type SampledFrame } from "./reconstruction";
import type { EvidenceCamera, ReconstructionResult } from "./reconstruction/result";

export const localStudio = () => document.querySelector('meta[name="video-to-3d-local-studio"]') !== null &&
  location.hostname === "127.0.0.1";

function sampledFramesForm(frames: SampledFrame[]) {
  const form = new FormData();
  form.append("frames", JSON.stringify(frames.map(({ width, height, time }) => ({ width, height, time }))));
  for (const frame of frames) {
    form.append("pixels", new Blob([frame.rgba]));
  }
  return form;
}

async function post(path: string, body: BodyInit, bundle = false) {
  const headers = bundle ? { Accept: "multipart/form-data, model/gltf-binary" } : undefined;
  const response = await fetch(path, { method: "POST", body, headers, redirect: "error" });
  if (!response.ok) {
    throw new Error(await response.text() || `Local processing failed (HTTP ${response.status})`);
  }
  return response;
}

export type CatalogReview = {
  blob: Blob | null;
  error: string | null;
  matches: {
    object: string; label: string; template: string | null; proposed: boolean; reason: string;
    heldout_frame: number | null; heldout_iou: number | null; fragment_iou: number | null;
    shared_color_samples: number; median_rgb_error: number | null;
    review: { camera: EvidenceCamera; bbox: number[]; depth: number; focal_pixels: number } | null;
  }[];
};

export type OutlineReview = {
  blob: Blob | null;
  error: string | null;
  items: {
    object: string; label: string; camera: Pick<EvidenceCamera, "frame_index" | "rotation" | "translation"> & { focal_pixels: number };
    bbox: number[]; depth: number; anchors: number; coverage: number; checks: [number, number][];
    triangles: number; edges: number; reason: string;
  }[];
};

export async function readSurface(response: Response): Promise<{ blob: Blob; catalog?: CatalogReview; outlines?: OutlineReview }> {
  if (!response.headers.get("Content-Type")?.startsWith("multipart/form-data")) {
    return { blob: await response.blob() };
  }
  const form = await response.formData();
  const blob = form.get("surface");
  if (!(blob instanceof Blob)) { throw new Error("Missing source surface."); }
  const file = (key: string) => {
    const value = form.get(key);
    return value instanceof Blob ? value : null;
  };
  return {
    blob,
    catalog: form.has("matches") ? {
      blob: file("catalog"), error: form.get("error") as string | null,
      matches: JSON.parse(String(form.get("matches"))),
    } : undefined,
    outlines: form.has("outlines") ? {
      blob: file("outlineScene"), error: form.get("outlineError") as string | null,
      items: JSON.parse(String(form.get("outlines"))),
    } : undefined,
  };
}

/** Preserve every observed export. Only request a separate estimate for weak coverage. */
export function needsLearnedSurface(sampled: number, registered: number, meshReferences: number, coverage = 1) {
  return sampled >= 3 && (registered * 3 < sampled || meshReferences < 2 || coverage < 2 / 3);
}

export async function estimateStudioSurface(frames: SampledFrame[], inventory?: string, registration?: string) {
  const form = sampledFramesForm(frames);
  if (registration) { form.append("registration", new Blob([registration], { type: "application/json" })); }
  if (inventory) { form.append("inventory", new Blob([inventory], { type: "application/json" })); }
  const response = await post("/local/learned-surface", form, true);
  const summary = response.headers.get("X-Video-To-3D-Learned-Report");
  const preview = JSON.parse(response.headers.get("X-Video-To-3D-Preview") ?? "null");
  const camera = preview?.camera;
  if (!summary || camera?.authority !== "provider_estimated" || !frames[camera.frame_index] ||
      !Number.isFinite(preview.depth) || preview.depth <= 0 ||
      !Number.isFinite(preview.focal_pixels) || preview.focal_pixels <= 0) {
    throw new Error("Missing learned camera or surface diagnostics.");
  }
  const view = sourceCameraView(camera, preview.depth, frames[camera.frame_index].height, preview.focal_pixels);
  return { ...await readSurface(response), summary, view };
}

export async function reconstructStudioFrames(
  frames: SampledFrame[],
  onStatus: (message: string) => void,
  detectedInventory: () => Promise<string | null>,
  onRegistered: (result: ReconstructionResult) => void,
) {
  if (!localStudio()) { return { result: await reconstructFrames(frames), nativeSurface: null }; }
  let choice: { provider: string; reason: string };
  try {
    const response = await fetch("/local/native-provider", { redirect: "error" });
    if (!response.ok) { throw new Error(await response.text() || `HTTP ${response.status}`); }
    choice = await response.json();
  } catch (cause) {
    choice = { provider: "rust", reason: "Could not choose a native provider. " + (cause instanceof Error ? cause.message : String(cause)) };
  }
  if (choice.provider !== "colmap") {
    onStatus(`Using Rust camera reconstruction. ${choice.reason}`);
    return { result: await reconstructFrames(frames), nativeSurface: null };
  }
  onStatus("Registering cameras with local COLMAP…");
  let result: ReconstructionResult;
  let registration: string | null;
  let calibration: string;
  let incrementalViews: number | undefined;
  let removedViews = 0;
  let contrastStatus = "";
  try {
    const response = await post("/local/register-cameras", sampledFramesForm(frames));
    registration = response.headers.get("X-Video-To-3D-Registration");
    calibration = await response.text();
    const evidence: unknown = JSON.parse(calibration);
    result = await reconstructFrames(frames, evidence);
    if (!result.sparse_camera_provider) { throw new Error("Missing validated sparse camera provenance"); }
    if (evidence && typeof evidence === "object" && "registration_diagnostics" in evidence) {
      const diagnostics = evidence.registration_diagnostics;
      if (diagnostics && typeof diagnostics === "object" && "contrast_retry" in diagnostics) {
        const retry = diagnostics.contrast_retry;
        if (retry === "accepted" && "initial_registered_frames" in diagnostics) {
          const initial = diagnostics.initial_registered_frames;
          if (typeof initial === "number" && Number.isSafeInteger(initial) &&
              initial >= 0 && initial < result.accepted_camera_evidence.length) {
            contrastStatus = ` Low-contrast matching recovered ${result.accepted_camera_evidence.length - initial} additional views.`;
          }
        } else if (retry === "failed" || retry === "declined") {
          contrastStatus = " Low-contrast matching could not extend the original registration.";
        }
      }
      if (diagnostics && typeof diagnostics === "object" && "removed_unsupported_frames" in diagnostics) {
        const removed = diagnostics.removed_unsupported_frames;
        if (typeof removed === "number" && Number.isSafeInteger(removed) && removed > 0) {
          removedViews = removed;
        }
      }
      if (diagnostics && typeof diagnostics === "object" &&
          "mapper" in diagnostics && diagnostics.mapper === "global" &&
          "incremental_registered_frames" in diagnostics) {
        const count = diagnostics.incremental_registered_frames;
        if (typeof count === "number" && Number.isSafeInteger(count) &&
            count > 0 && count < result.accepted_camera_evidence.length) {
          incrementalViews = count;
        }
      }
    }
  } catch (cause) {
    const detail = cause instanceof Error ? cause.message : String(cause);
    onStatus(`Using browser camera reconstruction. Local COLMAP registration failed. ${detail}`);
    return { result: await reconstructFrames(frames), nativeSurface: null };
  }
  const acceptedViews = result.accepted_camera_evidence.length;
  let status = incrementalViews === undefined
    ? `Local COLMAP registered ${acceptedViews} of ${frames.length} cameras.`
    : `Global COLMAP registration increased coverage from ${incrementalViews} to ${acceptedViews} of ${frames.length} cameras.`;
  status += contrastStatus;
  if (removedViews) {
    status += ` Excluded ${removedViews} cameras with too few unambiguous landmarks.`;
  }
  if (registration) {
    onRegistered(result);
    try {
      onStatus(status + " Reconstructing dense geometry on the GPU…");
      const inventory = await detectedInventory();
      const response = await post("/local/dense/" + encodeURIComponent(registration), inventory ?? "", true);
      const denseTriangles = Number(response.headers.get("X-Video-To-3D-Dense-Triangles"));
      if (!Number.isSafeInteger(denseTriangles) || denseTriangles <= 0) {
        throw new Error("COLMAP did not report a validated dense surface.");
      }
      // Deduplication can remove most overlapping faces without reducing scene coverage.
      const verified = Number(response.headers.get("X-Video-To-3D-Dense-Verified-Triangles") ?? denseTriangles);
      if (!Number.isSafeInteger(verified) || verified < result.mesh_triangles.length) {
        throw new Error(`COLMAP verified ${verified} triangles before merging views. Rust recovered ${result.mesh_triangles.length} triangles from the same registered cameras.`);
      }
      const { blob: nativeSurface, catalog, outlines } = await readSurface(response);
      const report = response.headers.get("X-Video-To-3D-Dense-Report");
      onStatus(status + " COLMAP dense geometry passed Rust validation." + (report ? " " + report : ""));
      const referenceViews = Number(response.headers.get("X-Video-To-3D-Dense-References"));
      if (!Number.isSafeInteger(referenceViews) || referenceViews < 1) {
        throw new Error("Missing COLMAP surface reference count.");
      }
      const coverage = Number(response.headers.get("X-Video-To-3D-Dense-Coverage") ?? 1);
      return { result, nativeSurface, referenceViews, coverage, calibration, catalog, outlines };
    } catch (cause) {
      onStatus(status + " Using Rust surfaces. " + (cause instanceof Error ? cause.message : String(cause)));
      return { result, nativeSurface: null, calibration };
    }
  }
  onStatus(status);
  return { result, nativeSurface: null, calibration };
}

/** Only the loopback Studio host advertises the on-device inference service. */
export async function detectInLocalStudio(frames: SampledFrame[]): Promise<string | null> {
  if (!localStudio()) { return null; }
  return (await post("/local/objects", sampledFramesForm(frames))).text();
}

export type ModelCandidate = {
  method: "multiview" | "triposr";
  object: string;
  label: string;
  frame: number | null;
  crop: [number, number, number, number] | null;
  triangles: number;
  meshUrl: string | null;
  placement: "accepted" | "approximate" | "contradicted" | "unplaced";
  reason: string;
};

export type ObjectModels = {
  token: string;
  candidates: ModelCandidate[];
  unavailableReason?: string;
  unpackaged: number;
};

export async function reconstructLocalObjects(frames: SampledFrame[], inventory: string, result: ReconstructionResult): Promise<ObjectModels | null> {
  if (!localStudio()) { return null; }
  const form = sampledFramesForm(frames);
  const points: number[][] = [];
  if (result.calibrated_pair) {
    for (const p of result.points) { points.push([p.x, p.y, p.z]); }
    const xyz = result.dense_points.values;
    for (const region of result.geometry_confidence.regions) {
      if (region.origin !== "geometric_multi_view") { continue; }
      for (let i = region.points.start; i < region.points.start + region.points.count; i++) {
        points.push([xyz[i * 4], xyz[i * 4 + 1], xyz[i * 4 + 2]]);
      }
    }
  }
  const cameras = result.accepted_camera_evidence.map(({ frame_index, rotation, translation }) => {
    const frame = frames[frame_index];
    return { frame_index, rotation, translation, focal_pixels: result.calibrated_pair?.focal_pixels,
      principal_point: [frame.width / 2, frame.height / 2] };
  });
  form.append("inventory", new Blob([inventory], { type: "application/json" }));
  form.append("geometry", new Blob([JSON.stringify({ cameras, points })], { type: "application/json" }));
  return (await post("/local/models", form)).json();
}

export async function completeLocalScene(observed: Blob, models: ObjectModels) {
  return (await post("/local/complete/" + encodeURIComponent(models.token), observed)).blob();
}
