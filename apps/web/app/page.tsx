"use client";

import { type ChangeEvent, useEffect, useState } from "react";
import {
  LEARNED_PROVIDER_CATALOG,
  benchmarkLearnedMode,
  learnedModeFromQueryParam,
  learnedModeLabel,
  learnedModeQueryParam,
  type LearnedBenchmarkSuite,
  type LearnedReconstructionMode,
} from "../src/learnedDepth";
import type { SampledFrame } from "../src/reconstruction";
import {
  describeClipSegments,
  describeFrameSelection,
  describeBootstrap,
  describeCollider,
  describeNavigation,
  describeConfidenceFactors,
  describeGeometryConfidence,
  describeSeedRejections,
  describeSegmentSolves,
} from "../src/reconstruction/describe";
import type { FrameCameraState, ReconstructionResult } from "../src/reconstruction/result";
import { observedPointCloudPly, observedPointCount } from "../src/pointCloud";
import { SceneCanvas } from "../src/SceneCanvas";
import {
  bakeTexturedSurface,
  retainReferenceImages,
  type RecordedAppearance,
  type ReferenceImage,
} from "../src/surfaceMaterials";
import { assessReadiness, type ReadinessReport } from "../src/readiness";
import { sampleVideoWithInfo } from "../src/video";
import { assertSameFrames, detectInBrowser } from "../src/browserObjects";
import { completeLocalScene, detectInLocalStudio, estimateStudioSurface, localStudio, needsLearnedSurface, reconstructLocalObjects, reconstructStudioFrames, type CatalogReview, type OutlineReview, type ObjectModels as ModelRun } from "../src/localObjects";
import { catalogCameraView, sceneCameraView, type CameraView } from "../src/sourceView";
import { DEFAULT_SAMPLING_FPS, MAX_SAMPLED_FRAMES, MAX_SAMPLING_FPS } from "../src/videoSampling";
import { OutlineControls } from "./OutlineReview";
import { MeshViewer, ObjectModels } from "./ObjectModels";
import { ObjectDetections, previewFrames, readInventory, type ImportedInventory, type PreviewFrame } from "./ObjectDetections";

type RunPhase =
  | "queued"
  | "sampling"
  | "reconstructing"
  | "learned"
  | "done"
  | "points"
  | "preview"
  | "error";
type StatusPhase = "idle" | "detecting" | "generating" | RunPhase;

type VideoRun = {
  id: string;
  fileName: string;
  file: File | null;
  models: ModelRun | null;
  generating: boolean;
  generationError: string;
  phase: RunPhase;
  frames: PreviewFrame[];
  objectInventory: ImportedInventory | null;
  detectingObjects: boolean;
  detectionError: string;
  detectionProgress?: string;
  cameraRegistration: string;
  reconstruction: ReconstructionResult | null;
  error: string;
  samplingFps: number;
  /** `null`: automatic, from the clip length (see `buildVideoSamplingPlan`). */
  frameCap: number | null;
  mode: LearnedReconstructionMode;
  learnedBenchmark: LearnedBenchmarkSuite | null;
  readiness: ReadinessReport | null;
  readinessError: string;
  /** RGBA of accepted dense reference frames only; kept for material export. */
  referenceImages: ReferenceImage[];
  materialExport: MaterialExportState | null;
  scenePreview: Blob | null;
  nativeSurface: Blob | null;
  learnedSurface?: Awaited<ReturnType<typeof estimateStudioSurface>>;
  learnedStatus?: string;
  showLearned?: boolean;
  catalog?: CatalogReview;
  outlines?: OutlineReview;
  showReview?: { source: "observed" | "learned"; object: string; kind: "original" | "catalog" | "outline" };
};

type MaterialExportState = {
  busy: boolean;
  diagnostic: string;
  error: string;
  appearance: RecordedAppearance[];
};

const MIN_SAMPLING_FPS = 0.25;
const MIN_FRAME_CAP = 4;
const MAX_FRAME_CAP = MAX_SAMPLED_FRAMES;
const RECONSTRUCTION_MODE_QUERY_PARAM = "reconstruction";

const TREVI_DEMO_URL =
  "https://upload.wikimedia.org/wikipedia/commons/a/a8/Fontaine_de_Trevi.webm";
const TREVI_DEMO_FILE_PAGE =
  "https://commons.wikimedia.org/wiki/File:Fontaine_de_Trevi.webm";
const TREVI_DEMO_LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/";
const TREVI_DEMO_FILE_NAME = "trevi-fountain-demo.webm";

function normalizedSamplingFps(value: number): number {
  if (!Number.isFinite(value)) return DEFAULT_SAMPLING_FPS;
  return Math.min(MAX_SAMPLING_FPS, Math.max(MIN_SAMPLING_FPS, value));
}

function normalizedFrameCap(value: number | null): number | null {
  if (value === null || !Number.isFinite(value)) return null;
  return Math.min(MAX_FRAME_CAP, Math.max(MIN_FRAME_CAP, Math.floor(value)));
}

function downloadFile(blob: Blob, fileName: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = fileName;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

function ScenePreview({ scene, camera, label }: { scene: Blob; camera?: CameraView; label: string }) {
  const [url, setUrl] = useState("");
  useEffect(() => {
    const next = URL.createObjectURL(scene);
    setUrl(next);
    return () => URL.revokeObjectURL(next);
  }, [scene]);
  return url ? <MeshViewer url={url} camera={camera} alt={label} /> : null;
}

function geometryPhase(result: ReconstructionResult): RunPhase {
  if (result.mesh_triangles.length > 0) {
    return "done";
  }
  return observedPointCount(result) > 0 ? "points" : "preview";
}

function phaseLabel(phase: RunPhase | "detecting" | "generating"): string {
  switch (phase) {
    case "queued":
      return "Queued";
    case "sampling":
      return "Sampling";
    case "generating":
      return "Reconstructing objects";
    case "detecting":
      return "Detecting objects";
    case "reconstructing":
      return "Rust/WASM";
    case "learned":
      return "AI model";
    case "done":
      return "Surface ready";
    case "points":
      return "Point cloud ready";
    case "preview":
      return "No calibrated scene";
    case "error":
      return "Failed";
  }
}

function registrationStatusLabel(state: FrameCameraState | null): string {
  if (!state) return "awaiting reconstruction";
  switch (state.registration_status) {
    case "seed":
      return "seed camera";
    case "registered":
      return state.recovered_from_revisit ? "registered · revisit" : "registered";
    case "insufficient_correspondences":
      return `insufficient correspondences · ${state.correspondences}/8`;
    case "pnp_rejected":
      return `PnP rejected · ${state.correspondences} correspondences`;
    case "low_parallax":
      return "low parallax";
    case "not_selected":
      return state.camera_kind === "approximate_motion" ? "approximate motion" : "not selected";
  }
}

function selectedFrameEvidence(state: FrameCameraState | null): string[] {
  if (!state) return [];
  const details = [registrationStatusLabel(state)];
  if (state.correspondences > 0) {
    details.push(`${state.correspondences} correspondences`);
  }
  if (state.inliers > 0) {
    details.push(`${state.inliers} inliers`);
  }
  if (state.median_reprojection_error_pixels !== null) {
    details.push(`${state.median_reprojection_error_pixels.toFixed(2)} px median reprojection`);
  }
  if (state.camera_kind === "seed" || state.camera_kind === "registered") {
    if (state.bundle_adjustment === "accepted") {
      details.push("bundle adjustment accepted");
    } else if (state.bundle_adjustment === "rejected") {
      details.push("bundle adjustment rejected; previous geometry retained");
    }
  }
  if (state.dense_role) {
    details.push(`dense ${state.dense_role}`);
  } else if (state.dense_ineligibility_reason) {
    details.push(`dense-ineligible: ${state.dense_ineligibility_reason}`);
  }
  return details;
}

export default function Home() {
  const [runs, setRuns] = useState<VideoRun[]>([]);
  const [activeRunId, setActiveRunId] = useState("");
  const [batchRunning, setBatchRunning] = useState(false);
  const [demoDownloading, setDemoDownloading] = useState(false);
  const [samplingFps, setSamplingFps] = useState(DEFAULT_SAMPLING_FPS);
  const [frameCap, setFrameCap] = useState<number | null>(null);
  const [mode, setMode] = useState<LearnedReconstructionMode>("classic");
  const [selectedFrameIndex, setSelectedFrameIndex] = useState<number | null>(null);

  useEffect(() => {
    const synchronizeModeFromLocation = () => {
      const query = new URLSearchParams(window.location.search);
      setMode(learnedModeFromQueryParam(query.get(RECONSTRUCTION_MODE_QUERY_PARAM)));
    };

    synchronizeModeFromLocation();
    window.addEventListener("popstate", synchronizeModeFromLocation);
    return () => {
      window.removeEventListener("popstate", synchronizeModeFromLocation);
    };
  }, []);

  function selectMode(nextMode: LearnedReconstructionMode) {
    setMode(nextMode);
    const url = new URL(window.location.href);
    const queryValue = learnedModeQueryParam(nextMode);
    if (queryValue === null) {
      url.searchParams.delete(RECONSTRUCTION_MODE_QUERY_PARAM);
    } else {
      url.searchParams.set(RECONSTRUCTION_MODE_QUERY_PARAM, queryValue);
    }
    window.history.replaceState(
      window.history.state,
      "",
      `${url.pathname}${url.search}${url.hash}`,
    );
  }

  function updateRun(id: string, update: Partial<VideoRun>) {
    setRuns((current) =>
      current.map((run) => (run.id === id ? { ...run, ...update } : run)),
    );
  }

  async function runFiles(files: File[]) {
    const runSamplingFps = normalizedSamplingFps(samplingFps);
    const runFrameCap = normalizedFrameCap(frameCap);
    const runMode = mode;
    setSamplingFps(runSamplingFps);
    setFrameCap(runFrameCap);

    const nextRuns: VideoRun[] = files.map((file, index) => ({
      id: `${file.name}:${file.size}:${file.lastModified}:${index}`,
      fileName: file.name, file, models: null, generating: false, generationError: "",
      phase: "queued",
      frames: [],
      objectInventory: null,
      detectingObjects: false,
      detectionError: "",
      cameraRegistration: "",
      reconstruction: null,
      error: "",
      samplingFps: runSamplingFps,
      frameCap: runFrameCap,
      mode: runMode,
      learnedBenchmark: null,
      readiness: null,
      readinessError: "",
      referenceImages: [],
      materialExport: null, scenePreview: null, nativeSurface: null,
    }));

    setRuns(nextRuns);
    setActiveRunId(nextRuns[0].id);
    setSelectedFrameIndex(null);

    for (const [index, file] of files.entries()) {
      const run = nextRuns[index];
      let detection: Promise<ImportedInventory | null> | undefined;
      try {
        updateRun(run.id, { phase: "sampling", error: "" });
        const { frames: sampled, info } = await sampleVideoWithInfo(file, {
          framesPerSecond: run.samplingFps,
          maxFrames: run.frameCap ?? undefined,
          profile: localStudio() ? "local-reconstruction" : "browser",
        });
        // Readiness is evidence only: it never prevents the reconstruction attempt.
        let readiness: ReadinessReport | null = null;
        let readinessError = "";
        try {
          readiness = await assessReadiness(sampled, info);
        } catch (readinessFailure) {
          readinessError =
            readinessFailure instanceof Error ? readinessFailure.message : String(readinessFailure);
        }
        const previews = await previewFrames(sampled);
        updateRun(run.id, {
          phase: "reconstructing",
          frames: previews,
          detectingObjects: true,
          readiness,
          readinessError,
        });
        const solving = reconstructStudioFrames(sampled, cameraRegistration => {
          updateRun(run.id, { cameraRegistration });
        }, async () => (await detection)?.json ?? null, reconstruction => {
          updateRun(run.id, { reconstruction });
        });
        detection = detectInLocalStudio(sampled).then(async (json) => {
          if (json !== null) {
            const objectInventory = await readInventory(json, previews);
            updateRun(run.id, { objectInventory });
            return objectInventory;
          }
          return null;
        }).catch((cause: unknown) => {
          const message = cause instanceof Error ? cause.message : String(cause);
          updateRun(run.id, { detectionError: `Local object detection failed. ${message}` });
          return null;
        }).finally(() => updateRun(run.id, { detectingObjects: false }));
        const { result, nativeSurface, referenceViews, coverage, calibration, catalog, outlines } = await solving;
        updateRun(run.id, { referenceImages: retainReferenceImages(result, sampled) });
        let learnedBenchmark: LearnedBenchmarkSuite | null = null;
        const learnedIssues: string[] = [];
        if (run.mode !== "classic") {
          updateRun(run.id, { phase: "learned", reconstruction: result });
          try {
            learnedBenchmark = await benchmarkLearnedMode(run.mode, sampled, result);
            for (const provider of learnedBenchmark?.providers ?? []) {
              if (provider.status === "completed") continue;
              const outcome = provider.status === "skipped" ? "was skipped" : "produced no evidence";
              learnedIssues.push(
                `${provider.label} ${outcome}: ${provider.diagnostic.replace(/\.$/, "")}.`,
              );
            }
          } catch (learnedError) {
            learnedIssues.push(
              `${learnedModeLabel(run.mode)} failed: ${
                learnedError instanceof Error ? learnedError.message : String(learnedError)
              }.`,
            );
          }
        }
        updateRun(run.id, {
          phase: nativeSurface ? "done" : geometryPhase(result),
          nativeSurface, catalog, outlines,
          reconstruction: result,
          learnedBenchmark,
          error:
            learnedIssues.length > 0
              ? `${learnedIssues.join(" ")} The Rust/WASM reconstruction is shown without AI model evidence.`
              : "",
        });
        const detected = await detection;
        const hasMesh = !!nativeSurface || result.mesh_triangles.length > 0;
        const references = referenceViews ?? result.mesh.reference_patches.filter(p => p.accepted_triangles > 0).length;
        if (localStudio() && needsLearnedSurface(sampled.length, result.accepted_camera_evidence.length, references, coverage)) {
          updateRun(run.id, { learnedStatus: "Estimating missing coverage on the local GPU…" });
          try {
            const estimate = await estimateStudioSurface(sampled, detected?.json, calibration);
            updateRun(run.id, { learnedSurface: estimate, learnedStatus: estimate.summary, showLearned: !hasMesh });
          } catch (failure) {
            const reason = failure instanceof Error ? failure.message : String(failure);
            updateRun(run.id, { learnedStatus: "Learned preview unavailable. " + reason });
          }
        }
        if (detected) { await generateObjects(run.id, sampled, detected, result); }
      } catch (caught) {
        updateRun(run.id, {
          phase: "error",
          error: caught instanceof Error ? caught.message : String(caught),
        });
      } finally {
        await detection;
      }
    }
  }

  async function generateObjects(id: string, frames: SampledFrame[], inventory: ImportedInventory, result: ReconstructionResult) {
    if (inventory.inventory.status !== "available") { return; }
    updateRun(id, { generating: true, generationError: "", models: null });
    try {
      const models = await reconstructLocalObjects(frames, inventory.json, result);
      updateRun(id, { models });
    } catch (cause) {
      updateRun(id, { generationError: cause instanceof Error ? cause.message : String(cause) });
    } finally {
      updateRun(id, { generating: false });
    }
  }

  async function importObjectInventory(run: VideoRun, objectInventory: ImportedInventory) {
    updateRun(run.id, {
      objectInventory, detectionError: "", materialExport: null, scenePreview: null, models: null, generationError: "",
      catalog: undefined, outlines: undefined, showReview: undefined, learnedSurface: undefined, learnedStatus: undefined, showLearned: false,
      nativeSurface: run.objectInventory?.json === objectInventory.json ? run.nativeSurface : null,
    });
    if (!run.file || !run.reconstruction || !localStudio()) { return; }
    updateRun(run.id, { generating: true });
    try {
      const { frames } = await sampleVideoWithInfo(run.file, {
        framesPerSecond: run.samplingFps, maxFrames: run.frameCap ?? undefined,
        profile: "local-reconstruction",
      });
      const matched = await readInventory(objectInventory.json, await previewFrames(frames));
      await generateObjects(run.id, frames, matched, run.reconstruction);
    } catch (cause) {
      updateRun(run.id, { generationError: cause instanceof Error ? cause.message : String(cause) });
    } finally {
      updateRun(run.id, { generating: false });
    }
  }

  /** In-browser Grounding DINO + SAM 2.1 on the run's own sampled frames (#214). */
  async function detectObjectsInBrowser(run: VideoRun) {
    if (!run.file || run.detectingObjects) { return; }
    updateRun(run.id, { detectingObjects: true, detectionError: "", detectionProgress: "Decoding the sampled frames again…" });
    try {
      const { frames } = await sampleVideoWithInfo(run.file, {
        framesPerSecond: run.samplingFps, maxFrames: run.frameCap ?? undefined, profile: "browser",
      });
      const previews = await previewFrames(frames);
      assertSameFrames(previews, run.frames);
      const json = await detectInBrowser(frames, previews.map((frame) => frame.contentHash),
        (detectionProgress) => updateRun(run.id, { detectionProgress }));
      await importObjectInventory(run, await readInventory(json, run.frames));
    } catch (cause) {
      const message = cause instanceof Error ? cause.message : String(cause);
      updateRun(run.id, { detectionError: `In-browser object detection failed. ${message}` });
    } finally {
      updateRun(run.id, { detectingObjects: false, detectionProgress: undefined });
    }
  }

  async function exportTexturedSurface(run: VideoRun, action: "completed" | "observed" | "preview" = "completed") {
    if (!run.reconstruction || run.materialExport?.busy || run.detectingObjects || run.generating) return;
    if (action === "completed" && run.scenePreview) {
      downloadFile(run.scenePreview, `${run.fileName.replace(/\.[^.]+$/, "")}-completed.glb`);
      return;
    }
    const previous = run.materialExport?.appearance ?? [];
    updateRun(run.id, {
      materialExport: { busy: true, diagnostic: "", error: "", appearance: previous },
    });
    try {
      const baked = run.nativeSurface ? null : await bakeTexturedSurface(run.reconstruction, run.referenceImages, previous, run.objectInventory?.json);
      const blob = baked ? new Blob([baked.glb.slice().buffer], { type: "model/gltf-binary" }) : run.nativeSurface;
      if (!blob) { throw new Error("No reconstructed surface is available"); }
      const complete = action !== "observed" && run.models?.candidates.some(c => c.placement === "accepted" && c.meshUrl);
      const scene = complete && run.models ? await completeLocalScene(blob, run.models) : blob;
      if (action === "preview") {
        updateRun(run.id, { scenePreview: scene, showLearned: false, showReview: undefined });
      } else {
        downloadFile(scene, `${run.fileName.replace(/\.[^.]+$/, "")}-${complete ? "completed" : "observed"}.glb`);
      }
      updateRun(run.id, {
        materialExport: {
          busy: false,
          diagnostic: baked?.diagnostic ?? "Textured COLMAP surface validated against the video.",
          error: "",
          appearance: baked?.appearance ?? previous,
        },
      });
    } catch (caught) {
      updateRun(run.id, {
        materialExport: {
          busy: false,
          diagnostic: "",
          error: caught instanceof Error ? caught.message : String(caught),
          appearance: previous,
        },
      });
    }
  }

  async function handleVideos(event: ChangeEvent<HTMLInputElement>) {
    const files = Array.from(event.target.files ?? []);
    event.target.value = "";
    if (files.length === 0 || batchRunning) return;

    setBatchRunning(true);
    try {
      await runFiles(files);
    } finally {
      setBatchRunning(false);
    }
  }

  async function handleTreviDemo() {
    if (batchRunning) return;

    setRuns([]);
    setActiveRunId("");
    setSelectedFrameIndex(null);
    setBatchRunning(true);
    setDemoDownloading(true);
    try {
      const response = await fetch(TREVI_DEMO_URL);
      if (!response.ok) {
        throw new Error(`Trevi demo download failed with HTTP ${response.status}`);
      }
      const blob = await response.blob();
      const file = new File([blob], TREVI_DEMO_FILE_NAME, {
        type: blob.type || "video/webm",
        lastModified: 0,
      });
      setDemoDownloading(false);
      await runFiles([file]);
    } catch (caught) {
      const message = caught instanceof Error ? caught.message : String(caught);
      const runSamplingFps = normalizedSamplingFps(samplingFps);
      const runFrameCap = normalizedFrameCap(frameCap);
      const failedRun: VideoRun = {
        id: "trevi-fountain-demo:error",
        fileName: TREVI_DEMO_FILE_NAME, file: null, models: null, generating: false, generationError: "",
        phase: "error",
        frames: [],
        objectInventory: null,
        detectingObjects: false,
        detectionError: "",
        cameraRegistration: "",
        reconstruction: null,
        error: message,
        samplingFps: runSamplingFps,
        frameCap: runFrameCap,
        mode,
        learnedBenchmark: null,
        referenceImages: [],
        materialExport: null, scenePreview: null, nativeSurface: null,
        readiness: null,
        readinessError: "",
      };
      setRuns([failedRun]);
      setActiveRunId(failedRun.id);
      setSelectedFrameIndex(null);
    } finally {
      setDemoDownloading(false);
      setBatchRunning(false);
    }
  }

  const activeRun = runs.find((run) => run.id === activeRunId) ?? runs[0] ?? null;
  const processingRun = runs.find(
    (run) =>
      run.phase === "sampling" || run.phase === "reconstructing" || run.phase === "learned" || run.detectingObjects || run.generating,
  );
  const processingIndex = processingRun
    ? runs.findIndex((run) => run.id === processingRun.id)
    : -1;
  const detectingAfterGeometry = processingRun?.detectingObjects &&
    !["sampling", "reconstructing", "learned"].includes(processingRun.phase);
  let progressPhase: StatusPhase | undefined = processingRun?.phase;
  if (detectingAfterGeometry) { progressPhase = "detecting"; }
  if (processingRun?.generating) { progressPhase = "generating"; }
  const statusPhase: StatusPhase = demoDownloading
    ? "sampling"
    : (progressPhase ?? activeRun?.phase ?? "idle");
  const frames = activeRun?.frames ?? [];
  const reconstruction = activeRun?.reconstruction ?? null;
  const error = activeRun?.error ?? "";
  const hasCompletedScene = activeRun?.models?.candidates.some(c => c.placement === "accepted" && c.meshUrl);
  let exportLabel = hasCompletedScene ? "Export completed scene GLB" : "Export textured GLB";
  if (activeRun?.materialExport?.busy) { exportLabel = "Baking materials…"; }
  const selectedFrame =
    selectedFrameIndex === null ? null : (frames[selectedFrameIndex] ?? null);
  const selectedFrameState =
    selectedFrameIndex === null
      ? null
      : (reconstruction?.camera_state.frames[selectedFrameIndex] ?? null);
  const hasRegisteredGeometry =
    reconstruction?.camera_state.calibrated_seed_cameras.length === 2;
  const selectedSelection =
    selectedFrameIndex !== null && reconstruction
      ? describeFrameSelection(reconstruction.multi_view.keyframe_selection, selectedFrameIndex)
      : null;
  const selectedEvidence = selectedFrameEvidence(selectedFrameState);

  let status = "Choose one or more videos to begin";
  if (demoDownloading) {
    status = "Downloading the Trevi test video from Wikimedia Commons…";
  } else if (processingRun) {
    if (processingRun.generating) {
      status = `Reconstructing objects in video ${processingIndex + 1} of ${runs.length} locally…`;
    } else if (detectingAfterGeometry) {
      status = `Detecting objects in video ${processingIndex + 1} of ${runs.length} locally…`;
    } else if (processingRun.phase === "sampling") {
      status = `Sampling video ${processingIndex + 1} of ${runs.length} locally…`;
    } else if (processingRun.phase === "reconstructing") {
      status = `Running Rust/WASM reconstruction for video ${processingIndex + 1} of ${runs.length}…`;
    } else {
      status = `Running ${learnedModeLabel(processingRun.mode)} on accepted frames for video ${processingIndex + 1} of ${runs.length}…`;
    }
  } else if (runs.length > 0) {
    if (runs.length === 1) {
      status = phaseLabel(runs[0].phase);
    } else {
      const outcomes = new Map<string, number>();
      for (const run of runs) {
        const label = phaseLabel(run.phase);
        outcomes.set(label, (outcomes.get(label) ?? 0) + 1);
      }
      status = Array.from(outcomes, ([label, count]) => `${label} (${count})`).join(" · ");
    }
  }

  const selection = activeRun?.showReview;
  const catalog = selection?.source === "learned" ? activeRun?.learnedSurface?.catalog : activeRun?.catalog;
  const outlines = selection?.source === "learned" ? activeRun?.learnedSurface?.outlines : activeRun?.outlines;
  const item = selection?.kind === "outline" && outlines?.items.find(m => m.object === selection.object);
  const review = item ? { ...item, focal_pixels: item.camera.focal_pixels } :
    catalog?.matches.find(m => m.object === selection?.object)?.review;
  const sourceFrame = review && frames[review.camera.frame_index];
  const reviewPreview = selection?.kind === "original"
    ? (selection.source === "learned" ? activeRun?.learnedSurface?.blob : activeRun?.nativeSurface)
    : item ? outlines?.blob : selection && catalog?.blob;
  let materialNote = "Try a clip where the camera moves sideways around a textured, stationary subject.";
  if (hasRegisteredGeometry) {
    materialNote = "No observed surface triangles were recovered.";
  }
  if (activeRun?.nativeSurface || (reconstruction && reconstruction.mesh_triangles.length > 0)) {
    materialNote = activeRun?.materialExport?.diagnostic ||
      "The GLB contains the reconstructed surface and its baked appearance.";
  }
  if (activeRun?.materialExport?.error) {
    materialNote = `Material export failed: ${activeRun.materialExport.error}`;
  }

  const selectedProvider =
    mode === "classic" || mode === "benchmark"
      ? null
      : (LEARNED_PROVIDER_CATALOG.find((provider) => provider.id === mode) ?? null);
  let modeHelp =
    "Classical Rust/WASM feature matching, camera registration, dense depth, and surface reconstruction.";
  if (mode === "benchmark") {
    const totalDownloadBytes = LEARNED_PROVIDER_CATALOG.reduce(
      (sum, provider) => sum + provider.approximateDownloadBytes,
      0,
    );
    modeHelp = `Runs both browser-local AI providers after the Rust camera reconstruction (~${Math.round(totalDownloadBytes / 1_000_000)} MB of model weights total).`;
  } else if (selectedProvider) {
    modeHelp = `Runs ${selectedProvider.label} after the Rust camera reconstruction (~${Math.round(selectedProvider.approximateDownloadBytes / 1_000_000)} MB model download). Its output remains evidence until Rust validation/fusion accepts it.`;
  }

  return (
    <main>
      <header className="hero">
        <div>
          <p className="eyebrow">Local browser reconstruction</p>
          <h1>Video to 3D</h1>
          <p className="lede">
            Sample a moving-camera video, reconstruct geometry in Rust/WASM, and inspect why each
            source frame did or did not become an accepted camera.
          </p>
        </div>
        <div className="run-controls">
          <label className="reconstruction-mode-control">
            <span>Algorithm / AI model</span>
            <select
              value={mode}
              disabled={batchRunning}
              onChange={(event) => selectMode(learnedModeFromQueryParam(event.currentTarget.value))}
            >
              <option value="classic">Classical Rust/WASM</option>
              {LEARNED_PROVIDER_CATALOG.map((provider) => (
                <option key={provider.id} value={provider.id}>
                  {provider.label}
                </option>
              ))}
              <option value="benchmark">Compare both AI models</option>
            </select>
          </label>
          <small className="reconstruction-mode-note">{modeHelp}</small>
          <div className="sampling-controls" aria-label="Sampling controls">
            <label>
              <span>Sample FPS</span>
              <input
                type="number"
                min={MIN_SAMPLING_FPS}
                max={MAX_SAMPLING_FPS}
                step="0.25"
                value={samplingFps}
                disabled={batchRunning}
                onChange={(event) => {
                  if (Number.isFinite(event.currentTarget.valueAsNumber)) {
                    setSamplingFps(event.currentTarget.valueAsNumber);
                  }
                }}
              />
            </label>
            <label>
              <span>Frame cap</span>
              <input
                type="number"
                min={MIN_FRAME_CAP}
                max={MAX_FRAME_CAP}
                step="1"
                value={frameCap ?? ""}
                placeholder="auto"
                disabled={batchRunning}
                onChange={(event) => {
                  const value = event.currentTarget.valueAsNumber;
                  setFrameCap(Number.isFinite(value) ? value : null);
                }}
              />
            </label>
          </div>
          <div className="input-actions">
            <label className="upload-button">
              <input
                type="file"
                accept="video/*"
                multiple
                onChange={handleVideos}
                disabled={batchRunning}
              />
              Select video files
            </label>
            <button
              type="button"
              className="demo-button"
              onClick={() => void handleTreviDemo()}
              disabled={batchRunning}
            >
              {demoDownloading ? "Loading Trevi…" : "Try Trevi test video"}
            </button>
          </div>
          <small>Sampling settings apply to newly selected videos and the test clip.</small>
          <small className="demo-attribution">
            Trevi Fountain demo:{" "}
            <a href={TREVI_DEMO_FILE_PAGE} target="_blank" rel="noreferrer">
              Benoit-caen / Wikimedia Commons
            </a>{" "}
            ·{" "}
            <a href={TREVI_DEMO_LICENSE} target="_blank" rel="noreferrer">
              CC BY-SA 4.0
            </a>{" "}
            · 18 s · 14.9 MB. The clip is fetched only when you choose it; reconstruction still runs
            locally in your browser.
          </small>
        </div>
      </header>

      <section className="scene-status">
        <strong>Scene detection:</strong> the reconstruction splits a clip into segments at hard cuts,
        lost overlap and motion jumps, and solves every segment with a usable seed pair on its own
        (see Segment solves). The viewer shows the segment with the strongest seed; other segments
        are not yet related to it. The scenedetect-rs integration is not used yet.
      </section>

      <section className="status-line" aria-live="polite">
        <span className={`status-dot status-${statusPhase}`} />
        <strong>{status}</strong>
        {demoDownloading ? (
          <span>{TREVI_DEMO_FILE_NAME}</span>
        ) : processingRun?.fileName ?? activeRun?.fileName ? (
          <span>{processingRun?.fileName ?? activeRun?.fileName}</span>
        ) : null}
      </section>

      {runs.length > 0 ? (
        <nav className="video-runs" aria-label="Selected videos">
          {runs.map((run) => (
            <button
              key={run.id}
              type="button"
              className={`video-run${run.id === activeRun?.id ? " video-run-active" : ""}`}
              aria-pressed={run.id === activeRun?.id}
              onClick={() => {
                setActiveRunId(run.id);
                setSelectedFrameIndex(null);
              }}
            >
              <span>{run.fileName}</span>
              <small>
                {phaseLabel(run.phase)} · {learnedModeLabel(run.mode)}
              </small>
            </button>
          ))}
        </nav>
      ) : null}

      {activeRun?.cameraRegistration && <p data-testid="camera-registration">{activeRun.cameraRegistration}</p>}
      {activeRun?.learnedStatus && <p role="status" data-testid="learned-status">{activeRun.learnedStatus}</p>}
      {error ? <section className="notice notice-error">{error}</section> : null}

      {activeRun && frames.length > 0 && (
        <ObjectDetections key={activeRun.id} frames={frames} imported={activeRun.objectInventory}
          frameIndex={selectedFrameIndex} onSelectFrame={setSelectedFrameIndex}
          busy={activeRun.materialExport?.busy === true || activeRun.generating} detecting={activeRun.detectingObjects}
          detectionError={activeRun.detectionError} detectionProgress={activeRun.detectionProgress}
          onDetect={localStudio() || !activeRun.file || !activeRun.reconstruction ? undefined : () => void detectObjectsInBrowser(activeRun)}
          onSave={() => {
            if (activeRun.objectInventory) {
              downloadFile(new Blob([activeRun.objectInventory.json], { type: "application/json" }),
                `${activeRun.fileName.replace(/\.[^.]+$/, "")}.objects.json`);
            }
          }}
          onImport={(objectInventory) => void importObjectInventory(activeRun, objectInventory)} />
      )}

      {activeRun && <ObjectModels key={`models-${activeRun.id}`} frames={frames} scene={reconstruction} result={activeRun.models} running={activeRun.generating}
        error={activeRun.generationError} onFrame={setSelectedFrameIndex} />}

      <section className="workspace">
        <div className="viewer-panel">
          {reviewPreview && selection && review && sourceFrame ? (
            <ScenePreview key={selection.source + selection.object + selection.kind} scene={reviewPreview}
              label={item ? "Inferred 3D outline" : selection.kind === "original" ? "Original fragment" : "Generated catalog suggestion"}
              camera={catalogCameraView(review, sourceFrame)} />
          ) : activeRun?.showLearned && activeRun.learnedSurface ? (
            <ScenePreview scene={activeRun.learnedSurface.blob} camera={activeRun.learnedSurface.view} label="Estimated multi-view surface" />
          ) : activeRun?.scenePreview && reconstruction ? <ScenePreview label="Reconstructed scene" scene={activeRun.scenePreview} camera={sceneCameraView(reconstruction, frames, selectedFrameIndex)} /> : reconstruction ? (
            <>
              <SceneCanvas
                reconstruction={reconstruction}
                textureFrames={frames}
                selectedFrameIndex={selectedFrameIndex}
                onSelectFrame={setSelectedFrameIndex}
              />
              {selectedFrame ? (
                <div className="selected-frame-preview">
                  <img
                    src={selectedFrame.thumbnail}
                    alt={`Selected sampled frame ${selectedFrameIndex! + 1}`}
                  />
                  <span>
                    Frame {selectedFrameIndex! + 1} · {selectedFrame.time.toFixed(2)}s
                  </span>
                </div>
              ) : null}
              <div className="viewer-caption">
                Drag to orbit · wheel to zoom · click a camera marker to select its source frame
              </div>
            </>
          ) : (
            <div className="empty-viewer">
              <div className="axis-mark" aria-hidden="true">
                XYZ
              </div>
              <p>The camera track and reconstructed geometry will appear here.</p>
            </div>
          )}
        </div>

        <aside className="method-panel">
          <h2>What happens</h2>
          <ol>
            <li>Sample the video locally at your requested rate, bounded by the frame cap.</li>
            <li>Match local features and build multi-frame tracks in Rust/WASM.</li>
            <li>Register supported cameras, triangulate sparse points, and refine accepted geometry.</li>
          </ol>
          <p className="method-note">
            Squares are accepted camera geometry: blue-center squares are the calibrated seed pair and
            plain squares are additional PnP or revisit registrations. Before calibration, dim circles
            are only approximate motion samples. Dense-eligible cameras are tracked as a separate
            subset and never inferred from the display path.
          </p>
          {activeRun && reconstruction ? (
            <div className="material-export">
              {(["observed", "learned"] as const).map(source => {
                const outlines = source === "learned" ? activeRun.learnedSurface?.outlines : activeRun.outlines;
                return outlines && <OutlineControls key={source} source={source} frames={frames} review={outlines}
                  selected={selection?.source === source && selection.kind === "outline" ? selection.object : undefined}
                  inspect={object => updateRun(activeRun.id, {
                    showReview: object ? { source, object, kind: "outline" } : undefined,
                    showLearned: false, scenePreview: null,
                  })}
                  save={blob => downloadFile(blob, activeRun.fileName.replace(/\.[^.]+$/, "") + `-${source}.outlines.glb`)} />;
              })}
              {(["observed", "learned"] as const).map(source => {
                const catalog = source === "learned" ? activeRun.learnedSurface?.catalog : activeRun.catalog;
                if (!catalog) { return null; }
                const { blob, matches, error } = catalog;
                const proposed = matches.filter(m => m.proposed && m.review);
                return <div key={source} className="material-export">
                  <details className="method-note">
                    <summary data-testid="catalog-summary">{source === "learned" ? "AI estimate" : "Observed surface"} · Catalog suggested {proposed.length} of {matches.length} objects</summary>
                    {matches.map(m => <p key={m.object}>
                      <strong>{m.label} · {m.template ?? "Unmatched"}</strong>{" "}
                      {m.fragment_iou !== null && m.heldout_iou !== null && m.heldout_frame !== null &&
                        <>Mask overlap on frame {m.heldout_frame + 1} changed from {Math.round(m.fragment_iou * 100)}% to {Math.round(m.heldout_iou * 100)}%. </>}
                      {m.median_rgb_error !== null && <>Median color error {m.median_rgb_error}/255 across {m.shared_color_samples} samples. </>}
                      {m.reason}
                    </p>)}
                  </details>
                  {error && <p role="alert">{error}</p>}
                  {blob && <>
                    <p className="method-note">Generated shapes replace fragments in a separate copy. Check contact with nearby surfaces and unseen sides.</p>
                    {proposed.map(m => {
                      const selected = selection?.source === source && selection.kind !== "outline" && selection.object === m.object;
                      const frame = frames[m.review!.camera.frame_index];
                      if (!frame) { return null; }
                      const [x, y, right, bottom] = m.review!.bbox;
                      const inspect = (original: boolean) => updateRun(activeRun.id, {
                        showReview: { source, object: m.object, kind: original ? "original" : "catalog" }, showLearned: false, scenePreview: null,
                      });
                      return <div key={m.object} className="catalog-choice">
                        <svg viewBox={`${x} ${y} ${right - x} ${bottom - y}`} role="img"
                          aria-label={`Source crop labeled ${m.label}`}>
                          <image href={frame.thumbnail} width={frame.width} height={frame.height} />
                        </svg>
                        <span>{m.label} · {m.template} · {frame.time.toFixed(2)} s</span>
                        <button type="button" aria-pressed={selected && selection.kind === "catalog"}
                          onClick={() => inspect(false)}>Inspect shape</button>
                        <button type="button" aria-pressed={selected && selection.kind === "original"}
                          onClick={() => inspect(true)}>Original fragment</button>
                        {selected && <button type="button" onClick={() => updateRun(activeRun.id, { showReview: undefined })}>Show camera evidence</button>}
                      </div>;
                    })}
                    <button type="button" data-testid={`catalog-${source}`} onClick={() =>
                      downloadFile(blob, activeRun.fileName.replace(/\.[^.]+$/, "") + `-${source}.catalog.glb`)
                    }>Export catalog GLB</button>
                  </>}
                </div>;
              })}
              {activeRun.learnedSurface && <>
                <p className="method-note">AI estimate · May contain gaps and misplaced surfaces. Keep the observed export for comparison.</p>
                <button type="button" onClick={() => updateRun(activeRun.id, { showLearned: !activeRun.showLearned, scenePreview: null, showReview: undefined })}>
                  {activeRun.showLearned ? "Show camera evidence" : "Inspect AI estimate"}
                </button>
                <button type="button" onClick={() => {
                  if (activeRun.learnedSurface) {
                    downloadFile(activeRun.learnedSurface.blob, activeRun.fileName.replace(/\.[^.]+$/, "") + "-learned.glb");
                  }
                }}>Export AI estimate GLB</button>
              </>}
              {observedPointCount(reconstruction) > 0 && (
                <button
                  type="button"
                  onClick={() => {
                    const fileName = activeRun.fileName.replace(/\.[^.]+$/, "");
                    downloadFile(observedPointCloudPly(reconstruction), `${fileName}-points.ply`);
                  }}
                >
                  Export point cloud (PLY)
                </button>
              )}
              <button
                type="button"
                disabled={
                  activeRun.detectingObjects || activeRun.generating || (!activeRun.nativeSurface && reconstruction.mesh_triangles.length === 0) ||
                  activeRun.materialExport?.busy === true
                }
                onClick={() => void exportTexturedSurface(activeRun)}
              >
                {exportLabel}
              </button>
              {(hasCompletedScene || activeRun.nativeSurface) && <>
                <button type="button" disabled={activeRun.materialExport?.busy || (!activeRun.nativeSurface && reconstruction.mesh_triangles.length === 0)}
                  onClick={() => activeRun.scenePreview ? updateRun(activeRun.id, { scenePreview: null }) : void exportTexturedSurface(activeRun, "preview")}>
                  {activeRun.scenePreview ? "Show camera evidence" : hasCompletedScene ? "Inspect completed scene" : "Inspect observed scene"}
                </button>
                <button type="button" disabled={activeRun.materialExport?.busy || (!activeRun.nativeSurface && reconstruction.mesh_triangles.length === 0)}
                  onClick={() => void exportTexturedSurface(activeRun, "observed")}>Export observed-only GLB</button>
              </>}
              <p className="method-note">{materialNote}</p>
            </div>
          ) : null}
        </aside>
      </section>

      {activeRun?.learnedBenchmark ? (
        <section className="section-block">
          <div className="section-heading">
            <div>
              <p className="eyebrow">Selected AI evidence</p>
              <h2>AI model diagnostics</h2>
            </div>
            <p>{learnedModeLabel(activeRun.mode)}</p>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Status</th>
                  <th>Backend</th>
                  <th>Frames</th>
                  <th>Diagnostic</th>
                </tr>
              </thead>
              <tbody>
                {activeRun.learnedBenchmark.providers.map((provider) => (
                  <tr key={provider.providerId}>
                    <td>{provider.label}</td>
                    <td>{provider.status}</td>
                    <td>{provider.runtimeLabel ?? provider.backend ?? "—"}</td>
                    <td>
                      {provider.selectedFrames.length > 0
                        ? provider.selectedFrames.map((frame) => frame + 1).join(", ")
                        : "—"}
                    </td>
                    <td>{provider.diagnostic}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      ) : null}

      {frames.length > 0 ? (
        <section className="section-block">
          <div className="section-heading">
            <div>
              <p className="eyebrow">Input evidence</p>
              <h2>Sampled frames</h2>
            </div>
            <p>
              {frames.length} frames · {activeRun?.samplingFps.toFixed(2)} target FPS · cap{" "}
              {activeRun?.frameCap ?? "auto"}
            </p>
          </div>
          <div className="frame-strip">
            {frames.map((frame, index) => {
              const frameState = reconstruction?.camera_state.frames[index] ?? null;
              const frameStatus = registrationStatusLabel(frameState);
              return (
                <button
                  key={`${frame.time}-${index}`}
                  type="button"
                  className={`frame-card${selectedFrameIndex === index ? " frame-card-selected" : ""}`}
                  aria-pressed={selectedFrameIndex === index}
                  aria-label={`Frame ${index + 1}, ${frame.time.toFixed(2)} seconds, ${frameStatus}`}
                  onClick={() => setSelectedFrameIndex(index)}
                >
                  <img src={frame.thumbnail} alt={`Sampled frame ${index + 1}`} />
                  <span>Frame {index + 1}</span>
                  <small>{frame.time.toFixed(2)}s</small>
                  <small className="frame-card-status">{frameStatus}</small>
                </button>
              );
            })}
          </div>
          {selectedFrameIndex !== null ? (
            <div className="selection-summary">
              <strong>
                Frame {selectedFrameIndex + 1}
                {selectedSelection ? ` · ${selectedSelection}` : ""}
              </strong>
              {selectedEvidence.length > 0 ? <span>{selectedEvidence.join(" · ")}</span> : null}
            </div>
          ) : null}
        </section>
      ) : null}

      {activeRun?.readiness || activeRun?.readinessError ? (
        <section className="section-block readiness">
          <div className="section-heading">
            <div>
              <h2>Input readiness</h2>
              <p>
                {activeRun.readiness
                  ? `Geometric reconstruction: ${activeRun.readiness.geometric_verdict}. ` +
                    (activeRun.readiness.sampling.decoded_time_samples < activeRun.readiness.pairs.length + 1
                      ? `${activeRun.readiness.pairs.length + 1 - activeRun.readiness.sampling.decoded_time_samples} sample times are seek positions (no decoded frame time reported). `
                      : "") +
                    `Max seek error ${activeRun.readiness.sampling.max_seek_error_seconds.toFixed(3)} s, ` +
                    `median sample interval ${activeRun.readiness.sampling.median_interval_seconds.toFixed(2)} s. ` +
                    "This is measured evidence about the sampled frames, not a confidence score; " +
                    "it never blocks reconstruction or generative paths."
                  : `Readiness could not be measured: ${activeRun.readinessError}`}
              </p>
            </div>
          </div>
          {activeRun.readiness && activeRun.readiness.issues.length > 0 ? (
            <ul className="warnings">
              {activeRun.readiness.issues.map((issue, index) => (
                <li key={`${issue.code}-${index}`} data-severity={issue.severity}>
                  <strong>{issue.severity === "blocking" ? "Blocking" : "Warning"}:</strong>{" "}
                  {issue.message}
                  {issue.frames.length > 0
                    ? ` (frames ${issue.frames.map((frame) => frame + 1).join(", ")})`
                    : ""}
                </li>
              ))}
            </ul>
          ) : null}
        </section>
      ) : null}

      {reconstruction ? (
        <details className="section-block diagnostics">
          <summary>Technical reconstruction evidence</summary>
          <div className="diagnostics-body">
            <div className="table-wrap">
              <table>
                <tbody>
                  <tr>
                    <th>Selected keyframes</th>
                    <td>
                      {reconstruction.multi_view.keyframes.length > 0
                        ? reconstruction.multi_view.keyframes
                            .map((frameIndex) => frameIndex + 1)
                            .join(", ")
                        : "None"}
                    </td>
                  </tr>
                  <tr>
                    <th>Clip segments</th>
                    <td>{describeClipSegments(reconstruction.multi_view.keyframe_selection)}</td>
                  </tr>
                  {reconstruction.multi_view.segment_solves?.length ? (
                    <tr>
                      <th>Segment solves</th>
                      <td>
                        {describeSegmentSolves(reconstruction.multi_view.segment_solves).map((line) => (
                          <div key={line}>{line}</div>
                        ))}
                      </td>
                    </tr>
                  ) : null}
                  <tr>
                    <th>Approximate motion samples</th>
                    <td>{reconstruction.camera_state.approximate_motion_samples.length}</td>
                  </tr>
                  <tr>
                    <th>Calibrated seed cameras</th>
                    <td>{reconstruction.camera_state.calibrated_seed_cameras.length}</td>
                  </tr>
                  <tr>
                    <th>Additional registered cameras</th>
                    <td>{reconstruction.camera_state.registered_cameras.length}</td>
                  </tr>
                  <tr>
                    <th>Dense-eligible cameras</th>
                    <td>{reconstruction.camera_state.dense_eligible_cameras.length}</td>
                  </tr>
                  <tr>
                    <th>Camera-track display</th>
                    <td>
                      {hasRegisteredGeometry
                        ? "Accepted seed and registered camera geometry"
                        : `${reconstruction.camera_state.approximate_motion_samples.length} approximate motion samples (not registered)`}
                    </td>
                  </tr>
                  <tr>
                    <th>Feature tracks</th>
                    <td>{reconstruction.multi_view.track_count}</td>
                  </tr>
                  <tr>
                    <th>{hasRegisteredGeometry ? "Sparse landmarks" : "Approximate preview points"}</th>
                    <td>{reconstruction.points.length}</td>
                  </tr>
                  <tr>
                    <th>Coarse dense points</th>
                    <td>{reconstruction.dense_points.length}</td>
                  </tr>
                  <tr>
                    <th>Mesh triangles</th>
                    <td>{reconstruction.mesh_triangles.length}</td>
                  </tr>
                  <tr>
                    <th>Geometry confidence</th>
                    <td>{describeGeometryConfidence(reconstruction)}</td>
                  </tr>
                  <tr>
                    <th>Confidence factors</th>
                    <td>{describeConfidenceFactors(reconstruction)}</td>
                  </tr>
                  <tr>
                    <th>Coarse collider</th>
                    <td>{describeCollider(reconstruction.collision)}</td>
                  </tr>
                  <tr>
                    <th>Walkable surfaces</th>
                    <td>{describeNavigation(reconstruction.navigation)}</td>
                  </tr>
                  <tr>
                    <th>Seed pair</th>
                    <td>
                      {reconstruction.calibrated_pair
                        ? `Frame ${reconstruction.calibrated_pair.from_frame + 1} → Frame ${reconstruction.calibrated_pair.to_frame + 1}`
                        : "No calibrated seed pair"}
                    </td>
                  </tr>
                  <tr>
                    <th>Bootstrap</th>
                    <td>{describeBootstrap(reconstruction.bootstrap)}</td>
                  </tr>
                  <tr>
                    <th>Rejected seed candidates</th>
                    <td>{describeSeedRejections(reconstruction.bootstrap)}</td>
                  </tr>
                  <tr>
                    <th>Dense camera set</th>
                    <td>
                      {reconstruction.dense.attempted && reconstruction.dense.reference_frame !== null
                        ? `Reference frame ${reconstruction.dense.reference_frame + 1}; source frames ${
                            reconstruction.dense.source_frames.length > 0
                              ? reconstruction.dense.source_frames
                                  .map((frameIndex) => frameIndex + 1)
                                  .join(", ")
                              : "none"
                          } · grid spacing ${reconstruction.dense.grid_stride} px`
                        : reconstruction.dense.skip_reason ?? "Not run"}
                    </td>
                  </tr>
                  <tr>
                    <th>Dense working set</th>
                    <td>
                      {(reconstruction.dense.working_set_estimate.total_bytes / (1024 * 1024)).toFixed(1)} MiB estimated
                      {` / ${(reconstruction.dense.working_set_budget_bytes / (1024 * 1024)).toFixed(0)} MiB budget`}
                      {reconstruction.dense.reference_view_limit !== null
                        ? ` · limited to ${reconstruction.dense.reference_view_limit} reference view(s); all views need ${(reconstruction.dense.full_working_set_bytes / (1024 * 1024)).toFixed(1)} MiB`
                        : ""}
                    </td>
                  </tr>
                  <tr>
                    <th>Bundle adjustment</th>
                    <td>
                      {reconstruction.multi_view.bundle_adjustment.accepted
                        ? "Accepted"
                        : reconstruction.multi_view.bundle_adjustment.attempted
                          ? "Rejected; previous geometry retained"
                          : "Not run"}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
            {reconstruction.warnings.length > 0 ? (
              <ul className="warnings">
                {reconstruction.warnings.map((warning) => (
                  <li key={warning}>{warning}</li>
                ))}
              </ul>
            ) : null}
          </div>
        </details>
      ) : null}

      <footer>
        User-selected videos never leave the browser. The optional Trevi test clip is fetched from
        Wikimedia Commons, then processed locally; the GitHub Pages demo has no upload endpoint.
      </footer>
    </main>
  );
}
