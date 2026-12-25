/** One selected video and everything its reconstruction has produced so far. */
import { learnedModeLabel, type LearnedBenchmarkSuite, type LearnedReconstructionMode } from "../src/learnedDepth";
import type {
  CatalogReview, estimateStudioSurface, ObjectModels as ModelRun, OutlineReview,
} from "../src/localObjects";
import { observedPointCount } from "../src/pointCloud";
import type { ReadinessReport } from "../src/readiness";
import type { ReconstructionResult } from "../src/reconstruction/result";
import type { RecordedAppearance, ReferenceImage } from "../src/surfaceMaterials";
import type { ImportedInventory, PreviewFrame } from "./ObjectDetections";

export type RunPhase =
  | "queued"
  | "sampling"
  | "reconstructing"
  | "learned"
  | "done"
  | "points"
  | "preview"
  | "error";
export type StatusPhase = "idle" | "detecting" | "generating" | RunPhase;

export type VideoRun = {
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

/** The last material bake; its appearance record lets the next one reuse textures. */
type MaterialExportState = {
  busy: boolean;
  diagnostic: string;
  error: string;
  appearance: RecordedAppearance[];
};

/** What a run was started with. */
export type RunSettings = Pick<VideoRun, "samplingFps" | "frameCap" | "mode">;

export function newVideoRun(id: string, fileName: string, file: File | null, settings: RunSettings): VideoRun {
  return {
    ...settings, id, fileName, file,
    phase: "queued", error: "",
    frames: [], reconstruction: null, cameraRegistration: "",
    readiness: null, readinessError: "",
    learnedBenchmark: null,
    objectInventory: null, detectingObjects: false, detectionError: "",
    models: null, generating: false, generationError: "",
    referenceImages: [], materialExport: null, scenePreview: null, nativeSurface: null,
  };
}

/** The surface can be exported or inspected. */
export function hasSurface(run: VideoRun): boolean {
  return Boolean(run.nativeSurface) || (run.reconstruction?.mesh_triangles.length ?? 0) > 0;
}

/** At least one generated object was placed, so a completed scene exists. */
export function hasPlacedObjects(run: VideoRun): boolean {
  return run.models?.candidates.some(c => c.placement === "accepted" && c.meshUrl) ?? false;
}

export function geometryPhase(result: ReconstructionResult): RunPhase {
  if (result.mesh_triangles.length > 0) {
    return "done";
  }
  return observedPointCount(result) > 0 ? "points" : "preview";
}

export function phaseLabel(phase: Exclude<StatusPhase, "idle">): string {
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

/** The status line: what is running now, else how the runs ended. */
export function runProgress(
  runs: VideoRun[], activeRun: VideoRun | null, demoDownloading: boolean,
): { status: string; phase: StatusPhase; processing: VideoRun | undefined } {
  const processing = runs.find(
    (run) =>
      run.phase === "sampling" || run.phase === "reconstructing" || run.phase === "learned" || run.detectingObjects || run.generating,
  );
  if (demoDownloading) {
    return { status: "Downloading the Trevi test video from Wikimedia Commons…", phase: "sampling", processing };
  }
  if (!processing) {
    return { status: outcomes(runs), phase: activeRun?.phase ?? "idle", processing };
  }
  const position = `video ${runs.indexOf(processing) + 1} of ${runs.length}`;
  if (processing.generating) {
    return { status: `Reconstructing objects in ${position} locally…`, phase: "generating", processing };
  }
  if (processing.phase === "sampling") {
    return { status: `Sampling ${position} locally…`, phase: "sampling", processing };
  }
  if (processing.phase === "reconstructing") {
    return { status: `Running Rust/WASM reconstruction for ${position}…`, phase: "reconstructing", processing };
  }
  if (processing.phase === "learned") {
    return {
      status: `Running ${learnedModeLabel(processing.mode)} on accepted frames for ${position}…`, phase: "learned", processing,
    };
  }
  return { status: `Detecting objects in ${position} locally…`, phase: "detecting", processing };
}

function outcomes(runs: VideoRun[]): string {
  if (runs.length === 0) { return "Choose one or more videos to begin"; }
  if (runs.length === 1) { return phaseLabel(runs[0].phase); }
  const counts = new Map<string, number>();
  for (const run of runs) {
    const label = phaseLabel(run.phase);
    counts.set(label, (counts.get(label) ?? 0) + 1);
  }
  return Array.from(counts, ([label, count]) => `${label} (${count})`).join(" · ");
}
