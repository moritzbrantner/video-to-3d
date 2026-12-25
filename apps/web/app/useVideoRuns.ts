/** Runs the selected videos one after the other and keeps what each one produced. */
import { useState } from "react";
import { assertSameFrames, detectInBrowser } from "../src/browserObjects";
import { benchmarkLearnedMode, learnedModeLabel, type LearnedBenchmarkSuite } from "../src/learnedDepth";
import {
  completeLocalScene, detectInLocalStudio, estimateStudioSurface, localStudio, needsLearnedSurface,
  reconstructLocalObjects, reconstructStudioFrames,
} from "../src/localObjects";
import { assessReadiness, type ReadinessReport } from "../src/readiness";
import type { SampledFrame } from "../src/reconstruction";
import type { ReconstructionResult } from "../src/reconstruction/result";
import { bakeTexturedSurface, retainReferenceImages } from "../src/surfaceMaterials";
import { sampleVideoWithInfo } from "../src/video";
import { downloadFile, fileStem } from "./download";
import { previewFrames, readInventory, type ImportedInventory } from "./ObjectDetections";
import { downloadTreviDemo, TREVI_DEMO_FILE_NAME } from "./treviDemo";
import type { RunSettingsState } from "./useRunSettings";
import { geometryPhase, hasPlacedObjects, newVideoRun, type VideoRun } from "./videoRun";

export function useVideoRuns(settings: RunSettingsState) {
  const [runs, setRuns] = useState<VideoRun[]>([]);
  const [activeRunId, setActiveRunId] = useState("");
  const [batchRunning, setBatchRunning] = useState(false);
  const [demoDownloading, setDemoDownloading] = useState(false);
  const [selectedFrameIndex, setSelectedFrameIndex] = useState<number | null>(null);

  function updateRun(id: string, update: Partial<VideoRun>) {
    setRuns((current) =>
      current.map((run) => (run.id === id ? { ...run, ...update } : run)),
    );
  }

  async function runFiles(files: File[]) {
    const runSettings = settings.normalized();
    settings.setSamplingFps(runSettings.samplingFps);
    settings.setFrameCap(runSettings.frameCap);

    const nextRuns = files.map((file, index) =>
      newVideoRun(`${file.name}:${file.size}:${file.lastModified}:${index}`, file.name, file, runSettings));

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
      downloadFile(run.scenePreview, `${fileStem(run.fileName)}-completed.glb`);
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
      const complete = action !== "observed" && hasPlacedObjects(run);
      const scene = complete && run.models ? await completeLocalScene(blob, run.models) : blob;
      if (action === "preview") {
        updateRun(run.id, { scenePreview: scene, showLearned: false, showReview: undefined });
      } else {
        downloadFile(scene, `${fileStem(run.fileName)}-${complete ? "completed" : "observed"}.glb`);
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

  async function runVideos(files: File[]) {
    if (files.length === 0 || batchRunning) return;

    setBatchRunning(true);
    try {
      await runFiles(files);
    } finally {
      setBatchRunning(false);
    }
  }

  async function runTreviDemo() {
    if (batchRunning) return;

    setRuns([]);
    setActiveRunId("");
    setSelectedFrameIndex(null);
    setBatchRunning(true);
    setDemoDownloading(true);
    try {
      const file = await downloadTreviDemo();
      setDemoDownloading(false);
      await runFiles([file]);
    } catch (caught) {
      const failedRun: VideoRun = {
        ...newVideoRun("trevi-fountain-demo:error", TREVI_DEMO_FILE_NAME, null, settings.normalized()),
        phase: "error",
        error: caught instanceof Error ? caught.message : String(caught),
      };
      setRuns([failedRun]);
      setActiveRunId(failedRun.id);
      setSelectedFrameIndex(null);
    } finally {
      setDemoDownloading(false);
      setBatchRunning(false);
    }
  }

  function selectRun(id: string) {
    setActiveRunId(id);
    setSelectedFrameIndex(null);
  }

  return {
    runs, activeRun: runs.find((run) => run.id === activeRunId) ?? runs[0] ?? null, selectRun, updateRun,
    selectedFrameIndex, setSelectedFrameIndex, batchRunning, demoDownloading,
    runVideos, runTreviDemo, importObjectInventory, detectObjectsInBrowser, exportTexturedSurface,
  };
}
