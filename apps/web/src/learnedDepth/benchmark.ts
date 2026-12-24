import type { SampledFrame } from "../reconstruction";
import type { ReconstructionResult } from "../reconstruction/result";
import {
  learnedProviderDescriptor,
  learnedProvidersForMode,
  type LearnedProviderId,
  type LearnedReconstructionMode,
} from "./catalog";
import { evaluateRelativeDepthGeometry } from "./geometry";
import { evidenceQuality, median, percentile } from "./metrics";
import { createLearnedProviderSession } from "./runtime";
import { selectLearnedFrameIndices } from "./selection";
import type {
  LearnedBenchmarkSuite,
  LearnedGeometryBenchmark,
  LearnedProviderBenchmark,
  RelativeDepthFrameEvidence,
} from "./types";

function mean(values: number[]): number | null {
  if (values.length === 0) return null;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function summarizeGeometry(
  evaluation: Awaited<ReturnType<typeof evaluateRelativeDepthGeometry>>,
): LearnedGeometryBenchmark | null {
  if (!evaluation) return null;
  const errors = evaluation.frames
    .map((frame) => frame.median_relative_error)
    .filter((value): value is number => value !== null && Number.isFinite(value));
  const agreement = evaluation.frames
    .map((frame) => frame.agreement_ratio_15_percent)
    .filter((value): value is number => value !== null && Number.isFinite(value));
  return {
    evaluatedFrames: evaluation.frames.length,
    usableFrames: evaluation.frames.filter((frame) => frame.calibration_usable).length,
    medianRelativeError: median(errors),
    meanAgreementRatio15Percent: mean(agreement),
  };
}

async function benchmarkProvider(
  providerId: LearnedProviderId,
  frames: SampledFrame[],
  selectedFrames: number[],
  reconstruction: ReconstructionResult,
): Promise<LearnedProviderBenchmark> {
  const descriptor = learnedProviderDescriptor(providerId);
  if (selectedFrames.length === 0) {
    return {
      providerId,
      label: descriptor.label,
      status: "skipped",
      backend: null,
      runtimeLabel: null,
      modelReference: descriptor.modelReference,
      approximateDownloadBytes: descriptor.approximateDownloadBytes,
      selectedFrames,
      loadMs: null,
      inferenceMs: [],
      medianInferenceMs: null,
      p90InferenceMs: null,
      finiteEvidenceRatio: null,
      confidenceCoverage: null,
      geometricAgreement: null,
      diagnostic: `Skipped because the classical reconstruction exposed no accepted registered cameras. ${reconstruction.bootstrap.summary}`,
    };
  }

  const loadStartedAt = performance.now();
  let session: Awaited<ReturnType<typeof createLearnedProviderSession>> | null = null;
  try {
    session = await createLearnedProviderSession(providerId);
    const loadMs = performance.now() - loadStartedAt;
    const inferenceMs: number[] = [];
    const finiteRatios: number[] = [];
    const confidenceCoverage: number[] = [];
    const relativeDepthEvidence: RelativeDepthFrameEvidence[] = [];

    for (const frameIndex of selectedFrames) {
      const frame = frames[frameIndex];
      if (!frame) throw new Error(`selected learned frame ${frameIndex} is missing`);
      const evidence = await session.infer(frame, frameIndex);
      inferenceMs.push(evidence.inferenceMs);
      const quality = evidenceQuality(evidence);
      finiteRatios.push(quality.finiteRatio);
      if (quality.confidenceCoverage !== null) {
        confidenceCoverage.push(quality.confidenceCoverage);
      }
      if (evidence.representation === "relative_depth") {
        relativeDepthEvidence.push(evidence);
      }
    }

    const geometryEvaluation =
      relativeDepthEvidence.length > 0
        ? await evaluateRelativeDepthGeometry(reconstruction, relativeDepthEvidence)
        : null;
    const geometricAgreement = summarizeGeometry(geometryEvaluation);
    const diagnostic =
      descriptor.evidence === "affine_point_map"
        ? "Raw MoGe affine point evidence only; focal/shift recovery and Rust cross-view validation are still required before geometry promotion."
        : geometricAgreement
          ? `Rust aligned relative depth to final SfM geometry on ${geometricAgreement.usableFrames}/${geometricAgreement.evaluatedFrames} evaluated frames; this is still diagnostic evidence, not promoted mesh geometry.`
          : "Relative-depth inference completed, but accepted dense geometry was insufficient for Rust alignment diagnostics.";

    return {
      providerId,
      label: descriptor.label,
      status: "completed",
      backend: session.backend,
      runtimeLabel: session.runtimeLabel,
      modelReference: descriptor.modelReference,
      approximateDownloadBytes: descriptor.approximateDownloadBytes,
      selectedFrames,
      loadMs,
      inferenceMs,
      medianInferenceMs: median(inferenceMs),
      p90InferenceMs: percentile(inferenceMs, 0.9),
      finiteEvidenceRatio: mean(finiteRatios),
      confidenceCoverage: mean(confidenceCoverage),
      geometricAgreement,
      diagnostic,
    };
  } catch (error) {
    return {
      providerId,
      label: descriptor.label,
      status: "failed",
      backend: session?.backend ?? null,
      runtimeLabel: session?.runtimeLabel ?? null,
      modelReference: descriptor.modelReference,
      approximateDownloadBytes: descriptor.approximateDownloadBytes,
      selectedFrames,
      loadMs: null,
      inferenceMs: [],
      medianInferenceMs: null,
      p90InferenceMs: null,
      finiteEvidenceRatio: null,
      confidenceCoverage: null,
      geometricAgreement: null,
      diagnostic: error instanceof Error ? error.message : String(error),
    };
  } finally {
    try {
      await session?.dispose();
    } catch (cleanupError) {
      // Cleanup failure must not discard evidence or diagnostics that were already collected.
      console.warn(`${descriptor.label} cleanup failed`, cleanupError);
    }
  }
}

export async function benchmarkLearnedMode(
  mode: LearnedReconstructionMode,
  frames: SampledFrame[],
  reconstruction: ReconstructionResult,
): Promise<LearnedBenchmarkSuite | null> {
  const providerIds = learnedProvidersForMode(mode);
  if (providerIds.length === 0) return null;

  const selectedFrames = selectLearnedFrameIndices(reconstruction);
  const providers: LearnedProviderBenchmark[] = [];
  for (const providerId of providerIds) {
    providers.push(await benchmarkProvider(providerId, frames, selectedFrames, reconstruction));
  }
  return {
    selectedFrames,
    generatedAt: new Date().toISOString(),
    providers,
  };
}
