/** The settings for newly selected videos. The mode is kept in the page address. */
import { useEffect, useState } from "react";
import { learnedModeFromQueryParam, learnedModeQueryParam, type LearnedReconstructionMode } from "../src/learnedDepth";
import { DEFAULT_SAMPLING_FPS, MAX_SAMPLED_FRAMES, MAX_SAMPLING_FPS } from "../src/videoSampling";
import type { RunSettings } from "./videoRun";

export const MIN_SAMPLING_FPS = 0.25;
export const MIN_FRAME_CAP = 4;
export const MAX_FRAME_CAP = MAX_SAMPLED_FRAMES;
const RECONSTRUCTION_MODE_QUERY_PARAM = "reconstruction";

function normalizedSamplingFps(value: number): number {
  if (!Number.isFinite(value)) return DEFAULT_SAMPLING_FPS;
  return Math.min(MAX_SAMPLING_FPS, Math.max(MIN_SAMPLING_FPS, value));
}

function normalizedFrameCap(value: number | null): number | null {
  if (value === null || !Number.isFinite(value)) return null;
  return Math.min(MAX_FRAME_CAP, Math.max(MIN_FRAME_CAP, Math.floor(value)));
}

export function useRunSettings() {
  const [samplingFps, setSamplingFps] = useState(DEFAULT_SAMPLING_FPS);
  const [frameCap, setFrameCap] = useState<number | null>(null);
  const [mode, setMode] = useState<LearnedReconstructionMode>("classic");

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

  /** The entered values, brought into the range a run accepts. */
  function normalized(): RunSettings {
    return { samplingFps: normalizedSamplingFps(samplingFps), frameCap: normalizedFrameCap(frameCap), mode };
  }

  return { samplingFps, setSamplingFps, frameCap, setFrameCap, mode, selectMode, normalized };
}

export type RunSettingsState = ReturnType<typeof useRunSettings>;
