import { LEARNED_PROVIDER_CATALOG, learnedModeFromQueryParam, type LearnedReconstructionMode } from "../src/learnedDepth";
import { MAX_SAMPLING_FPS } from "../src/videoSampling";
import { TREVI_DEMO_FILE_PAGE, TREVI_DEMO_LICENSE } from "./treviDemo";
import { MAX_FRAME_CAP, MIN_FRAME_CAP, MIN_SAMPLING_FPS, type RunSettingsState } from "./useRunSettings";

/** What the chosen algorithm runs and how much it downloads. */
function modeHelp(mode: LearnedReconstructionMode): string {
  if (mode === "benchmark") {
    const totalDownloadBytes = LEARNED_PROVIDER_CATALOG.reduce(
      (sum, provider) => sum + provider.approximateDownloadBytes,
      0,
    );
    return `Runs both browser-local AI providers after the Rust camera reconstruction (~${Math.round(totalDownloadBytes / 1_000_000)} MB of model weights total).`;
  }
  const provider = mode === "classic" ? undefined : LEARNED_PROVIDER_CATALOG.find(({ id }) => id === mode);
  if (provider) {
    return `Runs ${provider.label} after the Rust camera reconstruction (~${Math.round(provider.approximateDownloadBytes / 1_000_000)} MB model download). Its output remains evidence until Rust validation/fusion accepts it.`;
  }
  return "Classical Rust/WASM feature matching, camera registration, dense depth, and surface reconstruction.";
}

/** Settings for the next videos, and the ways to choose them. */
export function RunControls({ settings, disabled, demoDownloading, onVideos, onDemo }: {
  settings: RunSettingsState;
  disabled: boolean;
  demoDownloading: boolean;
  onVideos: (files: File[]) => void;
  onDemo: () => void;
}) {
  return (
    <div className="run-controls">
      <label className="reconstruction-mode-control">
        <span>Algorithm / AI model</span>
        <select
          value={settings.mode}
          disabled={disabled}
          onChange={(event) => settings.selectMode(learnedModeFromQueryParam(event.currentTarget.value))}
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
      <small className="reconstruction-mode-note">{modeHelp(settings.mode)}</small>
      <div className="sampling-controls" aria-label="Sampling controls">
        <label>
          <span>Sample FPS</span>
          <input
            type="number"
            min={MIN_SAMPLING_FPS}
            max={MAX_SAMPLING_FPS}
            step="0.25"
            value={settings.samplingFps}
            disabled={disabled}
            onChange={(event) => {
              if (Number.isFinite(event.currentTarget.valueAsNumber)) {
                settings.setSamplingFps(event.currentTarget.valueAsNumber);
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
            value={settings.frameCap ?? ""}
            placeholder="auto"
            disabled={disabled}
            onChange={(event) => {
              const value = event.currentTarget.valueAsNumber;
              settings.setFrameCap(Number.isFinite(value) ? value : null);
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
            onChange={(event) => {
              const files = Array.from(event.target.files ?? []);
              event.target.value = "";
              onVideos(files);
            }}
            disabled={disabled}
          />
          Select video files
        </label>
        <button
          type="button"
          className="demo-button"
          onClick={onDemo}
          disabled={disabled}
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
  );
}
