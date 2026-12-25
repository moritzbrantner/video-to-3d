"use client";

import { learnedModeLabel } from "../src/learnedDepth";
import { localStudio } from "../src/localObjects";
import { downloadFile, fileStem } from "./download";
import { FrameStrip } from "./FrameStrip";
import { InputReadiness } from "./InputReadiness";
import { LearnedDiagnostics } from "./LearnedDiagnostics";
import { ObjectDetections } from "./ObjectDetections";
import { ObjectModels } from "./ObjectModels";
import { ReconstructionEvidence } from "./ReconstructionEvidence";
import { RunControls } from "./RunControls";
import { SceneExports } from "./SceneExports";
import { SceneViewer } from "./SceneViewer";
import { TREVI_DEMO_FILE_NAME } from "./treviDemo";
import { useRunSettings } from "./useRunSettings";
import { useVideoRuns } from "./useVideoRuns";
import { phaseLabel, runProgress } from "./videoRun";

export default function Home() {
  const settings = useRunSettings();
  const {
    runs, activeRun, selectRun, updateRun, selectedFrameIndex, setSelectedFrameIndex, batchRunning, demoDownloading,
    runVideos, runTreviDemo, importObjectInventory, detectObjectsInBrowser, exportTexturedSurface,
  } = useVideoRuns(settings);
  const { status, phase, processing } = runProgress(runs, activeRun, demoDownloading);
  const shownFile = demoDownloading ? TREVI_DEMO_FILE_NAME : processing?.fileName ?? activeRun?.fileName;
  const frames = activeRun?.frames ?? [];
  const reconstruction = activeRun?.reconstruction ?? null;
  const error = activeRun?.error ?? "";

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
        <RunControls settings={settings} disabled={batchRunning} demoDownloading={demoDownloading}
          onVideos={(files) => void runVideos(files)} onDemo={() => void runTreviDemo()} />
      </header>

      <section className="scene-status">
        <strong>Scene detection:</strong> the reconstruction splits a clip into segments at hard cuts,
        lost overlap and motion jumps, and solves every segment with a usable seed pair on its own
        (see Segment solves). The viewer shows the segment with the strongest seed; other segments
        are not yet related to it. The scenedetect-rs integration is not used yet.
      </section>

      <section className="status-line" aria-live="polite">
        <span className={`status-dot status-${phase}`} />
        <strong>{status}</strong>
        {shownFile ? <span>{shownFile}</span> : null}
      </section>

      {runs.length > 0 ? (
        <nav className="video-runs" aria-label="Selected videos">
          {runs.map((run) => (
            <button
              key={run.id}
              type="button"
              className={`video-run${run.id === activeRun?.id ? " video-run-active" : ""}`}
              aria-pressed={run.id === activeRun?.id}
              onClick={() => selectRun(run.id)}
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
                `${fileStem(activeRun.fileName)}.objects.json`);
            }
          }}
          onImport={(objectInventory) => void importObjectInventory(activeRun, objectInventory)} />
      )}

      {activeRun && <ObjectModels key={`models-${activeRun.id}`} frames={frames} scene={reconstruction} result={activeRun.models} running={activeRun.generating}
        error={activeRun.generationError} onFrame={setSelectedFrameIndex} />}

      <section className="workspace">
        <SceneViewer activeRun={activeRun} selectedFrameIndex={selectedFrameIndex} onSelectFrame={setSelectedFrameIndex} />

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
            <SceneExports activeRun={activeRun} reconstruction={reconstruction}
              update={(update) => updateRun(activeRun.id, update)}
              exportSurface={(action) => void exportTexturedSurface(activeRun, action)} />
          ) : null}
        </aside>
      </section>

      {activeRun?.learnedBenchmark ? (
        <LearnedDiagnostics mode={activeRun.mode} benchmark={activeRun.learnedBenchmark} />
      ) : null}

      {activeRun && frames.length > 0 ? (
        <FrameStrip activeRun={activeRun} selectedFrameIndex={selectedFrameIndex} onSelectFrame={setSelectedFrameIndex} />
      ) : null}

      {activeRun?.readiness || activeRun?.readinessError ? (
        <InputReadiness readiness={activeRun.readiness} error={activeRun.readinessError} />
      ) : null}

      {reconstruction ? (
        <ReconstructionEvidence reconstruction={reconstruction} />
      ) : null}

      <footer>
        User-selected videos never leave the browser. The optional Trevi test clip is fetched from
        Wikimedia Commons, then processed locally; the GitHub Pages demo has no upload endpoint.
      </footer>
    </main>
  );
}
