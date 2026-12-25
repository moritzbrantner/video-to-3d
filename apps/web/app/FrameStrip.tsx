import { describeFrameSelection } from "../src/reconstruction/describe";
import type { FrameCameraState } from "../src/reconstruction/result";
import type { VideoRun } from "./videoRun";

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

/** The sampled frames with what became of each one's camera. */
export function FrameStrip({ activeRun, selectedFrameIndex, onSelectFrame }: {
  activeRun: VideoRun;
  selectedFrameIndex: number | null;
  onSelectFrame: (index: number) => void;
}) {
  const { frames, reconstruction } = activeRun;
  const selectedSelection =
    selectedFrameIndex !== null && reconstruction
      ? describeFrameSelection(reconstruction.multi_view.keyframe_selection, selectedFrameIndex)
      : null;
  const selectedEvidence = selectedFrameEvidence(
    selectedFrameIndex === null ? null : (reconstruction?.camera_state.frames[selectedFrameIndex] ?? null),
  );
  return (
    <section className="section-block">
      <div className="section-heading">
        <div>
          <p className="eyebrow">Input evidence</p>
          <h2>Sampled frames</h2>
        </div>
        <p>
          {frames.length} frames · {activeRun.samplingFps.toFixed(2)} target FPS · cap{" "}
          {activeRun.frameCap ?? "auto"}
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
              onClick={() => onSelectFrame(index)}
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
  );
}
