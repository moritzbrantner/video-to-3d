import type { OutlineReview } from "../src/localObjects";
import type { PreviewFrame } from "./ObjectDetections";

type Props = {
  source: "observed" | "learned";
  review: OutlineReview;
  frames: PreviewFrame[];
  selected?: string;
  inspect: (object?: string) => void;
  save: (blob: Blob) => void;
};

export function OutlineControls({ source, review, frames, selected, inspect, save }: Props) {
  const { items, blob, error } = review;
  const shapes = items.filter(item => item.triangles > 0);
  return <div className="material-export">
    <details className="method-note">
      <summary data-testid="outlines-summary">
        {source === "learned" ? "AI estimate" : "Observed surface"} · 3D outlines for {shapes.length} of {items.length} objects
      </summary>
      {items.map(item => <p key={item.object}>
        <strong>{item.label} · Frame {item.camera.frame_index + 1}</strong>{" "}
        {item.anchors} depth samples cover {Math.round(item.coverage * 100)}% of the mask.{" "}
        {item.checks.length > 0 && <>Mask overlap in other frames was {item.checks.map(([frame, iou]) =>
          `${Math.round(iou * 100)}% (#${frame + 1})`).join(", ")}. </>}
        {item.reason}
      </p>)}
    </details>
    {error && <p role="alert">{error}</p>}
    {blob && <>
      <p className="method-note">These open surfaces use mask edges and nearby depth. Check the detected labels against the video. Hidden sides are missing.</p>
      {shapes.map(({ object, camera, label, bbox: [x, y, right, bottom] }) => {
        const frame = frames[camera.frame_index];
        if (!frame) { return null; }
        return <div key={object} className="catalog-choice">
          <svg viewBox={`${x} ${y} ${right - x} ${bottom - y}`} role="img" aria-label={`Source crop labeled ${label}`}>
            <image href={frame.thumbnail} width={frame.width} height={frame.height} />
          </svg>
          <span>{label} · {frame.time.toFixed(2)} s</span>
          <button type="button" aria-pressed={selected === object}
            onClick={() => inspect(selected === object ? undefined : object)}>
            {selected === object ? "Show camera evidence" : "Inspect 3D outline"}
          </button>
        </div>;
      })}
      <button type="button" data-testid={`outlines-${source}`} onClick={() => save(blob)}>Export outlines GLB</button>
    </>}
  </div>;
}
