import type { CatalogReview } from "../src/localObjects";
import type { PreviewFrame } from "./ObjectDetections";
import type { VideoRun } from "./videoRun";

type Selection = NonNullable<VideoRun["showReview"]>;

/** Catalog shapes suggested for the objects of one surface, to compare and save. */
export function CatalogControls({ source, review, frames, selection, inspect, close, save }: {
  source: Selection["source"];
  review: CatalogReview;
  frames: PreviewFrame[];
  selection: Selection | undefined;
  inspect: (selection: Selection) => void;
  close: () => void;
  save: (blob: Blob) => void;
}) {
  const { blob, matches, error } = review;
  const proposed = matches.filter(m => m.proposed && m.review);
  return <div className="material-export">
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
        const show = (kind: "original" | "catalog") => inspect({ source, object: m.object, kind });
        return <div key={m.object} className="catalog-choice">
          <svg viewBox={`${x} ${y} ${right - x} ${bottom - y}`} role="img"
            aria-label={`Source crop labeled ${m.label}`}>
            <image href={frame.thumbnail} width={frame.width} height={frame.height} />
          </svg>
          <span>{m.label} · {m.template} · {frame.time.toFixed(2)} s</span>
          <button type="button" aria-pressed={selected && selection.kind === "catalog"}
            onClick={() => show("catalog")}>Inspect shape</button>
          <button type="button" aria-pressed={selected && selection.kind === "original"}
            onClick={() => show("original")}>Original fragment</button>
          {selected && <button type="button" onClick={close}>Show camera evidence</button>}
        </div>;
      })}
      <button type="button" data-testid={`catalog-${source}`} onClick={() => save(blob)}>Export catalog GLB</button>
    </>}
  </div>;
}
