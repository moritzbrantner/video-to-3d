import { observedPointCloudPly, observedPointCount } from "../src/pointCloud";
import type { ReconstructionResult } from "../src/reconstruction/result";
import { CatalogControls } from "./CatalogControls";
import { downloadFile, fileStem } from "./download";
import { OutlineControls } from "./OutlineReview";
import { hasPlacedObjects, hasSurface, type VideoRun } from "./videoRun";

function exportNote(run: VideoRun, reconstruction: ReconstructionResult): string {
  if (run.materialExport?.error) {
    return `Material export failed: ${run.materialExport.error}`;
  }
  if (hasSurface(run)) {
    return run.materialExport?.diagnostic || "The GLB contains the reconstructed surface and its baked appearance.";
  }
  return reconstruction.camera_state.calibrated_seed_cameras.length === 2
    ? "No observed surface triangles were recovered."
    : "Try a clip where the camera moves sideways around a textured, stationary subject.";
}

/** Everything a run can be inspected as or saved to. */
export function SceneExports({ activeRun, reconstruction, update, exportSurface }: {
  activeRun: VideoRun;
  reconstruction: ReconstructionResult;
  update: (update: Partial<VideoRun>) => void;
  exportSurface: (action: "completed" | "observed" | "preview") => void;
}) {
  const { frames, showReview: selection } = activeRun;
  const completed = hasPlacedObjects(activeRun);
  let exportLabel = completed ? "Export completed scene GLB" : "Export textured GLB";
  if (activeRun.materialExport?.busy) { exportLabel = "Baking materials…"; }
  return (
    <div className="material-export">
      {(["observed", "learned"] as const).map(source => {
        const outlines = source === "learned" ? activeRun.learnedSurface?.outlines : activeRun.outlines;
        return outlines && <OutlineControls key={source} source={source} frames={frames} review={outlines}
          selected={selection?.source === source && selection.kind === "outline" ? selection.object : undefined}
          inspect={object => update({
            showReview: object ? { source, object, kind: "outline" } : undefined,
            showLearned: false, scenePreview: null,
          })}
          save={blob => downloadFile(blob, fileStem(activeRun.fileName) + `-${source}.outlines.glb`)} />;
      })}
      {(["observed", "learned"] as const).map(source => {
        const catalog = source === "learned" ? activeRun.learnedSurface?.catalog : activeRun.catalog;
        return catalog && <CatalogControls key={source} source={source} frames={frames} review={catalog} selection={selection}
          inspect={showReview => update({ showReview, showLearned: false, scenePreview: null })}
          close={() => update({ showReview: undefined })}
          save={blob => downloadFile(blob, fileStem(activeRun.fileName) + `-${source}.catalog.glb`)} />;
      })}
      {activeRun.learnedSurface && <>
        <p className="method-note">AI estimate · May contain gaps and misplaced surfaces. Keep the observed export for comparison.</p>
        <button type="button" onClick={() => update({ showLearned: !activeRun.showLearned, scenePreview: null, showReview: undefined })}>
          {activeRun.showLearned ? "Show camera evidence" : "Inspect AI estimate"}
        </button>
        <button type="button" onClick={() => {
          if (activeRun.learnedSurface) {
            downloadFile(activeRun.learnedSurface.blob, fileStem(activeRun.fileName) + "-learned.glb");
          }
        }}>Export AI estimate GLB</button>
      </>}
      {observedPointCount(reconstruction) > 0 && (
        <button
          type="button"
          onClick={() => {
            downloadFile(observedPointCloudPly(reconstruction), `${fileStem(activeRun.fileName)}-points.ply`);
          }}
        >
          Export point cloud (PLY)
        </button>
      )}
      <button
        type="button"
        disabled={
          activeRun.detectingObjects || activeRun.generating || !hasSurface(activeRun) ||
          activeRun.materialExport?.busy === true
        }
        onClick={() => exportSurface("completed")}
      >
        {exportLabel}
      </button>
      {(completed || activeRun.nativeSurface) && <>
        <button type="button" disabled={activeRun.materialExport?.busy || !hasSurface(activeRun)}
          onClick={() => activeRun.scenePreview ? update({ scenePreview: null }) : exportSurface("preview")}>
          {activeRun.scenePreview ? "Show camera evidence" : completed ? "Inspect completed scene" : "Inspect observed scene"}
        </button>
        <button type="button" disabled={activeRun.materialExport?.busy || !hasSurface(activeRun)}
          onClick={() => exportSurface("observed")}>Export observed-only GLB</button>
      </>}
      <p className="method-note">{exportNote(activeRun, reconstruction)}</p>
    </div>
  );
}
