import { useEffect, useState } from "react";
import { SceneCanvas } from "../src/SceneCanvas";
import { catalogCameraView, sceneCameraView, type CameraView } from "../src/sourceView";
import { MeshViewer } from "./ObjectModels";
import type { VideoRun } from "./videoRun";

function ScenePreview({ scene, camera, label }: { scene: Blob; camera?: CameraView; label: string }) {
  const [url, setUrl] = useState("");
  useEffect(() => {
    const next = URL.createObjectURL(scene);
    setUrl(next);
    return () => URL.revokeObjectURL(next);
  }, [scene]);
  return url ? <MeshViewer url={url} camera={camera} alt={label} /> : null;
}

/** The scene the user inspects: a reviewed object, a preview, or the camera evidence. */
export function SceneViewer({ activeRun, selectedFrameIndex, onSelectFrame }: {
  activeRun: VideoRun | null;
  selectedFrameIndex: number | null;
  onSelectFrame: (index: number | null) => void;
}) {
  const frames = activeRun?.frames ?? [];
  const reconstruction = activeRun?.reconstruction ?? null;
  const selectedFrame = selectedFrameIndex === null ? null : (frames[selectedFrameIndex] ?? null);
  const selection = activeRun?.showReview;
  const catalog = selection?.source === "learned" ? activeRun?.learnedSurface?.catalog : activeRun?.catalog;
  const outlines = selection?.source === "learned" ? activeRun?.learnedSurface?.outlines : activeRun?.outlines;
  const item = selection?.kind === "outline" && outlines?.items.find(m => m.object === selection.object);
  const review = item ? { ...item, focal_pixels: item.camera.focal_pixels } :
    catalog?.matches.find(m => m.object === selection?.object)?.review;
  const sourceFrame = review && frames[review.camera.frame_index];
  const reviewPreview = selection?.kind === "original"
    ? (selection.source === "learned" ? activeRun?.learnedSurface?.blob : activeRun?.nativeSurface)
    : item ? outlines?.blob : selection && catalog?.blob;
  return (
    <div className="viewer-panel">
      {reviewPreview && selection && review && sourceFrame ? (
        <ScenePreview key={selection.source + selection.object + selection.kind} scene={reviewPreview}
          label={item ? "Inferred 3D outline" : selection.kind === "original" ? "Original fragment" : "Generated catalog suggestion"}
          camera={catalogCameraView(review, sourceFrame)} />
      ) : activeRun?.showLearned && activeRun.learnedSurface ? (
        <ScenePreview scene={activeRun.learnedSurface.blob} camera={activeRun.learnedSurface.view} label="Estimated multi-view surface" />
      ) : activeRun?.scenePreview && reconstruction ? <ScenePreview label="Reconstructed scene" scene={activeRun.scenePreview} camera={sceneCameraView(reconstruction, frames, selectedFrameIndex)} /> : reconstruction ? (
        <>
          <SceneCanvas
            reconstruction={reconstruction}
            textureFrames={frames}
            selectedFrameIndex={selectedFrameIndex}
            onSelectFrame={onSelectFrame}
          />
          {selectedFrame ? (
            <div className="selected-frame-preview">
              <img
                src={selectedFrame.thumbnail}
                alt={`Selected sampled frame ${selectedFrameIndex! + 1}`}
              />
              <span>
                Frame {selectedFrameIndex! + 1} · {selectedFrame.time.toFixed(2)}s
              </span>
            </div>
          ) : null}
          <div className="viewer-caption">
            Drag to orbit · wheel to zoom · click a camera marker to select its source frame
          </div>
        </>
      ) : (
        <div className="empty-viewer">
          <div className="axis-mark" aria-hidden="true">
            XYZ
          </div>
          <p>The camera track and reconstructed geometry will appear here.</p>
        </div>
      )}
    </div>
  );
}
