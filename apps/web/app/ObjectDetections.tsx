import { useEffect, useRef, useState } from "react";
import {
  frameUncertainties, trackFrameState, trackTimeline, uncertaintyCounts, UNCERTAINTY_KINDS,
  type Inventory, type Mask, type Track,
} from "../src/semanticInventory";
import { loadReconstructionWasm, type SampledFrame } from "../src/reconstruction";
import { reviewDetections, type DetectionCorrection } from "../src/detectionCorrections";
import { DetectionCorrections, MaskPainter, type MaskEdit } from "./DetectionCorrections";
import { BROWSER_OBJECT_DOWNLOAD_MB } from "../src/browserObjects";

export type PreviewFrame = Pick<SampledFrame, "height" | "thumbnail" | "time" | "width"> & {
  contentHash: string | null;
};

export async function previewFrames(frames: SampledFrame[]): Promise<PreviewFrame[]> {
  return Promise.all(frames.map(async ({ width, height, time, thumbnail, rgba }) => {
    let contentHash = null;
    if (globalThis.crypto?.subtle) {
      const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", rgba));
      contentHash = "sha256:" + Array.from(digest, (byte) => byte.toString(16).padStart(2, "0")).join("");
    }
    return { width, height, time, thumbnail, contentHash };
  }));
}

/**
 * Detections shown in the app. After user corrections (#72), `json` is the
 * reviewed inventory, `provider` the unchanged provider detections and
 * `corrections` what the user changed, in order.
 */
export type ImportedInventory = {
  inventory: Inventory;
  json: string;
  provider?: string;
  corrections?: DetectionCorrection[];
  correctionsDocument?: string;
};

export async function readInventory(json: string, frames: PreviewFrame[]): Promise<ImportedInventory> {
  const value: unknown = JSON.parse(json);
  const wasm = await loadReconstructionWasm();
  wasm.validate_semantic_inventory(value);
  const inventory = value as Inventory;
  if (!inventory.frames.length) {
    throw new Error("The inventory contains no source frames to match against this video.");
  }
  for (const recorded of inventory.frames) {
    const source = frames[recorded.frame_index];
    if (!source || source.width !== recorded.width || source.height !== recorded.height ||
        source.contentHash !== recorded.content_hash) {
      throw new Error(`Sampled frame ${recorded.frame_index + 1} differs from the inventory. Open the same video with the same sampling settings.`);
    }
  }
  return { inventory, json };
}

function SelectedMask({ mask }: { mask: Mask }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const context = ref.current?.getContext("2d");
    if (!context) { return; }
    const pixels = context.createImageData(mask.width, mask.height);
    let offset = 0;
    const tint = [255, 194, 72, 110];
    for (const [index, count] of mask.counts.entries()) {
      if (index % 2 === 1) {
        for (let pixel = offset; pixel < offset + count; pixel++) {
          pixels.data.set(tint, pixel * 4);
        }
      }
      offset += count;
    }
    context.putImageData(pixels, 0, 0);
  }, [mask]);
  return <canvas ref={ref} className="object-mask" width={mask.width} height={mask.height} aria-hidden="true" />;
}

const percentage = (confidence: number) => `${Math.round(confidence * 100)}%`;

const STATE_TEXT = {
  detected: "detected",
  weak: "weak detection",
  ambiguous: "ambiguous detection",
  missing: "missing",
  absent: "no detection",
} as const;

/** Where one track was seen across the analyzed frames; each frame is a button that opens it. */
function TrackTimeline({ inventory, track, frameIndex, onSelectFrame }: {
  inventory: Inventory;
  track: Track;
  frameIndex: number;
  onSelectFrame: (index: number) => void;
}) {
  const timeline = trackTimeline(inventory, track);
  const seen = timeline.filter((entry) => entry.observation).length;
  return <div className="track-timeline" data-testid="track-timeline" data-track={track.id}>
    <p>Track {track.id} · {track.label} · seen in {seen} of {timeline.length} analyzed frames ·
      association {percentage(track.association_confidence)}</p>
    <div className="track-frames">
      {timeline.map((entry) => {
        const state = trackFrameState(entry);
        const detail = entry.observation ? ` ${percentage(entry.observation.detection_confidence)}` : "";
        const reasons = entry.uncertainties.map((item) => `${item.kind}: ${item.reason}`).join("\n");
        return <button type="button" key={entry.frameIndex} data-state={state}
          aria-current={entry.frameIndex === frameIndex ? "true" : undefined}
          title={`Frame ${entry.frameIndex + 1}: ${STATE_TEXT[state]}${detail}${reasons ? "\n" + reasons : ""}`}
          onClick={() => onSelectFrame(entry.frameIndex)}>
          {entry.frameIndex + 1}
        </button>;
      })}
    </div>
  </div>;
}

/** Missing, weak and ambiguous cases the detector recorded for the shown frame. */
function FrameUncertainties({ inventory, frameIndex, label, selectedId }: {
  inventory: Inventory;
  frameIndex: number;
  label: string;
  selectedId: string | null;
}) {
  const items = frameUncertainties(inventory, frameIndex, label);
  if (items.length === 0) { return null; }
  return <ul className="frame-uncertainties" data-testid="frame-uncertainties">
    {items.map((item, i) => <li key={i} data-kind={item.kind}
      className={item.observation && item.observation === selectedId ? "selected" : ""}>
      <strong>{item.kind}</strong> {item.label}{item.observation ? ` (${item.observation})` : ""}: {item.reason}
    </li>)}
  </ul>;
}

export function ObjectDetections({
  frames, imported, onImport, frameIndex, onSelectFrame, busy, detecting, detectionError, onSave,
  onDetect, detectionProgress,
}: {
  frames: PreviewFrame[];
  imported: ImportedInventory | null;
  onImport: (value: ImportedInventory) => void;
  frameIndex: number | null;
  onSelectFrame: (index: number) => void;
  busy: boolean;
  detecting: boolean;
  detectionError: string;
  onSave: () => void;
  /** In-browser detection (#214); absent when the local Studio detects. */
  onDetect?: () => void;
  detectionProgress?: string;
}) {
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [labelFilter, setLabelFilter] = useState("");
  const [showOtherBoxes, setShowOtherBoxes] = useState(false);
  // Corrections the user made but has not applied yet, previewed in place.
  const [pending, setPending] = useState<DetectionCorrection[]>([]);
  const [preview, setPreview] = useState<ImportedInventory | null>(null);
  const [maskEdit, setMaskEdit] = useState<MaskEdit | null>(null);
  const [correcting, setCorrecting] = useState(false);
  const shown = preview ?? imported;
  const inventory = shown?.inventory;
  // Corrections apply to provider detections; a saved reviewed file without
  // them cannot be corrected again.
  const provider = imported && (imported.provider ?? (imported.inventory.review ? null : imported.json));

  async function review(next: DetectionCorrection[]) {
    if (!imported || !provider) { return; }
    setCorrecting(true);
    setError("");
    try {
      if (next.length === 0) {
        setPending([]);
        setPreview(null);
        return;
      }
      const all = [...(imported.corrections ?? []), ...next];
      const { document, inventory: json } = await reviewDetections(provider, all);
      const reviewed = await readInventory(json, frames);
      setPending(next);
      setPreview({ ...reviewed, provider, corrections: all, correctionsDocument: document });
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setCorrecting(false);
    }
  }

  function saveCorrections() {
    const document = shown?.correctionsDocument;
    if (!document) { return; }
    const url = URL.createObjectURL(new Blob([document], { type: "application/json" }));
    const link = Object.assign(window.document.createElement("a"), { href: url, download: "detections.corrections.json" });
    link.click();
    URL.revokeObjectURL(url);
  }
  const index = frameIndex ?? inventory?.observations[0]?.frame_index ?? 0;
  const frame = frames[index];
  const labels = Array.from(new Set(inventory?.observations.map((o) => o.label))).sort();
  const frameObjects = inventory?.observations.filter((o) => o.frame_index === index) ?? [];
  const observations = frameObjects.filter((o) => !labelFilter || o.label === labelFilter)
    .sort((a, b) => b.detection_confidence - a.detection_confidence);
  const preferredTrack = selectedId && inventory?.tracks.find((t) => t.observations.includes(selectedId));
  const selected = preferredTrack
    ? observations.find((o) => preferredTrack.observations.includes(o.id))
    : observations.find((o) => o.id === selectedId) ?? observations[0];
  const track = selected && inventory?.tracks.find((t) => t.observations.includes(selected.id));
  // Stays on the chosen track while stepping through frames where it has no detection.
  const activeTrack = preferredTrack || track || null;
  const canMatch = Boolean(frames[0]?.contentHash);
  const recorded = inventory?.frames.some((f) => f.frame_index === index);
  const editing = maskEdit && maskEdit.observation === selected?.id ? maskEdit : null;

  async function importFile(file: File) {
    setLoading(true);
    setError("");
    try {
      const result = await readInventory(await file.text(), frames);
      onImport(result);
      setPending([]);
      setPreview(null);
      setMaskEdit(null);
      setSelectedId(null);
      setLabelFilter("");
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="section-block" aria-label="Detected objects">
      <div className="section-heading">
        <h2>Detected objects</h2>
        <div className="input-actions">
          {inventory && <button className="demo-button" type="button" onClick={onSave}>Save object detections</button>}
          {onDetect && <button className="demo-button" type="button" data-testid="detect-in-browser"
            disabled={busy || detecting || loading || !canMatch} onClick={onDetect}>Detect objects on this device</button>}
          <label className="upload-button">
            Import object detections
            <input type="file" accept=".json,application/json" disabled={busy || detecting || loading || !canMatch}
              onChange={(event) => {
                const file = event.target.files?.[0];
                event.target.value = "";
                if (file) { void importFile(file); }
              }} />
          </label>
        </div>
      </div>
      {!canMatch && <p>Open the app on localhost or HTTPS to match detections to the sampled pixels.</p>}
      {error && <p role="alert" className="notice notice-error">{error}</p>}
      {detecting && <p role="status" data-testid="detection-progress">{detectionProgress || "Detecting objects on this device…"}</p>}
      {detectionError && <p role="alert" className="notice notice-error">{detectionError}</p>}
      {!inventory && !detecting && !detectionError && (onDetect
        ? <p>Detect objects in this browser with WebGPU (about {BROWSER_OBJECT_DOWNLOAD_MB} MB of model weights are downloaded once and cached; frames stay on this device), run the local Studio, or import a .objects.json file for this video.</p>
        : <p>Run the local Studio to detect objects automatically, or import a .objects.json file for this video.</p>)}
      {inventory && <p data-testid="object-inventory-loaded" data-status={inventory.status} role="status">
        {inventory.status === "unavailable" ? `Object detection unavailable. ${inventory.unavailable_reason}`
          : `${inventory.observations.length} detections across ${inventory.frames.length} analyzed frames · ${inventory.tracks.length} candidate tracks`}
        {inventory.status === "available" && <span data-testid="uncertainty-counts">
          {" · " + UNCERTAINTY_KINDS.map((kind) => `${uncertaintyCounts(inventory)[kind]} ${kind}`).join(", ")}
        </span>}
      </p>}
      {inventory?.review && <p data-testid="detections-reviewed">
        You corrected {inventory.review.corrected_observations.length} detection(s) and rejected{" "}
        {inventory.review.rejected_observations.length}. The original detections are kept; detector uncertainty stays marked.
      </p>}
      {(pending.length > 0 || (imported?.corrections?.length ?? 0) > 0) && <div className="correction-row" role="status">
        {pending.length > 0 ? <>
          <span data-testid="pending-corrections">{pending.length} correction(s) not applied yet.</span>
          <button type="button" data-testid="apply-corrections" disabled={busy || correcting || !preview} onClick={() => {
            if (!preview) { return; }
            onImport(preview);
            setPending([]);
            setPreview(null);
          }}>Apply and rebuild objects</button>
          <button type="button" disabled={correcting} onClick={() => void review(pending.slice(0, -1))}>Undo last</button>
          <button type="button" disabled={correcting} onClick={() => void review([])}>Discard</button>
        </> : <span>Corrections applied. Only the object stages were rebuilt.</span>}
        {shown?.correctionsDocument && <button type="button" data-testid="save-corrections" onClick={saveCorrections}>Save corrections</button>}
      </div>}
      {inventory?.status === "available" && frame && (
        <>
          <div className="object-controls">
            <label>Source frame
              <select value={index} onChange={(event) => onSelectFrame(Number(event.target.value))}>
                {frames.map((f, i) => <option key={i} value={i}>Frame {i + 1} · {f.time.toFixed(2)}s</option>)}
              </select>
            </label>
            <label>Object class
              <select value={labelFilter} onChange={(event) => {
                setLabelFilter(event.target.value);
                setSelectedId(null);
              }}>
                <option value="">All objects</option>
                {labels.map((label) => <option key={label} value={label}>{label}</option>)}
              </select>
            </label>
            <label><input type="checkbox" checked={showOtherBoxes}
              onChange={(event) => setShowOtherBoxes(event.target.checked)} /> Show other boxes</label>
          </div>
          <div className="object-inspector">
            <div className="object-image">
              <img src={frame.thumbnail} width={frame.width} height={frame.height} alt={`Source video frame ${index + 1} with object detections`} />
              {!editing && selected?.mask && <SelectedMask mask={selected.mask} />}
              <svg viewBox={`0 0 ${frame.width} ${frame.height}`} aria-hidden="true">
                {observations.filter((o) => showOtherBoxes || o.id === selected?.id).map((item) => {
                  const [x, y, right, bottom] = item.bbox;
                  return <rect key={item.id} x={x} y={y} width={right - x} height={bottom - y}
                    className={selected?.id === item.id ? "selected" : ""}
                    onClick={() => setSelectedId(item.id)}>
                    <title>{item.label} {percentage(item.detection_confidence)}</title>
                  </rect>;
                })}
                {selected && <text x={Math.max(2, Math.min(selected.bbox[0], frame.width - 70))}
                  y={Math.max(12, selected.bbox[1] - 2)}>{selected.label} {percentage(selected.detection_confidence)}</text>}
              </svg>
              {editing && <MaskPainter pixels={editing.pixels} width={frame.width} height={frame.height} erase={editing.erase} />}
            </div>
            <div className="object-list">
              {!recorded && <p>The detector did not analyze this frame.</p>}
              {recorded && frameObjects.length === 0 && <p>No objects detected in this frame.</p>}
              {frameObjects.length > 0 && observations.length === 0 && <p>No {labelFilter} detections in this frame.</p>}
              <div className="object-options">
                {observations.map((item, ordinal) => <button type="button" key={item.id}
                  aria-pressed={selected?.id === item.id} onClick={() => setSelectedId(item.id)}>
                  {ordinal + 1}. {item.label} · {percentage(item.detection_confidence)}
                </button>)}
              </div>
              {recorded && preferredTrack && !selected && <p>The selected {preferredTrack.label} track has no detection in this frame.</p>}
              {selected && <p>{selected.mask ? "Pixel mask" : "Bounding box only"}
                {selected.mask_confidence != null && ` · Mask score ${percentage(selected.mask_confidence)}`}
                {track ? ` · Tracked in ${track.observations.length} sampled frame(s)` : " · Untracked detection"}
                {inventory.review?.corrected_observations.includes(selected.id) && " · Corrected by you"}
              </p>}
              {activeTrack && <TrackTimeline inventory={inventory} track={activeTrack} frameIndex={index}
                onSelectFrame={onSelectFrame} />}
              {recorded && <FrameUncertainties inventory={inventory} frameIndex={index} label={labelFilter}
                selectedId={selected?.id ?? null} />}
              {selected && (provider
                ? <DetectionCorrections key={selected.id} selected={selected} observations={inventory.observations}
                  terms={inventory.vocabulary.terms} tracked={Boolean(track)} frameSize={frame}
                  edit={editing} setEdit={setMaskEdit} disabled={busy || correcting}
                  frameLabel={(i) => `Frame ${i + 1}`}
                  correct={(correction) => void review([...pending, correction])} />
                : <p>These detections were already corrected. Import the original detections to correct them again.</p>)}
            </div>
          </div>
        </>
      )}
    </section>
  );
}
