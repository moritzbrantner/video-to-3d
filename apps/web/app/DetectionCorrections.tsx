import { useEffect, useRef, useState } from "react";
import {
  BRUSH_SHARE, boxMask, decodeMask, encodeMask, paint, type DetectionCorrection, type RleMask,
} from "../src/detectionCorrections";

type Observation = {
  id: string;
  frame_index: number;
  label: string;
  bbox: [number, number, number, number];
  mask: RleMask | null;
};

/** Brush editing of one observation's mask over its source frame. */
export function MaskPainter({ pixels, width, height, erase }: {
  pixels: Uint8Array; width: number; height: number; erase: boolean;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const drawing = useRef(false);
  const redraw = () => {
    const context = ref.current?.getContext("2d");
    if (!context) { return; }
    const image = context.createImageData(width, height);
    for (let i = 0; i < pixels.length; i++) {
      if (pixels[i]) { image.data.set([72, 220, 255, 130], i * 4); }
    }
    context.putImageData(image, 0, 0);
  };
  useEffect(redraw);
  const stroke = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drawing.current) { return; }
    const box = event.currentTarget.getBoundingClientRect();
    const x = (event.clientX - box.left) / box.width * width;
    const y = (event.clientY - box.top) / box.height * height;
    paint(pixels, width, height, x, y, Math.max(2, Math.min(width, height) * BRUSH_SHARE), erase ? 0 : 1);
    redraw();
  };
  return <canvas ref={ref} className="object-mask mask-painter" width={width} height={height}
    data-testid="mask-painter" aria-label="Paint the object mask"
    onPointerDown={(event) => {
      event.preventDefault();
      drawing.current = true;
      event.currentTarget.setPointerCapture(event.pointerId);
      stroke(event);
    }}
    onPointerMove={stroke}
    onPointerUp={() => { drawing.current = false; }}
    onPointerCancel={() => { drawing.current = false; }} />;
}

export type MaskEdit = { observation: string; pixels: Uint8Array; erase: boolean };

/**
 * Optional corrections of the selected detection (#72). Nothing here is
 * required: detections stay automatic until the user changes one.
 */
export function DetectionCorrections({
  selected, observations, terms, tracked, frameSize, edit, setEdit, correct, disabled, frameLabel,
}: {
  selected: Observation;
  observations: Observation[];
  terms: string[];
  tracked: boolean;
  frameSize: { width: number; height: number };
  edit: MaskEdit | null;
  setEdit: (edit: MaskEdit | null) => void;
  correct: (correction: DetectionCorrection) => void;
  disabled: boolean;
  frameLabel: (index: number) => string;
}) {
  const [partner, setPartner] = useState("");
  const others = observations.filter((o) => o.frame_index !== selected.frame_index)
    .sort((a, b) => a.frame_index - b.frame_index || a.label.localeCompare(b.label));
  const { width, height } = frameSize;
  return <div className="detection-corrections" aria-label="Correct this detection">
    <h3>Correct this detection</h3>
    <label>Object
      <select data-testid="correct-label" value={selected.label} disabled={disabled}
        onChange={(event) => correct({ action: "relabel", observation: selected.id, label: event.target.value })}>
        {terms.map((term) => <option key={term} value={term}>{term}</option>)}
      </select>
    </label>
    {edit ? <div className="correction-row">
      <button type="button" aria-pressed={!edit.erase} onClick={() => setEdit({ ...edit, erase: false })}>Add</button>
      <button type="button" aria-pressed={edit.erase} onClick={() => setEdit({ ...edit, erase: true })}>Erase</button>
      <button type="button" data-testid="keep-mask" onClick={() => {
        setEdit(null);
        correct({ action: "replace_mask", observation: selected.id, mask: encodeMask(edit.pixels, width, height) });
      }}>Keep mask</button>
      <button type="button" onClick={() => setEdit(null)}>Cancel</button>
    </div> : <button type="button" data-testid="edit-mask" disabled={disabled} onClick={() => setEdit({
      observation: selected.id,
      pixels: selected.mask ? decodeMask(selected.mask) : boxMask(selected.bbox, width, height), erase: false,
    })}>Edit mask</button>}
    <div className="correction-row">
      <label>Same object as
        <select data-testid="correct-partner" value={partner} disabled={disabled || others.length === 0}
          onChange={(event) => setPartner(event.target.value)}>
          <option value="">Choose a detection…</option>
          {others.map((o) => <option key={o.id} value={o.id}>{frameLabel(o.frame_index)} · {o.label}</option>)}
        </select>
      </label>
      <button type="button" data-testid="correct-associate" disabled={disabled || !partner} onClick={() => {
        correct({ action: "associate", observation: selected.id, with: partner });
        setPartner("");
      }}>Link</button>
    </div>
    <div className="correction-row">
      {tracked && <button type="button" data-testid="correct-detach" disabled={disabled}
        onClick={() => correct({ action: "detach", observation: selected.id })}>Not the same object as its track</button>}
      <button type="button" data-testid="correct-reject" disabled={disabled}
        onClick={() => correct({ action: "reject", observation: selected.id })}>Not an object</button>
    </div>
  </div>;
}
