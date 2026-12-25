// Display-side view of the semantic inventory (#215). Rust validates the full
// versioned artifact before any of this runs; these types only name the
// fields the UI reads.

export type Mask = { encoding?: "rle_row_major"; width: number; height: number; counts: number[] };
export type Observation = {
  id: string;
  frame_index: number;
  label: string;
  bbox: [number, number, number, number];
  detection_confidence: number;
  mask: Mask | null;
  mask_confidence: number | null;
};
export type Track = { id: string; label: string; observations: string[]; association_confidence: number };
export type UncertaintyKind = "missing" | "weak" | "ambiguous";
export type Uncertainty = {
  kind: UncertaintyKind;
  frame_index: number;
  label: string;
  observation: string | null;
  reason: string;
};
export type Inventory = {
  status: "available" | "unavailable";
  unavailable_reason?: string;
  vocabulary: { terms: string[] };
  frames: { frame_index: number; width: number; height: number; content_hash: string }[];
  observations: Observation[];
  tracks: Track[];
  uncertainties: Uncertainty[];
  review?: { corrected_observations: string[]; rejected_observations: string[]; corrected_tracks: string[] };
};

export const UNCERTAINTY_KINDS: UncertaintyKind[] = ["missing", "weak", "ambiguous"];

/** Number of recorded uncertainties per kind, in a fixed order. */
export function uncertaintyCounts(inventory: Inventory): Record<UncertaintyKind, number> {
  const counts = { missing: 0, weak: 0, ambiguous: 0 };
  for (const item of inventory.uncertainties) { counts[item.kind] += 1; }
  return counts;
}

/** Uncertainties recorded for one frame, optionally restricted to one label. */
export function frameUncertainties(inventory: Inventory, frameIndex: number, label = ""): Uncertainty[] {
  return inventory.uncertainties.filter((item) => item.frame_index === frameIndex && (!label || item.label === label));
}

/**
 * One entry per analyzed frame, in frame order, saying what the inventory
 * records for a track there: its observation, the uncertainties about it, or
 * nothing at all. A record names an observation or only a label. Providers
 * record "missing" for a gap between the first and last observation of one
 * track, so such a record is about the tracks of its label with a gap there.
 */
export type TrackFrame = {
  frameIndex: number;
  observation: Observation | null;
  uncertainties: Uncertainty[];
};

export function trackTimeline(inventory: Inventory, track: Track): TrackFrame[] {
  const members = new Set(track.observations);
  const byFrame = new Map<number, Observation>();
  for (const observation of inventory.observations) {
    if (members.has(observation.id)) { byFrame.set(observation.frame_index, observation); }
  }
  const first = Math.min(...byFrame.keys());
  const last = Math.max(...byFrame.keys());
  return inventory.frames.map(({ frame_index }) => frame_index).sort((a, b) => a - b).map((frameIndex) => {
    const observation = byFrame.get(frameIndex) ?? null;
    const gap = !observation && first < frameIndex && frameIndex < last;
    const uncertainties = inventory.uncertainties.filter((item) => {
      if (item.frame_index !== frameIndex) { return false; }
      if (item.observation) { return item.observation === observation?.id; }
      return item.label === track.label && (item.kind !== "missing" || gap);
    });
    return { frameIndex, observation, uncertainties };
  });
}

/** Short state of a timeline entry, used for its label and styling. */
export function trackFrameState(entry: TrackFrame): "detected" | UncertaintyKind | "absent" {
  const kinds = entry.uncertainties.map((item) => item.kind);
  if (entry.observation) {
    return kinds.includes("ambiguous") ? "ambiguous" : kinds.includes("weak") ? "weak" : "detected";
  }
  return kinds.includes("missing") ? "missing" : kinds[0] ?? "absent";
}
