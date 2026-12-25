import { expect, test } from "bun:test";
import {
  frameUncertainties, trackFrameState, trackTimeline, uncertaintyCounts, type Inventory, type Observation,
} from "../apps/web/src/semanticInventory";

const observation = (id: string, frame_index: number, label: string, confidence: number): Observation => ({
  id, frame_index, label, bbox: [1, 1, 4, 4], detection_confidence: confidence, mask: null, mask_confidence: null,
});

// A die tracked over frames 0, 2 and 5 of six analyzed frames, recorded out of order.
const inventory: Inventory = {
  status: "available",
  vocabulary: { terms: ["yellow die", "chair"] },
  frames: [5, 0, 1, 2, 3, 4].map((frame_index) => ({ frame_index, width: 8, height: 8, content_hash: "sha256:x" })),
  observations: [
    observation("obs-0", 0, "yellow die", 0.8),
    observation("obs-1", 2, "yellow die", 0.3),
    observation("obs-2", 5, "yellow die", 0.6),
    observation("obs-3", 1, "chair", 0.9),
  ],
  tracks: [
    { id: "track-0", label: "yellow die", observations: ["obs-2", "obs-0", "obs-1"], association_confidence: 0.7 },
    { id: "track-1", label: "chair", observations: ["obs-3"], association_confidence: 1 },
  ],
  uncertainties: [
    { kind: "missing", frame_index: 1, label: "yellow die", observation: null, reason: "occluded" },
    { kind: "weak", frame_index: 2, label: "yellow die", observation: "obs-1", reason: "low score" },
    { kind: "ambiguous", frame_index: 4, label: "chair", observation: null, reason: "two candidates" },
  ],
};

test("timeline lists every analyzed frame in order with the track's state there", () => {
  const timeline = trackTimeline(inventory, inventory.tracks[0]);
  expect(timeline.map((entry) => entry.frameIndex)).toEqual([0, 1, 2, 3, 4, 5]);
  expect(timeline.map((entry) => entry.observation?.id ?? null)).toEqual(["obs-0", null, "obs-1", null, null, "obs-2"]);
  expect(timeline.map(trackFrameState)).toEqual(["detected", "missing", "weak", "absent", "absent", "detected"]);
});

test("uncertainties about other labels do not leak into a track", () => {
  const timeline = trackTimeline(inventory, inventory.tracks[1]);
  expect(timeline.map(trackFrameState)).toEqual(["absent", "detected", "absent", "absent", "ambiguous", "absent"]);
});

test("a missing record belongs to the track with the gap, not to others of the same label", () => {
  const chairs: Inventory = {
    ...inventory,
    observations: [
      observation("a-0", 0, "chair", 0.9), observation("a-2", 2, "chair", 0.9),
      observation("b-1", 1, "chair", 0.9), observation("b-2", 2, "chair", 0.9),
      observation("c-3", 3, "chair", 0.9), observation("c-5", 5, "chair", 0.9),
    ],
    tracks: [["a-0", "a-2"], ["b-1", "b-2"], ["c-3", "c-5"]].map((observations, i) =>
      ({ id: `track-${i}`, label: "chair", observations, association_confidence: 1 })),
    uncertainties: [1, 4].map((frame_index) =>
      ({ kind: "missing", frame_index, label: "chair", observation: null, reason: "no linked detection" })),
  };
  const states = chairs.tracks.map((track) => trackTimeline(chairs, track));
  expect(states.map((timeline) => timeline.map(trackFrameState))).toEqual([
    ["detected", "missing", "detected", "absent", "absent", "absent"],
    ["absent", "detected", "detected", "absent", "absent", "absent"],
    ["absent", "absent", "absent", "detected", "missing", "detected"],
  ]);
  expect(states[1][1].uncertainties).toEqual([]);
});

test("frame uncertainties follow the frame and the label filter", () => {
  expect(frameUncertainties(inventory, 1).map((item) => item.reason)).toEqual(["occluded"]);
  expect(frameUncertainties(inventory, 4, "yellow die")).toEqual([]);
  expect(frameUncertainties(inventory, 3)).toEqual([]);
});

test("uncertainty counts cover every kind", () => {
  expect(uncertaintyCounts(inventory)).toEqual({ missing: 1, weak: 1, ambiguous: 1 });
  expect(uncertaintyCounts({ ...inventory, uncertainties: [] })).toEqual({ missing: 0, weak: 0, ambiguous: 0 });
});
