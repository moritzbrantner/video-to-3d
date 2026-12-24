import { expect, test } from "bun:test";
import { assertSameFrames, clippedRle, labelFor } from "../apps/web/src/browserObjects";

test("detector phrases map back to the vocabulary term they came from", () => {
  const terms = ["yellow die", "desk", "monitor"];
  expect(labelFor(" Desk ", terms)).toBe("desk");
  expect(labelFor("yellow", terms)).toBe("yellow die");
  expect(labelFor("computer monitor", terms)).toBe("monitor");
  expect(labelFor("lamp", terms)).toBeNull();
  expect(labelFor("", terms)).toBeNull();
});

test("masks are run-length encoded row-major and clipped to their box", () => {
  // 4x2, all foreground; box keeps columns 1..3 of row 0 only.
  const mask = clippedRle(new Array(8).fill(1), 4, 2, [1, 0, 3, 1]);
  expect(mask).toEqual({ encoding: "rle_row_major", width: 4, height: 2, counts: [1, 2, 5] });
  // Foreground starting at pixel 0 begins with an empty background run.
  expect(clippedRle([1, 0, 0, 0], 4, 1, [0, 0, 4, 1])?.counts).toEqual([0, 1, 3]);
  // Fractional box edges keep pixels they intersect.
  expect(clippedRle([1, 1, 1, 1], 4, 1, [0.5, 0, 2.5, 1])?.counts).toEqual([0, 3, 1]);
  expect(clippedRle([0, 0, 1, 1], 4, 1, [0, 0, 2, 1])).toBeNull();
});

test("a second decode must give the frames of the run before detection starts", () => {
  const frame = (contentHash: string, width = 4) => ({ width, height: 2, contentHash });
  const sampled = [frame("sha256:a"), frame("sha256:b")];
  expect(() => assertSameFrames([frame("sha256:a"), frame("sha256:b")], sampled)).not.toThrow();
  expect(() => assertSameFrames([frame("sha256:a"), frame("sha256:c")], sampled)).toThrow("Sampled frame 2");
  expect(() => assertSameFrames([frame("sha256:a", 8), frame("sha256:b")], sampled)).toThrow("Sampled frame 1");
  expect(() => assertSameFrames([frame("sha256:a")], sampled)).toThrow("1 sampled frames instead of 2");
});
