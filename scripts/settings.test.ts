import { expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { blenderProgram, nativeCli, studioSettings } from "./settings";

test("without variables the studio uses the providers of this checkout", () => {
  const settings = studioSettings({ VIDEO_TO_3D_LEARNED_DEPTH: "" });
  expect(settings).toMatchObject({
    nativeProvider: "auto", colmapDense: true, learnedProfile: "int8", learnedWindows: false, objectLabels: [],
  });
  for (const program of [settings.cameraSidecar, settings.semanticSidecar, settings.objectGenerationSidecar]) {
    expect(existsSync(program.path)).toBe(true);
    expect(program.missing).toBeNull();
  }
});

test("reads every studio variable", () => {
  const settings = studioSettings({
    VIDEO_TO_3D_NATIVE_PROVIDER: "rust", VIDEO_TO_3D_COLMAP_DENSE: "0", VIDEO_TO_3D_LEARNED_DEPTH: "0",
    VIDEO_TO_3D_LEARNED_WINDOWS: "1", VIDEO_TO_3D_OBJECT_LABELS: "dice, teddy bear,,",
    VIDEO_TO_3D_SEMANTIC_SIDECAR: import.meta.path,
  });
  expect(settings).toMatchObject({
    nativeProvider: "rust", colmapDense: false, learnedProfile: null, learnedWindows: true,
    objectLabels: ["dice", "teddy bear"], semanticSidecar: { path: import.meta.path, missing: null },
  });
});

test("a value that cannot be used names its variable", () => {
  expect(() => studioSettings({ VIDEO_TO_3D_NATIVE_PROVIDER: "glomap" }))
    .toThrow("VIDEO_TO_3D_NATIVE_PROVIDER must be colmap, rust or auto, not glomap");
  expect(() => studioSettings({ VIDEO_TO_3D_COLMAP_DENSE: "no" }))
    .toThrow("VIDEO_TO_3D_COLMAP_DENSE must be 0 or 1, not no");
  expect(() => studioSettings({ VIDEO_TO_3D_LEARNED_DEPTH: "da3" })).toThrow("VIDEO_TO_3D_LEARNED_DEPTH must be");
  expect(() => studioSettings({ VIDEO_TO_3D_LEARNED_WINDOWS: "2" })).toThrow("VIDEO_TO_3D_LEARNED_WINDOWS must be");
});

test("a missing provider is described and leaves the studio usable", () => {
  const { cameraSidecar } = studioSettings({ VIDEO_TO_3D_CAMERA_SIDECAR: "/missing/run.sh" });
  expect(cameraSidecar).toEqual({
    path: "/missing/run.sh", missing: "VIDEO_TO_3D_CAMERA_SIDECAR names /missing/run.sh, which does not exist",
  });
});

test("a missing required program is an error", () => {
  expect(blenderProgram({})).toBeNull();
  expect(blenderProgram({ VIDEO_TO_3D_BLENDER: import.meta.path })).toBe(import.meta.path);
  expect(() => blenderProgram({ VIDEO_TO_3D_BLENDER: "/missing/blender" })).toThrow("VIDEO_TO_3D_BLENDER names");
  expect(() => blenderProgram({ VIDEO_TO_3D_BLENDER: "no-such-blender" })).toThrow("VIDEO_TO_3D_BLENDER names");
  expect(() => nativeCli({ VIDEO_TO_3D_CLI: "/missing/video-to-3d" })).toThrow("VIDEO_TO_3D_CLI names");
});
