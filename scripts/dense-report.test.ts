import { expect, test } from "bun:test";
import { denseDiagnosticSummary, modelConfidenceSummary, verifiedTriangleCount } from "./dense-report";

// The production TUM export (108 keyframes, 32 PatchMatch reference views) as reported by Rust.
const tum = {
  triangles: 108445,
  diagnostics: {
    dominant_rejection: "missing_reference_depth",
    meshing: { exported_triangles: 108445 },
    topology: { islands: 3586, small_islands: 3436, largest_island_triangles: 4160 },
    verification: { reference_samples: 590400, missing_reference_depth: 278912, accepted: 195320 },
  },
};

test("summarises fragmentation and missing stereo depth", () => {
  expect(denseDiagnosticSummary(tum)).toBe(
    "Surface is 3,586 disconnected pieces (largest 4% of triangles, 3,436 tiny). " +
      "Stereo proposed no depth for 47% of reference samples. Most rejected samples: missing reference depth.",
  );
});

test("omits the summary for reports without a valid funnel", () => {
  expect(denseDiagnosticSummary({ triangles: 5 })).toBeNull();
  expect(denseDiagnosticSummary(null)).toBeNull();
  const empty = structuredClone(tum);
  empty.diagnostics.verification.reference_samples = 0;
  expect(denseDiagnosticSummary(empty)).toBeNull();
  const negative = structuredClone(tum);
  negative.diagnostics.topology.islands = -1;
  expect(denseDiagnosticSummary(negative)).toBeNull();
});

test("reports stereo recovery and cross-view surface merging", () => {
  const withFusion = (fused_pairs: number) => denseDiagnosticSummary({
    diagnostics: { ...tum.diagnostics,
      fusion: { fused_pairs, removed_duplicate_triangles: 620, recovered_samples: 1234 },
    },
  });
  expect(withFusion(100)).toContain("Recovered 1,234 depth samples. Joined 100 vertex pairs and removed 620 duplicate triangles.");
  expect(withFusion(0)).toContain("No matching seams between views.");
});

test("surface comparison counts verified triangles before overlap removal and requires a real export", () => {
  const diagnostics = { fusion: { input_triangles: 500 } };
  expect(verifiedTriangleCount({ triangles: 120, diagnostics })).toBe(500);
  expect(verifiedTriangleCount({ triangles: 0, diagnostics })).toBeNull();
  expect(verifiedTriangleCount(tum)).toBe(tum.triangles);
});

test("escalates missing or one-reference surfaces and poorly registered clips only", async () => {
  const { needsLearnedSurface } = await import("../apps/web/src/localObjects");
  expect(needsLearnedSurface(2, 0, 0)).toBe(false);
  expect(needsLearnedSurface(18, 0, 0)).toBe(true);
  expect(needsLearnedSurface(18, 5, 5)).toBe(true);
  expect(needsLearnedSurface(120, 56, 1)).toBe(true);
  expect(needsLearnedSurface(87, 38, 3)).toBe(false);
  expect(needsLearnedSurface(87, 87, 32, 0.52)).toBe(true);
  expect(needsLearnedSurface(87, 87, 32, 0.85)).toBe(false);
});

test("Studio bundles suggestions separately and keeps the original on failure or legacy requests", async () => {
  const { mkdtemp, rm } = await import("node:fs/promises");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const { surfaceResponse } = await import("./studio/surfaces");
  const { readSurface } = await import("../apps/web/src/localObjects");
  const scratch = await mkdtemp(join(tmpdir(), "catalog-"));
  try {
    const base = join(scratch, "surface.glb");
    await Bun.write(base, "original");
    await Bun.write(join(scratch, "surface.catalog.glb"), "review");
    const roundTrip = async (accept: string, proposed: boolean, catalog_error?: string) => {
      const request = new Request("http://127.0.0.1", { headers: { Accept: accept } });
      const headers = new Headers({ "Content-Type": "model/gltf-binary", "X-Test": "surface" });
      const response = await surfaceResponse(request, base, headers, { catalog: [{ proposed }], catalog_error });
      expect(response.headers.get("X-Test")).toBe("surface");
      const result = await readSurface(response);
      expect(await result.blob.text()).toBe("original");
      return result.catalog;
    };
    expect(await roundTrip("*/*", true)).toBeUndefined();
    expect((await roundTrip("multipart/form-data", false))?.blob).toBeNull();
    expect(await (await roundTrip("multipart/form-data", true))?.blob?.text()).toBe("review");
    const error = await roundTrip("multipart/form-data", true, "Export failed");
    expect(error?.blob).toBeNull();
    expect(error?.error).toBe("Export failed");
    await Bun.write(join(scratch, "surface.outlines.glb"), "edges");
    const request = new Request("http://127.0.0.1", { headers: { Accept: "multipart/form-data" } });
    for (const [triangles, outline_error] of [[4, undefined], [0, undefined], [4, "Write failed"]] as const) {
      const result = await readSurface(await surfaceResponse(request, base, new Headers(), {
        outlines: [{ triangles }], outline_error,
      }));
      expect(await result.blob.text()).toBe("original");
      expect(result.catalog).toBeUndefined();
      expect(result.outlines?.items[0].triangles).toBe(triangles);
      expect(result.outlines?.error).toBe(outline_error ?? null);
      expect(await result.outlines?.blob?.text()).toBe(triangles && !outline_error ? "edges" : undefined);
    }
  } finally {
    await rm(scratch, { recursive: true, force: true });
  }
});

test("the review orbit keeps an off-axis object centered in the original camera frame", async () => {
  const { catalogCameraView } = await import("../apps/web/src/sourceView");
  const camera = {
    frame_index: 2, authority: "provider_estimated" as const, rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1],
    translation: [1, 2, 3], confidence: null, median_reprojection_error_pixels: null,
  };
  const view = catalogCameraView({ camera, bbox: [130, 30, 170, 70], depth: 4, focal_pixels: 100 },
    { width: 200, height: 100 });
  expect(view.target).toBe("1m 2m -1m");
  expect(view.orbit.endsWith(`${Math.sqrt(20)}m`)).toBe(true);
  expect(view.fov).toBe(`${2 * Math.atan(0.5)}rad`);
});

test("reports learned samples the provider itself doubted", () => {
  const diagnostics = { model_confidence: true, verification: { accepted: 400, accepted_low_model_confidence: 50 } };
  expect(modelConfidenceSummary(diagnostics)).toBe(
    " The model scored 13% of accepted depth checks below one half confidence.");
  expect(modelConfidenceSummary({ ...diagnostics, model_confidence: false })).toBe("");
  expect(modelConfidenceSummary({ model_confidence: true, verification: { accepted: 0 } })).toBe("");
  expect(modelConfidenceSummary(null)).toBe("");
});
