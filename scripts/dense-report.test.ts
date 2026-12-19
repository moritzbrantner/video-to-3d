import { expect, test } from "bun:test";
import { denseDiagnosticSummary, verifiedTriangleCount } from "./dense-report";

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
