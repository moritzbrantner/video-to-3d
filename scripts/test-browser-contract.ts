import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { observedPointCloudPly, observedPointCount } from "../apps/web/src/pointCloud";
import init, {
  assess_input_readiness,
  bake_textured_surface,
  reconstruct_sequence,
  reconstruct_sequence_with_registered_geometry,
} from "../apps/web/public/wasm/video_to_3d_wasm.js";
import { normalizeWasmReconstruction } from "../apps/web/src/reconstruction/buffers";
import { assertReconstructionContract } from "../apps/web/src/reconstruction/contract";
import {
  describeCollider,
  describeNavigation,
  describeConfidenceFactors,
  describeGeometryConfidence,
} from "../apps/web/src/reconstruction/describe";
import {
  buildSurfaceMaterialRequest,
  normalizeSurfaceMaterialResult,
  retainReferenceImages,
  type SurfaceMaterialSource,
} from "../apps/web/src/surfaceMaterials";

const width = 48;
const height = 32;
const rgba = new Uint8Array(width * height * 4);
rgba.fill(120);
for (let index = 3; index < rgba.length; index += 4) {
  rgba[index] = 255;
}

const wasmPath = new URL(
  "../apps/web/public/wasm/video_to_3d_wasm_bg.wasm",
  import.meta.url,
);
const wasmBytes = await Bun.file(wasmPath).arrayBuffer();
await init({ module_or_path: wasmBytes });

const result = normalizeWasmReconstruction(
  reconstruct_sequence({
    frames: [
      { width, height, rgba },
      { width, height, rgba },
    ],
    options: {
      max_features: 320,
      min_feature_distance: 7,
      descriptor_radius: 3,
      match_radius: 42,
      max_descriptor_distance: 36,
      ratio_threshold: 0.82,
    },
  }),
);

assertReconstructionContract(result, 2);

// Three registered views share a sparse track set. The fourth image has no correspondences.
const registrationFrames = Array.from({ length: 4 }, (_, index) => ({
  width: 120, height: 90, rgba: new Uint8Array(120 * 90 * 4).fill(index),
}));
const cameras = [0, 1, 2].map(frame_index => ({
  frame_index, rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1], translation: [-frame_index, 0, 0],
}));
const registration = {
  schema_version: 1, provider: "colmap", version: "4.2.1", width: 120, height: 90, focal_pixels: 100,
  frames: registrationFrames.map(({ rgba }, frame_index) => ({
    frame_index, content_hash: "sha256:" + createHash("sha256").update(rgba).digest("hex"),
  })),
  cameras,
  landmarks: Array.from({ length: 24 }, (_, i) => {
    const xyz = [(i % 6) * .15, Math.floor(i / 6) * .12, 5 + .1 * (i % 3)];
    const observations = cameras.map(({ frame_index }) => ({
      frame_index, xy: [60 + 100 * (xyz[0] - frame_index) / xyz[2], 45 + 100 * xyz[1] / xyz[2]],
    }));
    return { xyz, rgb: [5, 10, 20], observations };
  }),
};
const sparse = normalizeWasmReconstruction(
  reconstruct_sequence_with_registered_geometry({ frames: registrationFrames, options: {} }, registration),
);
assertReconstructionContract(sparse, 4);
assert.equal(sparse.accepted_camera_evidence.length, 3);
assert.equal(sparse.multi_view.keyframe_selection.frames[3].decision, "unregistered");
assert.deepEqual(buildSurfaceMaterialRequest(sparse, []).camera_provider, { id: "colmap", version: "4.2.1" });


if (
  result.dense.working_set_estimate.total_bytes <= 0 ||
  result.dense.working_set_budget_bytes !== 256 * 1024 * 1024
) {
  throw new Error("WASM reconstruction did not expose its Rust-owned dense working-set budget");
}

if (
  !(result.dense_points.values instanceof Float32Array) ||
  !(result.dense_points.rgb instanceof Uint8Array) ||
  !(result.mesh_triangles.indices instanceof Uint32Array) ||
  !(result.mesh_triangles.confidence instanceof Float32Array) ||
  !(result.dense_point_attributes.values instanceof Float32Array)
) {
  throw new Error("WASM reconstruction did not expose packed typed geometry buffers");
}
if (
  result.dense_points.length !== 0 ||
  result.dense_point_attributes.length !== 0 ||
  result.mesh_triangles.length !== 0
) {
  throw new Error("flat browser-contract fixture unexpectedly exposed reconstructed geometry");
}

if (result.calibrated_pair !== null) {
  throw new Error("flat browser-contract fixture unexpectedly calibrated a seed pair");
}
if (result.camera_state.approximate_motion_samples.length !== 2) {
  throw new Error(
    `expected 2 approximate motion samples, got ${result.camera_state.approximate_motion_samples.length}`,
  );
}
if (
  result.camera_state.calibrated_seed_cameras.length !== 0 ||
  result.camera_state.registered_cameras.length !== 0 ||
  result.camera_state.dense_eligible_cameras.length !== 0
) {
  throw new Error("uncalibrated WASM result exposed accepted camera geometry");
}

const [firstSeed, secondSeed] = result.camera_state.approximate_motion_samples;
const contradictory = structuredClone(result);
contradictory.calibrated_pair = {
  from_frame: 0,
  to_frame: 1,
  matches: 8,
  inliers: 8,
  inlier_ratio: 1,
  focal_pixels: width,
  median_sampson_error_pixels: 0,
  median_reprojection_error_pixels: 0,
  median_triangulation_angle_degrees: 1,
  relative_rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1],
  translation_direction: [1, 0, 0],
};
contradictory.cameras = [firstSeed, secondSeed];
contradictory.camera_state = {
  approximate_motion_samples: [],
  calibrated_seed_cameras: [firstSeed, secondSeed],
  registered_cameras: [],
  dense_eligible_cameras: [],
  frames: contradictory.camera_state.frames.map((frame) => ({
    ...frame,
    camera_kind: "seed",
    registration_status: "seed",
  })),
};
contradictory.dense = {
  ...contradictory.dense,
  attempted: false,
  reference_frame: null,
  source_views: 0,
  source_frames: [],
  skip_reason: "fewer than two accepted registered cameras are available",
};

let contradictionRejected = false;
try {
  assertReconstructionContract(contradictory, 2);
} catch (error) {
  if (String(error).includes("fewer than two accepted registered cameras")) {
    contradictionRejected = true;
  } else {
    throw error;
  }
}
if (!contradictionRejected) {
  throw new Error(
    "TypeScript accepted contradictory dense camera evidence after Rust/WASM serialization",
  );
}

// Every adjacent pair crosses the boundary as a seed candidate, and an uncalibrated
// result names the decisive seed gate rather than only "no registered cameras".
if (
  result.seed_candidates.length !== 1 ||
  result.seed_candidates[0].rejected_gate === null ||
  result.bootstrap.decisive_gate !== result.seed_candidates[0].rejected_gate ||
  !result.bootstrap.summary.includes("decisive gate")
) {
  throw new Error(
    `bootstrap contract mismatch: ${JSON.stringify(result.bootstrap)} / ${JSON.stringify(result.seed_candidates)}`,
  );
}
const silentBootstrap = structuredClone(result);
silentBootstrap.bootstrap = { ...silentBootstrap.bootstrap, decisive_gate: null };
let silentBootstrapRejected = false;
try {
  assertReconstructionContract(silentBootstrap, 2);
} catch (error) {
  if (String(error).includes("bootstrap contract mismatch")) {
    silentBootstrapRejected = true;
  } else {
    throw error;
  }
}
if (!silentBootstrapRejected) {
  throw new Error("TypeScript accepted an uncalibrated result without a decisive bootstrap gate");
}

// Readiness evidence crosses the same boundary; flat duplicate frames must be
// reported as unsuitable for geometry while generative paths stay allowed.
const readinessValue = assess_input_readiness({
  frames: [
    { width, height, rgba },
    { width, height, rgba },
  ],
  metadata: {
    duration_seconds: 2,
    display_width: width,
    display_height: height,
    requested_times: [0.1, 1.1],
    presented_times: [0.1, 1.1],
  },
});
const readiness = (readinessValue instanceof Map
  ? Object.fromEntries(readinessValue)
  : readinessValue) as Record<string, unknown>;
if (readiness.geometric_verdict !== "unsuitable" || readiness.generative_paths_allowed !== true) {
  throw new Error(
    `readiness contract mismatch: ${String(readiness.geometric_verdict)} / ${String(readiness.generative_paths_allowed)}`,
  );
}

// Flat frames accept no surface: confidence must not be fabricated and no
// collider may be invented.
if (
  result.geometry_confidence.regions.length !== 0 ||
  result.collision.role !== "collision" ||
  result.collision.box_count !== 0 ||
  !describeGeometryConfidence(result).includes("unsupported") ||
  !describeConfidenceFactors(result).startsWith("No camera-backed regions") ||
  result.geometry_confidence.schema_version !== 2 ||
  !result.warnings.some((warning) =>
    warning.includes("carries per-point reciprocal-consistency and depth-margin attributes"),
  ) ||
  !describeCollider(result.collision).startsWith("No collider") ||
  !result.warnings.some((warning) => warning.startsWith("Geometry confidence")) ||
  !result.warnings.some((warning) => warning.startsWith("Coarse collider")) ||
  result.navigation.regions.length !== 0 ||
  !describeNavigation(result.navigation).startsWith("No walkable surfaces") ||
  !result.warnings.some((warning) => warning.startsWith("Walkable surfaces: none"))
) {
  throw new Error("geometry confidence / collider diagnostics did not cross the WASM boundary");
}
const contradictoryConfidence = {
  ...result,
  geometry_confidence: { ...result.geometry_confidence, point_count: result.dense_points.length + 1 },
};
let contradictoryConfidenceRejected = false;
try {
  assertReconstructionContract(contradictoryConfidence, 2);
} catch {
  contradictoryConfidenceRejected = true;
}
if (!contradictoryConfidenceRejected) {
  throw new Error("TypeScript accepted a confidence field for different dense points");
}
const staleConfidenceSchema = {
  ...result,
  geometry_confidence: { ...result.geometry_confidence, schema_version: 1 },
};
let staleConfidenceSchemaRejected = false;
try {
  assertReconstructionContract(staleConfidenceSchema, 2);
} catch (error) {
  staleConfidenceSchemaRejected = String(error).includes("geometry confidence schema v2");
}
if (!staleConfidenceSchemaRejected) {
  throw new Error("TypeScript accepted a geometry confidence field from an older schema");
}
const misalignedAttributes = {
  ...result,
  dense_point_attributes: { values: new Float32Array([0.5, 0.5]), length: 1 },
};
let misalignedAttributesRejected = false;
try {
  assertReconstructionContract(misalignedAttributes, 2);
} catch (error) {
  misalignedAttributesRejected = String(error).includes("packed reconstruction geometry");
}
if (!misalignedAttributesRejected) {
  throw new Error("TypeScript accepted dense-point attributes for different dense points");
}

// Factor diagnostics name both split factors, or say depth ambiguity is folded in.
const factorSummary = (split: number, combined: number) => ({
  ...result,
  geometry_confidence_summary: {
    ...result.geometry_confidence_summary,
    split_agreement_regions: split,
    combined_agreement_regions: combined,
    reciprocal_agreement: { min: 0.4, max: 0.9 },
    depth_ambiguity: split > 0 ? { min: 0.3, max: 1 } : null,
  },
});
if (
  describeConfidenceFactors(factorSummary(2, 0)) !==
    "Reciprocal agreement 0.40–0.90, depth ambiguity 0.30–1.00 (2 regions from per-point attributes)" ||
  !describeConfidenceFactors(factorSummary(0, 3)).includes("depth ambiguity folded in")
) {
  throw new Error("confidence factor diagnostics do not list reciprocal agreement and depth ambiguity");
}

if (!Array.isArray(result.accepted_camera_evidence)) {
  throw new Error("WASM reconstruction did not expose accepted camera evidence for material export");
}

// Surface material export: two reference patches (frames 0 and 1) share one
// mixed triangle that must fall back; the GLB must load without browser state.
const identity = [1, 0, 0, 0, 1, 0, 0, 0, 1];
const patch = (reference_frame: number, source: number, start: number) => ({
  reference_frame,
  source_frames: [source],
  primary_start: start,
  primary_points: 3,
  completion_start: start + 3,
  completed_points: 0,
  sampled_pixels: 0,
  accepted_points: 3,
  reciprocal_consistent_points: 3,
  grid_stride: 4,
  grid_border: 0,
  search_min_depth: null,
  search_max_depth: null,
});
const materialSource: SurfaceMaterialSource = {
  dense_points: {
    values: new Float32Array([
      0, 0, 2, 0.9, 1, 0, 2, 0.9, 0, 1, 2, 0.9,
      2, 0, 2, 0.9, 3, 0, 2, 0.9, 2, 1, 2, 0.9,
    ]),
    rgb: new Uint8Array(18).fill(140),
    length: 6,
  },
  dense_grid_sites: {
    xy: new Uint32Array([2, 2, 8, 2, 2, 8, 3, 3, 9, 3, 3, 9]),
    length: 6,
  },
  mesh_triangles: {
    indices: new Uint32Array([0, 1, 2, 3, 4, 5, 1, 3, 2]),
    confidence: new Float32Array([0.8, 0.8, 0.8]),
    length: 3,
  },
  accepted_camera_evidence: [0, 1].map((frame_index) => ({
    frame_index,
    authority: "calibrated_seed" as const,
    rotation: identity,
    translation: [frame_index * 0.2, 0, 0],
    confidence: 0.9,
    median_reprojection_error_pixels: 0.4,
  })),
  calibrated_pair: null,
  dense: { reference_patches: [patch(0, 1, 0), patch(1, 0, 3)] },
};
// A preview can contain apparent points even when the seed solve failed.
const cloudSource = {
  ...materialSource,
  points: [{ x: 7, y: -2, z: 3, r: 10, g: 20, b: 30, confidence: 0.75 }],
  geometry_confidence: { regions: [
    { origin: "revalidated_completion" as const, points: { start: 0, count: 3 } },
    { origin: "geometric_multi_view" as const, points: { start: 3, count: 1 } },
  ] },
};
assert.equal(observedPointCount(cloudSource), 0);
assert.throws(() => observedPointCloudPly(cloudSource), /No calibrated/);
const cloud = observedPointCloudPly({ ...cloudSource, calibrated_pair: contradictory.calibrated_pair });
const cloudBytes = Buffer.from(await cloud.arrayBuffer());
const bodyStart = cloudBytes.indexOf("end_header\n") + "end_header\n".length;
assert.match(cloudBytes.subarray(0, bodyStart).toString(), /element vertex 2\n/);
const body = cloudBytes.subarray(bodyStart);
assert.equal(body.length, 40);
assert.equal(body.readFloatLE(4), -2);
assert.deepEqual([...body.subarray(12, 15)], [10, 20, 30]);
assert.equal(body.readFloatLE(15), 0.75);
assert.equal(body[19], 0);
assert.equal(body.readFloatLE(20), 2);
assert.deepEqual([...body.subarray(32, 35)], [140, 140, 140]);
assert.equal(body[39], 1);

const referenceImages = retainReferenceImages(materialSource, [
  { width, height, rgba },
  { width, height, rgba },
  { width, height, rgba },
]);
if (referenceImages.map((image) => image.frame_index).join() !== "0,1") {
  throw new Error("material export must retain exactly the accepted reference frames");
}
const baked = normalizeSurfaceMaterialResult(
  bake_textured_surface(buildSurfaceMaterialRequest(materialSource, referenceImages)),
);
if (
  baked.bake.materials.length !== 2 ||
  baked.bake.fallback.reasons.mixed_reference !== 1 ||
  baked.bake.fallback.reasons.seam.no_candidate_camera !== 1 ||
  baked.bake.materials.some((material) => material.rule !== "same_reference_grid") ||
  !baked.diagnostic.includes("2 of 3 accepted triangles textured") ||
  !baked.diagnostic.includes("1 no candidate camera")
) {
  throw new Error(`surface material bake mismatch: ${baked.diagnostic}`);
}
const glb = new DataView(baked.glb.buffer, baked.glb.byteOffset, baked.glb.byteLength);
if (glb.getUint32(0, true) !== 0x46546c67 || glb.getUint32(8, true) !== baked.glb.byteLength) {
  throw new Error("textured surface export is not a well-formed GLB");
}
const jsonLength = glb.getUint32(12, true);
const gltf = JSON.parse(new TextDecoder().decode(baked.glb.subarray(20, 20 + jsonLength)));
const exportCameras = gltf.asset.extras.video_to_3d.accepted_camera_evidence;
assert.deepEqual(exportCameras.map((camera: { frame_index: number }) => camera.frame_index), [0, 1]);
assert.deepEqual(exportCameras[1].rotation, identity);
assert.equal(exportCameras[1].authority, "calibrated_seed");
assert(Math.abs(exportCameras[1].translation[0] - 0.2) < 1e-6);
const binOffset = 20 + jsonLength + 8;
const pngView = gltf.bufferViews[gltf.images[0].bufferView];
const pngSignature = baked.glb.subarray(binOffset + pngView.byteOffset, binOffset + pngView.byteOffset + 4);
if (
  gltf.images.length !== 2 ||
  gltf.images.some((image: { mimeType: string; uri?: string }) => image.mimeType !== "image/png" || image.uri) ||
  pngSignature[1] !== 0x50 ||
  gltf.materials[0].extras.video_to_3d.reference_frame !== 0 ||
  gltf.materials[0].extras.video_to_3d.appearance_key !== baked.appearance[0].appearance_key ||
  gltf.materials[2].extras.video_to_3d.fallback !== "vertex_color"
) {
  throw new Error("textured GLB does not carry embedded textures and reference provenance");
}
// The collider is exported separately from the visual surface: the default
// scene renders only the accepted surface, the "collision" scene the boxes.
const colliderNode = gltf.nodes[gltf.scenes[1]?.nodes?.[0]];
if (
  gltf.scene !== 0 ||
  gltf.scenes[0].nodes.join() !== "0" ||
  gltf.scenes[1]?.name !== "collision" ||
  colliderNode?.extras?.video_to_3d?.role !== "collision" ||
  baked.collision.box_count === 0 ||
  gltf.meshes[colliderNode.mesh].primitives[0].material !== undefined ||
  !baked.diagnostic.includes("Coarse collider")
) {
  throw new Error("textured GLB does not carry a separately identified collider");
}
const rebaked = normalizeSurfaceMaterialResult(
  bake_textured_surface(
    buildSurfaceMaterialRequest(materialSource, referenceImages, baked.appearance),
  ),
);
if (
  rebaked.invalidation.reused.map((artifact) => `${artifact.rule}:${artifact.reference_frame}`).join() !==
    "same_reference_grid:0,same_reference_grid:1" ||
  rebaked.invalidation.invalidated.length !== 0 ||
  baked.appearance.some((record) => record.rule !== "same_reference_grid")
) {
  throw new Error("unchanged reference appearance must be reused, not invalidated");
}
// The accepted focal length crosses into the Rust seam rule, which fails
// closed: this fixture's points do not lie on the rays of their grid sites.
const seamChecked = normalizeSurfaceMaterialResult(
  bake_textured_surface(
    buildSurfaceMaterialRequest(
      { ...materialSource, calibrated_pair: { ...contradictory.calibrated_pair!, focal_pixels: width } },
      referenceImages,
    ),
  ),
);
if (
  seamChecked.bake.fallback.reasons.seam.pose_inconsistent !== 1 ||
  seamChecked.bake.materials.some((material) => material.rule !== "same_reference_grid")
) {
  throw new Error(`seam rule must reject cameras that do not reproduce their grid: ${seamChecked.diagnostic}`);
}

// Per-point reciprocal/depth-margin attributes cross the bake boundary: strong
// attributes keep the collider, an ambiguous depth margin removes it, and
// out-of-range attributes are refused by the Rust evidence validation.
const withAttributes = (reciprocal: number, margin: number) => ({
  ...materialSource,
  dense_point_attributes: {
    values: new Float32Array(Array.from({ length: 6 }, () => [reciprocal, margin]).flat()),
    length: 6,
  },
});
const strongAttributes = normalizeSurfaceMaterialResult(
  bake_textured_surface(buildSurfaceMaterialRequest(withAttributes(1, 1), referenceImages)),
);
const ambiguousDepth = normalizeSurfaceMaterialResult(
  bake_textured_surface(buildSurfaceMaterialRequest(withAttributes(1, 0), referenceImages)),
);
if (
  strongAttributes.collision.box_count === 0 ||
  ambiguousDepth.collision.box_count !== 0 ||
  ambiguousDepth.collision.excluded.low_confidence !== 3
) {
  throw new Error(
    `dense-point attributes did not reach the bake's confidence field: ${strongAttributes.diagnostic} / ${ambiguousDepth.diagnostic}`,
  );
}
let invalidAttributesRejected = false;
try {
  bake_textured_surface(buildSurfaceMaterialRequest(withAttributes(1.5, 1), referenceImages));
} catch (error) {
  invalidAttributesRejected = String(error).includes("reciprocal/depth-margin");
}
if (!invalidAttributesRejected) {
  throw new Error("bake accepted out-of-range dense-point attributes");
}

// Rust-owned canonicalization records cross the bake boundary: a triangle whose
// corner was re-indexed onto a coincident point of another reference keeps its
// original same-reference texture, and a record that disagrees with the shared
// geometry is refused by the Rust evidence validation.
const canonicalizedSource: SurfaceMaterialSource = {
  ...materialSource,
  dense_points: {
    values: new Float32Array([
      0, 0, 2, 0.9, 1, 0, 2, 0.9, 0, 1, 2, 0.9, 2, 0, 2, 0.9,
      2, 0, 2, 0.9, 3, 0, 2, 0.9, 2, 1, 2, 0.9,
    ]),
    rgb: new Uint8Array(21).fill(140),
    length: 7,
  },
  dense_grid_sites: {
    xy: new Uint32Array([2, 2, 8, 2, 2, 8, 14, 2, 3, 3, 9, 3, 3, 9]),
    length: 7,
  },
  mesh_triangles: {
    indices: new Uint32Array([0, 1, 2, 4, 5, 6, 1, 4, 2]),
    confidence: new Float32Array([0.8, 0.8, 0.8]),
    sources: new Uint32Array([2, 1, 3, 2]),
    length: 3,
  },
  dense: {
    reference_patches: [
      { ...patch(0, 1, 0), primary_points: 4, completion_start: 4, accepted_points: 4 },
      patch(1, 0, 4),
    ],
  },
};
const canonicalized = normalizeSurfaceMaterialResult(
  bake_textured_surface(buildSurfaceMaterialRequest(canonicalizedSource, referenceImages)),
);
if (
  canonicalized.bake.fallback.reasons.mixed_reference !== 0 ||
  canonicalized.bake.materials.length !== 2 ||
  canonicalized.bake.materials.some((material) => material.rule !== "same_reference_grid") ||
  canonicalized.bake.materials.find((material) => material.reference_frame === 0)?.triangles.join() !== "0,2" ||
  !canonicalized.diagnostic.includes("3 of 3 accepted triangles textured") ||
  !canonicalized.diagnostic.includes("1 canonicalized seam triangle(s) textured from their original reference grid")
) {
  throw new Error(`canonicalized seam triangle lost its original reference: ${canonicalized.diagnostic}`);
}
let incoherentSourceRejected = false;
try {
  bake_textured_surface(
    buildSurfaceMaterialRequest(
      {
        ...canonicalizedSource,
        mesh_triangles: { ...canonicalizedSource.mesh_triangles, sources: new Uint32Array([2, 1, 0, 2]) },
      },
      referenceImages,
    ),
  );
} catch (error) {
  incoherentSourceRejected = String(error).includes("not coincident");
}
if (!incoherentSourceRejected) {
  throw new Error("bake accepted a triangle source that is not coincident with the shared geometry");
}

console.log(
  "Rust -> WASM -> TypeScript camera-state, readiness, confidence/collider, and surface-material contracts passed",
);
