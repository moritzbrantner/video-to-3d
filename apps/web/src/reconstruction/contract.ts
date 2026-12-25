/** Checks that a result keeps the promises the viewer relies on, instead of showing a wrong scene. */
import {
  type CameraPose,
  derivedPointCount,
  GEOMETRY_CONFIDENCE_SCHEMA_VERSION,
  type ReconstructionResult,
} from "./result";

const FEWER_THAN_TWO_REGISTERED_CAMERAS =
  "fewer than two accepted registered cameras are available";

function frameIndexSet(cameras: CameraPose[]): Set<number> {
  return new Set(cameras.map((camera) => camera.frame_index));
}

function sameFrameSet(left: Set<number>, right: Set<number>): boolean {
  return left.size === right.size && [...left].every((frameIndex) => right.has(frameIndex));
}

/** Whether the seed pair spans its whole segment, the only one its solve may register. */
function seedCoversSegment(result: ReconstructionResult, pairCount: number): boolean {
  const pair = result.calibrated_pair;
  if (!pair) return false;
  const segment = result.multi_view.keyframe_selection.segments.find(
    (candidate) => candidate.first_frame <= pair.from_frame && pair.to_frame <= candidate.last_frame,
  );
  return segment ? segment.last_frame - segment.first_frame <= 1 : pairCount <= 1;
}

/**
 * Every adjacent pair is a seed candidate with a rejection gate or acceptance, and the
 * bootstrap names a decisive gate exactly when no seed pair or no further camera was accepted.
 */
function assertBootstrapContract(result: ReconstructionResult, expectedFrameCount: number): void {
  const candidates = result.seed_candidates;
  const bootstrap = result.bootstrap;
  const adjacentPairs = Math.max(0, expectedFrameCount - 1);
  if (!Array.isArray(candidates) || !bootstrap || typeof bootstrap.summary !== "string") {
    throw new Error("bootstrap contract mismatch: seed candidates or diagnostics are missing");
  }
  if (result.sparse_camera_provider != null) {
    const { id, version } = result.sparse_camera_provider;
    if (id !== "colmap" || typeof version !== "string" || !version || !result.calibrated_pair) {
      throw new Error("bootstrap contract mismatch: external camera registration has incomplete provenance");
    }
  } else {
    // The built-in solver scans every adjacent pair, then any wider pairs in unresolved segments.
    const scanned = candidates.length >= adjacentPairs && candidates.every((candidate, index) =>
      index < adjacentPairs
        ? candidate.from_frame === index && candidate.to_frame === index + 1
        : candidate.to_frame > candidate.from_frame + 1 && candidate.to_frame < expectedFrameCount,
    );
    if (!scanned) {
      throw new Error("bootstrap contract mismatch: seed candidates do not cover every adjacent pair");
    }
  }
  const pair = result.calibrated_pair;
  const seed = pair
    ? candidates.find(
        (candidate) => candidate.from_frame === pair.from_frame && candidate.to_frame === pair.to_frame,
      ) ?? null
    : null;
  if (pair && (!seed || seed.rejected_gate !== null || !seed.selected)) {
    throw new Error("bootstrap contract mismatch: the calibrated seed pair is not an accepted candidate");
  }
  const expectedGate = !pair
    ? bootstrap.decisive_gate !== null && bootstrap.decisive_gate !== "registration"
    : result.registered_views.length === 0 && !seedCoversSegment(result, adjacentPairs)
      ? bootstrap.decisive_gate === "registration"
      : // Registered views, or a two-frame segment that the seed pair covers.
        bootstrap.decisive_gate === null;
  if (candidates.length > 0 && !expectedGate) {
    throw new Error(
      `bootstrap contract mismatch: decisive gate ${String(bootstrap.decisive_gate)} contradicts the accepted cameras`,
    );
  }
}

export function assertReconstructionContract(
  result: ReconstructionResult,
  expectedFrameCount: number,
): void {
  const state = result.camera_state;
  const workingSet = result.dense.working_set_estimate;
  if (!state || !Array.isArray(state.frames)) {
    throw new Error("camera-state contract mismatch: WASM result has no explicit camera_state");
  }
  const selection = result.multi_view.keyframe_selection;
  if (
    !selection ||
    selection.frames.length !== expectedFrameCount ||
    !result.multi_view.keyframes.every(
      (frameIndex) => selection.frames[frameIndex]?.decision === "keyframe",
    )
  ) {
    throw new Error(
      "camera-state contract mismatch: keyframe selection does not explain every frame",
    );
  }
  if (
    !workingSet ||
    !Object.values(workingSet).every(
      (value) => Number.isSafeInteger(value) && value >= 0,
    ) ||
    !Number.isSafeInteger(result.dense.working_set_budget_bytes) ||
    result.dense.working_set_budget_bytes <= 0
  ) {
    throw new Error("camera-state contract mismatch: dense working-set evidence is invalid");
  }
  const workingSetSum =
    workingSet.frame_bytes +
    workingSet.retry_frame_bytes +
    workingSet.remapped_frame_bytes +
    workingSet.luminance_bytes +
    workingSet.sparse_pipeline_bytes +
    workingSet.dense_sample_bytes +
    workingSet.topology_bytes +
    workingSet.mesh_builder_bytes +
    workingSet.surface_fusion_bytes +
    workingSet.retained_candidate_bytes +
    workingSet.packed_output_bytes;
  if (workingSet.total_bytes !== workingSetSum) {
    throw new Error("camera-state contract mismatch: dense working-set components do not sum to the total");
  }
  if (
    workingSet.total_bytes > result.dense.working_set_budget_bytes &&
    (result.dense.attempted ||
      result.dense_points.length > 0 ||
      result.mesh.attempted ||
      result.mesh_triangles.length > 0 ||
      !result.dense.skip_reason?.includes("working set"))
  ) {
    throw new Error(
      "camera-state contract mismatch: over-budget dense reconstruction did not fail closed",
    );
  }
  const limit = result.dense.reference_view_limit;
  if (
    !Number.isSafeInteger(result.dense.full_working_set_bytes) ||
    result.dense.full_working_set_bytes < workingSet.total_bytes ||
    (limit !== null &&
      (!Number.isSafeInteger(limit) ||
        limit < 1 ||
        result.dense.full_working_set_bytes <= result.dense.working_set_budget_bytes ||
        result.dense.reference_patches.length > limit))
  ) {
    throw new Error(
      "camera-state contract mismatch: a limited dense plan must be within budget and keep at most its reference views",
    );
  }
  if (
    result.dense_points.values.length !== result.dense_points.length * 4 ||
    result.dense_points.rgb.length !== result.dense_points.length * 3 ||
    result.dense_grid_sites.xy.length !== result.dense_grid_sites.length * 2 ||
    derivedPointCount(result.mesh_triangles) > result.dense_points.length ||
    result.dense_grid_sites.length !==
      result.dense_points.length - derivedPointCount(result.mesh_triangles) ||
    result.dense_point_attributes.values.length !== result.dense_point_attributes.length * 2 ||
    result.dense_point_attributes.length !==
      result.dense_points.length - derivedPointCount(result.mesh_triangles) ||
    result.mesh_triangles.indices.length !== result.mesh_triangles.length * 3 ||
    result.mesh_triangles.confidence.length !== result.mesh_triangles.length
  ) {
    throw new Error("camera-state contract mismatch: packed reconstruction geometry is inconsistent");
  }
  if (
    !Array.isArray(result.dense.reference_frames) ||
    !Array.isArray(result.dense.reference_attempts) ||
    !Array.isArray(result.dense.reference_patches) ||
    !Array.isArray(result.mesh.reference_frames) ||
    !Array.isArray(result.mesh.reference_patches) ||
    !Array.isArray(result.accepted_camera_evidence)
  ) {
    throw new Error(
      "camera-state contract mismatch: WASM result has no explicit multi-reference reconstruction evidence",
    );
  }
  if (
    result.dense.reference_attempts.some(
      (attempt) => !attempt.accepted && attempt.skip_reason === null,
    )
  ) {
    throw new Error(
      "camera-state contract mismatch: rejected dense reference attempt has no diagnostic reason",
    );
  }
  const acceptedCameras = [
    ...state.calibrated_seed_cameras,
    ...state.registered_cameras,
  ];
  const acceptedFrames = frameIndexSet(acceptedCameras);

  if (state.frames.length !== expectedFrameCount) {
    throw new Error(
      `camera-state contract mismatch: expected ${expectedFrameCount} frame states, got ${state.frames.length}`,
    );
  }
  if (state.frames.some((frame, index) => frame.frame_index !== index)) {
    throw new Error("camera-state contract mismatch: frame states are not index-aligned");
  }

  if (result.calibrated_pair) {
    if (state.calibrated_seed_cameras.length !== 2) {
      throw new Error(
        `camera-state contract mismatch: calibrated geometry exposed ${state.calibrated_seed_cameras.length} seed cameras instead of 2`,
      );
    }
    if (state.approximate_motion_samples.length !== 0) {
      throw new Error(
        "camera-state contract mismatch: approximate motion samples were exposed as calibrated camera geometry",
      );
    }
    if (acceptedCameras.length !== result.cameras.length) {
      throw new Error(
        "camera-state contract mismatch: explicit accepted-camera partition differs from the Rust reconstruction camera list",
      );
    }
    if (state.registered_cameras.length !== result.registered_views.length) {
      throw new Error(
        "camera-state contract mismatch: registered camera poses differ from registered-view evidence",
      );
    }
  } else {
    if (
      state.calibrated_seed_cameras.length !== 0 ||
      state.registered_cameras.length !== 0 ||
      state.dense_eligible_cameras.length !== 0
    ) {
      throw new Error(
        "camera-state contract mismatch: uncalibrated reconstruction exposed accepted camera geometry",
      );
    }
    if (state.approximate_motion_samples.length !== result.cameras.length) {
      throw new Error(
        "camera-state contract mismatch: approximate motion samples differ from the fallback motion track",
      );
    }
  }

  if (result.dense.source_frames.length !== result.dense.source_views) {
    throw new Error(
      `camera-state contract mismatch: dense reports ${result.dense.source_views} source views but ${result.dense.source_frames.length} source frame ids`,
    );
  }
  if (new Set(result.dense.source_frames).size !== result.dense.source_frames.length) {
    throw new Error("camera-state contract mismatch: dense source frame ids are not unique");
  }

  if (
    result.dense.skip_reason?.includes(FEWER_THAN_TWO_REGISTERED_CAMERAS) &&
    acceptedCameras.length >= 2
  ) {
    throw new Error(
      `camera-state contract mismatch: dense reports fewer than two accepted registered cameras while ${acceptedCameras.length} accepted cameras are exposed`,
    );
  }

  if (result.dense.attempted) {
    if (result.dense.reference_frame === null) {
      throw new Error(
        "camera-state contract mismatch: attempted dense reconstruction has no reference frame",
      );
    }
    if (acceptedCameras.length < 2) {
      throw new Error(
        `camera-state contract mismatch: dense reconstruction ran with only ${acceptedCameras.length} accepted cameras`,
      );
    }
    const expectedDenseFrames = new Set([
      result.dense.reference_frame,
      ...result.dense.source_frames,
    ]);
    const actualDenseFrames = frameIndexSet(state.dense_eligible_cameras);
    if (!sameFrameSet(expectedDenseFrames, actualDenseFrames)) {
      throw new Error(
        "camera-state contract mismatch: dense reference/source frames differ from dense-eligible camera state",
      );
    }
    if ([...actualDenseFrames].some((frameIndex) => !acceptedFrames.has(frameIndex))) {
      throw new Error(
        "camera-state contract mismatch: dense-eligible camera is not part of accepted camera geometry",
      );
    }
  } else if (state.dense_eligible_cameras.length !== 0) {
    throw new Error(
      "camera-state contract mismatch: skipped dense reconstruction exposed dense-eligible cameras",
    );
  }
  assertBootstrapContract(result, expectedFrameCount);
  assertConfidenceContract(result);
}

/**
 * Confidence regions partition the accepted dense points, stay in [0, 1] and
 * keep generative completion unsupported; the collider is a separate,
 * collision-only representation whose triangle accounting adds up.
 */
function assertConfidenceContract(result: ReconstructionResult): void {
  const field = result.geometry_confidence;
  const collider = result.collision;
  if (!field || !Array.isArray(field.regions) || !result.geometry_confidence_summary || !collider) {
    throw new Error("confidence contract mismatch: WASM result has no geometry confidence or collider");
  }
  if (
    field.schema_version !== GEOMETRY_CONFIDENCE_SCHEMA_VERSION ||
    result.geometry_confidence_summary.schema_version !== GEOMETRY_CONFIDENCE_SCHEMA_VERSION
  ) {
    throw new Error(
      `confidence contract mismatch: expected geometry confidence schema v${GEOMETRY_CONFIDENCE_SCHEMA_VERSION}, got v${field.schema_version}`,
    );
  }
  if (field.point_count !== result.dense_points.length) {
    throw new Error("confidence contract mismatch: confidence field covers different dense points");
  }
  if (!result.dense_point_attributes.values.every((value) => value >= 0 && value <= 1)) {
    throw new Error("confidence contract mismatch: dense-point attributes are outside [0, 1]");
  }
  // The built-in provider records per-point attributes, so every region must score
  // reciprocal agreement and depth ambiguity separately.
  const unit = (value: number) => value >= 0 && value <= 1;
  if (
    field.regions.some(({ factors }) =>
      factors.agreement_source === "point_attributes"
        ? factors.depth_ambiguity === null ||
          !unit(factors.depth_ambiguity) ||
          !unit(factors.reciprocal_agreement)
        : true,
    )
  ) {
    throw new Error(
      "confidence contract mismatch: regions do not score reciprocal agreement and depth ambiguity from the dense-point attributes",
    );
  }
  // An exact partition: sorted by start, each non-empty range begins where the last ended.
  const ranges = field.regions.map((region) => region.points).sort((a, b) => a.start - b.start);
  let next = 0;
  for (const range of ranges) {
    if (range.count <= 0 || range.start !== next) {
      throw new Error("confidence contract mismatch: regions do not partition the dense points");
    }
    next = range.start + range.count;
  }
  // Regions partition the observed points; derived (clipped) points follow them and
  // inherit their source corner's region in Rust.
  if (next !== result.dense_points.length - derivedPointCount(result.mesh_triangles)) {
    throw new Error("confidence contract mismatch: regions do not partition the dense points");
  }
  if (
    field.regions.some(
      (region) =>
        !(region.confidence >= 0 && region.confidence <= 1) ||
        (region.origin === "generative_completion" && region.band !== "unsupported"),
    )
  ) {
    throw new Error("confidence contract mismatch: region confidence is out of range or fabricated");
  }
  if (
    collider.role !== "collision" ||
    collider.accepted_triangles !== result.mesh_triangles.length ||
    collider.source_triangles +
      collider.excluded.unobserved_provenance +
      collider.excluded.low_confidence +
      collider.excluded.mismatched_confidence !==
      collider.accepted_triangles ||
    (collider.box_count > 0) !== (collider.cell_size !== null)
  ) {
    throw new Error("confidence contract mismatch: collider accounting is inconsistent");
  }
}
