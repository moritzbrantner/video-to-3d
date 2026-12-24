export type SampledFrame = {
  width: number;
  height: number;
  rgba: Uint8Array<ArrayBuffer>;
  thumbnail: string;
  /** Requested sample time in seconds. */
  time: number;
  /** Time the decoder actually presented after seeking, in seconds. */
  presentedTime: number;
  /** True when `presentedTime` is the decoder's media timestamp, false for a seek position. */
  presentedTimeDecoded: boolean;
};

export type CameraPose = {
  frame_index: number;
  x: number;
  y: number;
  z: number;
  matched_features: number;
};

export type Point3 = {
  x: number;
  y: number;
  z: number;
  confidence: number;
  r: number;
  g: number;
  b: number;
};

export type PairStats = {
  from_frame: number;
  to_frame: number;
  features_from: number;
  features_to: number;
  matches: number;
  overlap_ratio: number;
  median_dx: number;
  median_dy: number;
  median_motion: number;
  median_parallax_residual: number;
  low_parallax: boolean;
};

export type CalibratedPairStats = {
  from_frame: number;
  to_frame: number;
  matches: number;
  inliers: number;
  inlier_ratio: number;
  focal_pixels: number;
  median_sampson_error_pixels: number;
  median_reprojection_error_pixels: number;
  median_triangulation_angle_degrees: number;
  relative_rotation: number[];
  translation_direction: number[];
};

export type RegistrationCandidateStats = {
  frame_index: number;
  seed_landmark_correspondences: number;
  pnp_ready: boolean;
};

export type RegisteredViewStats = {
  frame_index: number;
  correspondences: number;
  inliers: number;
  inlier_ratio: number;
  median_reprojection_error_pixels: number;
  rotation: number[];
  translation: number[];
  recovered_from_revisit: boolean;
};

export type RevisitCandidateStats = {
  from_frame: number;
  to_frame: number;
  matches: number;
  overlap_ratio: number;
};

export type RevisitRecoveryStats = {
  frame_index: number;
  source_frame_index: number;
  matches: number;
  correspondences: number;
  accepted: boolean;
  inliers: number;
  median_reprojection_error_pixels: number | null;
};

export type RevisitClosureStats = {
  frame_index: number;
  source_frame_index: number;
  matches: number;
  correspondences: number;
  accepted: boolean;
  inliers: number;
  median_reprojection_error_pixels: number | null;
  camera_center_delta_seed_baselines: number | null;
  rotation_delta_degrees: number | null;
};

export type RevisitStats = {
  evaluated_pairs: number;
  candidates: RevisitCandidateStats[];
  recoveries: RevisitRecoveryStats[];
  closures: RevisitClosureStats[];
};

export type NewLandmarkStats = {
  candidate_tracks: number;
  accepted_landmarks: number;
  supporting_observations: number;
  median_reprojection_error_pixels: number | null;
  median_triangulation_angle_degrees: number | null;
};

export type BundleAdjustmentStats = {
  attempted: boolean;
  accepted: boolean;
  iterations: number;
  observations: number;
  optimized_cameras: number;
  optimized_landmarks: number;
  initial_median_reprojection_error_pixels: number | null;
  final_median_reprojection_error_pixels: number | null;
  initial_rmse_reprojection_error_pixels: number | null;
  final_rmse_reprojection_error_pixels: number | null;
};

export type FrameDecision = "keyframe" | "redundant" | "blurred" | "poor_exposure" | "unregistered";

export type SegmentBreak = "hard_cut" | "lost_overlap" | "motion_jump";

export type FrameSelectionStats = {
  frame_index: number;
  segment: number;
  decision: FrameDecision;
  sharpness_ratio: number;
  mean_luma: number;
};

export type ClipSegmentStats = {
  first_frame: number;
  last_frame: number;
  keyframes: number;
  ends_with: SegmentBreak | null;
};

export type KeyframeSelectionStats = {
  segments: ClipSegmentStats[];
  frames: FrameSelectionStats[];
};

const FRAME_DECISION_LABELS: Record<FrameDecision, string> = {
  unregistered: "COLMAP could not register this frame",
  keyframe: "keyframe",
  redundant: "not a keyframe: too little parallax since the last keyframe",
  blurred: "rejected: motion blur",
  poor_exposure: "rejected: poor exposure",
};

const SEGMENT_BREAK_LABELS: Record<SegmentBreak, string> = {
  hard_cut: "hard cut",
  lost_overlap: "lost overlap",
  motion_jump: "motion jump",
};

/** Why a frame was or was not selected, and its clip segment when the clip splits. */
export function describeFrameSelection(
  selection: KeyframeSelectionStats,
  frameIndex: number,
): string | null {
  const frame = selection.frames[frameIndex];
  if (!frame) {
    return null;
  }
  const label = FRAME_DECISION_LABELS[frame.decision];
  return selection.segments.length > 1 ? `${label} · segment ${frame.segment + 1}` : label;
}

/** Clip segments as one-based frame spans with the reason each one ends. */
export function describeClipSegments(selection: KeyframeSelectionStats): string {
  return selection.segments
    .map((segment) => {
      const span = `frames ${segment.first_frame + 1}–${segment.last_frame + 1}`;
      return segment.ends_with ? `${span} (${SEGMENT_BREAK_LABELS[segment.ends_with]})` : span;
    })
    .join(", ");
}

/** One clip segment's independent solve, in that segment's own arbitrary frame. */
export type SegmentSolveStats = {
  segment: number;
  first_frame: number;
  last_frame: number;
  primary: boolean;
  seed_pair: CalibratedPairStats | null;
  registration_candidates: number;
  pnp_ready_candidates: number;
  registered_views: number;
  recovered_from_revisit: number;
  sparse_points: number;
  bundle_adjustment_accepted: boolean;
  cameras: CameraPose[];
};

/** Per-segment seed choice and registration counts; one line per segment of a split clip. */
export function describeSegmentSolves(solves: SegmentSolveStats[]): string[] {
  return solves.map((solve) => {
    const span = `Segment ${solve.segment + 1} (frames ${solve.first_frame + 1}–${solve.last_frame + 1})`;
    if (!solve.seed_pair) {
      return `${span}: no calibrated seed pair, not solved`;
    }
    const seed = `seed ${solve.seed_pair.from_frame + 1} → ${solve.seed_pair.to_frame + 1}`;
    const registered = `${solve.cameras.length} registered cameras (${solve.registered_views} beyond the seed)`;
    const adjustment = solve.bundle_adjustment_accepted ? "bundle adjustment accepted" : "no accepted bundle adjustment";
    const role = solve.primary ? " · displayed" : "";
    return `${span}: ${seed}, ${registered}, ${solve.sparse_points} sparse points, ${adjustment}${role}`;
  });
}

/** The gate that rejected a calibrated seed-pair candidate, in pipeline order. */
export type SeedGate =
  | "frame_quality"
  | "segment_break"
  | "parallax"
  | "matches"
  | "essential_inliers"
  | "baseline"
  | "cheirality"
  | "reprojection"
  | "triangulation_angle";

export type BootstrapGate = SeedGate | "registration";

/** Evidence that could lift a bootstrap failure; reported only, never invoked. */
export type BootstrapEscalation = "learned_matching" | "learned_calibration" | "learned_multi_view";

/** One adjacent pair as a calibrated seed-pair candidate; null fields were not reached. */
export type SeedCandidateStats = {
  from_frame: number;
  to_frame: number;
  matches: number;
  median_motion: number;
  median_parallax_residual: number;
  rejected_gate: SeedGate | null;
  selected: boolean;
  inliers: number | null;
  inlier_ratio: number | null;
  rotation_only_residual_pixels: number | null;
  required_points: number | null;
  triangulated_points: number | null;
  behind_camera: number | null;
  /** Inliers whose rays gave no finite point; not counted as behind a camera. */
  failed_triangulations: number | null;
  high_reprojection: number | null;
  median_reprojection_error_pixels: number | null;
  median_triangulation_angle_degrees: number | null;
};

export type BootstrapDiagnosis = {
  decisive_gate: BootstrapGate | null;
  decisive_pair: SeedCandidateStats | null;
  escalation: BootstrapEscalation | null;
  rejections: { gate: SeedGate; candidates: number }[];
  summary: string;
};

const SEED_GATE_LABELS: Record<SeedGate, string> = {
  frame_quality: "frame quality",
  segment_break: "segment break",
  parallax: "residual parallax",
  matches: "feature matches",
  essential_inliers: "essential-matrix inliers",
  baseline: "translation baseline",
  cheirality: "cheirality",
  reprojection: "reprojection error",
  triangulation_angle: "triangulation angle",
};

const ESCALATION_LABELS: Record<BootstrapEscalation, string> = {
  learned_matching: "learned matching",
  learned_calibration: "learned calibration",
  learned_multi_view: "learned multi-view depth",
};

/** Seed-candidate rejections per gate, e.g. "translation baseline ×15, triangulation angle ×1". */
/** Region and triangle confidence bands, for the result summary. */
export function describeGeometryConfidence(result: ReconstructionResult): string {
  const summary = result.geometry_confidence_summary;
  if (result.geometry_confidence.regions.length === 0) {
    return "No accepted surface regions; everything is unsupported";
  }
  const bands = (counts: BandCounts) =>
    `${counts.high} high, ${counts.medium} medium, ${counts.low} low, ${counts.unsupported} unsupported`;
  const range =
    summary.min_region_confidence === null || summary.max_region_confidence === null
      ? ""
      : ` (${summary.min_region_confidence.toFixed(2)}–${summary.max_region_confidence.toFixed(2)})`;
  return `Regions: ${bands(summary.regions)}${range}; triangles: ${bands(summary.triangles)}`;
}

/** Reciprocal-agreement and depth-ambiguity factor ranges over camera-backed regions. */
export function describeConfidenceFactors(result: ReconstructionResult): string {
  const summary = result.geometry_confidence_summary;
  const range = (value: FactorRange | null) =>
    value === null ? "n/a" : `${value.min.toFixed(2)}–${value.max.toFixed(2)}`;
  const parts: string[] = [];
  if (summary.split_agreement_regions > 0) {
    parts.push(
      `Reciprocal agreement ${range(summary.reciprocal_agreement)}, depth ambiguity ${range(summary.depth_ambiguity)} (${summary.split_agreement_regions} regions from per-point attributes)`,
    );
  }
  if (summary.combined_agreement_regions > 0) {
    parts.push(
      summary.split_agreement_regions === 0
        ? `Reciprocal agreement ${range(summary.reciprocal_agreement)} from combined point confidence; depth ambiguity folded in (${summary.combined_agreement_regions} regions)`
        : `${summary.combined_agreement_regions} regions fold depth ambiguity into combined point confidence`,
    );
  }
  return parts.length === 0 ? "No camera-backed regions report reciprocal or depth evidence" : parts.join("; ");
}

export function describeCollider(collider: CoarseCollider): string {
  const excluded = `${collider.excluded.unobserved_provenance} learned/generative and ${collider.excluded.low_confidence} low-confidence triangles excluded`;
  if (collider.cell_size === null || collider.box_count === 0) {
    return `No collider; ${excluded}`;
  }
  return `${collider.box_count} boxes from ${collider.source_triangles} of ${collider.accepted_triangles} triangles (cell ${collider.cell_size.toFixed(3)}); ${excluded}`;
}

export function describeNavigation(navigation: NavigationReport): string {
  if (navigation.cell_size === null) {
    return "No walkable surfaces; no collision geometry, so no free space is assumed";
  }
  const area = (cells: number) => (cells * navigation.cell_size! ** 2).toFixed(3);
  const walkable = `${navigation.regions.length} regions, ${area(navigation.walkable_observed_cells)} observed and ${area(navigation.walkable_inferred_cells)} inferred area; ${navigation.blocked_cells} cells blocked, ${navigation.eroded_cells} too close to unknown space`;
  const issues = navigation.diagnostics.map((diagnostic) =>
    diagnostic.kind === "impossible_intersection"
      ? `intersecting ${diagnostic.assets.join("+")}`
      : `${diagnostic.kind.replaceAll("_", " ")} ${diagnostic.asset}`,
  );
  const scale = navigation.unit === "arbitrary_monocular" ? "; agent size relative to the collider cell" : "";
  return `${walkable}${issues.length > 0 ? `; ${issues.join(", ")}` : ""}${scale}`;
}

export function describeSeedRejections(bootstrap: BootstrapDiagnosis): string {
  if (bootstrap.rejections.length === 0) return "None rejected";
  return bootstrap.rejections
    .map(({ gate, candidates }) => `${SEED_GATE_LABELS[gate]} ×${candidates}`)
    .join(", ");
}

/** The decisive bootstrap gate and the escalation its evidence supports. */
export function describeBootstrap(bootstrap: BootstrapDiagnosis): string {
  const escalation = bootstrap.escalation
    ? ` Evidence suits ${ESCALATION_LABELS[bootstrap.escalation]} escalation (not run automatically).`
    : "";
  return `${bootstrap.summary}${escalation}`;
}

export type MultiViewStats = {
  keyframes: number[];
  keyframe_selection: KeyframeSelectionStats;
  track_count: number;
  tracks_three_plus: number;
  longest_track: number;
  observations: number;
  linked_pairs: number;
  registration_candidates: RegistrationCandidateStats[];
  new_landmarks: NewLandmarkStats;
  bundle_adjustment: BundleAdjustmentStats;
  /** Present only when the clip splits into several segments. */
  segment_solves?: SegmentSolveStats[];
  /** Present only when independently moving content was kept out of the static solve. */
  dynamic_content?: DynamicContentStats;
};

export type DynamicObservation = { frame_index: number; x: number; y: number };

export type DynamicContentStats = {
  tracks: { observations: DynamicObservation[] }[];
  regions: {
    frame_index: number;
    min_x: number;
    min_y: number;
    max_x: number;
    max_y: number;
    tracks: number;
  }[];
  excluded_matches: number;
};

export type DenseReferenceAttemptStats = {
  reference_frame: number;
  attempted: boolean;
  accepted: boolean;
  skip_reason: string | null;
  sampled_pixels: number;
  accepted_points: number;
  reciprocal_checked_points: number;
  reciprocal_rejected_points: number;
  reciprocal_consistent_points: number;
  surface_completion_proposals: number;
  surface_completed_points: number;
  surface_completion_rejected_texture: number;
  surface_completion_rejected_cross_view: number;
  surface_completion_rejected_reciprocal: number;
  surface_completion_rejected_fusion: number;
  surface_completion_rejected_footprint: number;
};

export type DenseReferencePatchStats = {
  reference_frame: number;
  source_frames: number[];
  primary_start: number;
  primary_points: number;
  completion_start: number;
  completed_points: number;
  sampled_pixels: number;
  accepted_points: number;
  reciprocal_consistent_points: number;
  grid_stride: number;
  grid_border: number;
  search_min_depth: number | null;
  search_max_depth: number | null;
};

export type DenseWorkingSetEstimate = {
  frame_bytes: number;
  retry_frame_bytes: number;
  remapped_frame_bytes: number;
  luminance_bytes: number;
  sparse_pipeline_bytes: number;
  dense_sample_bytes: number;
  topology_bytes: number;
  mesh_builder_bytes: number;
  surface_fusion_bytes: number;
  retained_candidate_bytes: number;
  packed_output_bytes: number;
  total_bytes: number;
};

export type DenseStats = {
  attempted: boolean;
  skip_reason: string | null;
  reference_frame: number | null;
  source_views: number;
  source_frames: number[];
  sampled_pixels: number;
  depth_hypotheses: number;
  accepted_points: number;
  surface_completion_proposals: number;
  surface_completed_points: number;
  surface_completion_rejected_texture: number;
  surface_completion_rejected_cross_view: number;
  surface_completion_rejected_reciprocal: number;
  surface_completion_rejected_fusion: number;
  surface_completion_rejected_footprint: number;
  grid_stride: number;
  grid_border: number;
  reciprocal_checked_points: number;
  reciprocal_rejected_points: number;
  reciprocal_consistent_points: number;
  fusion_input_observations: number;
  fusion_rejected_observations: number;
  fusion_rejected_points: number;
  median_fusion_observations: number | null;
  median_supporting_views: number | null;
  median_photometric_error: number | null;
  search_min_depth: number | null;
  search_max_depth: number | null;
  reference_frames: number[];
  reference_attempts: DenseReferenceAttemptStats[];
  reference_patches: DenseReferencePatchStats[];
  /** The working set of the dense plan that ran. */
  working_set_estimate: DenseWorkingSetEstimate;
  working_set_budget_bytes: number;
  /** The whole input's working set with every reference view. */
  full_working_set_bytes: number;
  /** Reference views the budget allowed when the whole input did not fit. */
  reference_view_limit: number | null;
};

export type MeshTriangle = {
  a: number;
  b: number;
  c: number;
  confidence: number;
};

export type MeshReferencePatchStats = {
  reference_frame: number;
  point_count: number;
  attempted: boolean;
  skip_reason: string | null;
  grid_vertices: number;
  rejected_grid_vertices: number;
  candidate_cells: number;
  candidate_triangles: number;
  accepted_triangles: number;
  rejected_discontinuities: number;
  rejected_degenerate: number;
};

export type MeshStats = {
  attempted: boolean;
  skip_reason: string | null;
  reference_frame: number | null;
  grid_vertices: number;
  rejected_grid_vertices: number;
  candidate_cells: number;
  candidate_triangles: number;
  accepted_triangles: number;
  rejected_discontinuities: number;
  rejected_degenerate: number;
  reference_frames: number[];
  reference_patches: MeshReferencePatchStats[];
};

export type CameraKind = "none" | "approximate_motion" | "seed" | "registered";
export type RegistrationStatus =
  | "seed"
  | "registered"
  | "insufficient_correspondences"
  | "pnp_rejected"
  | "low_parallax"
  | "not_selected";
export type BundleAdjustmentStatus = "not_run" | "accepted" | "rejected";
export type DenseCameraRole = "reference" | "source";

export type FrameCameraState = {
  frame_index: number;
  camera_kind: CameraKind;
  registration_status: RegistrationStatus;
  correspondences: number;
  inliers: number;
  median_reprojection_error_pixels: number | null;
  recovered_from_revisit: boolean;
  bundle_adjustment: BundleAdjustmentStatus;
  dense_role: DenseCameraRole | null;
  dense_ineligibility_reason: string | null;
};

export type CameraPipelineState = {
  approximate_motion_samples: CameraPose[];
  calibrated_seed_cameras: CameraPose[];
  registered_cameras: CameraPose[];
  dense_eligible_cameras: CameraPose[];
  frames: FrameCameraState[];
};

export type DensePointBuffer = {
  values: Float32Array;
  rgb: Uint8Array;
  length: number;
};

export type DenseGridSiteBuffer = {
  xy: Uint32Array;
  length: number;
};

/** Per-point `(reciprocal_consistency, depth_margin)` pairs, parallel to the dense points. */
export type DensePointAttributeBuffer = {
  values: Float32Array;
  length: number;
};

export type MeshTriangleBuffer = {
  indices: Uint32Array;
  confidence: Float32Array;
  /**
   * Rust-owned pre-canonicalization corners of merged triangles as `(triangle, a, b, c)`
   * quads, sorted by triangle. Forwarded unchanged to the texture bake so canonicalized
   * seam triangles keep their original reference; absent or empty when none.
   */
  sources?: Uint32Array;
  /**
   * Rust-owned lineage of derived (clipped) points, which follow the observed dense points:
   * `(point, source_triangle, a, b, c)` quintuples in point order. Derived points have no
   * grid site or point attributes. Absent or empty when none.
   */
  derived?: Uint32Array;
  /** Little-endian `f64` barycentric weights, three per derived record; forwarded unchanged. */
  derived_barycentric_bytes?: Uint8Array;
  length: number;
};

/** Number of derived (clipped) points at the end of the dense point buffer. */
export function derivedPointCount(mesh: Pick<MeshTriangleBuffer, "derived">): number {
  return (mesh.derived?.length ?? 0) / 5;
}

export type EvidenceCamera = {
  frame_index: number;
  authority: "calibrated_seed" | "registered_geometry" | "provider_estimated";
  rotation: number[];
  translation: number[];
  confidence: number | null;
  median_reprojection_error_pixels: number | null;
};

export type ConfidenceBand = "high" | "medium" | "low" | "unsupported";

export type RegionConfidence = {
  region: number;
  origin:
    | "geometric_multi_view"
    | "revalidated_completion"
    | "learned_multi_view"
    | "generative_completion";
  reference_frame: number | null;
  source_frames: number[];
  points: { start: number; count: number };
  factors: {
    camera_support: number;
    reprojection: number;
    reciprocal_agreement: number;
    /** Null when the provider records no depth margin; it is then part of reciprocal_agreement. */
    depth_ambiguity: number | null;
    triangulation: number;
    reference_exclusivity: number;
    agreement_source: "combined_point_confidence" | "point_attributes";
  };
  provenance_weight: number;
  confidence: number;
  band: ConfidenceBand;
  worst_reprojection_error_pixels: number | null;
  median_triangulation_angle_degrees: number | null;
  triangles: number;
  mixed_reference_triangles: number;
};

export type BandCounts = Record<ConfidenceBand, number>;

export type FactorRange = { min: number; max: number };

/** Geometry confidence schema this browser build understands. */
export const GEOMETRY_CONFIDENCE_SCHEMA_VERSION = 2;

export type GeometryConfidenceField = {
  schema_version: number;
  point_count: number;
  regions: RegionConfidence[];
};

export type GeometryConfidenceSummary = {
  schema_version: number;
  regions: BandCounts;
  points: BandCounts;
  triangles: BandCounts;
  min_region_confidence: number | null;
  max_region_confidence: number | null;
  split_agreement_regions: number;
  combined_agreement_regions: number;
  reciprocal_agreement: FactorRange | null;
  depth_ambiguity: FactorRange | null;
};

/** Coarse collision geometry; kept separate from the visual mesh. */
export type CoarseCollider = {
  schema_version: number;
  role: "collision";
  options: { min_confidence: number; cell_edge_multiple: number; max_cells_per_axis: number };
  accepted_triangles: number;
  source_triangles: number;
  excluded: { unobserved_provenance: number; low_confidence: number; mismatched_confidence: number };
  cell_size: number | null;
  occupied_cells: number;
  box_count: number;
  max_surface_offset: number | null;
};

type SceneBox = { min: [number, number, number]; max: [number, number, number] };

/** Walkable surfaces from collision geometry only; uncertain space stays non-walkable. */
export type NavigationReport = {
  schema_version: number;
  unit: "arbitrary_monocular" | "meters";
  cell_size: number | null;
  grid_cells: [number, number];
  walkable_observed_cells: number;
  walkable_inferred_cells: number;
  eroded_cells: number;
  blocked_cells: number;
  regions: {
    id: number;
    cells: number;
    observed_cells: number;
    inferred_cells: number;
    area: number;
    support: string[];
    bounds: SceneBox;
  }[];
  diagnostics: (
    | { kind: "floating_object"; asset: string; gap: number | null; below: string | null; region: SceneBox }
    | { kind: "collider_mismatch"; asset: string; iou: number; center_offset: number }
    | { kind: "blocked_navigation"; asset: string; blocked_cells: number; separated_regions: number[]; region: SceneBox }
    | { kind: "impossible_intersection"; assets: [string, string]; depth: number; region: SceneBox }
  )[];
};

export type ReconstructionResult = {
  sparse_camera_provider?: { id: string; version: string } | null;
  cameras: CameraPose[];
  points: Point3[];
  dense_points: DensePointBuffer;
  dense_grid_sites: DenseGridSiteBuffer;
  dense_point_attributes: DensePointAttributeBuffer;
  dense: DenseStats;
  mesh_triangles: MeshTriangleBuffer;
  mesh: MeshStats;
  pairs: PairStats[];
  calibrated_pair: CalibratedPairStats | null;
  multi_view: MultiViewStats;
  revisits: RevisitStats;
  registered_views: RegisteredViewStats[];
  seed_candidates: SeedCandidateStats[];
  bootstrap: BootstrapDiagnosis;
  warnings: string[];
  camera_state: CameraPipelineState;
  accepted_camera_evidence: EvidenceCamera[];
  geometry_confidence: GeometryConfidenceField;
  geometry_confidence_summary: GeometryConfidenceSummary;
  collision: CoarseCollider;
  navigation: NavigationReport;
};

type WasmModule = {
  default: () => Promise<unknown>;
  reconstruct_sequence: (request: unknown) => unknown;
  reconstruct_sequence_with_registered_geometry: (request: unknown, geometry: unknown) => unknown;
  validate_semantic_inventory: (inventory: unknown) => void;
  review_semantic_inventory: (inventory: string, corrections: string) => string[];
  default_semantic_vocabulary: () => string[];
  semantic_inventory_from_frame_detections: (request: string) => string;
  bake_textured_surface: (request: unknown) => unknown;
};

type RawDensePointBuffer = {
  values_f32_le: Uint8Array;
  rgb: Uint8Array;
  length: number;
};

type RawDenseGridSiteBuffer = {
  xy_u32_le: Uint8Array;
  length: number;
};

type RawDensePointAttributeBuffer = {
  values_f32_le: Uint8Array;
  length: number;
};

type RawMeshTriangleBuffer = {
  indices_u32_le: Uint8Array;
  confidence_f32_le: Uint8Array;
  sources_u32_le?: Uint8Array;
  derived_u32_le?: Uint8Array;
  derived_barycentric_f64_le?: Uint8Array;
  length: number;
};

type RawReconstructionResult = Omit<
  ReconstructionResult,
  "dense_points" | "dense_grid_sites" | "dense_point_attributes" | "mesh_triangles"
> & {
  dense_points: RawDensePointBuffer;
  dense_grid_sites: RawDenseGridSiteBuffer;
  dense_point_attributes: RawDensePointAttributeBuffer;
  mesh_triangles: RawMeshTriangleBuffer;
};

const FEWER_THAN_TWO_REGISTERED_CAMERAS =
  "fewer than two accepted registered cameras are available";

const NATIVE_LITTLE_ENDIAN =
  new Uint8Array(new Uint32Array([0x01020304]).buffer)[0] === 0x04;

let wasmPromise: Promise<WasmModule> | null = null;

export async function loadReconstructionWasm(): Promise<WasmModule> {
  if (!wasmPromise) {
    const basePath = process.env.NEXT_PUBLIC_BASE_PATH ?? "";
    const moduleUrl = `${basePath}/wasm/video_to_3d_wasm.js`;
    const importModule = new Function("url", "return import(url)") as (
      url: string,
    ) => Promise<WasmModule>;
    wasmPromise = importModule(moduleUrl).then(async (module) => {
      await module.default();
      return module;
    });
  }
  return wasmPromise;
}

function objectRecord(value: unknown, label: string): Record<string, unknown> {
  const normalized = value instanceof Map ? Object.fromEntries(value) : value;
  if (!normalized || typeof normalized !== "object") {
    throw new Error(`camera-state contract mismatch: WASM returned invalid ${label}`);
  }
  return normalized as Record<string, unknown>;
}

function byteBuffer(value: unknown, label: string): Uint8Array {
  if (!(value instanceof Uint8Array)) {
    throw new Error(`camera-state contract mismatch: ${label} is not a Uint8Array`);
  }
  return value;
}

function packedLength(value: unknown, label: string): number {
  if (!Number.isSafeInteger(value) || (value as number) < 0) {
    throw new Error(`camera-state contract mismatch: ${label} is not a valid length`);
  }
  return value as number;
}

function float32LittleEndian(bytes: Uint8Array, label: string): Float32Array {
  if (bytes.byteLength % 4 !== 0) {
    throw new Error(`camera-state contract mismatch: ${label} byte length is not divisible by 4`);
  }
  if (NATIVE_LITTLE_ENDIAN) {
    const aligned = bytes.byteOffset % 4 === 0 ? bytes : bytes.slice();
    return new Float32Array(
      aligned.buffer,
      aligned.byteOffset,
      aligned.byteLength / Float32Array.BYTES_PER_ELEMENT,
    );
  }
  const source = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const values = new Float32Array(bytes.byteLength / 4);
  for (let index = 0; index < values.length; index += 1) {
    values[index] = source.getFloat32(index * 4, true);
  }
  return values;
}

function uint32LittleEndian(bytes: Uint8Array, label: string): Uint32Array {
  if (bytes.byteLength % 4 !== 0) {
    throw new Error(`camera-state contract mismatch: ${label} byte length is not divisible by 4`);
  }
  if (NATIVE_LITTLE_ENDIAN) {
    const aligned = bytes.byteOffset % 4 === 0 ? bytes : bytes.slice();
    return new Uint32Array(
      aligned.buffer,
      aligned.byteOffset,
      aligned.byteLength / Uint32Array.BYTES_PER_ELEMENT,
    );
  }
  const source = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const values = new Uint32Array(bytes.byteLength / 4);
  for (let index = 0; index < values.length; index += 1) {
    values[index] = source.getUint32(index * 4, true);
  }
  return values;
}

function normalizeDensePointBuffer(value: unknown): DensePointBuffer {
  const raw = objectRecord(value, "dense-point buffer") as RawDensePointBuffer;
  const length = packedLength(raw.length, "dense-point count");
  const values = float32LittleEndian(
    byteBuffer(raw.values_f32_le, "dense-point float buffer"),
    "dense-point float buffer",
  );
  const rgb = byteBuffer(raw.rgb, "dense-point RGB buffer");
  if (values.length !== length * 4 || rgb.length !== length * 3) {
    throw new Error("camera-state contract mismatch: dense-point buffer lengths are inconsistent");
  }
  return { values, rgb, length };
}

function normalizeDenseGridSiteBuffer(value: unknown): DenseGridSiteBuffer {
  const raw = objectRecord(value, "dense-grid-site buffer") as RawDenseGridSiteBuffer;
  const length = packedLength(raw.length, "dense-grid-site count");
  const xy = uint32LittleEndian(
    byteBuffer(raw.xy_u32_le, "dense-grid-site coordinate buffer"),
    "dense-grid-site coordinate buffer",
  );
  if (xy.length !== length * 2) {
    throw new Error("camera-state contract mismatch: dense-grid-site buffer lengths are inconsistent");
  }
  return { xy, length };
}

function normalizeDensePointAttributeBuffer(value: unknown): DensePointAttributeBuffer {
  const raw = objectRecord(value, "dense-point attribute buffer") as RawDensePointAttributeBuffer;
  const length = packedLength(raw.length, "dense-point attribute count");
  const values = float32LittleEndian(
    byteBuffer(raw.values_f32_le, "dense-point attribute buffer"),
    "dense-point attribute buffer",
  );
  if (values.length !== length * 2) {
    throw new Error("camera-state contract mismatch: dense-point attribute buffer lengths are inconsistent");
  }
  return { values, length };
}

function normalizeMeshTriangleBuffer(value: unknown): MeshTriangleBuffer {
  const raw = objectRecord(value, "mesh-triangle buffer") as RawMeshTriangleBuffer;
  const length = packedLength(raw.length, "mesh-triangle count");
  const indices = uint32LittleEndian(
    byteBuffer(raw.indices_u32_le, "mesh-triangle index buffer"),
    "mesh-triangle index buffer",
  );
  const confidence = float32LittleEndian(
    byteBuffer(raw.confidence_f32_le, "mesh-triangle confidence buffer"),
    "mesh-triangle confidence buffer",
  );
  const sources =
    raw.sources_u32_le === undefined
      ? new Uint32Array(0)
      : uint32LittleEndian(
          byteBuffer(raw.sources_u32_le, "mesh-triangle source buffer"),
          "mesh-triangle source buffer",
        );
  const derived =
    raw.derived_u32_le === undefined
      ? new Uint32Array(0)
      : uint32LittleEndian(
          byteBuffer(raw.derived_u32_le, "mesh derived-vertex buffer"),
          "mesh derived-vertex buffer",
        );
  const derivedBarycentric =
    raw.derived_barycentric_f64_le === undefined
      ? new Uint8Array(0)
      : byteBuffer(raw.derived_barycentric_f64_le, "mesh derived-barycentric buffer");
  if (
    indices.length !== length * 3 ||
    confidence.length !== length ||
    sources.length % 4 !== 0 ||
    derived.length % 5 !== 0 ||
    derivedBarycentric.byteLength !== (derived.length / 5) * 3 * 8
  ) {
    throw new Error("camera-state contract mismatch: mesh-triangle buffer lengths are inconsistent");
  }
  return {
    indices,
    confidence,
    sources,
    derived,
    derived_barycentric_bytes: derivedBarycentric,
    length,
  };
}

export function normalizeWasmReconstruction(value: unknown): ReconstructionResult {
  const normalized = objectRecord(value, "reconstruction") as RawReconstructionResult;
  return {
    ...normalized,
    dense_points: normalizeDensePointBuffer(normalized.dense_points),
    dense_grid_sites: normalizeDenseGridSiteBuffer(normalized.dense_grid_sites),
    dense_point_attributes: normalizeDensePointAttributeBuffer(normalized.dense_point_attributes),
    mesh_triangles: normalizeMeshTriangleBuffer(normalized.mesh_triangles),
  };
}

function frameIndexSet(cameras: CameraPose[]): Set<number> {
  return new Set(cameras.map((camera) => camera.frame_index));
}

function sameFrameSet(left: Set<number>, right: Set<number>): boolean {
  return left.size === right.size && [...left].every((frameIndex) => right.has(frameIndex));
}

/**
 * Every adjacent pair is a seed candidate with a rejection gate or acceptance, and the
 * bootstrap names a decisive gate exactly when no seed pair or no further camera was accepted.
 */
/** Whether the seed pair spans its whole segment, the only one its solve may register. */
function seedCoversSegment(result: ReconstructionResult, pairCount: number): boolean {
  const pair = result.calibrated_pair;
  if (!pair) return false;
  const segment = result.multi_view.keyframe_selection.segments.find(
    (candidate) => candidate.first_frame <= pair.from_frame && pair.to_frame <= candidate.last_frame,
  );
  return segment ? segment.last_frame - segment.first_frame <= 1 : pairCount <= 1;
}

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

export async function reconstructFrames(frames: SampledFrame[], registeredGeometry?: unknown): Promise<ReconstructionResult> {
  const wasm = await loadReconstructionWasm();
  const request = {
    frames: frames.map(({ width, height, rgba }) => ({ width, height, rgba })),
    options: {
      max_features: 320,
      min_feature_distance: 7,
      descriptor_radius: 3,
      match_radius: 42,
      max_descriptor_distance: 36,
      ratio_threshold: 0.82,
      max_dense_working_set_bytes: 256 * 1024 * 1024,
    },
  };
  const raw = registeredGeometry === undefined
    ? wasm.reconstruct_sequence(request)
    : wasm.reconstruct_sequence_with_registered_geometry(request, registeredGeometry);
  const result = normalizeWasmReconstruction(raw);
  assertReconstructionContract(result, frames.length);
  return result;
}
