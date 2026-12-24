/** The reconstruction result as Rust serializes it, with its packed buffers as typed arrays. */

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
