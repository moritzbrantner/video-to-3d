/** One-line texts for the evidence a reconstruction reports. */
import type {
  FrameDecision,
  SegmentBreak,
  KeyframeSelectionStats,
  SegmentSolveStats,
  SeedGate,
  BootstrapEscalation,
  BootstrapDiagnosis,
  BandCounts,
  FactorRange,
  CoarseCollider,
  NavigationReport,
  ReconstructionResult,
} from "./result";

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

/** Seed-candidate rejections per gate, e.g. "translation baseline ×15, triangulation angle ×1". */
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
