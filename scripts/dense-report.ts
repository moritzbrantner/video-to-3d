/** Summarise the Rust `colmap-surface` stage funnel for the studio status line. */
export type DenseSurfaceDiagnostics = {
  verification: {
    reference_samples: number;
    missing_reference_depth: number;
    accepted: number;
  };
  meshing: { exported_triangles: number };
  fusion?: { fused_pairs: number; removed_duplicate_triangles: number; recovered_samples: number };
  topology: { islands: number; small_islands: number; largest_island_triangles: number };
  dominant_rejection: string | null;
};

const count = (value: unknown): value is number => Number.isSafeInteger(value) && (value as number) >= 0;
const percent = (part: number, whole: number) => `${Math.round((100 * part) / whole)}%`;

/** Compare the same pre-merge stage as older Studio builds while preserving the actual export count. */
export function verifiedTriangleCount(report: unknown): number | null {
  const result = report as { triangles?: number; diagnostics?: { fusion?: { input_triangles?: number } } } | null;
  const exported = result?.triangles;
  if (!count(exported) || !exported) return null;
  const input = result?.diagnostics?.fusion?.input_triangles;
  return count(input) && input > 0 ? input : exported;
}

/** How many accepted learned samples the provider itself doubted. Empty when it reports no confidence. */
export function modelConfidenceSummary(diagnostics: unknown): string {
  const d = diagnostics as {
    model_confidence?: boolean;
    verification?: { accepted?: number; accepted_low_model_confidence?: number };
  } | null;
  const accepted = d?.verification?.accepted;
  const low = d?.verification?.accepted_low_model_confidence;
  if (d?.model_confidence !== true || !count(accepted) || !count(low) || accepted === 0) return "";
  return ` The model scored ${percent(low, accepted)} of accepted depth checks below one half confidence.`;
}

export function denseDiagnosticSummary(report: unknown): string | null {
  const diagnostics = (report as { diagnostics?: DenseSurfaceDiagnostics } | null)?.diagnostics;
  const v = diagnostics?.verification;
  const m = diagnostics?.meshing;
  const t = diagnostics?.topology;
  if (!v || !m || !t || ![v.reference_samples, v.missing_reference_depth, m.exported_triangles,
    t.islands, t.small_islands, t.largest_island_triangles].every(count) || v.reference_samples === 0
    || m.exported_triangles === 0) {
    return null;
  }
  const parts = [
    `Surface is ${t.islands.toLocaleString("en-US")} disconnected pieces` +
      ` (largest ${percent(t.largest_island_triangles, m.exported_triangles)} of triangles,` +
      ` ${t.small_islands.toLocaleString("en-US")} tiny).`,
    `Stereo proposed no depth for ${percent(v.missing_reference_depth, v.reference_samples)} of reference samples.`,
  ];
  const fusion = diagnostics.fusion;
  if (fusion && [fusion.recovered_samples, fusion.fused_pairs, fusion.removed_duplicate_triangles].every(count)) {
    parts.push(`Recovered ${fusion.recovered_samples.toLocaleString("en-US")} depth samples.`);
    if (fusion.fused_pairs === 0) {
      parts.push("No matching seams between views.");
    } else {
      parts.push(`Joined ${fusion.fused_pairs.toLocaleString("en-US")} vertex pairs and removed ` +
        `${fusion.removed_duplicate_triangles.toLocaleString("en-US")} duplicate triangles.`);
    }
  }
  if (diagnostics.dominant_rejection) {
    parts.push(`Most rejected samples: ${diagnostics.dominant_rejection.replaceAll("_", " ")}.`);
  }
  return parts.join(" ");
}
