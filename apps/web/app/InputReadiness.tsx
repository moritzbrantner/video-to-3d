import type { ReadinessReport } from "../src/readiness";

/** How well the sampled frames suit a geometric reconstruction, or why that was not measured. */
export function InputReadiness({ readiness, error }: { readiness: ReadinessReport | null; error: string }) {
  return (
    <section className="section-block readiness">
      <div className="section-heading">
        <div>
          <h2>Input readiness</h2>
          <p>
            {readiness
              ? `Geometric reconstruction: ${readiness.geometric_verdict}. ` +
                (readiness.sampling.decoded_time_samples < readiness.pairs.length + 1
                  ? `${readiness.pairs.length + 1 - readiness.sampling.decoded_time_samples} sample times are seek positions (no decoded frame time reported). `
                  : "") +
                `Max seek error ${readiness.sampling.max_seek_error_seconds.toFixed(3)} s, ` +
                `median sample interval ${readiness.sampling.median_interval_seconds.toFixed(2)} s. ` +
                "This is measured evidence about the sampled frames, not a confidence score; " +
                "it never blocks reconstruction or generative paths."
              : `Readiness could not be measured: ${error}`}
          </p>
        </div>
      </div>
      {readiness && readiness.issues.length > 0 ? (
        <ul className="warnings">
          {readiness.issues.map((issue, index) => (
            <li key={`${issue.code}-${index}`} data-severity={issue.severity}>
              <strong>{issue.severity === "blocking" ? "Blocking" : "Warning"}:</strong>{" "}
              {issue.message}
              {issue.frames.length > 0
                ? ` (frames ${issue.frames.map((frame) => frame + 1).join(", ")})`
                : ""}
            </li>
          ))}
        </ul>
      ) : null}
    </section>
  );
}
