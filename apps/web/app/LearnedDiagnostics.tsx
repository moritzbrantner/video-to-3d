import { learnedModeLabel, type LearnedBenchmarkSuite, type LearnedReconstructionMode } from "../src/learnedDepth";

/** What each browser AI model did in this run. */
export function LearnedDiagnostics({ mode, benchmark }: { mode: LearnedReconstructionMode; benchmark: LearnedBenchmarkSuite }) {
  return (
    <section className="section-block">
      <div className="section-heading">
        <div>
          <p className="eyebrow">Selected AI evidence</p>
          <h2>AI model diagnostics</h2>
        </div>
        <p>{learnedModeLabel(mode)}</p>
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>Status</th>
              <th>Backend</th>
              <th>Frames</th>
              <th>Diagnostic</th>
            </tr>
          </thead>
          <tbody>
            {benchmark.providers.map((provider) => (
              <tr key={provider.providerId}>
                <td>{provider.label}</td>
                <td>{provider.status}</td>
                <td>{provider.runtimeLabel ?? provider.backend ?? "—"}</td>
                <td>
                  {provider.selectedFrames.length > 0
                    ? provider.selectedFrames.map((frame) => frame + 1).join(", ")
                    : "—"}
                </td>
                <td>{provider.diagnostic}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
