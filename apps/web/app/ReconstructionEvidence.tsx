import {
  describeBootstrap, describeClipSegments, describeCollider, describeConfidenceFactors, describeGeometryConfidence,
  describeNavigation, describeSeedRejections, describeSegmentSolves,
} from "../src/reconstruction/describe";
import type { ReconstructionResult } from "../src/reconstruction/result";

/** The technical record of a reconstruction: counts, decisions and warnings. */
export function ReconstructionEvidence({ reconstruction }: { reconstruction: ReconstructionResult }) {
  const hasRegisteredGeometry = reconstruction.camera_state.calibrated_seed_cameras.length === 2;
  return (
    <details className="section-block diagnostics">
      <summary>Technical reconstruction evidence</summary>
      <div className="diagnostics-body">
        <div className="table-wrap">
          <table>
            <tbody>
              <tr>
                <th>Selected keyframes</th>
                <td>
                  {reconstruction.multi_view.keyframes.length > 0
                    ? reconstruction.multi_view.keyframes
                        .map((frameIndex) => frameIndex + 1)
                        .join(", ")
                    : "None"}
                </td>
              </tr>
              <tr>
                <th>Clip segments</th>
                <td>{describeClipSegments(reconstruction.multi_view.keyframe_selection)}</td>
              </tr>
              {reconstruction.multi_view.segment_solves?.length ? (
                <tr>
                  <th>Segment solves</th>
                  <td>
                    {describeSegmentSolves(reconstruction.multi_view.segment_solves).map((line) => (
                      <div key={line}>{line}</div>
                    ))}
                  </td>
                </tr>
              ) : null}
              <tr>
                <th>Approximate motion samples</th>
                <td>{reconstruction.camera_state.approximate_motion_samples.length}</td>
              </tr>
              <tr>
                <th>Calibrated seed cameras</th>
                <td>{reconstruction.camera_state.calibrated_seed_cameras.length}</td>
              </tr>
              <tr>
                <th>Additional registered cameras</th>
                <td>{reconstruction.camera_state.registered_cameras.length}</td>
              </tr>
              <tr>
                <th>Dense-eligible cameras</th>
                <td>{reconstruction.camera_state.dense_eligible_cameras.length}</td>
              </tr>
              <tr>
                <th>Camera-track display</th>
                <td>
                  {hasRegisteredGeometry
                    ? "Accepted seed and registered camera geometry"
                    : `${reconstruction.camera_state.approximate_motion_samples.length} approximate motion samples (not registered)`}
                </td>
              </tr>
              <tr>
                <th>Feature tracks</th>
                <td>{reconstruction.multi_view.track_count}</td>
              </tr>
              <tr>
                <th>{hasRegisteredGeometry ? "Sparse landmarks" : "Approximate preview points"}</th>
                <td>{reconstruction.points.length}</td>
              </tr>
              <tr>
                <th>Coarse dense points</th>
                <td>{reconstruction.dense_points.length}</td>
              </tr>
              <tr>
                <th>Mesh triangles</th>
                <td>{reconstruction.mesh_triangles.length}</td>
              </tr>
              <tr>
                <th>Geometry confidence</th>
                <td>{describeGeometryConfidence(reconstruction)}</td>
              </tr>
              <tr>
                <th>Confidence factors</th>
                <td>{describeConfidenceFactors(reconstruction)}</td>
              </tr>
              <tr>
                <th>Coarse collider</th>
                <td>{describeCollider(reconstruction.collision)}</td>
              </tr>
              <tr>
                <th>Walkable surfaces</th>
                <td>{describeNavigation(reconstruction.navigation)}</td>
              </tr>
              <tr>
                <th>Seed pair</th>
                <td>
                  {reconstruction.calibrated_pair
                    ? `Frame ${reconstruction.calibrated_pair.from_frame + 1} → Frame ${reconstruction.calibrated_pair.to_frame + 1}`
                    : "No calibrated seed pair"}
                </td>
              </tr>
              <tr>
                <th>Bootstrap</th>
                <td>{describeBootstrap(reconstruction.bootstrap)}</td>
              </tr>
              <tr>
                <th>Rejected seed candidates</th>
                <td>{describeSeedRejections(reconstruction.bootstrap)}</td>
              </tr>
              <tr>
                <th>Dense camera set</th>
                <td>
                  {reconstruction.dense.attempted && reconstruction.dense.reference_frame !== null
                    ? `Reference frame ${reconstruction.dense.reference_frame + 1}; source frames ${
                        reconstruction.dense.source_frames.length > 0
                          ? reconstruction.dense.source_frames
                              .map((frameIndex) => frameIndex + 1)
                              .join(", ")
                          : "none"
                      } · grid spacing ${reconstruction.dense.grid_stride} px`
                    : reconstruction.dense.skip_reason ?? "Not run"}
                </td>
              </tr>
              <tr>
                <th>Dense working set</th>
                <td>
                  {(reconstruction.dense.working_set_estimate.total_bytes / (1024 * 1024)).toFixed(1)} MiB estimated
                  {` / ${(reconstruction.dense.working_set_budget_bytes / (1024 * 1024)).toFixed(0)} MiB budget`}
                  {reconstruction.dense.reference_view_limit !== null
                    ? ` · limited to ${reconstruction.dense.reference_view_limit} reference view(s); all views need ${(reconstruction.dense.full_working_set_bytes / (1024 * 1024)).toFixed(1)} MiB`
                    : ""}
                </td>
              </tr>
              <tr>
                <th>Bundle adjustment</th>
                <td>
                  {reconstruction.multi_view.bundle_adjustment.accepted
                    ? "Accepted"
                    : reconstruction.multi_view.bundle_adjustment.attempted
                      ? "Rejected; previous geometry retained"
                      : "Not run"}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        {reconstruction.warnings.length > 0 ? (
          <ul className="warnings">
            {reconstruction.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        ) : null}
      </div>
    </details>
  );
}
