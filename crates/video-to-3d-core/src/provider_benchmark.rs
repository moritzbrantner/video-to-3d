//! Compare built-in, learned and hybrid reconstruction runs on identical fixtures (#81).
//!
//! Every run crosses the same Rust cross-view verifier, so the comparison here only
//! reads the reports that verifier produced. Quality and cost are judged separately:
//! a run can only "improve" or "regress" on quality, and wall-clock time or memory
//! can at most turn an otherwise equivalent result into "costs more".
//!
//! Hybrid runs must keep the geometric camera registration. A hybrid surface that
//! fell back to the model's own cameras is reported as a violation, never as a
//! learned improvement.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Mode {
    /// Geometric multi-view depth on the registered cameras (COLMAP PatchMatch).
    BuiltIn,
    /// Learned depth and cameras without a geometric registration.
    Learned,
    /// Learned depth placed on the geometric registration and landmark scale.
    Hybrid,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkRuns {
    pub version: u32,
    pub runs: Vec<Run>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Run {
    pub fixture: String,
    /// Content hash of the keyframe manifest every mode of this fixture consumed.
    pub keyframes: String,
    pub frames: usize,
    pub mode: Mode,
    pub provider: String,
    /// The `colmap-surface` or `learned-surface` report.
    pub surface: SurfaceSummary,
    /// The held-out `score_surface.py` report, when independent depth exists.
    #[serde(default)]
    pub held_out: Option<HeldOut>,
    pub cost: Cost,
}

/// The subset of the Rust surface report the comparison reads.
#[derive(Debug, Deserialize)]
pub struct SurfaceSummary {
    #[serde(default)]
    pub preview: Option<PreviewSummary>,
    pub registered_views: usize,
    pub triangles: usize,
    pub textured_triangles: usize,
    pub diagnostics: DiagnosticsSummary,
}

#[derive(Debug, Deserialize)]
pub struct PreviewSummary {
    pub anchored: bool,
}

#[derive(Debug, Deserialize)]
pub struct DiagnosticsSummary {
    pub verification: VerificationSummary,
    pub topology: TopologySummary,
}

#[derive(Debug, Deserialize)]
pub struct VerificationSummary {
    pub reference_samples: usize,
    pub accepted: usize,
}

#[derive(Debug, Deserialize)]
pub struct TopologySummary {
    pub islands: usize,
    pub largest_island_triangles: usize,
    pub boundary_edges: usize,
}

#[derive(Debug, Deserialize)]
pub struct HeldOut {
    pub camera_center_rmse_m: Option<f64>,
    pub between_sampled: HeldOutGroup,
}

#[derive(Debug, Deserialize)]
pub struct HeldOutGroup {
    pub coverage: Option<f64>,
    pub median_absolute_error_m: Option<f64>,
    pub fraction_of_valid_depth_within_10cm: Option<f64>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Cost {
    /// Wall-clock seconds for the whole mode, including model loading or stereo.
    pub wall_seconds: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inference_seconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_device_mib: Option<f64>,
}

/// One tolerance set applied to every provider and fixture.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Tolerances {
    /// Absolute change in a [0, 1] fraction treated as noise.
    pub fraction: f64,
    /// Relative change in a count or an error treated as noise.
    pub relative: f64,
    /// Relative increase in time or memory that makes a run cost more.
    pub cost: f64,
}

impl Default for Tolerances {
    fn default() -> Self {
        Self {
            fraction: 0.02,
            relative: 0.10,
            cost: 0.10,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Improves,
    Regresses,
    /// Better on some quality metrics and worse on others.
    Mixed,
    /// Quality within tolerance, but slower or larger.
    CostsMore,
    Equivalent,
}

/// What the quality verdict was based on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Basis {
    /// Independent depth at held-out viewpoints.
    HeldOut,
    /// Rust-accepted surface size and connectivity only; no accuracy claim.
    AcceptedSurface,
}

#[derive(Debug, Serialize)]
pub struct Quality {
    pub registered_views: usize,
    pub registered_camera_fraction: f64,
    pub accepted_check_fraction: f64,
    pub textured_triangles: usize,
    pub islands: usize,
    pub largest_island_share: f64,
    pub boundary_edges_per_triangle: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub held_out_coverage: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub held_out_within_10cm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub held_out_median_error_m: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub camera_center_rmse_m: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct MetricChange {
    pub metric: &'static str,
    pub baseline: f64,
    pub candidate: f64,
    /// +1 better, -1 worse, 0 within tolerance.
    pub direction: i8,
}

#[derive(Debug, Serialize)]
pub struct CostChange {
    pub wall_seconds_ratio: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_device_ratio: Option<f64>,
    pub costs_more: bool,
}

#[derive(Debug, Serialize)]
pub struct ModeResult {
    pub mode: Mode,
    pub provider: String,
    pub quality: Quality,
    pub cost: Cost,
    /// Absent for the built-in baseline.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub comparison: Option<Comparison>,
}

#[derive(Debug, Serialize)]
pub struct Comparison {
    pub basis: Basis,
    pub quality: Vec<MetricChange>,
    pub cost: CostChange,
    pub verdict: Verdict,
}

#[derive(Debug, Serialize)]
pub struct FixtureResult {
    pub fixture: String,
    pub keyframes: String,
    pub frames: usize,
    pub modes: Vec<ModeResult>,
}

#[derive(Debug, Serialize)]
pub struct Violation {
    pub fixture: String,
    pub provider: String,
    pub reason: &'static str,
}

#[derive(Debug, Serialize)]
pub struct BenchmarkReport {
    pub tolerances: Tolerances,
    pub fixtures: Vec<FixtureResult>,
    /// Hybrid runs that did not keep the geometric registration.
    pub violations: Vec<Violation>,
}

fn ratio(part: usize, whole: usize) -> f64 {
    if whole == 0 {
        0.
    } else {
        part as f64 / whole as f64
    }
}

fn fraction(value: Option<f64>, name: &str) -> Result<Option<f64>, String> {
    match value {
        Some(v) if !(0.0..=1.0).contains(&v) => Err(format!("{name} is outside [0, 1]")),
        _ => Ok(value),
    }
}

fn quality(run: &Run) -> Result<Quality, String> {
    let s = &run.surface;
    let v = &s.diagnostics.verification;
    let t = &s.diagnostics.topology;
    if v.accepted > v.reference_samples
        || t.largest_island_triangles > s.triangles
        || s.textured_triangles > s.triangles
        || s.registered_views > run.frames
    {
        return Err(format!(
            "{} {:?}: inconsistent surface report counts",
            run.fixture, run.mode
        ));
    }
    let held = run.held_out.as_ref();
    let group = held.map(|h| &h.between_sampled);
    let median = group.and_then(|g| g.median_absolute_error_m);
    if median.is_some_and(|m| !m.is_finite() || m < 0.) {
        return Err(format!(
            "{} {:?}: invalid held-out error",
            run.fixture, run.mode
        ));
    }
    Ok(Quality {
        registered_views: s.registered_views,
        registered_camera_fraction: ratio(s.registered_views, run.frames),
        accepted_check_fraction: ratio(v.accepted, v.reference_samples),
        textured_triangles: s.textured_triangles,
        islands: t.islands,
        largest_island_share: ratio(t.largest_island_triangles, s.triangles),
        boundary_edges_per_triangle: ratio(t.boundary_edges, s.triangles),
        held_out_coverage: fraction(group.and_then(|g| g.coverage), "held-out coverage")?,
        held_out_within_10cm: fraction(
            group.and_then(|g| g.fraction_of_valid_depth_within_10cm),
            "held-out within 10 cm",
        )?,
        held_out_median_error_m: median,
        camera_center_rmse_m: held.and_then(|h| h.camera_center_rmse_m),
    })
}

enum Kind {
    Fraction,
    Count,
    Error,
}

fn change(
    metric: &'static str,
    kind: Kind,
    base: f64,
    cand: f64,
    tol: &Tolerances,
) -> MetricChange {
    let delta = cand - base;
    let direction = match kind {
        Kind::Fraction if delta.abs() <= tol.fraction => 0,
        Kind::Fraction => delta.signum() as i8,
        Kind::Count | Kind::Error if delta.abs() <= tol.relative * base.abs().max(1e-9) => 0,
        Kind::Count => delta.signum() as i8,
        Kind::Error => -delta.signum() as i8,
    };
    MetricChange {
        metric,
        baseline: base,
        candidate: cand,
        direction,
    }
}

fn compare(base: &ModeResult, cand: &Quality, cost: &Cost, tol: &Tolerances) -> Comparison {
    let b = &base.quality;
    let held_out = (
        b.held_out_within_10cm,
        cand.held_out_within_10cm,
        b.held_out_median_error_m,
        cand.held_out_median_error_m,
    );
    let (basis, quality) = match held_out {
        (Some(bw), Some(cw), Some(bm), Some(cm)) => {
            let mut changes = vec![
                change("held_out_within_10cm", Kind::Fraction, bw, cw, tol),
                change("held_out_median_error_m", Kind::Error, bm, cm, tol),
            ];
            if let (Some(bc), Some(cc)) = (b.held_out_coverage, cand.held_out_coverage) {
                changes.push(change("held_out_coverage", Kind::Fraction, bc, cc, tol));
            }
            (Basis::HeldOut, changes)
        }
        _ => (
            Basis::AcceptedSurface,
            vec![
                change(
                    "textured_triangles",
                    Kind::Count,
                    b.textured_triangles as f64,
                    cand.textured_triangles as f64,
                    tol,
                ),
                change(
                    "largest_island_share",
                    Kind::Fraction,
                    b.largest_island_share,
                    cand.largest_island_share,
                    tol,
                ),
            ],
        ),
    };
    let wall_seconds_ratio = cost.wall_seconds / base.cost.wall_seconds;
    let peak_device_ratio = base
        .cost
        .peak_device_mib
        .zip(cost.peak_device_mib)
        .map(|(b, c)| c / b);
    let costs_more =
        wall_seconds_ratio > 1. + tol.cost || peak_device_ratio.is_some_and(|r| r > 1. + tol.cost);
    let better = quality.iter().any(|c| c.direction > 0);
    let worse = quality.iter().any(|c| c.direction < 0);
    let verdict = match (better, worse) {
        (true, true) => Verdict::Mixed,
        (true, false) => Verdict::Improves,
        (false, true) => Verdict::Regresses,
        (false, false) if costs_more => Verdict::CostsMore,
        (false, false) => Verdict::Equivalent,
    };
    Comparison {
        basis,
        quality,
        cost: CostChange {
            wall_seconds_ratio,
            peak_device_ratio,
            costs_more,
        },
        verdict,
    }
}

/// Validate that each fixture was run on identical inputs with one built-in baseline,
/// then compare every learned and hybrid run against that baseline.
pub fn evaluate(runs: BenchmarkRuns, tol: Tolerances) -> Result<BenchmarkReport, String> {
    if runs.version != 1 {
        return Err("unsupported provider benchmark version".into());
    }
    let mut fixtures: BTreeMap<String, Vec<Run>> = BTreeMap::new();
    for run in runs.runs {
        let finite = |v: Option<f64>| v.is_none_or(|v| v.is_finite() && v > 0.);
        if run.frames == 0
            || !finite(Some(run.cost.wall_seconds))
            || !finite(run.cost.inference_seconds)
            || !finite(run.cost.peak_device_mib)
        {
            return Err(format!("{}: invalid frame count or cost", run.fixture));
        }
        fixtures.entry(run.fixture.clone()).or_default().push(run);
    }
    if fixtures.is_empty() {
        return Err("no benchmark runs".into());
    }
    let mut report = BenchmarkReport {
        tolerances: tol,
        fixtures: Vec::new(),
        violations: Vec::new(),
    };
    for (fixture, mut runs) in fixtures {
        let first = &runs[0];
        let (keyframes, frames) = (first.keyframes.clone(), first.frames);
        if runs
            .iter()
            .any(|r| r.keyframes != keyframes || r.frames != frames)
        {
            return Err(format!("{fixture}: modes did not use identical keyframes"));
        }
        runs.sort_by_key(|r| r.mode);
        if runs.iter().filter(|r| r.mode == Mode::BuiltIn).count() != 1 {
            return Err(format!(
                "{fixture}: needs exactly one built-in baseline run"
            ));
        }
        let mut modes: Vec<ModeResult> = Vec::new();
        for run in runs {
            let anchored = run.surface.preview.as_ref().map(|p| p.anchored);
            let expected = match run.mode {
                Mode::BuiltIn => None,
                Mode::Learned => Some(false),
                Mode::Hybrid => Some(true),
            };
            let lost_registration = run.mode == Mode::Hybrid && anchored == Some(false);
            if anchored != expected && !lost_registration {
                return Err(format!(
                    "{fixture}: {:?} run does not match its surface report",
                    run.mode
                ));
            }
            let quality = quality(&run)?;
            // A hybrid surface on the model's own cameras is never credited as an improvement.
            let comparison = (run.mode != Mode::BuiltIn && !lost_registration)
                .then(|| compare(&modes[0], &quality, &run.cost, &tol));
            if lost_registration {
                report.violations.push(Violation {
                    fixture: fixture.clone(),
                    provider: run.provider.clone(),
                    reason: "hybrid surface kept the model's own cameras instead of the geometric registration",
                });
            }
            modes.push(ModeResult {
                mode: run.mode,
                provider: run.provider,
                quality,
                cost: run.cost,
                comparison,
            });
        }
        report.fixtures.push(FixtureResult {
            fixture,
            keyframes,
            frames,
            modes,
        });
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run(
        mode: &str,
        anchored: Option<bool>,
        textured: usize,
        held: Option<(f64, f64)>,
        wall: f64,
    ) -> serde_json::Value {
        let mut surface = json!({
            "registered_views": 36, "reference_views": 36, "verified_points": 10,
            "triangles": textured, "textured_triangles": textured,
            "object_surfaces": 0, "object_triangles": 0,
            "diagnostics": {
                "model_confidence": false,
                "verification": {"reference_samples": 1000, "accepted": 500},
                "meshing": {}, "fusion": {},
                "topology": {"islands": 10, "small_islands": 2, "small_island_triangles": 4,
                    "largest_island_triangles": textured / 2, "boundary_edges": 100},
                "dominant_rejection": null
            }
        });
        if let Some(anchored) = anchored {
            surface["preview"] =
                json!({"anchored": anchored, "camera": {}, "focal_pixels": 300., "depth": 1.});
        }
        json!({
            "fixture": "tum-office", "keyframes": "sha256:aa", "frames": 108,
            "mode": mode, "provider": mode, "surface": surface,
            "held_out": held.map(|(within, median)| json!({
                "camera_center_rmse_m": 0.01,
                "between_sampled": {"coverage": 0.8, "median_absolute_error_m": median,
                    "fraction_of_valid_depth_within_10cm": within}
            })),
            "cost": {"wall_seconds": wall}
        })
    }

    fn evaluate_runs(runs: Vec<serde_json::Value>) -> Result<BenchmarkReport, String> {
        let runs = serde_json::from_value(json!({"version": 1, "runs": runs})).unwrap();
        evaluate(runs, Tolerances::default())
    }

    fn verdict(report: &BenchmarkReport, mode: Mode) -> Verdict {
        report.fixtures[0]
            .modes
            .iter()
            .find(|m| m.mode == mode)
            .and_then(|m| m.comparison.as_ref())
            .unwrap()
            .verdict
    }

    #[test]
    fn held_out_accuracy_decides_quality_and_cost_stays_separate() {
        let report = evaluate_runs(vec![
            run("hybrid", Some(true), 100_000, Some((0.66, 0.041)), 30.),
            run("built-in", None, 100_000, Some((0.55, 0.027)), 400.),
            run("learned", Some(false), 150_000, Some((0.49, 0.077)), 35.),
        ])
        .unwrap();
        assert!(report.violations.is_empty());
        assert_eq!(report.fixtures[0].modes[0].mode, Mode::BuiltIn);
        // More within 10 cm but a larger median error on hits.
        assert_eq!(verdict(&report, Mode::Hybrid), Verdict::Mixed);
        assert_eq!(verdict(&report, Mode::Learned), Verdict::Regresses);
        let hybrid = report.fixtures[0].modes[2].comparison.as_ref().unwrap();
        assert_eq!(hybrid.basis, Basis::HeldOut);
        assert!(!hybrid.cost.costs_more);
    }

    #[test]
    fn equal_quality_at_higher_cost_is_reported_as_costs_more() {
        let report = evaluate_runs(vec![
            run("built-in", None, 100_000, Some((0.55, 0.027)), 10.),
            run("hybrid", Some(true), 100_000, Some((0.56, 0.028)), 30.),
            run("learned", Some(false), 104_000, None, 10.5),
        ])
        .unwrap();
        assert_eq!(verdict(&report, Mode::Hybrid), Verdict::CostsMore);
        // Without held-out depth on both sides, only the accepted surface is compared.
        let learned = report.fixtures[0].modes[1].comparison.as_ref().unwrap();
        assert_eq!(learned.basis, Basis::AcceptedSurface);
        assert_eq!(learned.verdict, Verdict::Equivalent);
    }

    #[test]
    fn larger_accepted_surface_improves_without_accuracy_claim() {
        let report = evaluate_runs(vec![
            run("built-in", None, 100_000, None, 10.),
            run("hybrid", Some(true), 150_000, None, 5.),
        ])
        .unwrap();
        assert_eq!(verdict(&report, Mode::Hybrid), Verdict::Improves);
    }

    #[test]
    fn hybrid_that_lost_the_registration_is_a_violation() {
        let report = evaluate_runs(vec![
            run("built-in", None, 100_000, None, 10.),
            run("hybrid", Some(false), 150_000, None, 5.),
        ])
        .unwrap();
        assert_eq!(report.violations.len(), 1);
        // The larger surface is not credited as a hybrid improvement.
        assert!(report.fixtures[0].modes[1].comparison.is_none());
    }

    #[test]
    fn rejects_mismatched_fixtures_and_missing_baselines() {
        let mut other = run("hybrid", Some(true), 1, None, 1.);
        other["keyframes"] = json!("sha256:bb");
        assert!(
            evaluate_runs(vec![run("built-in", None, 1, None, 1.), other])
                .unwrap_err()
                .contains("identical keyframes")
        );
        assert!(evaluate_runs(vec![run("hybrid", Some(true), 1, None, 1.)])
            .unwrap_err()
            .contains("baseline"));
        assert!(evaluate_runs(vec![
            run("built-in", None, 1, None, 1.),
            run("learned", Some(true), 1, None, 1.),
        ])
        .is_err());
        assert!(evaluate_runs(vec![run("built-in", None, 1, None, 0.)]).is_err());
    }
}
