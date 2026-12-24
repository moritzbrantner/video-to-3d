//! Comparisons of reconstruction providers from recorded runs.

use crate::outcome::{Exit, Outcome};
use serde_json::{json, Value};
use std::path::Path;

/// Compare built-in, learned and hybrid runs of the same fixtures (#81). A hybrid
/// run that dropped the geometric registration fails the command.
pub(crate) fn provider_benchmark(path: &Path) -> Outcome {
    use video_to_3d_core::provider_benchmark::{evaluate, Tolerances};
    let document = std::fs::read_to_string(path).map_err(|e| (e.to_string(), Exit::Usage))?;
    let runs =
        serde_json::from_str(&document).map_err(|e| (e.to_string(), Exit::InvalidProject))?;
    let report = evaluate(runs, Tolerances::default()).map_err(|e| (e, Exit::InvalidProject))?;
    for fixture in &report.fixtures {
        for mode in &fixture.modes {
            let verdict = mode.comparison.as_ref().map_or("baseline".into(), |c| {
                format!(
                    "{:?} on {:?}, {:.2}x wall time",
                    c.verdict, c.basis, c.cost.wall_seconds_ratio
                )
            });
            eprintln!(
                "{} {:?} {}: {verdict}",
                fixture.fixture, mode.mode, mode.provider
            );
        }
    }
    for violation in &report.violations {
        eprintln!(
            "{} {}: {}",
            violation.fixture, violation.provider, violation.reason
        );
    }
    let exit = if report.violations.is_empty() {
        Exit::Success
    } else {
        Exit::AcceptanceFailure
    };
    let report = serde_json::to_value(report).map_err(|e| (e.to_string(), Exit::Internal))?;
    Ok((
        json!({ "command": "provider-benchmark", "report": report }),
        exit,
    ))
}

/// Pick the preferred native provider from a Rust/COLMAP parity record measured on
/// the corpus's first-release videos (#204). Rust wins only at parity on all of them.
pub(crate) fn native_provider(record: &Path, corpus: &Path) -> Outcome {
    use video_to_3d_core::native_provider::{prefer, ParityLimits};
    let read = |path: &Path| {
        std::fs::read_to_string(path).map_err(|e| (format!("{}: {e}", path.display()), Exit::Usage))
    };
    let record =
        serde_json::from_str(&read(record)?).map_err(|e| (e.to_string(), Exit::InvalidProject))?;
    let corpus: Value =
        serde_json::from_str(&read(corpus)?).map_err(|e| (e.to_string(), Exit::InvalidProject))?;
    let required: Vec<String> = corpus["subsets"]["first-release"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|id| id.as_str().map(String::from))
        .collect();
    let preference = prefer(&record, &required, ParityLimits::default())
        .map_err(|e| (e, Exit::InvalidProject))?;
    eprintln!("{:?}: {}", preference.provider, preference.reason);
    let preference =
        serde_json::to_value(preference).map_err(|e| (e.to_string(), Exit::Internal))?;
    Ok((
        json!({ "command": "native-provider", "preference": preference }),
        Exit::Success,
    ))
}
