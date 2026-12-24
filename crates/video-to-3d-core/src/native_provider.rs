//! Choose the preferred native reconstruction provider (#204, Atlas 2.7.1).
//!
//! Local COLMAP is preferred on native hosts until the owned Rust pipeline shows
//! comparable or better accepted results on every pinned first-release real video.
//! Both providers must have consumed the identical keyframes, and their outputs
//! must already have passed the shared Rust validation, so this module only reads
//! accepted counts and cost. A missing, partial or mismatched record keeps COLMAP.
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeProvider {
    Colmap,
    Rust,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParityRecord {
    pub version: u32,
    pub fixtures: Vec<FixtureParity>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FixtureParity {
    /// A case id from `benchmarks/real-video-corpus.json`.
    pub fixture: String,
    /// Content hash of the keyframe manifest both providers consumed.
    pub keyframes: String,
    pub frames: usize,
    pub colmap: ProviderRun,
    pub rust: ProviderRun,
}

/// Accepted output and cost of one provider on one fixture.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderRun {
    /// Cameras that passed the shared Rust validation.
    pub registered_views: usize,
    /// Observed triangles that passed the shared cross-view checks.
    pub accepted_triangles: usize,
    /// Independently editable observed objects in the exported scene.
    pub editable_objects: usize,
    pub wall_seconds: f64,
    pub peak_memory_mib: f64,
}

/// When Rust counts as comparable to COLMAP.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct ParityLimits {
    /// Relative shortfall in a count still treated as comparable.
    pub count_shortfall: f64,
    /// Largest acceptable Rust/COLMAP wall-clock ratio.
    pub wall_ratio: f64,
    /// Largest acceptable Rust/COLMAP peak-memory ratio.
    pub memory_ratio: f64,
}

impl Default for ParityLimits {
    fn default() -> Self {
        Self {
            count_shortfall: 0.10,
            wall_ratio: 2.0,
            memory_ratio: 1.5,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct FixtureVerdict {
    pub fixture: String,
    pub parity: bool,
    /// Metrics on which Rust fell short; empty at parity.
    pub shortfalls: Vec<&'static str>,
}

#[derive(Debug, Serialize)]
pub struct Preference {
    pub provider: NativeProvider,
    pub reason: String,
    pub limits: ParityLimits,
    pub fixtures: Vec<FixtureVerdict>,
}

fn comparable(rust: usize, colmap: usize, limits: &ParityLimits) -> bool {
    rust as f64 >= colmap as f64 * (1. - limits.count_shortfall)
}

fn verdict(fixture: &FixtureParity, limits: &ParityLimits) -> FixtureVerdict {
    let (c, r) = (&fixture.colmap, &fixture.rust);
    let checks = [
        (
            "registered_views",
            comparable(r.registered_views, c.registered_views, limits),
        ),
        (
            "accepted_triangles",
            comparable(r.accepted_triangles, c.accepted_triangles, limits),
        ),
        // Objects are few and whole: Rust must keep every one COLMAP produced.
        ("editable_objects", r.editable_objects >= c.editable_objects),
        (
            "wall_seconds",
            r.wall_seconds <= c.wall_seconds * limits.wall_ratio,
        ),
        (
            "peak_memory_mib",
            r.peak_memory_mib <= c.peak_memory_mib * limits.memory_ratio,
        ),
    ];
    let shortfalls: Vec<_> = checks
        .into_iter()
        .filter(|(_, ok)| !ok)
        .map(|(metric, _)| metric)
        .collect();
    FixtureVerdict {
        fixture: fixture.fixture.clone(),
        parity: shortfalls.is_empty(),
        shortfalls,
    }
}

fn validate(record: &ParityRecord) -> Result<(), String> {
    if record.version != 1 {
        return Err("unsupported native provider parity version".into());
    }
    let mut seen = BTreeSet::new();
    for f in &record.fixtures {
        if !seen.insert(f.fixture.as_str()) {
            return Err(format!("{}: recorded more than once", f.fixture));
        }
        if f.frames == 0 || !f.keyframes.starts_with("sha256:") {
            return Err(format!("{}: missing keyframe receipt", f.fixture));
        }
        for (name, run) in [("colmap", &f.colmap), ("rust", &f.rust)] {
            let positive = |v: f64| v.is_finite() && v > 0.;
            if run.registered_views > f.frames
                || !positive(run.wall_seconds)
                || !positive(run.peak_memory_mib)
            {
                return Err(format!("{}: invalid {name} run", f.fixture));
            }
        }
    }
    Ok(())
}

/// Prefer Rust only when every required fixture shows parity; otherwise COLMAP.
pub fn prefer(
    record: &ParityRecord,
    required: &[String],
    limits: ParityLimits,
) -> Result<Preference, String> {
    validate(record)?;
    if required.is_empty() {
        return Err("no required parity fixtures".into());
    }
    let mut fixtures = Vec::new();
    let mut missing = Vec::new();
    for id in required {
        match record.fixtures.iter().find(|f| &f.fixture == id) {
            Some(f) => fixtures.push(verdict(f, &limits)),
            None => missing.push(id.as_str()),
        }
    }
    let short: Vec<_> = fixtures
        .iter()
        .filter(|v| !v.parity)
        .map(|v| format!("{} ({})", v.fixture, v.shortfalls.join(", ")))
        .collect();
    let (provider, reason) = if !missing.is_empty() {
        (
            NativeProvider::Colmap,
            format!("Rust parity is not yet measured on {}.", missing.join(", ")),
        )
    } else if !short.is_empty() {
        (
            NativeProvider::Colmap,
            format!("Rust falls short of COLMAP on {}.", short.join("; ")),
        )
    } else {
        (
            NativeProvider::Rust,
            format!(
                "Rust matched COLMAP on all {} pinned real videos.",
                required.len()
            ),
        )
    };
    Ok(Preference {
        provider,
        reason,
        limits,
        fixtures,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run(views: usize, triangles: usize, objects: usize, wall: f64) -> serde_json::Value {
        json!({"registered_views": views, "accepted_triangles": triangles,
            "editable_objects": objects, "wall_seconds": wall, "peak_memory_mib": 2000.})
    }

    fn fixture(id: &str, rust: serde_json::Value) -> serde_json::Value {
        json!({"fixture": id, "keyframes": "sha256:aa", "frames": 18,
            "colmap": run(16, 10_000, 3, 60.), "rust": rust})
    }

    fn required() -> Vec<String> {
        ["tum", "h1", "h3"].map(String::from).to_vec()
    }

    fn decide(fixtures: Vec<serde_json::Value>) -> Result<Preference, String> {
        let record = serde_json::from_value(json!({"version": 1, "fixtures": fixtures})).unwrap();
        prefer(&record, &required(), ParityLimits::default())
    }

    #[test]
    fn rust_is_preferred_only_at_parity_on_every_pinned_video() {
        let comparable = run(15, 9_500, 3, 100.);
        let all = ["tum", "h1", "h3"].map(|id| fixture(id, comparable.clone()));
        let preference = decide(all.to_vec()).unwrap();
        assert_eq!(preference.provider, NativeProvider::Rust);
        assert!(preference.fixtures.iter().all(|f| f.parity));
    }

    #[test]
    fn a_missing_video_keeps_colmap() {
        let comparable = run(16, 10_000, 3, 60.);
        let preference = decide(vec![
            fixture("tum", comparable.clone()),
            fixture("h1", comparable),
        ])
        .unwrap();
        assert_eq!(preference.provider, NativeProvider::Colmap);
        assert!(preference.reason.contains("h3"), "{}", preference.reason);
    }

    #[test]
    fn a_lost_object_or_slow_run_keeps_colmap_and_names_the_metric() {
        let comparable = run(16, 10_000, 3, 60.);
        let preference = decide(vec![
            fixture("tum", comparable.clone()),
            fixture("h1", run(16, 10_000, 2, 60.)),
            fixture("h3", run(16, 10_000, 3, 121.)),
        ])
        .unwrap();
        assert_eq!(preference.provider, NativeProvider::Colmap);
        let short: Vec<_> = preference
            .fixtures
            .iter()
            .map(|f| f.shortfalls.clone())
            .collect();
        assert_eq!(
            short,
            vec![vec![], vec!["editable_objects"], vec!["wall_seconds"]]
        );
    }

    #[test]
    fn fewer_accepted_cameras_or_triangles_keeps_colmap() {
        let comparable = run(16, 10_000, 3, 60.);
        let preference = decide(vec![
            fixture("tum", run(14, 10_000, 3, 60.)),
            fixture("h1", run(16, 8_999, 3, 60.)),
            fixture("h3", comparable),
        ])
        .unwrap();
        assert_eq!(preference.provider, NativeProvider::Colmap);
        assert_eq!(preference.fixtures[0].shortfalls, vec!["registered_views"]);
        assert_eq!(
            preference.fixtures[1].shortfalls,
            vec!["accepted_triangles"]
        );
    }

    #[test]
    fn invalid_records_fail_closed() {
        let ok = run(16, 10_000, 3, 60.);
        assert!(decide(vec![fixture("tum", ok.clone()), fixture("tum", ok.clone())]).is_err());
        assert!(decide(vec![fixture("tum", run(19, 10_000, 3, 60.))]).is_err());
        assert!(decide(vec![fixture("tum", run(16, 10_000, 3, 0.))]).is_err());
        let mut unhashed = fixture("tum", ok);
        unhashed["keyframes"] = json!("aa");
        assert!(decide(vec![unhashed]).is_err());
    }
}
