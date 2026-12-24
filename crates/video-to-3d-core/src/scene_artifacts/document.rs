//! The versioned JSON envelope every artifact document shares.

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

pub(super) fn parse_versioned<T: DeserializeOwned>(
    document: &str,
    label: &str,
    expected: u32,
) -> Result<T, String> {
    parse_versioned_with_cancel(document, label, expected, &mut || Ok(()))
}

pub(super) fn parse_versioned_with_cancel<T: DeserializeOwned>(
    document: &str,
    label: &str,
    expected: u32,
    poll: &mut dyn FnMut() -> Result<(), String>,
) -> Result<T, String> {
    // Only the version is read first; every other field is skipped without
    // building a generic JSON tree, so a dense mesh is materialized once.
    #[derive(Deserialize)]
    struct Version {
        #[serde(default)]
        schema_version: Option<serde_json::Value>,
    }
    let header: Version = crate::controlled_json::from_str(document, poll)
        .map_err(|error| format!("{label}: {error}"))?;
    match header
        .schema_version
        .as_ref()
        .and_then(serde_json::Value::as_u64)
    {
        Some(version) if version == u64::from(expected) => {}
        Some(version) => {
            return Err(format!(
                "{label}: unsupported schema version {version}; this build reads version {expected}"
            ))
        }
        None => return Err(format!("{label}: `schema_version` is missing")),
    }
    crate::controlled_json::from_str(document, poll).map_err(|error| format!("{label}: {error}"))
}

pub(super) fn to_document<T: Serialize>(value: &T) -> String {
    let mut document = serde_json::to_string_pretty(value).expect("artifact documents serialize");
    document.push('\n');
    document
}
