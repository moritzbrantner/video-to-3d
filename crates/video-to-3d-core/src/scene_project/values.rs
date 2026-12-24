//! Checked values a manifest is made of: project paths and content hashes.

use super::{invalid, SceneProjectError};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

const MAX_PATH_LENGTH: usize = 1024;

/// Portable project-relative path: forward slashes, no root, no `.`/`..`
/// components, no empty components, no drive prefixes or backslashes.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ProjectPath(String);

impl ProjectPath {
    pub fn new(path: impl Into<String>) -> Result<Self, SceneProjectError> {
        let path = path.into();
        if path.is_empty() || path.len() > MAX_PATH_LENGTH {
            return invalid(format!(
                "project path must contain 1..={MAX_PATH_LENGTH} bytes"
            ));
        }
        if path.contains('\\') || path.contains(':') || path.chars().any(char::is_control) {
            return invalid(format!(
                "project path `{path}` must use portable forward-slash separators without drive prefixes"
            ));
        }
        if path.starts_with('/') {
            return invalid(format!("project path `{path}` must be project-relative"));
        }
        for component in path.split('/') {
            if component.is_empty() || component == "." || component == ".." {
                return invalid(format!(
                    "project path `{path}` must not contain empty, `.` or `..` components"
                ));
            }
            if !component
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
            {
                return invalid(format!(
                    "project path `{path}` components may only contain ASCII letters, digits, `-`, `_` and `.`"
                ));
            }
            if component.ends_with('.') {
                return invalid(format!(
                    "project path `{path}` components must not end with `.`"
                ));
            }
            let stem = component
                .split('.')
                .next()
                .unwrap_or_default()
                .to_ascii_lowercase();
            let reserved = matches!(stem.as_str(), "con" | "prn" | "aux" | "nul")
                || ((stem.starts_with("com") || stem.starts_with("lpt"))
                    && stem.len() == 4
                    && stem.as_bytes()[3].is_ascii_digit());
            if reserved {
                return invalid(format!("project path `{path}` uses a reserved device name"));
            }
        }
        Ok(Self(path))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Resolve against an explicit project root; never against the ambient
    /// working directory.
    pub fn resolve(&self, project_root: &Path) -> PathBuf {
        self.0
            .split('/')
            .fold(project_root.to_path_buf(), |path, component| {
                path.join(component)
            })
    }
}

impl TryFrom<String> for ProjectPath {
    type Error = SceneProjectError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<ProjectPath> for String {
    fn from(value: ProjectPath) -> Self {
        value.0
    }
}

/// `sha256:` followed by 64 lowercase hexadecimal digits.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ContentHash(String);

impl ContentHash {
    pub fn new(value: impl Into<String>) -> Result<Self, SceneProjectError> {
        let value = value.into();
        let valid = value.strip_prefix("sha256:").is_some_and(|digest| {
            digest.len() == 64
                && digest
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        });
        if !valid {
            return invalid(format!(
                "content hash `{value}` must be `sha256:` followed by 64 lowercase hex digits"
            ));
        }
        Ok(Self(value))
    }

    pub fn of_bytes(bytes: &[u8]) -> Self {
        Self(format!("sha256:{}", hex(&Sha256::digest(bytes))))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The hash of a SHA-256 digest computed incrementally (for inputs too large to
    /// concatenate into one buffer first).
    pub(crate) fn of_digest(digest: &[u8]) -> Self {
        Self(format!("sha256:{}", hex(digest)))
    }
}

impl TryFrom<String> for ContentHash {
    type Error = SceneProjectError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<ContentHash> for String {
    fn from(value: ContentHash) -> Self {
        value.0
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}
