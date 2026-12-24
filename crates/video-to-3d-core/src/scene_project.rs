//! Versioned scene-project manifest.
//!
//! A manifest is the single declarative description of a whole-scene build: the
//! input media identities, the quality mode, the provider policy, the declared
//! operation graph, the scene artifacts already produced, and the export targets.
//! It is sufficient to start a build or to resume one after a process restart,
//! because every artifact produced so far is recorded with its project-relative
//! path and content hash.
//!
//! The manifest is fail-closed: unknown schema versions, unknown fields, unsafe
//! paths, unbounded paid execution, and invalid quality/provider/operation
//! combinations are rejected instead of being interpreted heuristically.
//! Credentials are never stored; providers reference an externally resolved
//! capability name instead.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::Path;

mod identities;
mod kinds;
mod revisions;
mod validation;
mod values;

pub use kinds::{ArtifactKind, ExportFormat, OperationExecution, OperationKind, QualityMode};
pub use values::{ContentHash, ProjectPath};

pub const SCENE_PROJECT_SCHEMA_VERSION: u32 = 1;
/// Project-relative directory reserved for build state (receipts, caches).
/// Declared manifest paths may not point into it.
pub const STATE_DIRECTORY: &str = ".video-to-3d";
/// Upper bound for declared attempts of one operation (first attempt plus retries).
pub const MAX_OPERATION_ATTEMPTS: u32 = 5;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SceneProjectError {
    /// The document is not well-formed JSON or does not match the schema shape.
    Malformed(String),
    /// The document declares a schema version this build does not understand.
    UnsupportedSchemaVersion(u64),
    /// The document is well-formed but violates a manifest invariant.
    Invalid(String),
}

impl fmt::Display for SceneProjectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed(message) => write!(f, "malformed scene-project manifest: {message}"),
            Self::UnsupportedSchemaVersion(version) => write!(
                f,
                "unsupported scene-project schema version {version}; this build supports version {SCENE_PROJECT_SCHEMA_VERSION}"
            ),
            Self::Invalid(message) => write!(f, "invalid scene-project manifest: {message}"),
        }
    }
}

impl std::error::Error for SceneProjectError {}

fn invalid<T>(message: impl Into<String>) -> Result<T, SceneProjectError> {
    Err(SceneProjectError::Invalid(message.into()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderLocation {
    /// Runs on the user's device (browser, Tauri, or a local native process).
    Local,
    /// Runs on a remote service.
    Cloud,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionPolicy {
    /// Only local providers may be referenced.
    LocalOnly,
    /// Cloud providers are allowed when free; local providers are preferred in
    /// fallback order.
    LocalFirst,
    /// Paid cloud providers are allowed within a declared total budget.
    AllowPaidCloud,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MediaInput {
    pub id: String,
    pub path: ProjectPath,
    pub content_hash: ContentHash,
    pub byte_length: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderDeclaration {
    pub id: String,
    pub location: ProviderLocation,
    /// Operation kinds this provider may serve.
    pub capabilities: Vec<OperationKind>,
    /// Model or service revision; part of the identity of operations using it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// Name of an externally resolved credential capability. The secret itself
    /// is never part of the manifest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub credential_capability: Option<String>,
    /// Declared worst-case cost of one attempt, in the policy's minor cost unit.
    /// Required for cloud providers (`0` declares them free explicitly); local
    /// providers must omit it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_per_attempt: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderPolicy {
    pub execution: ExecutionPolicy,
    #[serde(default)]
    pub providers: Vec<ProviderDeclaration>,
    /// Provider preference order used for mechanical provider selection.
    #[serde(default)]
    pub fallback_order: Vec<String>,
    /// Artifact kinds that may be sent to cloud providers. Source media can never
    /// be listed.
    #[serde(default)]
    pub cloud_upload_allowlist: Vec<ArtifactKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cost_per_operation: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_total_cost: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum OperationInput {
    Media(String),
    Operation(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OperationDeclaration {
    pub id: String,
    pub kind: OperationKind,
    pub inputs: Vec<OperationInput>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    /// First attempt plus bounded retries.
    #[serde(default = "default_attempts")]
    pub max_attempts: u32,
    /// Per-project prompt vocabulary of a `semantic_inventory` operation,
    /// verbatim and in order; `None` uses the default room vocabulary. Part
    /// of that operation's identity only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocabulary: Option<Vec<String>>,
    /// User corrections of a `semantic_review` operation (#72); `None`
    /// passes the provider inventory through. Part of that operation's
    /// identity only, so editing them reruns only its consumers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corrections: Option<crate::semantic_review::SemanticCorrections>,
    /// Scene edits of a `scene_edit` operation (#90), in order. Part of that
    /// operation's identity only, so editing the scene reruns only the edit
    /// and its consumers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub edits: Vec<crate::scene_edit::SceneEdit>,
}

fn default_attempts() -> u32 {
    1
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactRecord {
    pub id: String,
    pub kind: ArtifactKind,
    pub produced_by: String,
    /// Identity of the producing operation at the time the artifact was written.
    pub operation_identity: ContentHash,
    pub path: ProjectPath,
    pub content_hash: ContentHash,
    /// Provider that actually produced the output (`None` for built-in
    /// operations). Receipts must agree with it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportDeclaration {
    pub id: String,
    pub format: ExportFormat,
    pub path: ProjectPath,
    pub includes: Vec<ArtifactKind>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneProjectManifest {
    pub schema_version: u32,
    pub project_id: String,
    pub quality_mode: QualityMode,
    pub inputs: Vec<MediaInput>,
    pub provider_policy: ProviderPolicy,
    pub operations: Vec<OperationDeclaration>,
    pub requested_outputs: Vec<ArtifactKind>,
    #[serde(default)]
    pub artifacts: Vec<ArtifactRecord>,
    #[serde(default)]
    pub exports: Vec<ExportDeclaration>,
    /// Attempts already spent on operations that have not produced a current
    /// artifact. Persisting this keeps `max_attempts` (and therefore the
    /// validated worst-case cost) binding across resumed runs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attempt_usage: Vec<AttemptUsage>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttemptUsage {
    pub operation: String,
    /// Identity the attempts were spent on; a changed declaration or input
    /// yields a new identity and a fresh budget.
    pub operation_identity: ContentHash,
    pub attempts: u32,
}

impl SceneProjectManifest {
    /// Parse, validate and canonicalize a manifest document.
    pub fn from_json(document: &str) -> Result<Self, SceneProjectError> {
        let value: serde_json::Value = serde_json::from_str(document)
            .map_err(|error| SceneProjectError::Malformed(error.to_string()))?;
        match value.get("schema_version").map(serde_json::Value::as_u64) {
            Some(Some(version)) if version == u64::from(SCENE_PROJECT_SCHEMA_VERSION) => {}
            Some(Some(version)) => {
                return Err(SceneProjectError::UnsupportedSchemaVersion(version))
            }
            _ => {
                return Err(SceneProjectError::Malformed(
                    "`schema_version` must be a non-negative integer".into(),
                ))
            }
        }
        let mut manifest: Self = serde_json::from_value(value)
            .map_err(|error| SceneProjectError::Malformed(error.to_string()))?;
        manifest.validate()?;
        manifest.canonicalize();
        Ok(manifest)
    }

    pub fn load(path: &Path) -> Result<Self, SceneProjectError> {
        let document = std::fs::read_to_string(path).map_err(|error| {
            SceneProjectError::Malformed(format!("cannot read {}: {error}", path.display()))
        })?;
        Self::from_json(&document)
    }

    /// Validate and serialize in canonical order. Equivalent manifests produce
    /// byte-identical documents.
    pub fn to_canonical_json(&self) -> Result<String, SceneProjectError> {
        self.validate()?;
        let mut canonical = self.clone();
        canonical.canonicalize();
        let mut document = serde_json::to_string_pretty(&canonical)
            .map_err(|error| SceneProjectError::Malformed(error.to_string()))?;
        document.push('\n');
        Ok(document)
    }

    /// Order-insensitive collections are sorted; ordered collections
    /// (`fallback_order`) keep their declared order.
    pub fn canonicalize(&mut self) {
        self.inputs.sort_by(|a, b| a.id.cmp(&b.id));
        self.provider_policy
            .providers
            .sort_by(|a, b| a.id.cmp(&b.id));
        for provider in &mut self.provider_policy.providers {
            provider.capabilities.sort();
        }
        self.provider_policy.cloud_upload_allowlist.sort();
        self.operations.sort_by(|a, b| a.id.cmp(&b.id));
        for operation in &mut self.operations {
            operation.inputs.sort();
        }
        self.requested_outputs.sort();
        self.artifacts.sort_by(|a, b| a.id.cmp(&b.id));
        self.exports.sort_by(|a, b| a.id.cmp(&b.id));
        self.attempt_usage
            .sort_by(|a, b| a.operation.cmp(&b.operation));
        for export in &mut self.exports {
            export.includes.sort();
        }
    }

    /// Providers that may execute an operation: its declared provider first,
    /// then every other provider in `fallback_order` that declares the
    /// operation's capability. `max_attempts` bounds attempts across all of
    /// them, so upload and cost rules are checked against every reachable one.
    pub fn reachable_providers(
        &self,
        operation: &OperationDeclaration,
    ) -> Vec<&ProviderDeclaration> {
        let Some(primary) = operation.provider.as_deref() else {
            return Vec::new();
        };
        let find = |id: &str| {
            self.provider_policy
                .providers
                .iter()
                .find(|provider| provider.id == id)
        };
        let mut reachable: Vec<&ProviderDeclaration> = find(primary).into_iter().collect();
        for id in &self.provider_policy.fallback_order {
            if id == primary {
                continue;
            }
            if let Some(provider) = find(id) {
                if provider.capabilities.contains(&operation.kind) {
                    reachable.push(provider);
                }
            }
        }
        reachable
    }

    /// Recorded artifacts whose producing operation identity changed since they
    /// were written. These, and everything downstream of them, must be rebuilt.
    pub fn stale_artifacts(&self) -> Result<Vec<&ArtifactRecord>, SceneProjectError> {
        let identities = self.operation_identities()?;
        Ok(self
            .artifacts
            .iter()
            .filter(|artifact| identities[&artifact.produced_by] != artifact.operation_identity)
            .collect())
    }
}

#[cfg(test)]
mod tests;
