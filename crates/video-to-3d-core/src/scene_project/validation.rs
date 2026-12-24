//! Every rule a manifest must satisfy before it is used.

use super::identities::topological_order;
use super::*;
use std::collections::{BTreeMap, BTreeSet};

const MAX_IDENTIFIER_LENGTH: usize = 64;

impl SceneProjectManifest {
    pub fn validate(&self) -> Result<(), SceneProjectError> {
        if self.schema_version != SCENE_PROJECT_SCHEMA_VERSION {
            return Err(SceneProjectError::UnsupportedSchemaVersion(u64::from(
                self.schema_version,
            )));
        }
        validate_identifier("project_id", &self.project_id)?;

        let mut ids = BTreeSet::new();
        let mut paths = BTreeSet::new();
        let mut unique_id = |scope: &str, id: &str| -> Result<(), SceneProjectError> {
            validate_identifier(scope, id)?;
            if !ids.insert(id.to_owned()) {
                return invalid(format!("identifier `{id}` is declared more than once"));
            }
            Ok(())
        };

        if self.inputs.is_empty() {
            return invalid("at least one media input is required");
        }
        for input in &self.inputs {
            unique_id("media input id", &input.id)?;
            if input.byte_length == 0 {
                return invalid(format!("media input `{}` has zero byte length", input.id));
            }
            unique_path(&mut paths, &input.path)?;
        }

        let providers = self.validate_provider_policy(&mut unique_id)?;

        let media: BTreeSet<&str> = self.inputs.iter().map(|input| input.id.as_str()).collect();
        let operations: BTreeMap<&str, &OperationDeclaration> = self
            .operations
            .iter()
            .map(|operation| (operation.id.as_str(), operation))
            .collect();
        if self.operations.is_empty() {
            return invalid("at least one operation is required");
        }
        for operation in &self.operations {
            unique_id("operation id", &operation.id)?;
            // Operation ids name receipt and artifact paths, so they must be
            // valid project path components (no device names, no trailing dot).
            if ProjectPath::new(format!("artifacts/{}", operation.id)).is_err() {
                return invalid(format!(
                    "operation id `{}` cannot name a project path (reserved device name or trailing `.`)",
                    operation.id
                ));
            }
        }
        for operation in &self.operations {
            self.validate_operation(operation, &media, &operations, &providers)?;
        }
        topological_order(&self.operations)?;
        self.validate_costs()?;

        let produced: BTreeSet<ArtifactKind> = self
            .operations
            .iter()
            .map(|operation| operation.kind.output())
            .collect();
        let mut requested = BTreeSet::new();
        for output in &self.requested_outputs {
            if !requested.insert(*output) {
                return invalid(format!(
                    "requested output {output:?} is listed more than once"
                ));
            }
            if !produced.contains(output) {
                return invalid(format!(
                    "requested output {output:?} is not produced by any declared operation"
                ));
            }
        }
        if requested.is_empty() {
            return invalid("at least one requested output is required");
        }

        let mut recorded_operations = BTreeSet::new();
        for artifact in &self.artifacts {
            unique_id("artifact id", &artifact.id)?;
            unique_path(&mut paths, &artifact.path)?;
            let Some(operation) = operations.get(artifact.produced_by.as_str()) else {
                return invalid(format!(
                    "artifact `{}` references unknown operation `{}`",
                    artifact.id, artifact.produced_by
                ));
            };
            if operation.kind.output() != artifact.kind {
                return invalid(format!(
                    "artifact `{}` is {:?} but operation `{}` produces {:?}",
                    artifact.id,
                    artifact.kind,
                    operation.id,
                    operation.kind.output()
                ));
            }
            if !recorded_operations.insert(artifact.produced_by.as_str()) {
                return invalid(format!(
                    "operation `{}` has more than one recorded artifact",
                    artifact.produced_by
                ));
            }
            // A stale artifact is not invalid: its recorded identity no longer
            // matches and it must be rebuilt (see `stale_artifacts`).
        }

        for export in &self.exports {
            unique_id("export id", &export.id)?;
            unique_path(&mut paths, &export.path)?;
            if export.includes.is_empty() {
                return invalid(format!("export `{}` includes no artifacts", export.id));
            }
            let mut included = BTreeSet::new();
            for kind in &export.includes {
                if !included.insert(*kind) {
                    return invalid(format!(
                        "export `{}` includes {kind:?} more than once",
                        export.id
                    ));
                }
                if !requested.contains(kind) {
                    return invalid(format!(
                        "export `{}` includes {kind:?}, which is not a requested output",
                        export.id
                    ));
                }
            }
        }

        let mut usage_operations = BTreeSet::new();
        for usage in &self.attempt_usage {
            let Some(operation) = operations.get(usage.operation.as_str()) else {
                return invalid(format!(
                    "attempt usage references unknown operation `{}`",
                    usage.operation
                ));
            };
            if !usage_operations.insert(usage.operation.as_str()) {
                return invalid(format!(
                    "attempt usage for operation `{}` is recorded more than once",
                    usage.operation
                ));
            }
            if usage.attempts == 0 || usage.attempts > MAX_OPERATION_ATTEMPTS {
                return invalid(format!(
                    "attempt usage for operation `{}` must be within 1..={MAX_OPERATION_ATTEMPTS}",
                    operation.id
                ));
            }
        }
        Ok(())
    }

    fn validate_provider_policy<'a>(
        &'a self,
        unique_id: &mut impl FnMut(&str, &str) -> Result<(), SceneProjectError>,
    ) -> Result<BTreeMap<&'a str, &'a ProviderDeclaration>, SceneProjectError> {
        let policy = &self.provider_policy;
        let mut providers = BTreeMap::new();
        for provider in &policy.providers {
            unique_id("provider id", &provider.id)?;
            providers.insert(provider.id.as_str(), provider);
            if provider.capabilities.is_empty() {
                return invalid(format!(
                    "provider `{}` declares no capabilities",
                    provider.id
                ));
            }
            let mut capabilities = BTreeSet::new();
            for kind in &provider.capabilities {
                if kind.execution() != OperationExecution::Provider {
                    return invalid(format!(
                        "provider `{}` cannot serve built-in operation kind {}",
                        provider.id,
                        kind.name()
                    ));
                }
                if !capabilities.insert(*kind) {
                    return invalid(format!(
                        "provider `{}` lists capability {} more than once",
                        provider.id,
                        kind.name()
                    ));
                }
            }
            if let Some(revision) = &provider.revision {
                if revision.trim().is_empty() || revision.chars().any(char::is_control) {
                    return invalid(format!("provider `{}` has an empty revision", provider.id));
                }
            }
            if let Some(capability) = &provider.credential_capability {
                validate_capability_name(&provider.id, capability)?;
            }
            match provider.location {
                ProviderLocation::Local if provider.cost_per_attempt.is_some() => {
                    return invalid(format!(
                        "local provider `{}` must not declare a cost",
                        provider.id
                    ))
                }
                ProviderLocation::Cloud if provider.cost_per_attempt.is_none() => {
                    return invalid(format!(
                        "cloud provider `{}` must declare cost_per_attempt (0 when free)",
                        provider.id
                    ))
                }
                ProviderLocation::Cloud if policy.execution == ExecutionPolicy::LocalOnly => {
                    return invalid(format!(
                        "cloud provider `{}` is not allowed by the local_only execution policy",
                        provider.id
                    ))
                }
                ProviderLocation::Cloud
                    if provider.cost_per_attempt.unwrap_or(0) > 0
                        && policy.execution != ExecutionPolicy::AllowPaidCloud =>
                {
                    return invalid(format!(
                        "paid cloud provider `{}` requires the allow_paid_cloud execution policy",
                        provider.id
                    ))
                }
                _ => {}
            }
        }

        let mut seen = BTreeSet::new();
        let mut seen_cloud = false;
        for id in &policy.fallback_order {
            let Some(provider) = providers.get(id.as_str()) else {
                return invalid(format!("fallback order references unknown provider `{id}`"));
            };
            if !seen.insert(id.as_str()) {
                return invalid(format!(
                    "fallback order lists provider `{id}` more than once"
                ));
            }
            match provider.location {
                ProviderLocation::Cloud => seen_cloud = true,
                ProviderLocation::Local
                    if seen_cloud && policy.execution == ExecutionPolicy::LocalFirst =>
                {
                    return invalid(format!(
                        "local_first policy must order local provider `{id}` before cloud providers"
                    ))
                }
                ProviderLocation::Local => {}
            }
        }
        // An empty fallback order declares no fallbacks: each operation uses only
        // its own provider. A non-empty order ranks every provider.
        if !policy.fallback_order.is_empty() && seen.len() != providers.len() {
            return invalid("fallback order must list every declared provider exactly once");
        }

        let mut uploads = BTreeSet::new();
        for kind in &policy.cloud_upload_allowlist {
            if !uploads.insert(*kind) {
                return invalid(format!(
                    "cloud upload allowlist lists {kind:?} more than once"
                ));
            }
        }
        if policy.execution == ExecutionPolicy::LocalOnly && !uploads.is_empty() {
            return invalid("local_only execution policy must not allow cloud uploads");
        }
        if policy.execution == ExecutionPolicy::AllowPaidCloud && policy.max_total_cost.is_none() {
            return invalid("allow_paid_cloud execution policy requires max_total_cost");
        }
        Ok(providers)
    }

    fn validate_operation(
        &self,
        operation: &OperationDeclaration,
        media: &BTreeSet<&str>,
        operations: &BTreeMap<&str, &OperationDeclaration>,
        providers: &BTreeMap<&str, &ProviderDeclaration>,
    ) -> Result<(), SceneProjectError> {
        let kind = operation.kind;
        if kind.minimum_quality() > self.quality_mode {
            return invalid(format!(
                "operation `{}` ({}) requires quality mode {:?} or higher, but the project declares {:?}",
                operation.id,
                kind.name(),
                kind.minimum_quality(),
                self.quality_mode
            ));
        }
        if operation.max_attempts == 0 || operation.max_attempts > MAX_OPERATION_ATTEMPTS {
            return invalid(format!(
                "operation `{}` must declare 1..={MAX_OPERATION_ATTEMPTS} attempts",
                operation.id
            ));
        }
        if operation.inputs.is_empty() {
            return invalid(format!("operation `{}` declares no inputs", operation.id));
        }
        let mut seen = BTreeSet::new();
        let mut upstream_kinds = Vec::new();
        for input in &operation.inputs {
            if !seen.insert(input) {
                return invalid(format!(
                    "operation `{}` lists input {input:?} more than once",
                    operation.id
                ));
            }
            match input {
                OperationInput::Media(id) => {
                    if kind != OperationKind::IngestVideo {
                        return invalid(format!(
                            "operation `{}` ({}) must not consume source media directly; only ingest_video may",
                            operation.id,
                            kind.name()
                        ));
                    }
                    if !media.contains(id.as_str()) {
                        return invalid(format!(
                            "operation `{}` references unknown media input `{id}`",
                            operation.id
                        ));
                    }
                }
                OperationInput::Operation(id) => {
                    let Some(upstream) = operations.get(id.as_str()) else {
                        return invalid(format!(
                            "operation `{}` references unknown operation `{id}`",
                            operation.id
                        ));
                    };
                    if !kind.allowed_upstream().contains(&upstream.kind) {
                        return invalid(format!(
                            "operation `{}` ({}) cannot consume `{id}` ({})",
                            operation.id,
                            kind.name(),
                            upstream.kind.name()
                        ));
                    }
                    upstream_kinds.push(upstream.kind.output());
                }
            }
        }
        if kind == OperationKind::TextureBake {
            let count = |wanted: ArtifactKind| {
                upstream_kinds
                    .iter()
                    .filter(|output| **output == wanted)
                    .count()
            };
            if operation.inputs.len() != 2
                || count(ArtifactKind::Keyframes) != 1
                || count(ArtifactKind::SurfaceMesh) != 1
            {
                return invalid(format!(
                    "operation `{}` (texture_bake) must consume exactly one ingest_video and one surface_mesh operation",
                    operation.id
                ));
            }
        }
        if kind == OperationKind::SemanticInventory {
            let keyframes = upstream_kinds
                .iter()
                .filter(|output| **output == ArtifactKind::Keyframes)
                .count();
            if keyframes != 1 {
                return invalid(format!(
                    "operation `{}` (semantic_inventory) must consume exactly one ingest_video operation",
                    operation.id
                ));
            }
        }
        if kind == OperationKind::ObjectIdentity {
            let count = |wanted: ArtifactKind| {
                upstream_kinds
                    .iter()
                    .filter(|output| **output == wanted)
                    .count()
            };
            if operation.inputs.len() != 3
                || count(ArtifactKind::SemanticInventory) != 1
                || count(ArtifactKind::SparseReconstruction) != 1
                || count(ArtifactKind::SurfaceMesh) != 1
            {
                return invalid(format!(
                    "operation `{}` (object_identity) must consume exactly one semantic_inventory, sparse_reconstruction and surface_mesh operation",
                    operation.id
                ));
            }
        }
        if kind == OperationKind::ObjectMasks {
            let count = |wanted: ArtifactKind| {
                upstream_kinds
                    .iter()
                    .filter(|output| **output == wanted)
                    .count()
            };
            if operation.inputs.len() != 4
                || [
                    ArtifactKind::SemanticInventory,
                    ArtifactKind::ObjectIdentity,
                    ArtifactKind::SparseReconstruction,
                    ArtifactKind::SurfaceMesh,
                ]
                .iter()
                .any(|kind| count(*kind) != 1)
            {
                return invalid(format!(
                    "operation `{}` (object_masks) must consume exactly one semantic_inventory, object_identity, sparse_reconstruction and surface_mesh operation",
                    operation.id
                ));
            }
        }
        if kind == OperationKind::ObjectReferences {
            let count = |wanted: ArtifactKind| {
                upstream_kinds
                    .iter()
                    .filter(|output| **output == wanted)
                    .count()
            };
            if operation.inputs.len() != 5
                || [
                    ArtifactKind::SemanticInventory,
                    ArtifactKind::ObjectIdentity,
                    ArtifactKind::ObjectMasks,
                    ArtifactKind::SparseReconstruction,
                    ArtifactKind::SurfaceMesh,
                ]
                .iter()
                .any(|kind| count(*kind) != 1)
            {
                return invalid(format!(
                    "operation `{}` (object_references) must consume exactly one semantic_inventory, object_identity, object_masks, sparse_reconstruction and surface_mesh operation",
                    operation.id
                ));
            }
        }
        if kind == OperationKind::ObjectPlacement {
            let count = |wanted: ArtifactKind| {
                upstream_kinds
                    .iter()
                    .filter(|output| **output == wanted)
                    .count()
            };
            if operation.inputs.len() != 6
                || [
                    ArtifactKind::SemanticInventory,
                    ArtifactKind::ObjectIdentity,
                    ArtifactKind::ObjectReferences,
                    ArtifactKind::GeneratedObjects,
                    ArtifactKind::SparseReconstruction,
                    ArtifactKind::SurfaceMesh,
                ]
                .iter()
                .any(|kind| count(*kind) != 1)
            {
                return invalid(format!(
                    "operation `{}` (object_placement) must consume exactly one semantic_inventory, object_identity, object_references, object_generation, sparse_reconstruction and surface_mesh operation",
                    operation.id
                ));
            }
        }
        if kind == OperationKind::CleanPlate || kind == OperationKind::ObjectGeneration {
            let count = |wanted: ArtifactKind| {
                upstream_kinds
                    .iter()
                    .filter(|output| **output == wanted)
                    .count()
            };
            if operation.inputs.len() != 3
                || [
                    ArtifactKind::Keyframes,
                    ArtifactKind::SemanticInventory,
                    ArtifactKind::ObjectReferences,
                ]
                .iter()
                .any(|kind| count(*kind) != 1)
            {
                return invalid(format!(
                    "operation `{}` ({}) must consume exactly one ingest_video, semantic_inventory and object_references operation",
                    operation.id,
                    kind.name()
                ));
            }
        }
        if kind == OperationKind::SemanticReview && operation.inputs.len() != 1 {
            return invalid(format!(
                "operation `{}` (semantic_review) must consume exactly one semantic_inventory operation",
                operation.id
            ));
        }
        match (&operation.corrections, kind) {
            (Some(corrections), OperationKind::SemanticReview) => {
                if let Err(error) = corrections.validate() {
                    return invalid(format!("operation `{}`: {error}", operation.id));
                }
            }
            (Some(_), _) => {
                return invalid(format!(
                    "operation `{}` ({}) cannot declare corrections; only semantic_review can",
                    operation.id,
                    kind.name()
                ))
            }
            (None, _) => {}
        }
        if kind == OperationKind::SceneEdit && operation.inputs.len() != 1 {
            return invalid(format!(
                "operation `{}` (scene_edit) must consume exactly one scene_assembly operation",
                operation.id
            ));
        }
        if !operation.edits.is_empty() && kind != OperationKind::SceneEdit {
            return invalid(format!(
                "operation `{}` ({}) cannot declare edits; only scene_edit can",
                operation.id,
                kind.name()
            ));
        }
        for (index, edit) in operation.edits.iter().enumerate() {
            if let Err(error) = edit.validate() {
                return invalid(format!(
                    "operation `{}` edit {}: {error}",
                    operation.id,
                    index + 1
                ));
            }
        }
        match (&operation.vocabulary, kind) {
            (Some(terms), OperationKind::SemanticInventory) => {
                if let Err(error) = crate::semantic_inventory::validate_terms(terms) {
                    return invalid(format!("operation `{}`: {error}", operation.id));
                }
            }
            (Some(_), _) => {
                return invalid(format!(
                    "operation `{}` ({}) cannot declare a vocabulary; only semantic_inventory can",
                    operation.id,
                    kind.name()
                ))
            }
            (None, _) => {}
        }
        if kind == OperationKind::IngestVideo && operation.inputs.len() != 1 {
            return invalid(format!(
                "operation `{}` (ingest_video) must consume exactly one media input",
                operation.id
            ));
        }

        match (kind.execution(), &operation.provider) {
            (OperationExecution::BuiltIn, Some(provider)) => invalid(format!(
                "built-in operation `{}` ({}) must not declare provider `{provider}`",
                operation.id,
                kind.name()
            )),
            (OperationExecution::Provider, None) => invalid(format!(
                "operation `{}` ({}) requires a declared provider",
                operation.id,
                kind.name()
            )),
            (OperationExecution::BuiltIn, None) => Ok(()),
            (OperationExecution::Provider, Some(provider_id)) => {
                let Some(provider) = providers.get(provider_id.as_str()) else {
                    return invalid(format!(
                        "operation `{}` references unknown provider `{provider_id}`",
                        operation.id
                    ));
                };
                if !provider.capabilities.contains(&kind) {
                    return invalid(format!(
                        "provider `{provider_id}` does not declare capability {} required by operation `{}`",
                        kind.name(),
                        operation.id
                    ));
                }
                if self.provider_policy.execution == ExecutionPolicy::LocalFirst
                    && provider.location == ProviderLocation::Cloud
                {
                    if let Some(local) = self.provider_policy.providers.iter().find(|candidate| {
                        candidate.location == ProviderLocation::Local
                            && candidate.capabilities.contains(&kind)
                    }) {
                        return invalid(format!(
                            "local_first policy: operation `{}` names cloud provider `{provider_id}` although local provider `{}` can serve it",
                            operation.id, local.id
                        ));
                    }
                }
                for reachable in self.reachable_providers(operation) {
                    if reachable.location != ProviderLocation::Cloud {
                        continue;
                    }
                    for artifact in &upstream_kinds {
                        if !self
                            .provider_policy
                            .cloud_upload_allowlist
                            .contains(artifact)
                        {
                            return invalid(format!(
                                "operation `{}` can reach cloud provider `{}`, which would upload {artifact:?} not permitted by the cloud upload allowlist",
                                operation.id, reachable.id
                            ));
                        }
                    }
                }
                Ok(())
            }
        }
    }

    fn validate_costs(&self) -> Result<(), SceneProjectError> {
        let policy = &self.provider_policy;
        let mut total: u64 = 0;
        for operation in &self.operations {
            let reachable = self.reachable_providers(operation);
            if reachable.is_empty() {
                continue;
            }
            let worst_case = reachable
                .iter()
                .map(|provider| provider.cost_per_attempt.unwrap_or(0))
                .max()
                .unwrap_or(0)
                .checked_mul(u64::from(operation.max_attempts))
                .ok_or_else(|| {
                    SceneProjectError::Invalid(format!(
                        "operation `{}` worst-case cost overflows",
                        operation.id
                    ))
                })?;
            if let Some(limit) = policy.max_cost_per_operation {
                if worst_case > limit {
                    return invalid(format!(
                        "operation `{}` worst-case cost {worst_case} exceeds max_cost_per_operation {limit}",
                        operation.id
                    ));
                }
            }
            total = total.checked_add(worst_case).ok_or_else(|| {
                SceneProjectError::Invalid("project worst-case cost overflows".into())
            })?;
        }
        if let Some(limit) = policy.max_total_cost {
            if total > limit {
                return invalid(format!(
                    "project worst-case cost {total} exceeds max_total_cost {limit}"
                ));
            }
        }
        Ok(())
    }
}

fn validate_identifier(scope: &str, id: &str) -> Result<(), SceneProjectError> {
    let valid = !id.is_empty()
        && id.len() <= MAX_IDENTIFIER_LENGTH
        && id
            .bytes()
            .next()
            .is_some_and(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
        && id.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'-' | b'_' | b'.')
        });
    if !valid {
        return invalid(format!(
            "{scope} `{id}` must be 1..={MAX_IDENTIFIER_LENGTH} lowercase ASCII letters, digits, `-`, `_` or `.`, starting with a letter or digit"
        ));
    }
    Ok(())
}

/// Capability names are short dotted identifiers such as `providers.marble`.
/// The lowercase-only alphabet and length bound make it impossible to paste a
/// typical API key or token into this field by mistake.
fn validate_capability_name(provider: &str, capability: &str) -> Result<(), SceneProjectError> {
    let valid = !capability.is_empty()
        && capability.len() <= MAX_IDENTIFIER_LENGTH
        && capability
            .bytes()
            .next()
            .is_some_and(|byte| byte.is_ascii_lowercase())
        && capability.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'-' | b'_' | b'.')
        });
    if !valid {
        return invalid(format!(
            "provider `{provider}` credential capability must be a capability name (lowercase identifier), never a secret"
        ));
    }
    Ok(())
}

/// Paths are compared case-insensitively so that two declarations cannot alias
/// one file on case-insensitive filesystems.
fn unique_path(paths: &mut BTreeSet<String>, path: &ProjectPath) -> Result<(), SceneProjectError> {
    let folded = path.as_str().to_ascii_lowercase();
    if folded == STATE_DIRECTORY || folded.starts_with(&format!("{STATE_DIRECTORY}/")) {
        return invalid(format!(
            "project path `{}` is inside the reserved `{STATE_DIRECTORY}` state directory",
            path.as_str()
        ));
    }
    if !paths.insert(folded) {
        return invalid(format!(
            "project path `{}` is used more than once",
            path.as_str()
        ));
    }
    Ok(())
}
