//! The identity of each operation, which decides what a build can reuse.

use super::*;
use std::collections::{BTreeMap, BTreeSet};

/// Canonical identity input for one operation. Upstream operations contribute
/// their identities and media contribute their content hashes, so a change to
/// any input, provider, or revision changes exactly the affected descendants.
#[derive(Serialize)]
pub(super) struct OperationIdentityInput<'a> {
    pub(super) schema_version: u32,
    pub(super) kind: OperationKind,
    /// Built-in implementation revision and core crate version; `None` for
    /// provider operations, which are versioned by their declarations.
    pub(super) implementation: Option<(u32, &'static str)>,
    /// Declared provider followed by reachable fallbacks, in order.
    pub(super) providers: Vec<ProviderDeclaration>,
    pub(super) max_attempts: u32,
    pub(super) inputs: Vec<String>,
    /// Semantic vocabulary override; omitted otherwise, so other identities
    /// are unchanged.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) vocabulary: Option<Vec<String>>,
    /// Semantic review corrections; omitted otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) corrections: Option<&'a crate::semantic_review::SemanticCorrections>,
    /// Scene edits; omitted otherwise.
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    pub(super) edits: &'a [crate::scene_edit::SceneEdit],
}

impl SceneProjectManifest {
    /// Deterministic identity of every declared operation. Identities ignore
    /// operation ids and declaration order and depend only on kind, reachable
    /// provider declarations (id, revision, cost; not credentials), attempt bound,
    /// media hashes, and for each upstream operation its identity plus the
    /// content hash of its current recorded artifact (`pending` when none).
    /// Replacing an upstream artifact therefore invalidates its descendants.
    pub fn operation_identities(&self) -> Result<BTreeMap<String, ContentHash>, SceneProjectError> {
        self.validate()?;
        self.compute_operation_identities()
    }

    fn compute_operation_identities(
        &self,
    ) -> Result<BTreeMap<String, ContentHash>, SceneProjectError> {
        let media: BTreeMap<&str, &MediaInput> = self
            .inputs
            .iter()
            .map(|input| (input.id.as_str(), input))
            .collect();
        let mut identities: BTreeMap<String, ContentHash> = BTreeMap::new();
        for operation in topological_order(&self.operations)? {
            let mut inputs: Vec<String> = operation
                .inputs
                .iter()
                .map(|input| match input {
                    OperationInput::Media(id) => format!(
                        "media:{}:{}",
                        media[id.as_str()].content_hash.as_str(),
                        media[id.as_str()].byte_length
                    ),
                    OperationInput::Operation(id) => {
                        let identity = &identities[id];
                        // Downstream work depends on the bytes actually
                        // produced upstream, not only on how they were requested.
                        let content = self
                            .artifacts
                            .iter()
                            .find(|artifact| {
                                artifact.produced_by == *id
                                    && artifact.operation_identity == *identity
                            })
                            .map_or("pending", |artifact| artifact.content_hash.as_str());
                        format!("operation:{}:{content}", identity.as_str())
                    }
                })
                .collect();
            inputs.sort();
            let providers: Vec<ProviderDeclaration> = self
                .reachable_providers(operation)
                .into_iter()
                .map(|provider| {
                    let mut provider = provider.clone();
                    provider.capabilities.sort();
                    // The provider id is kept: it is the stable backend key that
                    // distinguishes otherwise identical declarations.
                    // Credentials select an account, not a result.
                    provider.credential_capability = None;
                    provider
                })
                .collect();
            let identity_input = OperationIdentityInput {
                schema_version: SCENE_PROJECT_SCHEMA_VERSION,
                kind: operation.kind,
                implementation: (operation.kind.execution() == OperationExecution::BuiltIn).then(
                    || {
                        (
                            operation.kind.implementation_revision(),
                            env!("CARGO_PKG_VERSION"),
                        )
                    },
                ),
                providers,
                max_attempts: operation.max_attempts,
                inputs,
                vocabulary: operation.vocabulary.clone(),
                corrections: operation.corrections.as_ref(),
                edits: &operation.edits,
            };
            let bytes = serde_json::to_vec(&identity_input)
                .map_err(|error| SceneProjectError::Malformed(error.to_string()))?;
            identities.insert(operation.id.clone(), ContentHash::of_bytes(&bytes));
        }
        Ok(identities)
    }
}

/// Deterministic topological order (ties broken by operation id). Fails on cycles.
pub(super) fn topological_order(
    operations: &[OperationDeclaration],
) -> Result<Vec<&OperationDeclaration>, SceneProjectError> {
    let by_id: BTreeMap<&str, &OperationDeclaration> = operations
        .iter()
        .map(|operation| (operation.id.as_str(), operation))
        .collect();
    let mut pending: BTreeMap<&str, usize> = BTreeMap::new();
    let mut dependents: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for operation in operations {
        let mut count = 0;
        for input in &operation.inputs {
            if let OperationInput::Operation(upstream) = input {
                if by_id.contains_key(upstream.as_str()) {
                    count += 1;
                    dependents
                        .entry(upstream.as_str())
                        .or_default()
                        .push(operation.id.as_str());
                }
            }
        }
        pending.insert(operation.id.as_str(), count);
    }
    let mut ready: BTreeSet<&str> = pending
        .iter()
        .filter(|(_, count)| **count == 0)
        .map(|(id, _)| *id)
        .collect();
    let mut order = Vec::with_capacity(operations.len());
    while let Some(id) = ready.pop_first() {
        order.push(by_id[id]);
        for dependent in dependents.get(id).into_iter().flatten() {
            let count = pending.get_mut(dependent).expect("dependent is declared");
            *count -= 1;
            if *count == 0 {
                ready.insert(dependent);
            }
        }
    }
    if order.len() != operations.len() {
        let cyclic: Vec<&str> = pending
            .iter()
            .filter(|(_, count)| **count > 0)
            .map(|(id, _)| *id)
            .collect();
        return invalid(format!(
            "operation graph contains a cycle through {}",
            cyclic.join(", ")
        ));
    }
    Ok(order)
}
