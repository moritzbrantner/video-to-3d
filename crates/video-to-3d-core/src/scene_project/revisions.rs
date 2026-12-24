//! User revisions of a declared project: semantic corrections and scene edits.

use super::*;
use std::collections::BTreeSet;

impl SceneProjectManifest {
    /// Records user corrections of the project's semantic evidence (#72) and
    /// returns the id of the `semantic_review` operation holding them.
    ///
    /// A declared review operation receives the corrections. Otherwise one is
    /// added over the single `semantic_inventory` operation and its consumers
    /// are rewired to the reviewed inventory. The provider operation and its
    /// artifact are untouched, so a resumed build reuses detection and every
    /// unrelated stage, and recomputes only consumers of the review.
    pub fn review_semantic_inventory(
        &mut self,
        corrections: crate::semantic_review::SemanticCorrections,
    ) -> Result<String, SceneProjectError> {
        let snapshot = self.clone();
        let reviews: Vec<usize> = (0..self.operations.len())
            .filter(|&i| self.operations[i].kind == OperationKind::SemanticReview)
            .collect();
        let index = match reviews.as_slice() {
            [index] => *index,
            [] => {
                let inventories: Vec<String> = self
                    .operations
                    .iter()
                    .filter(|operation| operation.kind == OperationKind::SemanticInventory)
                    .map(|operation| operation.id.clone())
                    .collect();
                let [source] = inventories.as_slice() else {
                    return invalid(format!(
                        "corrections need exactly one semantic_inventory operation, found {}",
                        inventories.len()
                    ));
                };
                let id = self.unused_id(&format!("{source}-review"));
                let from = OperationInput::Operation(source.clone());
                for operation in &mut self.operations {
                    if operation
                        .kind
                        .allowed_upstream()
                        .contains(&OperationKind::SemanticReview)
                    {
                        for input in &mut operation.inputs {
                            if *input == from {
                                *input = OperationInput::Operation(id.clone());
                            }
                        }
                    }
                }
                self.operations.push(OperationDeclaration {
                    id,
                    kind: OperationKind::SemanticReview,
                    inputs: vec![from],
                    provider: None,
                    max_attempts: default_attempts(),
                    vocabulary: None,
                    corrections: None,
                    edits: Vec::new(),
                });
                self.operations.len() - 1
            }
            _ => return invalid("corrections need at most one semantic_review operation"),
        };
        self.operations[index].corrections = Some(corrections);
        if let Err(error) = self.validate() {
            *self = snapshot;
            return Err(error);
        }
        Ok(self.operations[index].id.clone())
    }

    /// Appends user edits of the assembled scene (#90) and returns the id of
    /// the `scene_edit` operation holding them.
    ///
    /// A declared edit operation receives the edits. Otherwise one is added
    /// over the single `scene_assembly` operation. Assembly and its ancestors
    /// keep their identity, so a resumed build reuses all reconstruction and
    /// recomputes only the edit and its consumers.
    pub fn edit_scene(
        &mut self,
        edits: Vec<crate::scene_edit::SceneEdit>,
    ) -> Result<String, SceneProjectError> {
        let snapshot = self.clone();
        let index = match self.scene_edit_index()? {
            Some(index) => index,
            None => {
                let assemblies: Vec<String> = self
                    .operations
                    .iter()
                    .filter(|operation| operation.kind == OperationKind::SceneAssembly)
                    .map(|operation| operation.id.clone())
                    .collect();
                let [source] = assemblies.as_slice() else {
                    return invalid(format!(
                        "scene edits need exactly one scene_assembly operation, found {}",
                        assemblies.len()
                    ));
                };
                let id = self.unused_id(&format!("{source}-edit"));
                self.operations.push(OperationDeclaration {
                    id,
                    kind: OperationKind::SceneEdit,
                    inputs: vec![OperationInput::Operation(source.clone())],
                    provider: None,
                    max_attempts: default_attempts(),
                    vocabulary: None,
                    corrections: None,
                    edits: Vec::new(),
                });
                self.operations.len() - 1
            }
        };
        self.operations[index].edits.extend(edits);
        if let Err(error) = self.validate() {
            *self = snapshot;
            return Err(error);
        }
        Ok(self.operations[index].id.clone())
    }

    /// Withdraws the most recent scene edit and returns the edit operation
    /// id and the withdrawn edit. The edited scene is a pure function of the
    /// remaining declaration, so the next build reproduces the earlier state.
    pub fn undo_scene_edit(
        &mut self,
    ) -> Result<(String, crate::scene_edit::SceneEdit), SceneProjectError> {
        let Some(index) = self.scene_edit_index()? else {
            return invalid("the project declares no scene_edit operation");
        };
        let operation = &mut self.operations[index];
        let edit = operation
            .edits
            .pop()
            .ok_or_else(|| SceneProjectError::Invalid("there is no scene edit to undo".into()))?;
        Ok((operation.id.clone(), edit))
    }

    fn scene_edit_index(&self) -> Result<Option<usize>, SceneProjectError> {
        let edits: Vec<usize> = (0..self.operations.len())
            .filter(|&i| self.operations[i].kind == OperationKind::SceneEdit)
            .collect();
        match edits.as_slice() {
            [] => Ok(None),
            [index] => Ok(Some(*index)),
            _ => invalid("scene edits need at most one scene_edit operation"),
        }
    }

    /// First of `base`, `base-1`, `base-2`, ... that names nothing declared.
    fn unused_id(&self, base: &str) -> String {
        let taken: BTreeSet<&str> = self
            .operations
            .iter()
            .map(|operation| operation.id.as_str())
            .chain(self.inputs.iter().map(|input| input.id.as_str()))
            .chain(
                self.provider_policy
                    .providers
                    .iter()
                    .map(|provider| provider.id.as_str()),
            )
            .chain(self.artifacts.iter().map(|artifact| artifact.id.as_str()))
            .chain(self.exports.iter().map(|export| export.id.as_str()))
            .collect();
        (0..)
            .map(|n| match n {
                0 => base.to_owned(),
                n => format!("{base}-{n}"),
            })
            .find(|id| !taken.contains(id.as_str()))
            .expect("an unused id exists")
    }
}
