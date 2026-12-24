//! What a manifest can declare: quality modes, operation and artifact kinds, and
//! the rules that connect them.

use serde::{Deserialize, Serialize};

/// Declared quality mode. Modes only gate which operation kinds may be declared;
/// they never change the behavior of an operation that is declared.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualityMode {
    /// Fast local reconstruction and coarse outputs.
    Preview,
    /// Learned escalation, scene decomposition, and usable completion.
    Standard,
    /// Expensive provider escalation and higher-quality representations.
    Production,
}

/// Kind of a declared build operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperationKind {
    IngestVideo,
    SparseReconstruction,
    DenseReconstruction,
    SurfaceMesh,
    LearnedReconstruction,
    SceneDecomposition,
    GenerativeCompletion,
    TextureBake,
    SplatOptimization,
    SceneAssembly,
    /// Semantic inventory evidence over the browser keyframes (#60): labeled
    /// boxes, masks and tracks from a local segmentation provider. Evidence
    /// only; no geometry or camera producer consumes it.
    SemanticInventory,
    /// Stable scene-object identities and motion classes (#61) over semantic
    /// evidence, localized read-only with the accepted cameras and surface.
    ObjectIdentity,
    /// Cross-view consistency of every identified object's masks (#62).
    ObjectMasks,
    /// Multi-view reference packages of identified objects (#63).
    ObjectReferences,
    /// Clean-plate references of representative views with the packaged
    /// objects removed by a local inpainting provider (#64). Generated
    /// appearance; never camera evidence.
    CleanPlate,
    /// Generated candidate meshes of packaged objects from a local
    /// image-to-3D provider (#68). Candidate evidence; never scene authority.
    ObjectGeneration,
    /// Scene transforms and support contact of generated object candidates
    /// (#69), from observed evidence; read-only.
    ObjectPlacement,
    /// Optional user corrections of semantic evidence in sampled source
    /// frames (#72): a reviewed semantic inventory derived from the provider
    /// inventory, which stays recorded unchanged.
    SemanticReview,
    /// User edits of the assembled scene against object identities (#90):
    /// an edited assembled scene derived from the upstream one, which stays
    /// recorded unchanged.
    SceneEdit,
}

/// Whether an operation runs the built-in Rust pipeline or a declared provider.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperationExecution {
    /// Built-in, deterministic, local; a provider must not be declared.
    BuiltIn,
    /// Requires a declared provider from the provider policy.
    Provider,
}

impl OperationKind {
    pub const ALL: [OperationKind; 19] = [
        Self::IngestVideo,
        Self::SparseReconstruction,
        Self::DenseReconstruction,
        Self::SurfaceMesh,
        Self::LearnedReconstruction,
        Self::SceneDecomposition,
        Self::GenerativeCompletion,
        Self::TextureBake,
        Self::SplatOptimization,
        Self::SceneAssembly,
        Self::SemanticInventory,
        Self::ObjectIdentity,
        Self::ObjectMasks,
        Self::ObjectReferences,
        Self::CleanPlate,
        Self::ObjectGeneration,
        Self::ObjectPlacement,
        Self::SemanticReview,
        Self::SceneEdit,
    ];

    /// Lowest quality mode in which this operation may be declared.
    pub fn minimum_quality(self) -> QualityMode {
        match self {
            Self::IngestVideo
            | Self::SparseReconstruction
            | Self::DenseReconstruction
            | Self::SurfaceMesh
            | Self::SceneAssembly
            | Self::SceneEdit => QualityMode::Preview,
            Self::LearnedReconstruction
            | Self::SceneDecomposition
            | Self::GenerativeCompletion
            | Self::TextureBake
            | Self::SemanticInventory
            | Self::ObjectIdentity
            | Self::ObjectMasks
            | Self::ObjectReferences
            | Self::CleanPlate
            | Self::ObjectGeneration
            | Self::ObjectPlacement
            | Self::SemanticReview => QualityMode::Standard,
            Self::SplatOptimization => QualityMode::Production,
        }
    }

    pub fn execution(self) -> OperationExecution {
        match self {
            Self::LearnedReconstruction
            | Self::SceneDecomposition
            | Self::GenerativeCompletion
            | Self::SplatOptimization
            | Self::SemanticInventory
            | Self::CleanPlate
            | Self::ObjectGeneration => OperationExecution::Provider,
            _ => OperationExecution::BuiltIn,
        }
    }

    /// Artifact kind this operation produces.
    pub fn output(self) -> ArtifactKind {
        match self {
            Self::IngestVideo => ArtifactKind::Keyframes,
            Self::SparseReconstruction => ArtifactKind::SparseReconstruction,
            Self::DenseReconstruction => ArtifactKind::DenseEvidence,
            Self::SurfaceMesh => ArtifactKind::SurfaceMesh,
            Self::LearnedReconstruction => ArtifactKind::LearnedEvidence,
            Self::SceneDecomposition => ArtifactKind::SceneDecomposition,
            Self::GenerativeCompletion => ArtifactKind::GenerativeCompletion,
            Self::TextureBake => ArtifactKind::SurfaceTextures,
            Self::SplatOptimization => ArtifactKind::SplatField,
            Self::SceneAssembly => ArtifactKind::AssembledScene,
            Self::SemanticInventory => ArtifactKind::SemanticInventory,
            Self::ObjectIdentity => ArtifactKind::ObjectIdentity,
            Self::ObjectMasks => ArtifactKind::ObjectMasks,
            Self::ObjectReferences => ArtifactKind::ObjectReferences,
            Self::CleanPlate => ArtifactKind::CleanPlates,
            Self::ObjectGeneration => ArtifactKind::GeneratedObjects,
            Self::ObjectPlacement => ArtifactKind::ObjectPlacements,
            Self::SemanticReview => ArtifactKind::SemanticInventory,
            Self::SceneEdit => ArtifactKind::AssembledScene,
        }
    }

    /// Upstream operation kinds this operation may consume. `IngestVideo` is the
    /// only operation that consumes source media and consumes nothing else.
    pub fn allowed_upstream(self) -> &'static [OperationKind] {
        use OperationKind::*;
        match self {
            IngestVideo => &[],
            SparseReconstruction => &[IngestVideo],
            DenseReconstruction => &[IngestVideo, SparseReconstruction, LearnedReconstruction],
            SurfaceMesh => &[DenseReconstruction, LearnedReconstruction],
            LearnedReconstruction => &[IngestVideo, SparseReconstruction],
            SceneDecomposition => &[IngestVideo, SparseReconstruction],
            GenerativeCompletion => &[
                IngestVideo,
                SparseReconstruction,
                SurfaceMesh,
                SceneDecomposition,
            ],
            TextureBake => &[IngestVideo, SurfaceMesh],
            SemanticInventory => &[IngestVideo, SparseReconstruction],
            SemanticReview => &[SemanticInventory],
            SceneEdit => &[SceneAssembly],
            ObjectIdentity => &[
                SemanticInventory,
                SemanticReview,
                SparseReconstruction,
                SurfaceMesh,
            ],
            ObjectMasks => &[
                SemanticInventory,
                SemanticReview,
                ObjectIdentity,
                SparseReconstruction,
                SurfaceMesh,
            ],
            ObjectReferences => &[
                SemanticInventory,
                SemanticReview,
                ObjectIdentity,
                ObjectMasks,
                SparseReconstruction,
                SurfaceMesh,
            ],
            CleanPlate => &[
                IngestVideo,
                SemanticInventory,
                SemanticReview,
                ObjectReferences,
            ],
            ObjectGeneration => &[
                IngestVideo,
                SemanticInventory,
                SemanticReview,
                ObjectReferences,
            ],
            ObjectPlacement => &[
                SemanticInventory,
                SemanticReview,
                ObjectIdentity,
                ObjectReferences,
                ObjectGeneration,
                SparseReconstruction,
                SurfaceMesh,
            ],
            SplatOptimization => &[IngestVideo, SparseReconstruction, DenseReconstruction],
            SceneAssembly => &[
                SparseReconstruction,
                DenseReconstruction,
                SurfaceMesh,
                LearnedReconstruction,
                SceneDecomposition,
                GenerativeCompletion,
                TextureBake,
                SplatOptimization,
            ],
        }
    }

    /// Revision of the built-in implementation of this operation kind. Bump
    /// it whenever the built-in semantics change so previously recorded
    /// artifacts become stale. Provider operations are versioned by their
    /// provider declaration instead.
    pub fn implementation_revision(self) -> u32 {
        match self {
            // 3: GLB exports carry all accepted camera poses for reference comparison.
            Self::TextureBake => 3,
            // 3: overlap seams are clipped with derived-vertex lineage (#137).
            Self::SurfaceMesh => 3,
            // 7: incomplete incremental maps can recover supported views with calibrated global SfM.
            Self::SparseReconstruction => 7,
            // 3: adapt plane sweep density to sparse image coverage and memory.
            Self::DenseReconstruction => 3,
            // 2: native classic stages and canonical observed-environment assembly.
            Self::SceneAssembly => 2,
            // 2: separate isolated inconsistent observations from long stationary tracks.
            Self::ObjectIdentity => 2,
            // 5: recover the exact generated-object keyframes for RGB patch depth fitting.
            Self::ObjectPlacement => 5,
            _ => 1,
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::IngestVideo => "ingest_video",
            Self::SparseReconstruction => "sparse_reconstruction",
            Self::DenseReconstruction => "dense_reconstruction",
            Self::SurfaceMesh => "surface_mesh",
            Self::LearnedReconstruction => "learned_reconstruction",
            Self::SceneDecomposition => "scene_decomposition",
            Self::GenerativeCompletion => "generative_completion",
            Self::TextureBake => "texture_bake",
            Self::SplatOptimization => "splat_optimization",
            Self::SceneAssembly => "scene_assembly",
            Self::SemanticInventory => "semantic_inventory",
            Self::ObjectIdentity => "object_identity",
            Self::ObjectMasks => "object_masks",
            Self::ObjectReferences => "object_references",
            Self::CleanPlate => "clean_plate",
            Self::ObjectGeneration => "object_generation",
            Self::ObjectPlacement => "object_placement",
            Self::SemanticReview => "semantic_review",
            Self::SceneEdit => "scene_edit",
        }
    }
}

/// Kind of a scene artifact produced by an operation. Source media is not an
/// artifact kind, so it can never be named in a cloud-upload allowlist.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactKind {
    Keyframes,
    SparseReconstruction,
    DenseEvidence,
    SurfaceMesh,
    LearnedEvidence,
    SceneDecomposition,
    GenerativeCompletion,
    SurfaceTextures,
    SplatField,
    AssembledScene,
    SemanticInventory,
    ObjectIdentity,
    ObjectMasks,
    ObjectReferences,
    CleanPlates,
    GeneratedObjects,
    ObjectPlacements,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportFormat {
    WebBundle,
    Glb,
}
