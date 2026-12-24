//! On-disk formats of the scene-project artifacts that built-in operations
//! exchange, and the native built-in executors that read and write
//! them.
//!
//! The formats are intentionally minimal and versioned so they can change
//! without migration machinery: a reader rejects any other `schema_version`,
//! and the producing operation simply runs again.
//!
//! - **Keyframes** (`ingest_video` → `keyframes`): a JSON index of sampled
//!   frames. Each frame names its source frame index, timestamp, dimensions,
//!   and a sidecar file of raw row-major RGBA8 pixels with its content hash.
//! - **Surface mesh** (`surface_mesh` → `surface_mesh`): one JSON document
//!   holding the owned [`ReconstructionEvidenceView`] (provider, scale,
//!   cameras, provenance regions, points, triangles, optional per-point
//!   attributes) plus the reference-grid site of every dense point.
//! - **Surface textures** (`texture_bake` → `surface_textures`): a JSON
//!   material manifest of the Rust-owned bake ([`bake_surface_materials`]) with
//!   one sidecar PNG (8-bit RGB) per textured reference. Sidecar files are
//!   named by the material's appearance key, so a rebuild rewrites only the
//!   references whose appearance changed.
//!
//! Recorded artifacts and receipts cover the JSON documents. Their sidecar
//! files are covered by the content hashes inside those documents: build
//! reconciliation checks them (a missing or edited sidecar invalidates the
//! artifact, so it is rebuilt) and readers verify them again on use.

mod document;
mod executor;
mod files;
mod keyframes;
mod png;
mod recorded_sidecars;
mod surface_mesh;
mod surface_textures;
mod texture_bake;

pub use executor::{
    check_scene_edits, detect_keyframe_objects, generate_object_candidates, BuiltInExecutor,
    CLEAN_PLATE_ENVIRONMENT, CLEAN_PLATE_PROTOCOL, DEFAULT_CLEAN_PLATE_SIDECAR,
    DEFAULT_GENERATION_SIDECAR, DEFAULT_SIDECAR, GENERATION_ENVIRONMENT, GENERATION_PROTOCOL,
    SIDECAR_ENVIRONMENT, SIDECAR_PROTOCOL,
};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use files::{read_verified, read_verified_with_cancel};
pub use keyframes::{
    write_keyframes_artifact, write_project_keyframes_artifact, KeyframeRecord, KeyframesArtifact,
    SampledFrame, KEYFRAMES_ARTIFACT_SCHEMA_VERSION,
};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use png::decode_png_rgb8_with_cancel;
pub use png::{is_png_rgb8, validate_png_rgb8};
pub(crate) use recorded_sidecars::recorded_sidecar_paths;
pub use recorded_sidecars::{artifact_sidecars, ArtifactSidecar};
pub use surface_mesh::{SurfaceMeshArtifact, SURFACE_MESH_ARTIFACT_SCHEMA_VERSION};
pub use surface_textures::{
    surface_material_id, surface_texture_id, SurfaceTextureFile, SurfaceTextureMaterial,
    SurfaceTexturesArtifact, MAX_TEXTURE_PIXELS, SURFACE_TEXTURES_ARTIFACT_SCHEMA_VERSION,
    SURFACE_TEXTURES_FILE,
};
pub use texture_bake::{bake_texture_artifact, texture_bake_output, TextureBakeOutcome};

#[cfg(test)]
mod tests;
