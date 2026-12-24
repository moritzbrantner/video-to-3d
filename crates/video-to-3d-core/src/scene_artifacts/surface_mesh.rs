//! The surface-mesh artifact: a validated evidence view in owned form.

use super::document::{parse_versioned_with_cancel, to_document};
use crate::{
    DenseGridSite, EvidenceCamera, EvidencePointAttributes, EvidenceScale, MeshTriangle, Point3,
    ReconstructionEvidenceView, ReconstructionProviderDescriptor, SurfaceEvidenceRegion,
    TriangleSourceCorners, RECONSTRUCTION_EVIDENCE_SCHEMA_VERSION,
};
use serde::{Deserialize, Serialize};

pub const SURFACE_MESH_ARTIFACT_SCHEMA_VERSION: u32 = 1;

/// Owned, serialized form of a validated [`ReconstructionEvidenceView`] plus
/// the reference-grid site of every dense point.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurfaceMeshArtifact {
    pub schema_version: u32,
    pub provider: ReconstructionProviderDescriptor,
    pub scale: EvidenceScale,
    pub cameras: Vec<EvidenceCamera>,
    pub regions: Vec<SurfaceEvidenceRegion>,
    pub points: Vec<Point3>,
    pub triangles: Vec<MeshTriangle>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point_attributes: Option<Vec<EvidencePointAttributes>>,
    /// Sparse pre-canonicalization corners of merged triangles; empty when no
    /// triangle was re-indexed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub triangle_sources: Vec<TriangleSourceCorners>,
    /// Lineage of the derived (clipped) points at the end of `points`; empty
    /// without derived geometry (see [`crate::DerivedVertexSource`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub derived_vertices: Vec<crate::DerivedVertexSource>,
    /// `grid_sites[i]` is the pixel of observed dense point `i` in its own
    /// reference image; parallel to the observed points. Derived points have
    /// no site of their own: consumers resolve them through their lineage.
    pub grid_sites: Vec<DenseGridSite>,
}

impl SurfaceMeshArtifact {
    /// Materialize the evidence for interchange. This is the one place the
    /// borrowed buffers are copied, because the artifact must own them.
    pub fn from_evidence(
        evidence: &ReconstructionEvidenceView<'_>,
        grid_sites: &[DenseGridSite],
    ) -> Result<Self, String> {
        // Cheap invariant first, before any buffer is copied.
        if grid_sites.len() != evidence.observed_point_count() {
            return Err(format!(
                "surface mesh artifact has {} grid sites for {} points",
                grid_sites.len(),
                evidence.observed_point_count()
            ));
        }
        evidence.validate()?;
        let artifact = Self {
            schema_version: SURFACE_MESH_ARTIFACT_SCHEMA_VERSION,
            provider: evidence.provider.clone(),
            scale: evidence.scale,
            cameras: evidence.cameras.clone(),
            regions: evidence.regions.clone(),
            points: evidence.points.to_vec(),
            triangles: evidence.triangles.to_vec(),
            point_attributes: evidence.point_attributes.map(<[_]>::to_vec),
            triangle_sources: evidence
                .triangle_sources
                .map(<[_]>::to_vec)
                .unwrap_or_default(),
            derived_vertices: evidence.derived_vertices.to_vec(),
            grid_sites: grid_sites.to_vec(),
        };
        artifact.validate()?;
        Ok(artifact)
    }

    pub fn from_json(document: &str) -> Result<Self, String> {
        Self::from_json_with_cancel(document, || Ok(()))
    }

    /// Parse and validate with cooperative polling during the evidence
    /// traversal, so a large artifact can be canceled while it is checked.
    pub(crate) fn from_json_with_cancel(
        document: &str,
        mut poll: impl FnMut() -> Result<(), String>,
    ) -> Result<Self, String> {
        let artifact: Self = parse_versioned_with_cancel(
            document,
            "surface mesh artifact",
            SURFACE_MESH_ARTIFACT_SCHEMA_VERSION,
            &mut poll,
        )?;
        artifact.validate_with_cancel(poll)?;
        Ok(artifact)
    }

    pub fn validate(&self) -> Result<(), String> {
        self.validate_with_cancel(|| Ok(()))
    }

    pub(super) fn validate_with_cancel(
        &self,
        poll: impl FnMut() -> Result<(), String>,
    ) -> Result<(), String> {
        let view = self.evidence_view();
        view.validate_with_cancel(poll)?;
        if self.grid_sites.len() != view.observed_point_count() {
            return Err(format!(
                "surface mesh artifact has {} grid sites for {} points",
                self.grid_sites.len(),
                view.observed_point_count()
            ));
        }
        Ok(())
    }

    /// Borrowed, validated evidence view over the artifact's buffers.
    pub fn evidence(&self) -> Result<ReconstructionEvidenceView<'_>, String> {
        let view = self.evidence_view();
        view.validate()?;
        Ok(view)
    }

    /// The evidence view without validating it; callers validate it once
    /// (cancel-aware where the caller is cancelable).
    pub(super) fn evidence_view(&self) -> ReconstructionEvidenceView<'_> {
        ReconstructionEvidenceView {
            schema_version: RECONSTRUCTION_EVIDENCE_SCHEMA_VERSION,
            provider: self.provider.clone(),
            scale: self.scale,
            cameras: self.cameras.clone(),
            regions: self.regions.clone(),
            points: &self.points,
            triangles: &self.triangles,
            point_attributes: self.point_attributes.as_deref(),
            triangle_sources: (!self.triangle_sources.is_empty())
                .then_some(self.triangle_sources.as_slice()),
            derived_vertices: &self.derived_vertices,
        }
    }

    pub fn to_json(&self) -> String {
        to_document(self)
    }

    /// Preserve the native pretty document/newline, validating and emitting
    /// geometry cooperatively without publishing a partial buffer.
    pub fn to_json_with_cancel(
        &self,
        mut poll: impl FnMut() -> Result<(), String>,
    ) -> Result<String, String> {
        self.validate_with_cancel(&mut poll)?;
        crate::controlled_json::to_string(self, true, true, &mut poll)
    }
}
