//! What one export reports: its counts, where accepted geometry was lost, and
//! the connectivity of the exported surface.

use crate::*;
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Serialize)]
pub struct SurfaceReport {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preview: Option<Preview>,

    pub registered_views: usize,
    pub reference_views: usize,
    pub verified_points: usize,
    pub triangles: usize,
    pub textured_triangles: usize,
    pub object_surfaces: usize,
    pub object_triangles: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub catalog: Vec<crate::object_catalog::Match>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub outlines: Vec<crate::multi_view_objects::outlines::Outline>,
    #[serde(skip)]
    pub outline_glb: Option<Vec<u8>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outline_error: Option<String>,
    #[serde(skip)]
    pub catalog_glb: Option<Vec<u8>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub catalog_error: Option<String>,
    /// Where accepted geometry was lost on its way from depth samples to the exported surface.
    pub diagnostics: SurfaceDiagnostics,
}

/// Initial camera for a standalone learned preview in its own coordinate system.
#[derive(Serialize)]
pub struct Preview {
    pub(super) anchored: bool,
    pub(super) camera: EvidenceCamera,
    pub(super) focal_pixels: f64,
    pub(super) depth: f64,
}

/// Stage funnel for one export. Counts are deterministic for identical inputs.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct SurfaceDiagnostics {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub learned_windows: Option<WindowDiagnostics>,
    /// Whether every depth map carried per-sample provider confidence.
    pub model_confidence: bool,
    /// Reference-grid depth samples checked against each supporting source view.
    pub verification: VerificationFunnel,
    pub meshing: MeshingFunnel,
    pub topology: SurfaceTopology,
    pub fusion: FusionDiagnostics,
    /// The verification check that rejected the most reference samples.
    pub dominant_rejection: Option<&'static str>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct WindowDiagnostics {
    pub batches: usize,
    pub predictions: usize,
    pub unique_frames: usize,
}

/// One reference sample is counted once per source view that attempted to verify it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct VerificationFunnel {
    pub reference_samples: usize,
    pub missing_reference_depth: usize,
    pub insufficient_parallax: usize,
    pub behind_source: usize,
    pub outside_source: usize,
    pub missing_source_depth: usize,
    pub depth_disagreement: usize,
    pub color_disagreement: usize,
    pub accepted: usize,
    /// Accepted samples that the learned provider itself scored below one half.
    /// Always zero when the provider reports no per-sample confidence.
    pub accepted_low_model_confidence: usize,
}

impl VerificationFunnel {
    pub(super) fn add(&mut self, other: &Self) {
        self.accepted_low_model_confidence += other.accepted_low_model_confidence;
        self.reference_samples += other.reference_samples;
        self.missing_reference_depth += other.missing_reference_depth;
        self.insufficient_parallax += other.insufficient_parallax;
        self.behind_source += other.behind_source;
        self.outside_source += other.outside_source;
        self.missing_source_depth += other.missing_source_depth;
        self.depth_disagreement += other.depth_disagreement;
        self.color_disagreement += other.color_disagreement;
        self.accepted += other.accepted;
    }

    pub(super) fn dominant_rejection(&self) -> Option<&'static str> {
        [
            ("missing_reference_depth", self.missing_reference_depth),
            ("insufficient_parallax", self.insufficient_parallax),
            ("behind_source", self.behind_source),
            ("outside_source", self.outside_source),
            ("missing_source_depth", self.missing_source_depth),
            ("depth_disagreement", self.depth_disagreement),
            ("color_disagreement", self.color_disagreement),
        ]
        .into_iter()
        .filter(|(_, count)| *count > 0)
        .max_by_key(|(name, count)| (*count, std::cmp::Reverse(*name)))
        .map(|(name, _)| name)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct MeshingFunnel {
    /// Depth maps available for validation, and how many were meshed as references.
    pub depth_views: usize,
    pub meshed_reference_views: usize,
    /// Unique sites tested for meshing, counted once regardless of source count.
    pub reference_sites: usize,
    pub candidate_cells: usize,
    pub rejected_discontinuities: usize,
    pub rejected_degenerate: usize,
    /// Reference samples that more than one source camera verified (meshed once).
    pub multiply_verified_samples: usize,
    pub exported_triangles: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct FusionDiagnostics {
    pub recovered_samples: usize,
    pub rejected_single_source: usize,
    pub input_triangles: usize,
    pub fused_pairs: usize,
    pub removed_duplicate_triangles: usize,
    pub remaining_overlap_triangles: usize,
    pub stitched_seam_triangles: usize,
}

/// Connectivity before the GLB encoder splits vertices at material and object boundaries.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct SurfaceTopology {
    pub islands: usize,
    /// Islands with fewer than [`SMALL_ISLAND_TRIANGLES`] triangles.
    pub small_islands: usize,
    pub small_island_triangles: usize,
    pub largest_island_triangles: usize,
    pub boundary_edges: usize,
}

pub const SMALL_ISLAND_TRIANGLES: usize = 32;

pub(super) fn surface_topology(vertex_count: usize, triangles: &[MeshTriangle]) -> SurfaceTopology {
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut parent: Vec<usize> = (0..vertex_count).collect();
    let mut edges = BTreeMap::<(usize, usize), usize>::new();
    for t in triangles {
        for (a, b) in [(t.a, t.b), (t.b, t.c), (t.c, t.a)] {
            *edges.entry((a.min(b), a.max(b))).or_default() += 1;
            let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
            if ra != rb {
                parent[ra.max(rb)] = ra.min(rb);
            }
        }
    }
    let mut sizes = BTreeMap::<usize, usize>::new();
    for t in triangles {
        *sizes.entry(root(&mut parent, t.a)).or_default() += 1;
    }
    let small = || sizes.values().filter(|&&n| n < SMALL_ISLAND_TRIANGLES);
    SurfaceTopology {
        islands: sizes.len(),
        small_islands: small().count(),
        small_island_triangles: small().sum(),
        largest_island_triangles: sizes.values().copied().max().unwrap_or(0),
        boundary_edges: edges.values().filter(|&&n| n == 1).count(),
    }
}
