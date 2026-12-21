//! Verify external geometric or learned depth against another registered view, then pass the retained
//! reference grids to the shared topology, provenance, material and GLB exporters.
use crate::multi_view::RegisteredCamera;
use crate::registered_sparse::RegisteredSparseInput;
use crate::surface_materials::{bake_verified_grids, ReferenceImage, SeamProjection};
use crate::textured_glb::{build_textured_surface, CameraProviderMetadata, GridCalibration};
use crate::*;
pub use learned::{export_learned, LearnedDepth};
use nalgebra::Vector3;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

mod learned;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DepthGrids {
    version: u32,
    stride: usize,
    /// A multiple of the source grid spacing. Omit to mesh at the supplied spacing.
    reference_stride: Option<usize>,
    maps: Vec<Grid>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Grid {
    frame: usize,
    sources: Vec<usize>,
    depth: Vec<f32>,
    // Unfiltered hypotheses from the first stereo pass. Never override geometric depth.
    photometric: Option<Vec<f32>>,
    /// Per-sample confidence in [0, 1] reported by a learned provider. It can only lower
    /// the confidence of a sample that already passed the shared cross-view checks.
    confidence: Option<Vec<f32>>,
}

impl Grid {
    fn model_confidence(&self, index: usize) -> f32 {
        self.confidence.as_ref().map_or(1., |c| c[index])
    }

    fn sample(&self, index: usize) -> f32 {
        if self.depth[index] > 0. {
            self.depth[index]
        } else {
            self.photometric.as_ref().map_or(0., |p| p[index])
        }
    }
}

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
    anchored: bool,
    camera: EvidenceCamera,
    focal_pixels: f64,
    depth: f64,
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
    fn add(&mut self, other: &Self) {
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

    fn dominant_rejection(&self) -> Option<&'static str> {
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

fn surface_topology(vertex_count: usize, triangles: &[MeshTriangle]) -> SurfaceTopology {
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

struct View<'a> {
    grid: &'a Grid,
    camera: &'a RegisteredCamera,
    image: &'a FrameInput,
}

impl View<'_> {
    fn rgb(&self, x: usize, y: usize) -> [u8; 3] {
        let offset = (y * self.image.width as usize + x) * 4;
        [
            self.image.rgba[offset],
            self.image.rgba[offset + 1],
            self.image.rgba[offset + 2],
        ]
    }
}

fn verify_patch(
    reference: &View<'_>,
    source: &View<'_>,
    stride: usize,
    reference_stride: usize,
    focal: f64,
    origin: EvidenceOrigin,
    funnel: &mut VerificationFunnel,
) -> Vec<(Point3, DenseGridSite)> {
    let width = reference.image.width as usize;
    let height = reference.image.height as usize;
    let cols = width.div_ceil(stride);
    let rows = height.div_ceil(stride);
    let cx = width as f64 / 2.0;
    let cy = height as f64 / 2.0;
    let mut points = Vec::new();
    let source_center = source.camera.camera_center();
    let ref_center = reference.camera.camera_center();
    let learned = origin == EvidenceOrigin::LearnedMultiView;
    // The learned preview only needs resolvable image displacement to test
    // consistency. Stereo still needs its stronger triangulation baseline.
    let min_parallax_cos = if learned {
        (1. / focal).atan().cos()
    } else {
        0.5_f64.to_radians().cos()
    };
    for i in 0..reference.grid.depth.len() {
        let x = (i % cols) * stride;
        let y = (i / cols) * stride;
        if !x.is_multiple_of(reference_stride) || !y.is_multiple_of(reference_stride) {
            continue;
        }
        funnel.reference_samples += 1;
        let z = reference.grid.sample(i);
        if z <= 0. {
            funnel.missing_reference_depth += 1;
            continue;
        }
        let ray = Vector3::new(
            (x as f64 + 0.5 - cx) / focal,
            (y as f64 + 0.5 - cy) / focal,
            1.,
        );
        let world = reference.camera.rotation.transpose()
            * (ray * f64::from(z) - reference.camera.translation);
        let direction = world - ref_center;
        let from_source = world - source_center;
        if direction.dot(&from_source) >= min_parallax_cos * direction.norm() * from_source.norm() {
            funnel.insufficient_parallax += 1;
            continue;
        }
        let q = source.camera.rotation * world + source.camera.translation;
        if q.z <= 0. {
            funnel.behind_source += 1;
            continue;
        }
        let u = focal * q.x / q.z + cx - 0.5;
        let v = focal * q.y / q.z + cy - 0.5;
        let col = (u / stride as f64).round() as usize;
        let row = (v / stride as f64).round() as usize;
        if !(0.0..width as f64).contains(&u)
            || !(0.0..height as f64).contains(&v)
            || col >= cols
            || row >= rows
        {
            funnel.outside_source += 1;
            continue;
        }
        let other = f64::from(source.grid.sample(row * cols + col));
        // Require an independent measurement in the source map. A foreground/background
        // transition, an unobserved pixel, or an inconsistent depth cannot create topology.
        if other <= 0. {
            funnel.missing_source_depth += 1;
            continue;
        }
        let disagreement = (other - q.z).abs() / q.z;
        // Estimates share a network, so depth agreement cannot prove geometry.
        // For the separate learned preview, bound the effect of depth error in
        // image space as well. Following the source ray back at its predicted
        // depth must return to the same grid footprint, even at wide baselines.
        let consistent = if learned {
            let at_source_depth = source_center + from_source * (other / q.z);
            let back = reference.camera.rotation * at_source_depth + reference.camera.translation;
            let error = (back.xy() / back.z - ray.xy()).norm() * focal;
            disagreement <= 0.08 && back.z > 0. && error <= reference_stride as f64
        } else {
            disagreement <= 0.02
        };
        if !consistent {
            funnel.depth_disagreement += 1;
            continue;
        }
        let [r, g, b] = reference.rgb(x, y);
        let rgb = source.rgb(
            (u.round() as usize).min(width - 1),
            (v.round() as usize).min(height - 1),
        );
        let color_error = u32::from(r.abs_diff(rgb[0]))
            + u32::from(g.abs_diff(rgb[1]))
            + u32::from(b.abs_diff(rgb[2]));
        if color_error > 105 {
            funnel.color_disagreement += 1;
            continue;
        }
        funnel.accepted += 1;
        // Both depths are model claims, so the weaker one bounds the sample.
        let model = reference
            .grid
            .model_confidence(i)
            .min(source.grid.model_confidence(row * cols + col));
        if model < 0.5 {
            funnel.accepted_low_model_confidence += 1;
        }
        points.push((
            Point3 {
                x: world.x as f32,
                y: world.y as f32,
                z: world.z as f32,
                r,
                g,
                b,
                confidence: if learned {
                    (0.5 * (1. - disagreement / 0.08)) as f32 * model
                } else {
                    (1. - disagreement) as f32
                },
            },
            DenseGridSite {
                x: x as u32,
                y: y as u32,
            },
        ));
    }
    points
}

struct VerifiedSample {
    point: Point3,
    site: DenseGridSite,
    /// Every source camera that independently verified this reference sample.
    sources: Vec<usize>,
}

/// Merge the samples each source verified into one reference grid. A sample's position comes
/// from the reference depth alone, so every verifying source agrees on it; meshing the union
/// once keeps one reference view a connected surface instead of source-wise islands (the TUM
/// diagnosis of 2026-11-21 measured 3,586 islands before, 466 after). Confidence keeps the
/// strongest agreement. Output is ordered by grid row, then column.
fn verified_union(candidates: Vec<(usize, Vec<(Point3, DenseGridSite)>)>) -> Vec<VerifiedSample> {
    let mut union = BTreeMap::<(u32, u32), VerifiedSample>::new();
    for (source, patch) in candidates {
        for (point, site) in patch {
            union
                .entry((site.y, site.x))
                .and_modify(|sample| {
                    sample.point.confidence = sample.point.confidence.max(point.confidence);
                    sample.sources.push(source);
                })
                .or_insert(VerifiedSample {
                    point,
                    site,
                    sources: vec![source],
                });
        }
    }
    union
        .into_values()
        .map(|mut sample| {
            sample.sources.sort_unstable();
            sample.sources.dedup();
            sample
        })
        .collect()
}

pub(crate) type Inventory<'a> = Option<(
    &'a crate::semantic_inventory::SemanticInventoryArtifact,
    crate::scene_project::ContentHash,
)>;

enum Source {
    Stereo,
    Learned {
        provider: ReconstructionProviderDescriptor,
        anchored: bool,
    },
}

pub fn export(
    request: &ReconstructionRequest,
    registration: RegisteredSparseInput,
    grids: DepthGrids,
    inventory: Inventory<'_>,
) -> Result<(Vec<u8>, SurfaceReport), String> {
    let sparse = registration.sparse(request)?;
    let focal = f64::from(sparse.focal_length_pixels);
    let cameras: Vec<_> = sparse
        .dense_cameras
        .iter()
        .map(|c| c.registered())
        .collect();
    export_grids(request, cameras, focal, grids, inventory, Source::Stereo)
}

fn reference_slots(count: usize, origin: EvidenceOrigin) -> Vec<usize> {
    const LIMIT: usize = 36;
    if count > LIMIT && origin == EvidenceOrigin::LearnedMultiView {
        // Match the single-pass provider's uniform selection, including both endpoints.
        return (0..LIMIT)
            .map(|i| ((i * (count - 1)) as f64 / (LIMIT - 1) as f64).round_ties_even() as usize)
            .collect();
    }
    (0..count).step_by(count.div_ceil(LIMIT).max(1)).collect()
}

fn export_grids(
    request: &ReconstructionRequest,
    cameras: Vec<RegisteredCamera>,
    focal: f64,
    grids: DepthGrids,
    inventory: Inventory<'_>,
    source: Source,
) -> Result<(Vec<u8>, SurfaceReport), String> {
    let width = request.frames[0].width;
    let height = request.frames[0].height;
    let (provider, origin, authority, camera_provider) = match source {
        Source::Stereo => (
            ReconstructionProviderDescriptor::new(
                "colmap-patch-match",
                ReconstructionProviderClass::GeometricMultiView,
                Some("4.2.1".into()),
            )?,
            EvidenceOrigin::GeometricMultiView,
            EvidenceCameraAuthority::RegisteredGeometry,
            Some(CameraProviderMetadata {
                id: "colmap".into(),
                version: "4.2.1".into(),
            }),
        ),
        Source::Learned { provider, anchored } => (
            provider,
            EvidenceOrigin::LearnedMultiView,
            EvidenceCameraAuthority::ProviderEstimated,
            anchored.then(|| CameraProviderMetadata {
                id: "colmap".into(),
                version: "4.2.1".into(),
            }),
        ),
    };
    let reference_stride = grids.reference_stride.unwrap_or(grids.stride);
    if grids.version != 1
        || !(2..=64).contains(&grids.stride)
        || !(grids.stride..=64).contains(&reference_stride)
        || !reference_stride.is_multiple_of(grids.stride)
        || grids.maps.len() < 3
        || grids.maps.len() > cameras.len()
    {
        return Err("incompatible depth grid version, spacing or registered camera count".into());
    }
    let evidence_cameras = cameras
        .iter()
        .map(|c| EvidenceCamera {
            frame_index: c.frame_index,
            authority,
            rotation: std::array::from_fn(|i| c.rotation[(i / 3, i % 3)] as f32),
            translation: [
                c.translation.x as f32,
                c.translation.y as f32,
                c.translation.z as f32,
            ],
            confidence: None,
            median_reprojection_error_pixels: None,
        })
        .collect();
    // Bind the estimated poses to their provider before any cross-view tests.
    let poses = ReconstructionEvidenceView::new(
        provider,
        EvidenceScale::ArbitraryMonocular,
        evidence_cameras,
        vec![],
        &[],
        &[],
    )?;
    let length = (width as usize).div_ceil(grids.stride) * (height as usize).div_ceil(grids.stride);
    let mut views = BTreeMap::new();
    for grid in &grids.maps {
        let camera = cameras
            .iter()
            .find(|c| c.frame_index == grid.frame)
            .ok_or("unregistered depth map")?;
        if grid.depth.len() != length
            || grid.depth.iter().any(|z| !z.is_finite() || *z < 0.)
            || grid
                .photometric
                .as_ref()
                .is_some_and(|p| p.len() != length || p.iter().any(|z| !z.is_finite() || *z < 0.))
            || grid.confidence.as_ref().is_some_and(|c| {
                origin != EvidenceOrigin::LearnedMultiView
                    || c.len() != length
                    || c.iter().any(|v| !(0.0..=1.0).contains(v))
            })
            || grid.confidence.is_some() != grids.maps[0].confidence.is_some()
            || grid.sources.len() > 4
            || grid.sources.contains(&grid.frame)
            || views
                .insert(
                    grid.frame,
                    View {
                        grid,
                        camera,
                        image: &request.frames[grid.frame],
                    },
                )
                .is_some()
        {
            return Err("invalid depth map or reference view".into());
        }
    }
    let mut points = Vec::new();
    let mut sites = Vec::new();
    let mut triangles = Vec::new();
    let mut regions = Vec::new();
    let mut references = Vec::new();
    let mut cancel = || false;
    let mut control = ReconstructionControl::new(&mut cancel);
    let mut diagnostics = SurfaceDiagnostics::default();
    diagnostics.meshing.depth_views = views.len();
    diagnostics.model_confidence = grids.maps.iter().all(|g| g.confidence.is_some());
    // Keep the export bounded while covering the camera path. The adjacent views still
    // supply depth validation even when their own reference grid is not meshed.
    let references_by_index: Vec<_> = views.values().collect();
    for index in reference_slots(views.len(), origin) {
        let reference = references_by_index[index];
        diagnostics.meshing.reference_sites += (width as usize).div_ceil(reference_stride)
            * (height as usize).div_ceil(reference_stride);
        let mut candidates = Vec::new();
        for &source in &reference.grid.sources {
            let other = views.get(&source).ok_or("depth source is unregistered")?;
            let mut funnel = VerificationFunnel::default();
            let patch = verify_patch(
                reference,
                other,
                grids.stride,
                reference_stride,
                focal,
                origin,
                &mut funnel,
            );
            diagnostics.verification.add(&funnel);
            candidates.push((source, patch));
        }
        let previous_len = triangles.len();
        let mut union = verified_union(candidates);
        // Where geometric filtering left a hole, require independent agreement in two
        // other views. Repeating a camera id does not add a vote.
        let cols = (width as usize).div_ceil(grids.stride);
        union.retain(|sample| {
            let i = (sample.site.y as usize / grids.stride) * cols
                + sample.site.x as usize / grids.stride;
            if reference.grid.depth[i] > 0. {
                return true;
            }
            if sample.sources.len() < 2 {
                diagnostics.fusion.rejected_single_source += 1;
                return false;
            }
            diagnostics.fusion.recovered_samples += 1;
            true
        });
        diagnostics.meshing.multiply_verified_samples += union
            .iter()
            .filter(|sample| sample.sources.len() > 1)
            .count();
        if !union.is_empty() {
            let p: Vec<_> = union.iter().map(|sample| sample.point).collect();
            let g: Vec<_> = union.iter().map(|sample| sample.site).collect();
            let stats = DenseStats {
                attempted: true,
                reference_frame: Some(reference.grid.frame),
                grid_stride: reference_stride,
                ..Default::default()
            };
            let mesh = crate::mesh::reconstruct_dense_mesh_with_control(
                &p,
                &g,
                &stats,
                &cameras,
                width,
                height,
                focal,
                &mut control,
            );
            let meshing = &mut diagnostics.meshing;
            meshing.candidate_cells += mesh.stats.candidate_cells;
            meshing.rejected_discontinuities += mesh.stats.rejected_discontinuities;
            meshing.rejected_degenerate += mesh.stats.rejected_degenerate;
            let start = points.len();
            let mut indices = vec![None; p.len()];
            // Provenance names exactly the cameras that verified a retained vertex.
            let mut sources = BTreeSet::new();
            for mut face in mesh.triangles {
                for corner in [&mut face.a, &mut face.b, &mut face.c] {
                    let i = *corner;
                    *corner = *indices[i].get_or_insert_with(|| {
                        let index = points.len();
                        points.push(p[i]);
                        sites.push(g[i]);
                        sources.extend(&union[i].sources);
                        index
                    });
                }
                triangles.push(face);
            }
            if points.len() > start {
                regions.push(SurfaceEvidenceRegion {
                    origin,
                    reference_frame: Some(reference.grid.frame),
                    source_frames: sources.into_iter().collect(),
                    points: EvidenceRange::new(start, points.len() - start),
                });
            }
        }
        if triangles.len() == previous_len {
            continue;
        }
        references.push(ReferenceImage {
            frame_index: reference.grid.frame,
            width,
            height,
            rgba: &reference.image.rgba,
        });
    }
    if triangles.is_empty() {
        return Err("Depth provider produced no cross-view verified surface triangles".into());
    }
    diagnostics.meshing.meshed_reference_views = references.len();
    diagnostics.fusion.input_triangles = triangles.len();
    diagnostics.dominant_rejection = diagnostics.verification.dominant_rejection();
    let evidence = ReconstructionEvidenceView::new(
        poses.provider,
        poses.scale,
        poses.cameras,
        regions,
        &points,
        &triangles,
    )?;
    let groups = crate::surface_fusion::PatchGroups::from_evidence(&evidence, &mut control)?;
    let ReconstructionEvidenceView {
        provider,
        scale,
        cameras: evidence_cameras,
        regions,
        ..
    } = evidence;
    let merge = groups.merge_grid_patches(&mut points, &mut triangles, &mut control)?;
    diagnostics.fusion.fused_pairs = merge.fused_pairs;
    diagnostics.fusion.removed_duplicate_triangles = merge.removed_duplicate_triangles;
    diagnostics.fusion.remaining_overlap_triangles = merge.remaining_overlap_triangles;
    diagnostics.fusion.stitched_seam_triangles = merge.stitched_seam_triangles;
    diagnostics.meshing.exported_triangles = triangles.len();
    diagnostics.topology = surface_topology(points.len(), &triangles);
    let evidence = ReconstructionEvidenceView::new(
        provider,
        scale,
        evidence_cameras,
        regions,
        &points,
        &triangles,
    )?
    .with_triangle_sources(&merge.triangle_sources)?;
    let bake = bake_verified_grids(
        &evidence,
        &sites,
        &references,
        Some(SeamProjection {
            focal_pixels: focal as f32,
        }),
    )?;
    let mut catalog = Vec::new();
    let mut outlines = Vec::new();
    let mut scene = crate::textured_glb::outlines::OutlineScene::default();
    let mut outline_status = Ok(());
    let partition = inventory
        .clone()
        .map(|(inventory, hash)| {
            crate::object_surface::partition_with_matches(
                &evidence,
                inventory,
                hash,
                [width, height],
                Some(focal as f32),
                |object, views, points, partition, has_faces| {
                    let (outline, patch) = crate::multi_view_objects::outlines::extract(
                        object, views, points, request,
                    );
                    if let Some(patch) = patch {
                        if outline_status.is_ok() {
                            outline_status = scene.push(&outline, patch, &mut control);
                        }
                    }
                    outlines.push(outline);
                    if !has_faces {
                        return;
                    }
                    catalog.push(crate::object_catalog::match_object(
                        object, views, points, partition, &evidence, request,
                    ));
                },
            )
        })
        .transpose()?;
    let mut surface = build_textured_surface(
        &evidence,
        &bake,
        None,
        partition.as_ref(),
        camera_provider.as_ref(),
        Some(GridCalibration {
            source_image_size: [width, height],
            focal_pixels: focal,
        }),
        &mut control,
    )?;
    let preview = if origin == EvidenceOrigin::LearnedMultiView {
        let region = evidence
            .regions
            .iter()
            .max_by_key(|r| r.points.count)
            .ok_or("learned preview lacks a supported reference")?;
        let camera = evidence
            .cameras
            .iter()
            .find(|c| Some(c.frame_index) == region.reference_frame)
            .ok_or("learned preview lacks a camera")?;
        let r = camera.rotation;
        let mut depths: Vec<_> = points[region.points.start..][..region.points.count]
            .iter()
            .map(|p| r[6] * p.x + r[7] * p.y + r[8] * p.z + camera.translation[2])
            .filter(|z| z.is_finite() && *z > 0.)
            .collect();
        depths.sort_by(f32::total_cmp);
        let depth = *depths
            .get(depths.len() / 2)
            .ok_or("learned surface is behind its camera")?;
        Some(Preview {
            anchored: camera_provider.is_some(),
            camera: camera.clone(),
            focal_pixels: focal,
            depth: f64::from(depth),
        })
    } else {
        None
    };
    let bytes = surface.pack(&mut control)?;
    let (catalog_glb, catalog_error) = match surface.catalog(&catalog, &mut control) {
        Ok(glb) => (glb, None),
        Err(error) => (None, Some(error)),
    };
    let (outline_glb, outline_error) = match outline_status.and_then(|()| {
        scene.finish(
            &evidence,
            inventory,
            GridCalibration {
                source_image_size: [width, height],
                focal_pixels: focal,
            },
            &mut control,
        )
    }) {
        Ok(glb) => (glb, None),
        Err(error) => (None, Some(error)),
    };
    let report = SurfaceReport {
        outline_glb,
        outline_error,
        outlines,
        catalog,
        catalog_glb,
        catalog_error,
        preview,
        registered_views: cameras.len(),
        reference_views: references.len(),
        verified_points: points.len(),
        triangles: triangles.len(),
        textured_triangles: bake.textured_triangles(),
        object_surfaces: partition.as_ref().map_or(0, |part| {
            part.groups
                .iter()
                .flatten()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
        }),
        object_triangles: partition
            .as_ref()
            .map_or(0, |part| part.groups.iter().flatten().count()),
        diagnostics,
    };
    Ok((bytes, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Matrix3;

    #[test]
    fn sources_verifying_one_sample_share_one_vertex() {
        let sample = |x: u32, y: u32, confidence: f32| {
            (
                Point3 {
                    x: x as f32,
                    y: y as f32,
                    z: 5.,
                    r: 1,
                    g: 2,
                    b: 3,
                    confidence,
                },
                DenseGridSite { x, y },
            )
        };
        // Source 7 verified the left half of a 3x2 grid, source 3 the right half; they overlap
        // in the middle column.
        let union = verified_union(vec![
            (
                7,
                vec![
                    sample(0, 0, 0.9),
                    sample(4, 0, 0.9),
                    sample(0, 4, 0.9),
                    sample(4, 4, 0.9),
                ],
            ),
            (
                3,
                vec![
                    sample(4, 0, 0.95),
                    sample(8, 0, 0.95),
                    sample(4, 4, 0.8),
                    sample(8, 4, 0.95),
                ],
            ),
        ]);
        let sites: Vec<_> = union.iter().map(|s| (s.site.x, s.site.y)).collect();
        assert_eq!(sites, [(0, 0), (4, 0), (8, 0), (0, 4), (4, 4), (8, 4)]);
        let sources: Vec<_> = union.iter().map(|s| s.sources.clone()).collect();
        assert_eq!(
            sources,
            [vec![7], vec![3, 7], vec![3], vec![7], vec![3, 7], vec![3]]
        );
        // The strongest verification survives; the position is the reference depth either way.
        assert_eq!(union[1].point.confidence, 0.95);
        assert_eq!(union[4].point.confidence, 0.9);

        // Meshed once, both halves form one island; meshed per source they would be two.
        let cameras = [0, 3, 7].map(|frame_index| RegisteredCamera {
            frame_index,
            rotation: nalgebra::Matrix3::identity(),
            translation: Vector3::zeros(),
        });
        let points: Vec<_> = union
            .iter()
            .map(|s| Point3 {
                x: (s.site.x as f32 + 0.5 - 6.) / 20. * 5.,
                y: (s.site.y as f32 + 0.5 - 4.) / 20. * 5.,
                ..s.point
            })
            .collect();
        let sites: Vec<_> = union.iter().map(|s| s.site).collect();
        let stats = DenseStats {
            attempted: true,
            reference_frame: Some(0),
            grid_stride: 4,
            ..Default::default()
        };
        let mut cancel = || false;
        let mesh = crate::mesh::reconstruct_dense_mesh_with_control(
            &points,
            &sites,
            &stats,
            &cameras,
            12,
            8,
            20.,
            &mut ReconstructionControl::new(&mut cancel),
        );
        assert_eq!(mesh.triangles.len(), 4);
        assert_eq!(surface_topology(points.len(), &mesh.triangles).islands, 1);
    }

    #[test]
    fn plane_requires_agreeing_depth_color_and_camera_baseline() {
        let frame = FrameInput {
            width: 24,
            height: 16,
            rgba: vec![100; 24 * 16 * 4],
        };
        let other_color = FrameInput {
            width: 24,
            height: 16,
            rgba: vec![200; 24 * 16 * 4],
        };
        let first = RegisteredCamera {
            frame_index: 0,
            rotation: Matrix3::identity(),
            translation: Vector3::zeros(),
        };
        let second = RegisteredCamera {
            frame_index: 1,
            rotation: Matrix3::identity(),
            translation: Vector3::new(-1., 0., 0.),
        };
        let map = Grid {
            frame: 0,
            sources: vec![1],
            depth: vec![5.; 24],
            photometric: None,
            confidence: None,
        };
        let wrong = Grid {
            frame: 1,
            sources: vec![0],
            depth: vec![8.; 24],
            // A matching hypothesis cannot overrule contradictory geometric measurements.
            photometric: Some(vec![5.; 24]),
            confidence: None,
        };
        let reference = View {
            camera: &first,
            grid: &map,
            image: &frame,
        };
        let source = View {
            camera: &second,
            grid: &map,
            image: &frame,
        };
        let mut funnel = VerificationFunnel::default();
        assert_eq!(
            verify_patch(
                &reference,
                &source,
                4,
                4,
                20.,
                EvidenceOrigin::GeometricMultiView,
                &mut funnel
            )
            .len(),
            20
        );
        // The one-pixel baseline shifts a column of samples out of the source image.
        assert_eq!(
            funnel,
            VerificationFunnel {
                reference_samples: 24,
                outside_source: 4,
                accepted: 20,
                ..Default::default()
            }
        );
        let coarse = verify_patch(
            &reference,
            &source,
            4,
            8,
            20.,
            EvidenceOrigin::GeometricMultiView,
            &mut VerificationFunnel::default(),
        );
        assert_eq!(coarse.len(), 4);
        assert!(coarse
            .iter()
            .all(|(_, site)| site.x % 8 == 0 && site.y % 8 == 0));
        for (rejected, expected) in [
            (
                View {
                    grid: &wrong,
                    ..source
                },
                "depth_disagreement",
            ),
            (
                View {
                    image: &other_color,
                    ..source
                },
                "color_disagreement",
            ),
            (
                View {
                    camera: &first,
                    ..source
                },
                "insufficient_parallax",
            ),
        ] {
            let mut funnel = VerificationFunnel::default();
            assert!(verify_patch(
                &reference,
                &rejected,
                4,
                4,
                20.,
                EvidenceOrigin::GeometricMultiView,
                &mut funnel
            )
            .is_empty());
            assert_eq!(funnel.accepted, 0);
            assert_eq!(funnel.dominant_rejection(), Some(expected));
        }
    }

    #[test]
    fn model_confidence_weakens_but_never_admits_learned_samples() {
        let frame = FrameInput {
            width: 24,
            height: 16,
            rgba: vec![100; 24 * 16 * 4],
        };
        let first = RegisteredCamera {
            frame_index: 0,
            rotation: Matrix3::identity(),
            translation: Vector3::zeros(),
        };
        let second = RegisteredCamera {
            frame_index: 1,
            rotation: Matrix3::identity(),
            translation: Vector3::new(-1., 0., 0.),
        };
        let grid = |frame, depth: f32, confidence: f32| Grid {
            frame,
            sources: vec![1 - frame],
            depth: vec![depth; 24],
            photometric: None,
            confidence: Some(vec![confidence; 24]),
        };
        let verify = |reference: &Grid, source: &Grid| {
            let mut funnel = VerificationFunnel::default();
            let points = verify_patch(
                &View {
                    camera: &first,
                    grid: reference,
                    image: &frame,
                },
                &View {
                    camera: &second,
                    grid: source,
                    image: &frame,
                },
                4,
                4,
                20.,
                EvidenceOrigin::LearnedMultiView,
                &mut funnel,
            );
            (points, funnel)
        };
        let (trusted, funnel) = verify(&grid(0, 5., 1.), &grid(1, 5., 1.));
        assert_eq!(funnel.accepted_low_model_confidence, 0);
        // The weaker of the two depth claims bounds every accepted sample.
        let (doubted, low) = verify(&grid(0, 5., 1.), &grid(1, 5., 0.25));
        assert_eq!((low.accepted, low.accepted_low_model_confidence), (20, 20));
        assert_eq!(trusted.len(), doubted.len());
        for ((a, _), (b, _)) in trusted.iter().zip(&doubted) {
            assert_eq!((a.x, a.y, a.z), (b.x, b.y, b.z));
            assert_eq!(b.confidence, 0.25 * a.confidence);
        }
        // Full confidence cannot rescue contradictory depth.
        let (rejected, funnel) = verify(&grid(0, 5., 1.), &grid(1, 8., 1.));
        assert!(rejected.is_empty());
        assert_eq!(funnel.dominant_rejection(), Some("depth_disagreement"));
    }

    #[test]
    fn topology_counts_islands_and_open_boundaries() {
        let face = |a, b, c| MeshTriangle {
            a,
            b,
            c,
            confidence: 1.,
        };
        // A two-triangle quad, plus the same quad meshed again from another reference view
        // with its own vertices: the duplicate is a separate island, not a joined surface.
        let triangles = [face(0, 1, 2), face(1, 3, 2), face(4, 5, 6), face(5, 7, 6)];
        let topology = surface_topology(8, &triangles);
        assert_eq!(
            topology,
            SurfaceTopology {
                islands: 2,
                small_islands: 2,
                small_island_triangles: 4,
                largest_island_triangles: 2,
                boundary_edges: 8,
            }
        );
        let large: Vec<_> = (0..SMALL_ISLAND_TRIANGLES)
            .map(|i| face(i, i + 1, i + 2))
            .collect();
        let topology = surface_topology(SMALL_ISLAND_TRIANGLES + 2, &large);
        assert_eq!((topology.islands, topology.small_islands), (1, 0));
        assert_eq!(topology.largest_island_triangles, SMALL_ISLAND_TRIANGLES);
    }
}
