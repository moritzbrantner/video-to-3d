use serde::{
    de::{Deserializer, SeqAccess, Visitor},
    Deserialize, Serialize,
};
use std::fmt;
use video_to_3d_core::coarse_collision::{CoarseCollider, CoarseColliderOptions};
use video_to_3d_core::geometry_confidence::{GeometryConfidenceField, GeometryConfidenceSummary};
use video_to_3d_core::input_readiness::{assess_readiness, SamplingMetadata};
use video_to_3d_core::navigation::NavigationReport;
use video_to_3d_core::surface_materials::{
    bake_surface_materials_with_seams, AppearanceInvalidation, RecordedAppearance, ReferenceImage,
    SeamProjection, SurfaceMaterialBake,
};
use video_to_3d_core::textured_glb::{
    encode_textured_glb_with_camera_provider, CameraProviderMetadata,
};
use video_to_3d_core::{
    classic_reference_patch_regions, evaluate_relative_depth, reconstruct_browser,
    BootstrapDiagnosis, CalibratedPairStats, CameraPipelineState, CameraPose, DenseGridSite,
    DenseReferencePatchStats, DenseStats, DerivedVertexSource, EvidenceCamera,
    EvidencePointAttributes, EvidenceScale, FrameInput, LearnedDepthCamera, MeshStats,
    MeshTriangle, MultiViewStats, PairStats, Point3, ReconstructionEvidenceView,
    ReconstructionOptions, ReconstructionProviderDescriptor, ReconstructionRequest,
    RegisteredViewStats, RelativeDepthFrame, RevisitStats, SeedCandidateStats,
    TriangleSourceCorners,
};
use wasm_bindgen::prelude::*;

#[derive(Deserialize)]
struct WasmFrameInput {
    width: u32,
    height: u32,
    #[serde(deserialize_with = "deserialize_byte_buffer")]
    rgba: Vec<u8>,
}

#[derive(Deserialize)]
struct WasmReconstructionRequest {
    frames: Vec<WasmFrameInput>,
    #[serde(default)]
    options: ReconstructionOptions,
}

#[derive(Deserialize)]
struct WasmLearnedDepthCamera {
    frame_index: usize,
    rotation: [f32; 9],
    translation: [f32; 3],
}

#[derive(Deserialize)]
struct WasmRelativeDepthFrameInput {
    frame_index: usize,
    width: usize,
    height: usize,
    #[serde(deserialize_with = "deserialize_byte_buffer")]
    values_f32_le: Vec<u8>,
}

#[derive(Deserialize)]
struct WasmRelativeDepthEvaluationRequest {
    focal_pixels: f32,
    cameras: Vec<WasmLearnedDepthCamera>,
    dense_point_count: usize,
    #[serde(deserialize_with = "deserialize_byte_buffer")]
    dense_points_f32_le: Vec<u8>,
    frames: Vec<WasmRelativeDepthFrameInput>,
}

struct ByteBuffer(Vec<u8>);

impl Serialize for ByteBuffer {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_bytes(&self.0)
    }
}

#[derive(Serialize)]
struct PackedDensePointBuffer {
    values_f32_le: ByteBuffer,
    rgb: ByteBuffer,
    length: usize,
}

#[derive(Serialize)]
struct PackedDenseGridSiteBuffer {
    xy_u32_le: ByteBuffer,
    length: usize,
}

/// Per-point `(reciprocal_consistency, depth_margin)` pairs, parallel to the dense points.
#[derive(Serialize)]
struct PackedDensePointAttributeBuffer {
    values_f32_le: ByteBuffer,
    length: usize,
}

#[derive(Serialize)]
struct PackedMeshTriangleBuffer {
    indices_u32_le: ByteBuffer,
    confidence_f32_le: ByteBuffer,
    /// Pre-canonicalization corners of merged triangles as `(triangle, a, b, c)`
    /// little-endian `u32` quads, sorted by triangle; empty when none.
    sources_u32_le: ByteBuffer,
    /// Lineage of the derived (clipped) points that follow the observed dense
    /// points, as `(point, source_triangle, a, b, c)` little-endian `u32`
    /// quintuples in point order; empty when none.
    derived_u32_le: ByteBuffer,
    /// The derived points' world barycentric weights, three little-endian
    /// `f64` per record.
    derived_barycentric_f64_le: ByteBuffer,
    length: usize,
}

#[derive(Serialize)]
struct WasmBrowserReconstructionResult<'a> {
    sparse_camera_provider: Option<CameraProviderMetadata>,
    cameras: &'a [CameraPose],
    points: &'a [Point3],
    dense_points: PackedDensePointBuffer,
    dense_grid_sites: PackedDenseGridSiteBuffer,
    dense_point_attributes: PackedDensePointAttributeBuffer,
    dense: &'a DenseStats,
    mesh_triangles: PackedMeshTriangleBuffer,
    mesh: &'a MeshStats,
    pairs: &'a [PairStats],
    calibrated_pair: &'a Option<CalibratedPairStats>,
    multi_view: &'a MultiViewStats,
    revisits: &'a RevisitStats,
    registered_views: &'a [RegisteredViewStats],
    seed_candidates: &'a [SeedCandidateStats],
    bootstrap: &'a BootstrapDiagnosis,
    warnings: &'a [String],
    camera_state: &'a CameraPipelineState,
    accepted_camera_evidence: &'a [EvidenceCamera],
    geometry_confidence: &'a GeometryConfidenceField,
    geometry_confidence_summary: &'a GeometryConfidenceSummary,
    collision: &'a CoarseCollider,
    navigation: &'a NavigationReport,
}

#[cfg(feature = "boundary-benchmark")]
#[derive(Serialize)]
struct GeometryBenchmarkObjectPayload {
    dense_points: Vec<Point3>,
    mesh_triangles: Vec<MeshTriangle>,
}

#[cfg(feature = "boundary-benchmark")]
#[derive(Serialize)]
struct GeometryBenchmarkPackedPayload {
    dense_points: PackedDensePointBuffer,
    mesh_triangles: PackedMeshTriangleBuffer,
}

fn deserialize_byte_buffer<'de, D>(deserializer: D) -> Result<Vec<u8>, D::Error>
where
    D: Deserializer<'de>,
{
    struct ByteVisitor;

    impl<'de> Visitor<'de> for ByteVisitor {
        type Value = Vec<u8>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a byte buffer or byte sequence")
        }

        fn visit_byte_buf<E>(self, bytes: Vec<u8>) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Ok(bytes)
        }

        fn visit_bytes<E>(self, bytes: &[u8]) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Ok(bytes.to_vec())
        }

        fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let mut bytes = Vec::with_capacity(sequence.size_hint().unwrap_or(0));
            while let Some(byte) = sequence.next_element::<u8>()? {
                bytes.push(byte);
            }
            Ok(bytes)
        }
    }

    // serde-wasm-bindgen maps Uint8Array/ArrayBuffer to visit_byte_buf, which
    // performs one bulk copy instead of iterating through every JavaScript value.
    // visit_seq preserves the legacy number[] request shape for compatibility.
    deserializer.deserialize_byte_buf(ByteVisitor)
}

impl From<WasmReconstructionRequest> for ReconstructionRequest {
    fn from(request: WasmReconstructionRequest) -> Self {
        Self {
            frames: request
                .frames
                .into_iter()
                .map(|frame| FrameInput {
                    width: frame.width,
                    height: frame.height,
                    rgba: frame.rgba,
                })
                .collect(),
            options: request.options,
        }
    }
}

fn browser_serializer() -> serde_wasm_bindgen::Serializer {
    // Preserve the established plain-object / null shape, but unlike the
    // json_compatible preset keep explicit byte buffers as Uint8Array values.
    serde_wasm_bindgen::Serializer::new()
        .serialize_missing_as_null(true)
        .serialize_maps_as_objects(true)
}

fn pack_dense_points(points: &[Point3]) -> PackedDensePointBuffer {
    let mut values_f32_le = Vec::with_capacity(points.len() * 4 * size_of::<f32>());
    let mut rgb = Vec::with_capacity(points.len() * 3);
    for point in points {
        values_f32_le.extend_from_slice(&point.x.to_le_bytes());
        values_f32_le.extend_from_slice(&point.y.to_le_bytes());
        values_f32_le.extend_from_slice(&point.z.to_le_bytes());
        values_f32_le.extend_from_slice(&point.confidence.to_le_bytes());
        rgb.extend_from_slice(&[point.r, point.g, point.b]);
    }
    PackedDensePointBuffer {
        values_f32_le: ByteBuffer(values_f32_le),
        rgb: ByteBuffer(rgb),
        length: points.len(),
    }
}

fn pack_dense_grid_sites(sites: &[DenseGridSite]) -> PackedDenseGridSiteBuffer {
    let mut xy_u32_le = Vec::with_capacity(sites.len() * 2 * size_of::<u32>());
    for site in sites {
        xy_u32_le.extend_from_slice(&site.x.to_le_bytes());
        xy_u32_le.extend_from_slice(&site.y.to_le_bytes());
    }
    PackedDenseGridSiteBuffer {
        xy_u32_le: ByteBuffer(xy_u32_le),
        length: sites.len(),
    }
}

fn pack_dense_point_attributes(
    attributes: &[EvidencePointAttributes],
) -> PackedDensePointAttributeBuffer {
    let mut values_f32_le = Vec::with_capacity(attributes.len() * 2 * size_of::<f32>());
    for attribute in attributes {
        values_f32_le.extend_from_slice(&attribute.reciprocal_consistency.to_le_bytes());
        values_f32_le.extend_from_slice(&attribute.depth_margin.to_le_bytes());
    }
    PackedDensePointAttributeBuffer {
        values_f32_le: ByteBuffer(values_f32_le),
        length: attributes.len(),
    }
}

fn pack_mesh_triangles(
    triangles: &[MeshTriangle],
    sources: &[TriangleSourceCorners],
    derived: &[DerivedVertexSource],
    point_count: usize,
) -> Result<PackedMeshTriangleBuffer, JsValue> {
    let transport = |value: usize| {
        u32::try_from(value).map_err(|_| {
            JsValue::from_str(
                "failed to serialize reconstruction: triangle source exceeds browser transport range",
            )
        })
    };
    let mut sources_u32_le = Vec::with_capacity(sources.len() * 4 * size_of::<u32>());
    for source in sources {
        for value in [source.triangle].into_iter().chain(source.corners) {
            sources_u32_le.extend_from_slice(&transport(value)?.to_le_bytes());
        }
    }
    let mut derived_u32_le = Vec::with_capacity(derived.len() * 5 * size_of::<u32>());
    let mut derived_barycentric_f64_le = Vec::with_capacity(derived.len() * 3 * size_of::<f64>());
    for record in derived {
        for value in [record.point_index, record.source_triangle]
            .into_iter()
            .chain(record.source_corners)
        {
            derived_u32_le.extend_from_slice(&transport(value)?.to_le_bytes());
        }
        for weight in record.barycentric {
            derived_barycentric_f64_le.extend_from_slice(&weight.to_le_bytes());
        }
    }
    let mut indices_u32_le = Vec::with_capacity(triangles.len() * 3 * size_of::<u32>());
    let mut confidence_f32_le = Vec::with_capacity(triangles.len() * size_of::<f32>());
    for triangle in triangles {
        for index in [triangle.a, triangle.b, triangle.c] {
            if index >= point_count {
                return Err(JsValue::from_str(
                    "failed to serialize reconstruction: mesh triangle references a missing dense point",
                ));
            }
            let index = u32::try_from(index).map_err(|_| {
                JsValue::from_str(
                    "failed to serialize reconstruction: dense point index exceeds browser transport range",
                )
            })?;
            indices_u32_le.extend_from_slice(&index.to_le_bytes());
        }
        confidence_f32_le.extend_from_slice(&triangle.confidence.to_le_bytes());
    }
    Ok(PackedMeshTriangleBuffer {
        indices_u32_le: ByteBuffer(indices_u32_le),
        confidence_f32_le: ByteBuffer(confidence_f32_le),
        sources_u32_le: ByteBuffer(sources_u32_le),
        derived_u32_le: ByteBuffer(derived_u32_le),
        derived_barycentric_f64_le: ByteBuffer(derived_barycentric_f64_le),
        length: triangles.len(),
    })
}

fn decode_f32_le(bytes: &[u8], label: &str) -> Result<Vec<f32>, JsValue> {
    if !bytes.len().is_multiple_of(size_of::<f32>()) {
        return Err(JsValue::from_str(&format!(
            "invalid {label}: byte length is not divisible by four"
        )));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect())
}

fn unpack_dense_points(bytes: &[u8], point_count: usize) -> Result<Vec<Point3>, JsValue> {
    let values = decode_f32_le(bytes, "dense learned-evaluation point buffer")?;
    if values.len() != point_count * 4 {
        return Err(JsValue::from_str(
            "invalid learned-depth evaluation: dense-point buffer length is inconsistent",
        ));
    }
    Ok(values
        .as_chunks::<4>()
        .0
        .iter()
        .map(|values| Point3 {
            x: values[0],
            y: values[1],
            z: values[2],
            confidence: values[3],
            r: 0,
            g: 0,
            b: 0,
        })
        .collect())
}

#[cfg(feature = "boundary-benchmark")]
fn benchmark_point(index: usize) -> Point3 {
    Point3 {
        x: index as f32 * 0.001,
        y: (index % 97) as f32 * 0.003,
        z: 1.0 + (index % 31) as f32 * 0.002,
        confidence: 0.75 + (index % 20) as f32 * 0.01,
        r: (index % 251) as u8,
        g: ((index * 3) % 251) as u8,
        b: ((index * 7) % 251) as u8,
    }
}

#[cfg(feature = "boundary-benchmark")]
fn benchmark_triangle(index: usize, point_count: usize) -> MeshTriangle {
    let a = index % point_count;
    MeshTriangle {
        a,
        b: (a + 1) % point_count,
        c: (a + 2) % point_count,
        confidence: 0.8 + (index % 10) as f32 * 0.01,
    }
}

#[cfg(feature = "boundary-benchmark")]
fn validate_geometry_benchmark_counts(point_count: u32) -> Result<usize, JsValue> {
    let point_count = point_count as usize;
    if point_count < 3 {
        return Err(JsValue::from_str(
            "geometry boundary benchmark requires at least three points",
        ));
    }
    Ok(point_count)
}

#[cfg(feature = "boundary-benchmark")]
#[wasm_bindgen]
pub fn benchmark_object_geometry_result(
    point_count: u32,
    triangle_count: u32,
) -> Result<JsValue, JsValue> {
    let point_count = validate_geometry_benchmark_counts(point_count)?;
    let triangle_count = triangle_count as usize;
    let payload = GeometryBenchmarkObjectPayload {
        dense_points: (0..point_count).map(benchmark_point).collect(),
        mesh_triangles: (0..triangle_count)
            .map(|index| benchmark_triangle(index, point_count))
            .collect(),
    };
    let serializer = serde_wasm_bindgen::Serializer::json_compatible();
    payload.serialize(&serializer).map_err(|error| {
        JsValue::from_str(&format!("failed to serialize geometry benchmark: {error}"))
    })
}

#[cfg(feature = "boundary-benchmark")]
#[wasm_bindgen]
pub fn benchmark_packed_geometry_result(
    point_count: u32,
    triangle_count: u32,
) -> Result<JsValue, JsValue> {
    let point_count = validate_geometry_benchmark_counts(point_count)?;
    let triangle_count = triangle_count as usize;
    let points: Vec<_> = (0..point_count).map(benchmark_point).collect();
    let triangles: Vec<_> = (0..triangle_count)
        .map(|index| benchmark_triangle(index, point_count))
        .collect();
    let payload = GeometryBenchmarkPackedPayload {
        dense_points: pack_dense_points(&points),
        mesh_triangles: pack_mesh_triangles(&triangles, &[], &[], points.len())?,
    };
    let serializer = browser_serializer();
    payload.serialize(&serializer).map_err(|error| {
        JsValue::from_str(&format!(
            "failed to serialize packed geometry benchmark: {error}"
        ))
    })
}

#[wasm_bindgen]
pub fn evaluate_relative_depth_evidence(value: JsValue) -> Result<JsValue, JsValue> {
    let request: WasmRelativeDepthEvaluationRequest = serde_wasm_bindgen::from_value(value)
        .map_err(|error| {
            JsValue::from_str(&format!(
                "invalid learned-depth evaluation request: {error}"
            ))
        })?;
    let dense_points =
        unpack_dense_points(&request.dense_points_f32_le, request.dense_point_count)?;
    let cameras: Vec<_> = request
        .cameras
        .into_iter()
        .map(|camera| LearnedDepthCamera {
            frame_index: camera.frame_index,
            rotation: camera.rotation,
            translation: camera.translation,
        })
        .collect();
    let decoded_frames: Vec<_> = request
        .frames
        .iter()
        .map(|frame| {
            let values = decode_f32_le(&frame.values_f32_le, "relative-depth frame buffer")?;
            if values.len() != frame.width * frame.height {
                return Err(JsValue::from_str(
                    "invalid learned-depth evaluation: frame buffer dimensions are inconsistent",
                ));
            }
            Ok(values)
        })
        .collect::<Result<_, _>>()?;
    let frames: Vec<_> = request
        .frames
        .iter()
        .zip(decoded_frames.iter())
        .map(|(frame, values)| RelativeDepthFrame {
            frame_index: frame.frame_index,
            width: frame.width,
            height: frame.height,
            values,
        })
        .collect();
    let evaluation =
        evaluate_relative_depth(&cameras, &dense_points, request.focal_pixels, &frames);
    let serializer = browser_serializer();
    evaluation.serialize(&serializer).map_err(|error| {
        JsValue::from_str(&format!(
            "failed to serialize learned-depth evaluation: {error}"
        ))
    })
}

#[derive(Deserialize)]
struct WasmReadinessRequest {
    frames: Vec<WasmFrameInput>,
    metadata: SamplingMetadata,
}

/// Check the imported inventory with the same contract used by the native provider.
#[wasm_bindgen]
pub fn validate_semantic_inventory(value: JsValue) -> Result<(), JsValue> {
    let inventory: video_to_3d_core::semantic_inventory::SemanticInventoryArtifact =
        serde_wasm_bindgen::from_value(value)
            .map_err(|error| JsValue::from_str(&format!("invalid object detections: {error}")))?;
    inventory
        .validate()
        .map_err(|error| JsValue::from_str(&error))
}

/// The default room vocabulary the semantic providers prompt with (#60).
#[wasm_bindgen]
pub fn default_semantic_vocabulary() -> Vec<String> {
    video_to_3d_core::semantic_inventory::default_room_vocabulary()
}

/// Build the versioned semantic inventory from in-browser per-frame
/// detections (#214, a JSON `FrameDetectionRequest`): core links tracks,
/// records gaps and validates. Returns the artifact JSON.
#[wasm_bindgen]
pub fn semantic_inventory_from_frame_detections(request: &str) -> Result<String, JsValue> {
    video_to_3d_core::semantic_inventory::frame_detections_document(request)
        .map_err(|error| JsValue::from_str(&error))
}

/// Apply user corrections (a JSON list of `SemanticCorrection`) to provider
/// object detections with the core review semantics (#72). Returns JSON
/// `[corrections, inventory]`: the versioned corrections document, bound to
/// the detections it corrects, and the reviewed inventory document.
#[wasm_bindgen]
pub fn review_semantic_inventory(
    inventory: &str,
    corrections: &str,
) -> Result<Vec<String>, JsValue> {
    let (corrections, inventory) =
        video_to_3d_core::semantic_review::review_documents(inventory, corrections)
            .map_err(|error| JsValue::from_str(&error))?;
    Ok(vec![corrections, inventory])
}

/// Measure reconstruction readiness of sampled frames (core-owned evidence).
#[wasm_bindgen]
pub fn assess_input_readiness(value: JsValue) -> Result<JsValue, JsValue> {
    let request: WasmReadinessRequest = serde_wasm_bindgen::from_value(value)
        .map_err(|error| JsValue::from_str(&format!("invalid readiness request: {error}")))?;
    let frames: Vec<FrameInput> = request
        .frames
        .into_iter()
        .map(|frame| FrameInput {
            width: frame.width,
            height: frame.height,
            rgba: frame.rgba,
        })
        .collect();
    let report =
        assess_readiness(&frames, &request.metadata).map_err(|error| JsValue::from_str(&error))?;
    let serializer = browser_serializer();
    report
        .serialize(&serializer)
        .map_err(|error| JsValue::from_str(&format!("failed to serialize readiness: {error}")))
}

#[wasm_bindgen]
pub fn reconstruct_sequence(value: JsValue) -> Result<JsValue, JsValue> {
    let request: WasmReconstructionRequest = serde_wasm_bindgen::from_value(value)
        .map_err(|error| JsValue::from_str(&format!("invalid reconstruction request: {error}")))?;
    let request = ReconstructionRequest::from(request);
    let result = reconstruct_browser(&request).map_err(|error| JsValue::from_str(&error))?;
    serialize_browser_result(&result, None)
}

#[wasm_bindgen]
pub fn reconstruct_sequence_with_registered_geometry(
    value: JsValue,
    geometry: JsValue,
) -> Result<JsValue, JsValue> {
    let request: WasmReconstructionRequest =
        serde_wasm_bindgen::from_value(value).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let geometry =
        serde_wasm_bindgen::from_value(geometry).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let result = video_to_3d_core::registered_sparse::reconstruct_browser_with_registered_geometry(
        &request.into(),
        geometry,
    )
    .map_err(|e| JsValue::from_str(&e))?;
    serialize_browser_result(
        &result,
        Some(CameraProviderMetadata {
            id: "colmap".into(),
            version: video_to_3d_core::registered_sparse::COLMAP_VERSION.into(),
        }),
    )
}

fn serialize_browser_result(
    result: &video_to_3d_core::BrowserReconstructionResult,
    sparse_camera_provider: Option<CameraProviderMetadata>,
) -> Result<JsValue, JsValue> {
    let reconstruction = &result.reconstruction;
    let evidence = ReconstructionEvidenceView::from_classic(reconstruction)
        .map_err(|error| JsValue::from_str(&error))?;
    let payload = WasmBrowserReconstructionResult {
        sparse_camera_provider,
        cameras: &reconstruction.cameras,
        points: &reconstruction.points,
        dense_points: pack_dense_points(&reconstruction.dense_points),
        dense_grid_sites: pack_dense_grid_sites(&reconstruction.dense_grid_sites),
        dense_point_attributes: pack_dense_point_attributes(&reconstruction.dense_point_attributes),
        dense: &reconstruction.dense,
        mesh_triangles: pack_mesh_triangles(
            &reconstruction.mesh_triangles,
            &reconstruction.mesh_triangle_sources,
            &reconstruction.mesh_derived_vertices,
            reconstruction.dense_points.len(),
        )?,
        mesh: &reconstruction.mesh,
        pairs: &reconstruction.pairs,
        calibrated_pair: &reconstruction.calibrated_pair,
        multi_view: &reconstruction.multi_view,
        revisits: &reconstruction.revisits,
        registered_views: &reconstruction.registered_views,
        seed_candidates: &reconstruction.seed_candidates,
        bootstrap: &reconstruction.bootstrap,
        warnings: &reconstruction.warnings,
        camera_state: &result.camera_state,
        accepted_camera_evidence: &evidence.cameras,
        geometry_confidence: &result.geometry_confidence,
        geometry_confidence_summary: &result.geometry_confidence_summary,
        collision: &result.collision,
        navigation: &result.navigation,
    };
    let serializer = browser_serializer();
    payload
        .serialize(&serializer)
        .map_err(|error| JsValue::from_str(&format!("failed to serialize reconstruction: {error}")))
}

#[derive(Deserialize)]
struct WasmReferencePatch {
    reference_frame: usize,
    source_frames: Vec<usize>,
    primary_start: usize,
    primary_points: usize,
    completion_start: usize,
    completed_points: usize,
}

#[derive(Deserialize)]
struct WasmReferenceImage {
    frame_index: usize,
    width: u32,
    height: u32,
    #[serde(deserialize_with = "deserialize_byte_buffer")]
    rgba: Vec<u8>,
}

#[derive(Deserialize)]
struct WasmSurfaceMaterialRequest {
    dense_point_count: usize,
    #[serde(deserialize_with = "deserialize_byte_buffer")]
    dense_points_f32_le: Vec<u8>,
    #[serde(deserialize_with = "deserialize_byte_buffer")]
    dense_rgb: Vec<u8>,
    #[serde(deserialize_with = "deserialize_byte_buffer")]
    dense_grid_sites_u32_le: Vec<u8>,
    /// Optional `(reciprocal_consistency, depth_margin)` pairs per dense point. Empty or
    /// absent leaves the confidence field on the combined point-confidence factor.
    #[serde(default, deserialize_with = "deserialize_byte_buffer")]
    dense_point_attributes_f32_le: Vec<u8>,
    #[serde(deserialize_with = "deserialize_byte_buffer")]
    triangle_indices_u32_le: Vec<u8>,
    #[serde(deserialize_with = "deserialize_byte_buffer")]
    triangle_confidence_f32_le: Vec<u8>,
    /// Optional `(triangle, a, b, c)` quads of pre-canonicalization corners, as
    /// returned in the reconstruction's mesh-triangle buffer. Empty or absent
    /// means every triangle's support is given by its current corners.
    #[serde(default, deserialize_with = "deserialize_byte_buffer")]
    triangle_sources_u32_le: Vec<u8>,
    /// Optional derived-vertex lineage, as returned in the reconstruction's
    /// mesh-triangle buffer: `(point, source_triangle, a, b, c)` `u32`
    /// quintuples and three `f64` barycentric weights per record. Empty or
    /// absent means every dense point is observed.
    #[serde(default, deserialize_with = "deserialize_byte_buffer")]
    derived_u32_le: Vec<u8>,
    #[serde(default, deserialize_with = "deserialize_byte_buffer")]
    derived_barycentric_f64_le: Vec<u8>,
    reference_patches: Vec<WasmReferencePatch>,
    cameras: Vec<EvidenceCamera>,
    reference_images: Vec<WasmReferenceImage>,
    /// Focal length of the accepted cameras; without it no seam triangle is
    /// textured.
    #[serde(default)]
    seam_focal_pixels: Option<f32>,
    #[serde(default)]
    previous_appearance: Vec<RecordedAppearance>,
    #[serde(default)]
    semantic_inventory: Option<String>,
    #[serde(default)]
    camera_provider: Option<CameraProviderMetadata>,
}

#[derive(Serialize)]
struct WasmSurfaceMaterialResult<'a> {
    glb: ByteBuffer,
    bake: &'a SurfaceMaterialBake,
    invalidation: AppearanceInvalidation,
    appearance: Vec<RecordedAppearance>,
    collision: &'a CoarseCollider,
    diagnostic: String,
}

fn decode_u32_le(bytes: &[u8], label: &str) -> Result<Vec<u32>, JsValue> {
    if !bytes.len().is_multiple_of(size_of::<u32>()) {
        return Err(JsValue::from_str(&format!(
            "invalid {label}: byte length is not divisible by four"
        )));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| u32::from_le_bytes(*chunk))
        .collect())
}

/// Bake accepted reference appearance into a self-contained textured GLB.
/// Adapter only: the request carries the browser's packed copies of the
/// accepted reconstruction, and the core rebuilds and validates the same
/// provider-neutral evidence view before baking.
#[wasm_bindgen]
pub fn bake_textured_surface(value: JsValue) -> Result<JsValue, JsValue> {
    let request: WasmSurfaceMaterialRequest =
        serde_wasm_bindgen::from_value(value).map_err(|error| {
            JsValue::from_str(&format!("invalid surface material request: {error}"))
        })?;
    let mut points = unpack_dense_points(&request.dense_points_f32_le, request.dense_point_count)?;
    if request.dense_rgb.len() != points.len() * 3 {
        return Err(JsValue::from_str(
            "invalid surface material request: dense color buffer length is inconsistent",
        ));
    }
    for (point, rgb) in points.iter_mut().zip(request.dense_rgb.as_chunks::<3>().0) {
        (point.r, point.g, point.b) = (rgb[0], rgb[1], rgb[2]);
    }
    let sites = decode_u32_le(&request.dense_grid_sites_u32_le, "dense grid-site buffer")?
        .as_chunks::<2>()
        .0
        .iter()
        .map(|xy| DenseGridSite { x: xy[0], y: xy[1] })
        .collect::<Vec<_>>();
    let indices = decode_u32_le(&request.triangle_indices_u32_le, "mesh triangle buffer")?;
    let confidence = decode_f32_le(
        &request.triangle_confidence_f32_le,
        "mesh confidence buffer",
    )?;
    if indices.len() != confidence.len() * 3 {
        return Err(JsValue::from_str(
            "invalid surface material request: triangle index and confidence buffers disagree",
        ));
    }
    let triangles = indices
        .as_chunks::<3>()
        .0
        .iter()
        .zip(&confidence)
        .map(|(corners, confidence)| MeshTriangle {
            a: corners[0] as usize,
            b: corners[1] as usize,
            c: corners[2] as usize,
            confidence: *confidence,
        })
        .collect::<Vec<_>>();
    let patches = request
        .reference_patches
        .into_iter()
        .map(|patch| DenseReferencePatchStats {
            reference_frame: patch.reference_frame,
            source_frames: patch.source_frames,
            primary_start: patch.primary_start,
            primary_points: patch.primary_points,
            completion_start: patch.completion_start,
            completed_points: patch.completed_points,
            ..DenseReferencePatchStats::default()
        })
        .collect::<Vec<_>>();
    let attributes = decode_f32_le(
        &request.dense_point_attributes_f32_le,
        "dense point attribute buffer",
    )?
    .as_chunks::<2>()
    .0
    .iter()
    .map(|pair| EvidencePointAttributes {
        reciprocal_consistency: pair[0],
        depth_margin: pair[1],
    })
    .collect::<Vec<_>>();
    if request.dense_point_attributes_f32_le.len() != attributes.len() * 2 * size_of::<f32>() {
        return Err(JsValue::from_str(
            "invalid surface material request: dense point attribute buffer holds an incomplete pair",
        ));
    }
    let derived_values = decode_u32_le(&request.derived_u32_le, "derived vertex buffer")?;
    if !request
        .derived_barycentric_f64_le
        .len()
        .is_multiple_of(size_of::<f64>())
    {
        return Err(JsValue::from_str(
            "invalid surface material request: derived barycentric buffer byte length is not divisible by eight",
        ));
    }
    let weights: Vec<f64> = request
        .derived_barycentric_f64_le
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| f64::from_le_bytes(*chunk))
        .collect();
    if !derived_values.len().is_multiple_of(5) || derived_values.len() / 5 * 3 != weights.len() {
        return Err(JsValue::from_str(
            "invalid surface material request: derived vertex buffers hold incomplete records",
        ));
    }
    let derived = derived_values
        .as_chunks::<5>()
        .0
        .iter()
        .zip(weights.as_chunks::<3>().0)
        .map(|(record, weights)| DerivedVertexSource {
            point_index: record[0] as usize,
            source_triangle: record[1] as usize,
            source_corners: [record[2] as usize, record[3] as usize, record[4] as usize],
            barycentric: *weights,
        })
        .collect::<Vec<_>>();
    // The core validates the lineage against the shared points.
    let mut evidence = ReconstructionEvidenceView::new_with_derived_vertices(
        ReconstructionProviderDescriptor::classic(),
        EvidenceScale::ArbitraryMonocular,
        request.cameras,
        classic_reference_patch_regions(&patches),
        &points,
        &triangles,
        &derived,
    )
    .map_err(|error| JsValue::from_str(&error))?;
    if !request.dense_point_attributes_f32_le.is_empty() {
        // The core validates the count and range against the shared points.
        evidence = evidence
            .with_point_attributes(&attributes)
            .map_err(|error| JsValue::from_str(&error))?;
    }
    let source_values = decode_u32_le(&request.triangle_sources_u32_le, "triangle source buffer")?;
    if !source_values.len().is_multiple_of(4) {
        return Err(JsValue::from_str(
            "invalid surface material request: triangle source buffer holds an incomplete quad",
        ));
    }
    let sources = source_values
        .as_chunks::<4>()
        .0
        .iter()
        .map(|quad| TriangleSourceCorners {
            triangle: quad[0] as usize,
            corners: [quad[1] as usize, quad[2] as usize, quad[3] as usize],
        })
        .collect::<Vec<_>>();
    // The core validates order, bounds and coincidence with the current corners.
    evidence = evidence
        .with_triangle_sources(&sources)
        .map_err(|error| JsValue::from_str(&error))?;
    let images = request
        .reference_images
        .iter()
        .map(|image| ReferenceImage {
            frame_index: image.frame_index,
            width: image.width,
            height: image.height,
            rgba: &image.rgba,
        })
        .collect::<Vec<_>>();
    let seam_projection = request
        .seam_focal_pixels
        .map(|focal_pixels| SeamProjection { focal_pixels });
    let bake = bake_surface_materials_with_seams(&evidence, &sites, &images, seam_projection)
        .map_err(|error| JsValue::from_str(&error))?;
    let confidence = GeometryConfidenceField::from_evidence(&evidence);
    let collider =
        CoarseCollider::from_evidence(&evidence, &confidence, CoarseColliderOptions::default());
    let partition = request
        .semantic_inventory
        .as_ref()
        .map(|document| {
            let inventory =
                video_to_3d_core::semantic_inventory::SemanticInventoryArtifact::from_json(
                    document,
                )?;
            // All accepted cameras share the browser sampling geometry. A run without
            // reference images has no observed mesh patch to attribute.
            let dimensions = images
                .first()
                .map_or([0, 0], |image| [image.width, image.height]);
            video_to_3d_core::object_surface::partition_object_surfaces(
                &evidence,
                &inventory,
                video_to_3d_core::scene_project::ContentHash::of_bytes(document.as_bytes()),
                dimensions,
                request.seam_focal_pixels,
            )
        })
        .transpose()
        .map_err(|error| JsValue::from_str(&error))?;
    let glb = encode_textured_glb_with_camera_provider(
        &evidence,
        &bake,
        Some(&collider),
        partition.as_ref(),
        request.camera_provider.as_ref(),
    )
    .map_err(|error| JsValue::from_str(&error))?;
    let invalidation = bake.invalidation_against(&request.previous_appearance);
    let mut diagnostic = bake.diagnostic();
    if !request.previous_appearance.is_empty() {
        diagnostic = format!("{diagnostic} {}", invalidation.diagnostic());
    }
    if let Some(partition) = partition {
        diagnostic = format!("{diagnostic} {}", partition.diagnostic());
    }
    let diagnostic = format!("{diagnostic} {}", collider.diagnostic());
    let payload = WasmSurfaceMaterialResult {
        glb: ByteBuffer(glb),
        bake: &bake,
        invalidation,
        appearance: bake.recorded_appearance(),
        collision: &collider,
        diagnostic,
    };
    let serializer = browser_serializer();
    payload.serialize(&serializer).map_err(|error| {
        JsValue::from_str(&format!(
            "failed to serialize surface material bake: {error}"
        ))
    })
}
