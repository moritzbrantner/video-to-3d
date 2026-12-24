//! The rules every provider's evidence passes before it can be used.

use super::*;

pub(super) fn validate_cameras(
    provider: &ReconstructionProviderDescriptor,
    cameras: &[EvidenceCamera],
    poll: &mut impl FnMut() -> Result<(), String>,
) -> Result<(), String> {
    let mut frames = HashSet::with_capacity(cameras.len());
    for (index, camera) in cameras.iter().enumerate() {
        if index % 1024 == 0 {
            poll()?;
        }
        if !frames.insert(camera.frame_index) {
            return Err(format!(
                "reconstruction evidence contains duplicate camera frame {}",
                camera.frame_index
            ));
        }
        if !matches!(
            provider.class,
            ReconstructionProviderClass::GeometricMultiView
        ) && !matches!(camera.authority, EvidenceCameraAuthority::ProviderEstimated)
        {
            return Err(format!(
                "reconstruction evidence provider {} ({:?}) cannot claim {:?} camera authority for frame {}",
                provider.id, provider.class, camera.authority, camera.frame_index
            ));
        }
        if camera
            .rotation
            .iter()
            .chain(camera.translation.iter())
            .any(|value| !value.is_finite())
        {
            return Err(format!(
                "reconstruction evidence camera {} contains a non-finite pose",
                camera.frame_index
            ));
        }
        if camera
            .confidence
            .is_some_and(|value| !value.is_finite() || !(0.0..=1.0).contains(&value))
        {
            return Err(format!(
                "reconstruction evidence camera {} has invalid confidence",
                camera.frame_index
            ));
        }
        if camera
            .median_reprojection_error_pixels
            .is_some_and(|value| !value.is_finite() || value < 0.0)
        {
            return Err(format!(
                "reconstruction evidence camera {} has invalid reprojection error",
                camera.frame_index
            ));
        }
    }
    Ok(())
}

pub(super) fn validate_points(
    points: &[Point3],
    poll: &mut impl FnMut() -> Result<(), String>,
) -> Result<(), String> {
    for (index, point) in points.iter().enumerate() {
        if index % 1024 == 0 {
            poll()?;
        }
        if !point.x.is_finite()
            || !point.y.is_finite()
            || !point.z.is_finite()
            || !point.confidence.is_finite()
            || !(0.0..=1.0).contains(&point.confidence)
        {
            return Err(format!(
                "reconstruction evidence point {index} contains invalid geometry/confidence"
            ));
        }
    }
    Ok(())
}

pub(super) fn validate_point_attributes(
    provider: &ReconstructionProviderDescriptor,
    attributes: &[EvidencePointAttributes],
    point_count: usize,
    poll: &mut impl FnMut() -> Result<(), String>,
) -> Result<(), String> {
    if matches!(
        provider.class,
        ReconstructionProviderClass::GenerativeCompletion
    ) {
        return Err(format!(
            "reconstruction evidence provider {} ({:?}) cannot claim reciprocal or depth-margin point attributes",
            provider.id, provider.class
        ));
    }
    if attributes.len() != point_count {
        return Err(format!(
            "reconstruction evidence point attributes cover {} of {point_count} dense points",
            attributes.len()
        ));
    }
    for (index, attribute) in attributes.iter().enumerate() {
        if index % 1024 == 0 {
            poll()?;
        }
        if [attribute.reciprocal_consistency, attribute.depth_margin]
            .iter()
            .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
        {
            return Err(format!(
                "reconstruction evidence point {index} has invalid reciprocal/depth-margin attributes"
            ));
        }
    }
    Ok(())
}

pub(super) fn validate_provider_origins(
    provider: &ReconstructionProviderDescriptor,
    regions: &[SurfaceEvidenceRegion],
    poll: &mut impl FnMut() -> Result<(), String>,
) -> Result<(), String> {
    for (region_index, region) in regions.iter().enumerate() {
        if region_index % 1024 == 0 {
            poll()?;
        }
        let allowed = match provider.class {
            ReconstructionProviderClass::GeometricMultiView => matches!(
                region.origin,
                EvidenceOrigin::GeometricMultiView | EvidenceOrigin::RevalidatedCompletion
            ),
            ReconstructionProviderClass::LearnedMultiView => {
                matches!(region.origin, EvidenceOrigin::LearnedMultiView)
            }
            ReconstructionProviderClass::GenerativeCompletion => {
                matches!(region.origin, EvidenceOrigin::GenerativeCompletion)
            }
        };
        if !allowed {
            return Err(format!(
                "reconstruction evidence provider {} ({:?}) cannot emit {:?} provenance in region {region_index}",
                provider.id, provider.class, region.origin
            ));
        }
    }
    Ok(())
}

pub(super) fn validate_regions(
    regions: &[SurfaceEvidenceRegion],
    point_count: usize,
    cameras: &[EvidenceCamera],
    poll: &mut impl FnMut() -> Result<(), String>,
) -> Result<(), String> {
    if point_count == 0 {
        if regions.is_empty() {
            return Ok(());
        }
        return Err("reconstruction evidence has surface regions but no dense points".into());
    }
    if regions.is_empty() {
        return Err("reconstruction evidence dense points have no provenance regions".into());
    }

    let mut camera_frames = HashSet::with_capacity(cameras.len());
    for (index, camera) in cameras.iter().enumerate() {
        if index % 1024 == 0 {
            poll()?;
        }
        camera_frames.insert(camera.frame_index);
    }
    let mut intervals = Vec::with_capacity(regions.len());
    for (region_index, region) in regions.iter().enumerate() {
        if region_index % 1024 == 0 {
            poll()?;
        }
        if region.points.count == 0 {
            return Err(format!(
                "reconstruction evidence region {region_index} has an empty point range"
            ));
        }
        let Some(end) = region.points.end() else {
            return Err(format!(
                "reconstruction evidence region {region_index} point range overflows"
            ));
        };
        if end > point_count {
            return Err(format!(
                "reconstruction evidence region {region_index} point range {}..{} exceeds {point_count} dense points",
                region.points.start, end
            ));
        }

        if region.origin.requires_camera_evidence() {
            let Some(reference_frame) = region.reference_frame else {
                return Err(format!(
                    "reconstruction evidence region {region_index} requires a reference camera"
                ));
            };
            if !camera_frames.contains(&reference_frame) {
                return Err(format!(
                    "reconstruction evidence region {region_index} references unaccepted camera frame {reference_frame}"
                ));
            }
            if region.source_frames.is_empty() {
                return Err(format!(
                    "reconstruction evidence region {region_index} has no supporting source cameras"
                ));
            }
            let mut distinct_sources = HashSet::with_capacity(region.source_frames.len());
            for (index, source_frame) in region.source_frames.iter().enumerate() {
                if index % 1024 == 0 {
                    poll()?;
                }
                if *source_frame == reference_frame {
                    return Err(format!(
                        "reconstruction evidence region {region_index} cannot use reference camera frame {reference_frame} as a supporting source"
                    ));
                }
                if !distinct_sources.insert(*source_frame) {
                    return Err(format!(
                        "reconstruction evidence region {region_index} repeats supporting source camera frame {source_frame}"
                    ));
                }
                if !camera_frames.contains(source_frame) {
                    return Err(format!(
                        "reconstruction evidence region {region_index} references unaccepted source camera frame {source_frame}"
                    ));
                }
            }
        } else if region.reference_frame.is_some() || !region.source_frames.is_empty() {
            return Err(format!(
                "reconstruction evidence generative completion region {region_index} must not claim camera support"
            ));
        }

        intervals.push((region.points.start, end, region_index));
    }

    poll()?;
    intervals.sort_by_key(|(start, _, _)| *start);
    let mut cursor = 0usize;
    for (index, (start, end, region_index)) in intervals.into_iter().enumerate() {
        if index % 1024 == 0 {
            poll()?;
        }
        if start != cursor {
            return Err(format!(
                "reconstruction evidence provenance is not an exact non-overlapping partition at region {region_index}: expected point {cursor}, found range {start}..{end}"
            ));
        }
        cursor = end;
    }
    if cursor != point_count {
        return Err(format!(
            "reconstruction evidence provenance covers {cursor} of {point_count} dense points"
        ));
    }

    Ok(())
}

/// Largest distance, relative to the larger of one and the point's magnitude, between a
/// derived point and the world-space barycentric combination of its source corners
/// (single-precision storage of the point).
pub(super) const DERIVED_POSITION_TOLERANCE: f64 = 1.0e-5;

/// Barycentric slack for weights on the source triangle's boundary.
pub(super) const DERIVED_BARYCENTRIC_TOLERANCE: f64 = 1.0e-6;

/// Derived-vertex lineage must describe exactly the trailing points, in order, each on
/// an immutable source triangle of observed points (no derived parent, so no cycle), with
/// finite in-triangle weights summing to one that reconstruct its position, and with
/// one evidence origin over the corners it depends on. One source triangle has one set
/// of corners. A record that disagrees with the shared geometry is a contract violation.
pub(super) fn validate_derived_vertices(
    records: &[DerivedVertexSource],
    points: &[Point3],
    regions: &[SurfaceEvidenceRegion],
    poll: &mut impl FnMut() -> Result<(), String>,
) -> Result<(), String> {
    let observed = points.len() - records.len();
    let origin_of = |point: usize| {
        regions
            .iter()
            .find(|region| {
                point >= region.points.start && point - region.points.start < region.points.count
            })
            .map(|region| region.origin)
    };
    let mut corners_of: HashMap<usize, [usize; 3]> = HashMap::with_capacity(records.len());
    for (index, record) in records.iter().enumerate() {
        if index % 1024 == 0 {
            poll()?;
        }
        if record.point_index != observed + index {
            return Err(format!(
                "reconstruction evidence derived vertex {index} names point {} instead of trailing point {}",
                record.point_index,
                observed + index
            ));
        }
        let [a, b, c] = record.source_corners;
        if a == b || b == c || c == a {
            return Err(format!(
                "reconstruction evidence derived vertex {index} has a degenerate source triangle"
            ));
        }
        if record
            .source_corners
            .iter()
            .any(|&corner| corner >= observed)
        {
            return Err(format!(
                "reconstruction evidence derived vertex {index} source corner is not an observed point"
            ));
        }
        if let Some(previous) = corners_of.insert(record.source_triangle, record.source_corners) {
            if previous != record.source_corners {
                return Err(format!(
                    "reconstruction evidence derived vertex {index} disagrees on the corners of source triangle {}",
                    record.source_triangle
                ));
            }
        }
        let weights = record.barycentric;
        if weights.iter().any(|weight| {
            !weight.is_finite()
                || *weight < -DERIVED_BARYCENTRIC_TOLERANCE
                || *weight > 1.0 + DERIVED_BARYCENTRIC_TOLERANCE
        }) || (weights.iter().sum::<f64>() - 1.0).abs() > DERIVED_BARYCENTRIC_TOLERANCE
        {
            return Err(format!(
                "reconstruction evidence derived vertex {index} has barycentric weights outside its source triangle"
            ));
        }
        let mut expected = [0.0f64; 3];
        for (corner, weight) in record.source_corners.iter().zip(weights) {
            let p = &points[*corner];
            for (axis, value) in [p.x, p.y, p.z].into_iter().enumerate() {
                expected[axis] += f64::from(value) * weight;
            }
        }
        let p = &points[record.point_index];
        let actual = [f64::from(p.x), f64::from(p.y), f64::from(p.z)];
        let magnitude = actual.iter().fold(1.0f64, |m, v| m.max(v.abs()));
        let distance = expected
            .iter()
            .zip(actual)
            .map(|(e, a)| (e - a) * (e - a))
            .sum::<f64>()
            .sqrt();
        if distance > DERIVED_POSITION_TOLERANCE * magnitude {
            return Err(format!(
                "reconstruction evidence derived vertex {index} is not at its barycentric source position"
            ));
        }
        // A source triangle was triangulated in one reference patch: its corners share
        // one reference camera (and support), so its lineage cannot point across patches.
        let reference_of = |point: usize| {
            regions
                .iter()
                .find(|region| {
                    point >= region.points.start
                        && point - region.points.start < region.points.count
                })
                .map(|region| (region.reference_frame, &region.source_frames))
        };
        let support = reference_of(a);
        if support.is_none() || reference_of(b) != support || reference_of(c) != support {
            return Err(format!(
                "reconstruction evidence derived vertex {index} source corners are not one reference patch's triangle"
            ));
        }
        let mut origin = None;
        for (corner, weight) in record.source_corners.iter().zip(weights) {
            if weight <= DERIVED_BARYCENTRIC_TOLERANCE {
                continue;
            }
            let corner_origin = origin_of(*corner);
            if origin.is_some_and(|origin| Some(origin) != corner_origin) {
                return Err(format!(
                    "reconstruction evidence derived vertex {index} depends on corners of different evidence origins"
                ));
            }
            origin = Some(corner_origin.ok_or_else(|| {
                format!("reconstruction evidence derived vertex {index} source corner has no provenance")
            })?);
        }
    }
    Ok(())
}

/// Source corners must name existing points at exactly the position, and with the
/// evidence origin, of the current corner they replace, with one entry per re-indexed
/// triangle (at least one corner differs) in ascending order: a record that disagrees
/// with the shared geometry or provenance is a contract violation, never a hint.
pub(super) fn validate_triangle_sources(
    sources: &[TriangleSourceCorners],
    points: &[Point3],
    triangles: &[MeshTriangle],
    regions: &[SurfaceEvidenceRegion],
    poll: &mut impl FnMut() -> Result<(), String>,
) -> Result<(), String> {
    // Sources are sparse and regions few: look origins up per corner.
    let origin_of = |point: usize| {
        regions
            .iter()
            .find(|region| {
                point >= region.points.start && point - region.points.start < region.points.count
            })
            .map(|region| region.origin)
    };
    let mut previous: Option<usize> = None;
    for (index, source) in sources.iter().enumerate() {
        if index % 1024 == 0 {
            poll()?;
        }
        if previous.is_some_and(|previous| source.triangle <= previous) {
            return Err(format!(
                "reconstruction evidence triangle source {index} is not in ascending triangle order"
            ));
        }
        previous = Some(source.triangle);
        let Some(triangle) = triangles.get(source.triangle) else {
            return Err(format!(
                "reconstruction evidence triangle source {index} names a missing triangle"
            ));
        };
        let [a, b, c] = source.corners;
        if a == b || b == c || c == a {
            return Err(format!(
                "reconstruction evidence triangle source {index} is topologically degenerate"
            ));
        }
        let current = [triangle.a, triangle.b, triangle.c];
        if source.corners == current {
            return Err(format!(
                "reconstruction evidence triangle source {index} records no re-indexed corner"
            ));
        }
        for (corner, current) in source.corners.iter().zip(current) {
            let Some(point) = points.get(*corner) else {
                return Err(format!(
                    "reconstruction evidence triangle source {index} references a point outside the shared evidence buffer"
                ));
            };
            let at = &points[current];
            if point.x.to_bits() != at.x.to_bits()
                || point.y.to_bits() != at.y.to_bits()
                || point.z.to_bits() != at.z.to_bits()
            {
                return Err(format!(
                    "reconstruction evidence triangle source {index} corner is not coincident with the triangle's current corner"
                ));
            }
            if *corner != current && origin_of(*corner) != origin_of(current) {
                return Err(format!(
                    "reconstruction evidence triangle source {index} corner carries a different evidence origin than the triangle's current corner"
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn validate_triangles(
    triangles: &[MeshTriangle],
    point_count: usize,
    poll: &mut impl FnMut() -> Result<(), String>,
) -> Result<(), String> {
    for (index, triangle) in triangles.iter().enumerate() {
        if index % 1024 == 0 {
            poll()?;
        }
        if triangle.a >= point_count || triangle.b >= point_count || triangle.c >= point_count {
            return Err(format!(
                "reconstruction evidence triangle {index} references a point outside the shared evidence buffer"
            ));
        }
        if triangle.a == triangle.b || triangle.b == triangle.c || triangle.c == triangle.a {
            return Err(format!(
                "reconstruction evidence triangle {index} is topologically degenerate"
            ));
        }
        if !triangle.confidence.is_finite() || !(0.0..=1.0).contains(&triangle.confidence) {
            return Err(format!(
                "reconstruction evidence triangle {index} has invalid confidence"
            ));
        }
    }
    Ok(())
}
