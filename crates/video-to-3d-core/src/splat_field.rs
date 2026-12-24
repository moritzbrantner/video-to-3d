//! Gaussian splat fields optimized from accepted cameras and sparse points.
//!
//! A splat field is an appearance companion. It never contributes mesh or
//! point evidence, so an optimization failure or an unusable export only marks
//! the field unavailable; the accepted registration and every mesh built from
//! it stay valid. The portable form is the common 3D Gaussian splatting binary
//! PLY (positions, scales, rotations, opacity, DC color and optional
//! spherical-harmonic rest coefficients), which Brush, Spark and other viewers
//! read directly.
use crate::scene_project::ContentHash;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Write};

/// Brush's `--eval-split-every`: every eighth sorted training image starting
/// at the first is held out from optimization and used only for scoring.
pub const HELD_OUT_EVERY: usize = 8;

/// File format of the portable splat export.
pub const PORTABLE_FORMAT: &str = "3dgs_binary_little_endian_ply";

const REQUIRED: [&str; 14] = [
    "x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
    "rot_0", "rot_1", "rot_2", "rot_3",
];

/// A validated binary little-endian 3D Gaussian splatting PLY, borrowed
/// without copying its rows.
pub struct GaussianPly<'a> {
    header: &'a str,
    rows: &'a [u8],
    stride: usize,
    centers: [usize; 3],
    count: usize,
    sh_degree: u32,
}

impl<'a> GaussianPly<'a> {
    /// Parse and validate a nonempty field whose every value is finite.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, String> {
        let marker = b"end_header\n";
        let end = bytes[..bytes.len().min(16384)]
            .windows(marker.len())
            .position(|w| w == marker)
            .ok_or("missing Gaussian PLY header")?
            + marker.len();
        let header = std::str::from_utf8(&bytes[..end]).map_err(|e| e.to_string())?;
        let mut lines = header.lines();
        if lines.next() != Some("ply") || lines.next() != Some("format binary_little_endian 1.0") {
            return Err("expected little-endian binary PLY".into());
        }
        let mut properties = Vec::new();
        let mut count = None;
        for line in lines {
            match line.split_ascii_whitespace().collect::<Vec<_>>().as_slice() {
                ["comment", ..] | ["end_header"] => {}
                ["element", "vertex", n] if count.is_none() => {
                    count = Some(n.parse::<usize>().map_err(|_| "invalid vertex count")?);
                }
                ["property", "float", name] if count.is_some() && !properties.contains(name) => {
                    properties.push(*name);
                }
                _ => return Err("expected a single float-vertex Gaussian PLY".into()),
            }
        }
        let count = count.ok_or("missing vertex count")?;
        let stride = properties.len() * 4;
        if count == 0 || count.checked_mul(stride) != Some(bytes.len() - end) {
            return Err("unexpected PLY length".into());
        }
        let offset = |name: &str| {
            properties
                .iter()
                .position(|&n| n == name)
                .map(|i| i * 4)
                .ok_or_else(|| format!("missing splat property {name}"))
        };
        for name in REQUIRED {
            offset(name)?;
        }
        // Rest coefficients per channel are (degree + 1)^2 - 1.
        let rest = properties
            .iter()
            .filter(|n| n.starts_with("f_rest_"))
            .count();
        let sh_degree = (0..=4u32)
            .find(|d| 3 * ((d + 1).pow(2) - 1) as usize == rest)
            .ok_or("unexpected spherical-harmonic coefficient count")?;
        if (0..rest).any(|i| offset(&format!("f_rest_{i}")).is_err()) {
            return Err("spherical-harmonic coefficients are not numbered contiguously".into());
        }
        let rows = &bytes[end..];
        if let Some(index) = rows.chunks_exact(stride).position(|row| {
            row.as_chunks::<4>()
                .0
                .iter()
                .any(|c| !f32::from_le_bytes(*c).is_finite())
        }) {
            return Err(format!("nonfinite splat {index}"));
        }
        Ok(Self {
            header,
            rows,
            stride,
            centers: [offset("x")?, offset("y")?, offset("z")?],
            count,
            sh_degree,
        })
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn sh_degree(&self) -> u32 {
        self.sh_degree
    }

    pub fn center(&self, index: usize) -> [f32; 3] {
        let row = &self.rows[index * self.stride..(index + 1) * self.stride];
        self.centers
            .map(|i| f32::from_le_bytes(row[i..i + 4].try_into().unwrap()))
    }

    /// Write the selected splats, in the given order, with the same header and
    /// unchanged row bytes. Selecting every index reproduces the input.
    pub fn write_subset(&self, out: &mut impl Write, indices: &[usize]) -> io::Result<()> {
        for line in self.header.lines() {
            if line.starts_with("element ") {
                writeln!(out, "element vertex {}", indices.len())?;
            } else {
                writeln!(out, "{line}")?;
            }
        }
        for &i in indices {
            out.write_all(&self.rows[i * self.stride..(i + 1) * self.stride])?;
        }
        Ok(())
    }
}

/// Settings and identity of the optimizer executable.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Optimizer {
    pub name: String,
    /// Known only when the executable matches a pinned release.
    pub version: Option<String>,
    pub executable_hash: ContentHash,
    pub settings: BTreeMap<String, serde_json::Value>,
}

/// A GPU visible to the optimizer host.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Device {
    pub name: String,
    pub memory_mib: u64,
}

/// Held-out comparison of optimizer renders with the source RGB frames.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Score {
    pub frames: usize,
    pub rgb_mse: f64,
    pub psnr_db: Option<f64>,
    pub frame_mse: BTreeMap<String, f64>,
}

/// Outcome of one optimization run as recorded by the local runner.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum Optimization {
    Completed {
        optimizer: Optimizer,
        seconds: f64,
        devices: Vec<Device>,
        /// Absent when held-out scoring itself failed.
        score: Option<Score>,
    },
    Failed {
        optimizer: Optimizer,
        seconds: f64,
        devices: Vec<Device>,
        reason: String,
    },
    /// A previously exported field supplied for replay. Its optimizer and
    /// runtime are not known here.
    Supplied,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Optimized,
    Unavailable,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraIdentity {
    pub frame_index: usize,
    pub content_hash: ContentHash,
    /// Reserved for scoring; never used by optimization.
    pub held_out: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Training {
    pub registration_provider: String,
    pub registration_version: String,
    pub registration_hash: ContentHash,
    pub cameras: Vec<CameraIdentity>,
    /// Accepted sparse landmarks available for initialization.
    pub sparse_points: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Field {
    pub format: String,
    pub splats: usize,
    pub sh_degree: u32,
    pub bytes: usize,
    pub content_hash: ContentHash,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Quality {
    pub held_out_frames: usize,
    pub rgb_mse: f64,
    pub psnr_db: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Representation {
    pub primitives: usize,
    pub bytes: Option<usize>,
}

/// Size and cost of the splat field beside the accepted sparse points and the
/// exported mesh scene from the same registration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Comparison {
    pub splats: Option<Representation>,
    pub held_out_psnr_db: Option<f64>,
    pub optimization_seconds: Option<f64>,
    pub sparse_points: Representation,
    pub mesh_triangles: Representation,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SplatFieldReport {
    pub version: u32,
    pub purpose: String,
    pub status: Status,
    pub unavailable_reason: Option<String>,
    pub training: Training,
    pub optimization: Optimization,
    pub field: Option<Field>,
    pub quality: Option<Quality>,
    /// Why a completed optimization has no held-out quality.
    pub quality_unavailable_reason: Option<String>,
    pub comparison: Option<Comparison>,
}

#[derive(Deserialize)]
struct Registration {
    provider: String,
    version: String,
    frames: Vec<Receipt>,
    cameras: Vec<FrameRef>,
    landmarks: Vec<serde::de::IgnoredAny>,
}

#[derive(Deserialize)]
struct Receipt {
    frame_index: usize,
    content_hash: ContentHash,
}

#[derive(Deserialize)]
struct FrameRef {
    frame_index: usize,
}

#[derive(Deserialize)]
struct TrainingFrame {
    frame: usize,
}

/// Name of a training image as written by the COLMAP registration.
pub fn image_name(frame_index: usize) -> String {
    format!("{frame_index:08}.png")
}

/// Record the accepted cameras behind a splat field and decide whether the
/// field may be shown. `registration` is the accepted registration document,
/// `trained` the camera list of the optimizer scene (`[{"frame": n, ..}]`).
///
/// Only malformed registration or scene documents are errors; those inputs
/// are shared with the mesh path. Every problem with the field itself marks
/// it unavailable with a reason.
pub fn assess(
    registration: &str,
    trained: &str,
    optimization: Optimization,
    ply: Option<&[u8]>,
) -> Result<SplatFieldReport, String> {
    let accepted: Registration = serde_json::from_str(registration).map_err(|e| e.to_string())?;
    let trained: Vec<TrainingFrame> = serde_json::from_str(trained).map_err(|e| e.to_string())?;
    let receipts: BTreeMap<_, _> = accepted
        .frames
        .iter()
        .map(|r| (r.frame_index, &r.content_hash))
        .collect();
    let registered: BTreeSet<_> = accepted.cameras.iter().map(|c| c.frame_index).collect();
    if registered.len() != accepted.cameras.len()
        || registered.iter().any(|f| !receipts.contains_key(f))
    {
        return Err("registered cameras need distinct frames with pixel receipts".into());
    }
    let scene: BTreeSet<_> = trained.iter().map(|c| c.frame).collect();
    // Image names are zero-padded frame numbers, so frame order is name order.
    let held_out: BTreeSet<_> = scene.iter().step_by(HELD_OUT_EVERY).copied().collect();
    let cameras = scene
        .iter()
        .filter_map(|&frame_index| {
            Some(CameraIdentity {
                frame_index,
                content_hash: (*receipts.get(&frame_index)?).clone(),
                held_out: held_out.contains(&frame_index),
            })
        })
        .collect();
    let mut report = SplatFieldReport {
        version: 1,
        purpose: "appearance_only".into(),
        status: Status::Unavailable,
        unavailable_reason: None,
        training: Training {
            registration_provider: accepted.provider,
            registration_version: accepted.version,
            registration_hash: ContentHash::of_bytes(registration.as_bytes()),
            cameras,
            sparse_points: accepted.landmarks.len(),
        },
        optimization: optimization.clone(),
        field: None,
        quality: None,
        quality_unavailable_reason: None,
        comparison: None,
    };
    let reason = if scene.len() != trained.len() || scene != registered {
        Some("the optimizer scene does not use exactly the accepted cameras".to_owned())
    } else if let Optimization::Failed { reason, .. } = &optimization {
        Some(format!("optimization failed: {reason}"))
    } else if let Some(bytes) = ply {
        match GaussianPly::parse(bytes) {
            Ok(field) => {
                report.field = Some(Field {
                    format: PORTABLE_FORMAT.into(),
                    splats: field.len(),
                    sh_degree: field.sh_degree(),
                    bytes: bytes.len(),
                    content_hash: ContentHash::of_bytes(bytes),
                });
                if let Optimization::Completed {
                    score: Some(score), ..
                } = &optimization
                {
                    match quality(score, &held_out) {
                        Ok(quality) => report.quality = Some(quality),
                        Err(error) => report.quality_unavailable_reason = Some(error),
                    }
                }
                None
            }
            Err(error) => Some(format!("unusable splat export: {error}")),
        }
    } else {
        Some("the optimizer produced no export".to_owned())
    };
    if reason.is_none() {
        report.status = Status::Optimized;
    }
    report.unavailable_reason = reason;
    Ok(report)
}

/// A score counts only when it covers exactly the held-out accepted frames.
fn quality(score: &Score, held_out: &BTreeSet<usize>) -> Result<Quality, String> {
    let expected: BTreeSet<_> = held_out.iter().map(|&f| image_name(f)).collect();
    let scored: BTreeSet<_> = score.frame_mse.keys().cloned().collect();
    if expected != scored || score.frames != expected.len() {
        return Err("held-out score does not cover exactly the reserved accepted frames".into());
    }
    if !score.rgb_mse.is_finite()
        || score.rgb_mse < 0.
        || score.psnr_db.is_some_and(|p| !p.is_finite())
    {
        return Err("invalid held-out score".into());
    }
    Ok(Quality {
        held_out_frames: score.frames,
        rgb_mse: score.rgb_mse,
        psnr_db: score.psnr_db,
    })
}

/// Add size and cost beside the sparse points and the exported mesh scene.
#[cfg(not(target_arch = "wasm32"))]
pub fn compare(mut report: SplatFieldReport, glb: &[u8]) -> Result<SplatFieldReport, String> {
    let model = gltf::Gltf::from_slice(glb).map_err(|e| e.to_string())?;
    let mut triangles = 0;
    for mesh in model.meshes() {
        for primitive in mesh.primitives() {
            if primitive.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }
            let vertices = match primitive.indices() {
                Some(indices) => indices.count(),
                None => primitive
                    .get(&gltf::Semantic::Positions)
                    .ok_or("triangle primitive without positions")?
                    .count(),
            };
            triangles += vertices / 3;
        }
    }
    report.comparison = Some(Comparison {
        splats: report.field.as_ref().map(|f| Representation {
            primitives: f.splats,
            bytes: Some(f.bytes),
        }),
        held_out_psnr_db: report.quality.as_ref().and_then(|q| q.psnr_db),
        optimization_seconds: match &report.optimization {
            Optimization::Completed { seconds, .. } | Optimization::Failed { seconds, .. } => {
                Some(*seconds)
            }
            Optimization::Supplied => None,
        },
        sparse_points: Representation {
            primitives: report.training.sparse_points,
            bytes: None,
        },
        mesh_triangles: Representation {
            primitives: triangles,
            bytes: Some(glb.len()),
        },
    });
    Ok(report)
}

#[cfg(test)]
#[path = "splat_field_tests.rs"]
mod tests;
