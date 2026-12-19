//! Partition a Brush appearance export by reviewed, aligned regions. The source PLY
//! stays in its own camera coordinates. No Gaussian contributes to mesh evidence.
use nalgebra::{Matrix3, Vector3};
use serde::Deserialize;
use serde_json::json;
use std::collections::BTreeSet;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::{env, fs};

#[derive(Deserialize)]
struct Transform {
    origin: [f64; 3],
    rotation: [[f64; 3]; 3],
    scale: f64,
}

#[derive(Deserialize)]
struct Recipe {
    version: u32,
    transform: Transform,
    objects: Vec<Region>,
}

#[derive(Deserialize)]
struct Region {
    id: String,
    layer: String,
    bounds: Vec<[f64; 6]>,
}

impl Recipe {
    fn validate(&self) -> Result<Matrix3<f64>, String> {
        let t = &self.transform;
        let rotation = Matrix3::from_fn(|r, c| t.rotation[r][c]);
        if self.version != 1
            || !t.scale.is_finite()
            || t.scale <= 0.
            || !t
                .origin
                .iter()
                .chain(rotation.iter())
                .all(|n| n.is_finite())
            || (rotation.transpose() * rotation - Matrix3::identity()).norm() > 1e-6
            || (rotation.determinant() - 1.).abs() > 1e-6
        {
            return Err("invalid scene version or similarity transform".into());
        }
        let mut ids = BTreeSet::new();
        for r in &self.objects {
            if r.id.is_empty()
                || r.id.len() > 80
                || r.id == "environment"
                || !r.id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
                || !ids.insert(&r.id)
                || !matches!(r.layer.as_str(), "object" | "shell")
                || (r.layer == "shell") != r.bounds.is_empty()
                || r.bounds.iter().any(|b| {
                    !b.iter().all(|v| v.is_finite()) || (0..3).any(|axis| b[axis] >= b[axis + 3])
                })
            {
                return Err(format!("invalid or repeated reviewed region {}", r.id));
            }
        }
        Ok(rotation * t.scale)
    }
}

struct Ply<'a> {
    header: &'a str,
    rows: &'a [u8],
    stride: usize,
    offsets: [usize; 3],
    count: usize,
}

impl<'a> Ply<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self, String> {
        let marker = b"end_header\n";
        let end = bytes[..bytes.len().min(16384)]
            .windows(marker.len())
            .position(|w| w == marker)
            .ok_or("missing Brush PLY header")?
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
                _ => return Err("expected a single float-vertex Brush PLY".into()),
            }
        }
        let count = count.ok_or("missing vertex count")?;
        let stride = properties.len() * 4;
        if count == 0 || count.checked_mul(stride) != Some(bytes.len() - end) {
            return Err("unexpected PLY length".into());
        }
        let offset = |name| {
            properties
                .iter()
                .position(|&n| n == name)
                .map(|i| i * 4)
                .ok_or("missing splat property")
        };
        for name in [
            "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0",
            "rot_1", "rot_2", "rot_3",
        ] {
            offset(name)?;
        }
        Ok(Self {
            header,
            rows: &bytes[end..],
            stride,
            offsets: [offset("x")?, offset("y")?, offset("z")?],
            count,
        })
    }

    fn partition(&self, recipe: &Recipe) -> Result<Partition, String> {
        let transform = recipe.validate()?;
        let regions: Vec<_> = recipe
            .objects
            .iter()
            .filter(|r| r.layer == "object")
            .collect();
        let mut result = Partition {
            members: vec![Vec::new(); regions.len() + 1],
            overlaps: 0,
        };
        for (index, row) in self.rows.chunks_exact(self.stride).enumerate() {
            if row
                .as_chunks::<4>()
                .0
                .iter()
                .any(|c| !f32::from_le_bytes(*c).is_finite())
            {
                return Err(format!("nonfinite splat {index}"));
            }
            let center = self
                .offsets
                .map(|i| f32::from_le_bytes(row[i..i + 4].try_into().unwrap()) as f64);
            let aligned =
                transform * (Vector3::from(center) - Vector3::from(recipe.transform.origin));
            let mut matching = regions.iter().enumerate().filter(|(_, r)| {
                r.bounds
                    .iter()
                    .any(|b| (0..3).all(|axis| (b[axis]..b[axis + 3]).contains(&aligned[axis])))
            });
            // Recipe order is an explicit priority for boundary Gaussians.
            let slot = matching.next().map_or(regions.len(), |(i, _)| i);
            result.overlaps += usize::from(matching.next().is_some());
            result.members[slot].push(index);
        }
        Ok(result)
    }

    fn write(&self, path: &Path, indices: &[usize]) -> std::io::Result<()> {
        let mut out = BufWriter::new(fs::File::create_new(path)?);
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
        out.flush()
    }
}

#[derive(Debug, PartialEq)]
struct Partition {
    members: Vec<Vec<usize>>,
    overlaps: usize,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let [_, recipe, input, output]: [String; 4] = env::args()
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| "usage: splat_layers RECIPE_JSON BRUSH_PLY NEW_DIRECTORY")?;
    let layout = fs::read(recipe)?;
    let recipe: Recipe = serde_json::from_slice(&layout)?;
    let bytes = fs::read(input)?;
    let ply = Ply::parse(&bytes)?;
    let partition = ply.partition(&recipe)?;
    let output = Path::new(&output);
    fs::create_dir(output)?;
    let mut counts = serde_json::Map::new();
    for (name, indices) in recipe
        .objects
        .iter()
        .filter(|r| r.layer == "object")
        .map(|r| r.id.as_str())
        .chain(["environment"])
        .zip(&partition.members)
    {
        counts.insert(name.to_string(), json!(indices.len()));
        if !indices.is_empty() {
            ply.write(&output.join(format!("{name}.ply")), indices)?;
        }
    }
    let report = json!({"version":1,"purpose":"appearance_only","total":ply.count,"overlaps":partition.overlaps,
        "assignment":"center_in_first_matching_region","counts":counts,
        "recipe_hash":video_to_3d_core::scene_project::ContentHash::of_bytes(&layout),
        "source_hash":video_to_3d_core::scene_project::ContentHash::of_bytes(&bytes)});
    fs::write(
        output.join("layers.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (Recipe, Vec<u8>) {
        let mut data = b"ply\nformat binary_little_endian 1.0\nelement vertex 4\n".to_vec();
        for field in [
            "y", "z", "x", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1",
            "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
        ] {
            writeln!(data, "property float {field}").unwrap();
        }
        data.extend_from_slice(b"end_header\n");
        for x in [1_f32, 1.25, 1.5, 2.] {
            data.extend([0., 0., x].iter().flat_map(|x| x.to_le_bytes()));
            data.extend([0; 44]);
        }
        let recipe =
            serde_json::from_value(json!({"version":1,"transform":{"scale":2,"origin":[1,0,0],
            "rotation":[[0,-1,0],[1,0,0],[0,0,1]]},"objects":[
            {"id":"a","layer":"object","bounds":[[-1,0,-1,1,1,1]]},
            {"id":"b","layer":"object","bounds":[[-1,0.5,-1,1,2,1]]}]}))
            .unwrap();
        (recipe, data)
    }
    #[test]
    fn rotated_scaled_regions_have_single_ownership_and_open_upper_edges() {
        let (recipe, data) = fixture();
        let result = Ply::parse(&data).unwrap().partition(&recipe).unwrap();
        assert_eq!(
            result,
            Partition {
                members: vec![vec![0, 1], vec![2], vec![3]],
                overlaps: 1
            }
        );
    }
    #[test]
    fn invalid_appearance_and_unsafe_regions_are_rejected() {
        let (mut recipe, mut data) = fixture();
        assert!(Ply::parse(&data[..data.len() - 1]).is_err());
        let end = data.len();
        data[end - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(Ply::parse(&data).unwrap().partition(&recipe).is_err());
        recipe.transform.rotation[0][1] = 1.;
        assert!(recipe.validate().is_err());
        recipe.transform.rotation[0][1] = -1.;
        recipe.objects[0].id = "../escape".into();
        assert!(recipe.validate().is_err());
        recipe.objects[0].id = "b".into();
        assert!(recipe.validate().is_err());
    }
}
