//! Pack a second visual scene using the same evidence buffers. Replace only
//! explicitly proposed nodes. The original export has already been packed.
use super::{srgb_to_linear, GltfBuilder, SurfaceDocument};
use crate::object_catalog::Match;
use serde_json::json;

impl SurfaceDocument {
    pub(crate) fn catalog(
        &mut self,
        matches: &[Match],
        control: &mut crate::ReconstructionControl<'_>,
    ) -> Result<Option<Vec<u8>>, String> {
        if !matches.iter().any(|m| m.model.is_some()) {
            return Ok(None);
        }
        let doc = &mut self.document;
        let mut builder = GltfBuilder {
            bin: std::mem::take(&mut self.bin),
            accessors: serde_json::from_value(doc["accessors"].take())
                .map_err(|e| e.to_string())?,
            buffer_views: serde_json::from_value(doc["bufferViews"].take())
                .map_err(|e| e.to_string())?,
        };
        let mut replaced = 0;
        let mut generated = 0;
        let mut textured = 0;
        let mut seam = 0;
        for fit in matches {
            let Some(model) = &fit.model else { continue };
            let node = doc["nodes"]
                .as_array_mut()
                .and_then(|nodes| {
                    nodes
                        .iter_mut()
                        .find(|node| node["extras"]["video_to_3d"]["object_id"] == fit.object)
                })
                .ok_or("Missing catalog object node")?;
            let mesh = node["mesh"].as_u64().ok_or("Missing catalog mesh")? as usize;
            let name = format!("Review • {} {}", fit.label, fit.object);
            node["name"] = json!(name);
            let meta = &mut node["extras"]["video_to_3d"];
            meta["role"] = json!("catalog_object_surface");
            meta["geometry_origin"] = json!("generative_completion");
            meta["needs_review"] = json!(true);
            meta["catalog_fit"] = json!(fit);
            let primitives = doc["meshes"][mesh]["primitives"].take();
            for primitive in primitives.as_array().ok_or("Missing fragment primitives")? {
                let index = primitive["indices"]
                    .as_u64()
                    .ok_or("Missing fragment indices")? as usize;
                let count = builder.accessors[index]["count"]
                    .as_u64()
                    .ok_or("Missing fragment count")? as usize
                    / 3;
                let material = primitive["material"]
                    .as_u64()
                    .ok_or("Missing source material")? as usize;
                let stats = &mut doc["materials"][material]["extras"]["video_to_3d"];
                let total = stats["triangles"]
                    .as_u64()
                    .ok_or("Missing material counts")? as usize;
                stats["triangles"] = json!(total
                    .checked_sub(count)
                    .ok_or("Inconsistent material counts")?);
                if stats["rule"] == "seam_single_camera_projection" {
                    seam += count;
                }
                replaced += count;
                if !primitive["attributes"]["TEXCOORD_0"].is_null() {
                    textured += count;
                }
            }
            generated += model.faces.len();
            let positions: Vec<_> = model
                .vertices
                .iter()
                .flat_map(|&[x, y, z]| [x as f32, -(y as f32), -(z as f32)])
                .collect();
            let colors: Vec<_> = model
                .colors
                .iter()
                .flat_map(|c| c.map(srgb_to_linear))
                .collect();
            let indices: Vec<_> = model.faces.iter().flatten().copied().collect();
            let pos = builder.float_accessor(&positions, "VEC3", 3, true, control)?;
            let color = builder.float_accessor(&colors, "VEC3", 3, false, control)?;
            let index = builder.index_accessor(&indices, control)?;
            let materials = doc["materials"].as_array_mut().ok_or("Missing materials")?;
            let material = materials.len();
            materials.push(json!({
                "name":name, "extensions":{"KHR_materials_unlit":{}},
                "pbrMetallicRoughness":{"metallicFactor":0.0,"roughnessFactor":1.0},
                "extras":{"video_to_3d":{"geometry_origin":"generative_completion",
                    "rule":"front_facing_mask_colors_with_median_fill","triangles":model.faces.len()}}
            }));
            doc["meshes"][mesh] = json!({"name":name,"primitives":[{
                "attributes":{"POSITION":pos,"COLOR_0":color},"indices":index,"material":material
            }]});
        }
        let meta = &mut doc["asset"]["extras"]["video_to_3d"];
        meta["catalog"] = json!({
            "provider": "local-shape-catalog", "version": 1,
            "geometry_origin": "generative_completion", "needs_review": true,
            "replaced_triangles": replaced, "generated_triangles": generated
        });
        meta["geometry_origin"] = json!("mixed");
        for (key, removed, added) in [
            ("triangles", replaced, generated),
            ("textured_triangles", textured, 0),
            ("seam_textured_triangles", seam, 0),
            ("fallback_triangles", replaced - textured, 0),
        ] {
            let base = meta[key].as_u64().ok_or("Missing source statistics")? as usize;
            meta[key] = json!(
                base.checked_sub(removed)
                    .ok_or("Inconsistent source counts")?
                    + added
            );
        }
        doc["accessors"] = builder.accessors.into();
        doc["bufferViews"] = builder.buffer_views.into();
        self.bin = builder.bin;
        self.pack(control).map(Some)
    }
}
