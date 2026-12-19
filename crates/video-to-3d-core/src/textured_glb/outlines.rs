//! An objects-only review scene. Each open surface owns an editable line mesh.
use super::{pack_scene_glb, srgb_to_linear, GltfBuilder, GridCalibration};
use crate::multi_view_objects::outlines::{provider, Outline, Patch};
use crate::{ReconstructionControl, ReconstructionEvidenceView};
use serde_json::{json, Value};

#[derive(Default)]
pub(crate) struct OutlineScene {
    builder: GltfBuilder,
    nodes: Vec<Value>,
    meshes: Vec<Value>,
    triangles: usize,
    initial: (usize, usize),
}

impl OutlineScene {
    pub fn push(
        &mut self,
        item: &Outline,
        patch: Patch,
        control: &mut ReconstructionControl<'_>,
    ) -> Result<(), String> {
        if self.triangles + item.triangles > 1_000_000 {
            return Err("Outline scene exceeds one million triangles.".into());
        }
        let positions: Vec<_> = patch
            .points
            .iter()
            .flat_map(|p| [p.x, -p.y, -p.z])
            .collect();
        let colors: Vec<_> = patch
            .points
            .iter()
            .flat_map(|p| [p.r, p.g, p.b].map(srgb_to_linear))
            .collect();
        let faces: Vec<_> = patch
            .faces
            .iter()
            .flat_map(|t| [t.a, t.b, t.c].map(|i| i as u32))
            .collect();
        let pos = self
            .builder
            .float_accessor(&positions, "VEC3", 3, true, control)?;
        let color = self
            .builder
            .float_accessor(&colors, "VEC3", 3, false, control)?;
        let index = self.builder.index_accessor(&faces, control)?;
        let edges = self
            .builder
            .index_accessor(patch.boundary.as_flattened(), control)?;
        let parent = self.nodes.len();
        let name = format!("Review • {} {}", item.label, item.object);
        self.nodes
            .push(json!({"name":name,"mesh":parent,"children":[parent+1],
            "extras":{"video_to_3d":{"role":"segmented_surface","object_id":item.object,
            "geometry_origin":"generative_completion","needs_review":true,"outline":item}}}));
        self.meshes.push(json!({"name":name,"primitives":[{
            "attributes":{"POSITION":pos,"COLOR_0":color},"indices":index,"material":0
        }]}));
        self.nodes.push(
            json!({"name":format!("Outline • {} {}",item.label,item.object),"mesh":parent+1,
            "extras":{"video_to_3d":{"role":"mask_outline","object_id":item.object,
            "geometry_origin":"generative_completion","needs_review":true}}}),
        );
        self.meshes.push(json!({"primitives":[{
            "attributes":{"POSITION":pos},"indices":edges,"material":1,"mode":1
        }]}));
        self.triangles += item.triangles;
        if item.triangles > self.initial.0 {
            self.initial = (item.triangles, item.camera.frame_index);
        }
        Ok(())
    }

    pub fn finish(
        self,
        source: &ReconstructionEvidenceView<'_>,
        inventory: crate::colmap_surface::Inventory<'_>,
        calibration: GridCalibration,
        control: &mut ReconstructionControl<'_>,
    ) -> Result<Option<Vec<u8>>, String> {
        if self.nodes.is_empty() {
            return Ok(None);
        }
        let (inventory, hash) = inventory.ok_or("Missing segmentation inventory")?;
        let roots: Vec<_> = (0..self.nodes.len()).step_by(2).collect();
        let document = json!({
            "asset":{"version":"2.0","extras":{"video_to_3d":{
                "schema":"video-to-3d/mask-outlines","provider":provider(),"geometry_origin":"generative_completion",
                "needs_review":true,"source_provider":source.provider,"segmentation_provider":inventory.provider,
                "inventory_sha256":hash,"scale":source.scale,"calibration":calibration,
                "accepted_camera_evidence":source.cameras,"initial_frame":self.initial.1,"triangles":self.triangles
            }}},
            "scene":0,"scenes":[{"nodes":roots}],"nodes":self.nodes,"meshes":self.meshes,
            "extensionsUsed":["KHR_materials_unlit"],
            "materials":[
              {"name":"Source colors","extensions":{"KHR_materials_unlit":{}},"doubleSided":true},
              {"name":"Outline","extensions":{"KHR_materials_unlit":{}},"pbrMetallicRoughness":{"baseColorFactor":[0.05,0.84,0.64,1.0]}}
            ],
            "accessors":self.builder.accessors,"bufferViews":self.builder.buffer_views
        });
        pack_scene_glb(document, self.builder.bin, control).map(Some)
    }
}
