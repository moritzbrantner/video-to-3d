//! Objects from semantic evidence and accepted geometry: identities (#61), masks
//! across views (#62), reference packages (#63) and placement (#69). All of them
//! read their inputs only.

use super::super::*;
use crate::semantic_inventory::SemanticInventoryArtifact;

impl BuiltInExecutor {
    /// Built-in object identities (#61): semantic evidence localized with the
    /// accepted cameras and surface, read-only.
    pub(in crate::scene_artifacts) fn object_identity(
        &self,
        request: &OperationRequest,
        cancel: &CancellationToken,
    ) -> AttemptOutcome {
        if cancel.is_canceled() {
            return AttemptOutcome::Canceled;
        }
        let directory = format!("artifacts/native/{}", request.operation.id);
        match self.collision(&request.operation.id, &directory) {
            Ok(Some(path)) => {
                return AttemptOutcome::Unsupported(format!(
                    "object identity output would overwrite declared path {}",
                    path.as_str()
                ))
            }
            Err(message) => return AttemptOutcome::Failed(message),
            Ok(None) => {}
        }
        match self.run_object_identity(request, cancel, &directory) {
            Ok(produced) => AttemptOutcome::Succeeded(produced),
            Err(_) if cancel.is_canceled() => AttemptOutcome::Canceled,
            Err(message) => AttemptOutcome::Failed(message),
        }
    }

    fn run_object_identity(
        &self,
        request: &OperationRequest,
        cancel: &CancellationToken,
        directory: &str,
    ) -> Result<ProducedArtifact, String> {
        let semantic_record = self.input(request, ArtifactKind::SemanticInventory)?;
        let inventory =
            SemanticInventoryArtifact::from_json(&self.document(semantic_record, cancel)?)?;
        let (frame_cameras, points) = self.registered_geometry(request, cancel)?;
        if cancel.is_canceled() {
            return Err("object identity canceled".into());
        }
        let artifact = crate::object_identity::identify_objects(
            &inventory,
            semantic_record.content_hash.clone(),
            &frame_cameras,
            &points,
        );
        artifact.validate()?;
        let output =
            ProjectPath::new(format!("{directory}/artifact.json")).map_err(|e| e.to_string())?;
        let document = artifact.to_json();
        write_atomically(&output.resolve(&self.root), document.as_bytes())?;
        let mut produced = ProducedArtifact::new(
            output,
            ContentHash::of_bytes(document.as_bytes()),
            Reproducibility::Deterministic,
        );
        let count = |motion: crate::object_identity::MotionClass| {
            artifact
                .objects
                .iter()
                .filter(|object| object.motion == motion)
                .count()
                .to_string()
        };
        use crate::object_identity::MotionClass;
        produced
            .observations
            .insert("objects".into(), artifact.objects.len().to_string());
        produced.observations.insert(
            "static_structure".into(),
            count(MotionClass::StaticStructure),
        );
        produced.observations.insert(
            "movable_stationary".into(),
            count(MotionClass::MovableStationary),
        );
        produced
            .observations
            .insert("moving".into(), count(MotionClass::Moving));
        produced
            .observations
            .insert("motion_unknown".into(), count(MotionClass::Unknown));
        produced
            .observations
            .insert("ambiguities".into(), artifact.ambiguities.len().to_string());
        if let Some(reason) = &artifact.unavailable_reason {
            produced
                .observations
                .insert("identity_reason".into(), reason.clone());
        }
        Ok(produced)
    }
}

impl BuiltInExecutor {
    /// Registered pinhole cameras and accepted surface points, read-only.
    fn registered_geometry(
        &self,
        request: &OperationRequest,
        cancel: &CancellationToken,
    ) -> Result<(Vec<crate::object_identity::FrameCamera>, Vec<[f64; 3]>), String> {
        let (cameras, points, _) = self.registered_geometry_with_scale(request, cancel)?;
        Ok((cameras, points))
    }

    /// [`Self::registered_geometry`] plus the scene's evidence scale.
    #[allow(clippy::type_complexity)]
    fn registered_geometry_with_scale(
        &self,
        request: &OperationRequest,
        cancel: &CancellationToken,
    ) -> Result<
        (
            Vec<crate::object_identity::FrameCamera>,
            Vec<[f64; 3]>,
            crate::EvidenceScale,
        ),
        String,
    > {
        let cameras = crate::CameraStageArtifact::from_json_with_cancel(
            &self.document(
                self.input(request, ArtifactKind::SparseReconstruction)?,
                cancel,
            )?,
            || cancel.is_canceled(),
        )
        .map_err(|error| error.to_string())?;
        let mesh = SurfaceMeshArtifact::from_json_with_cancel(
            &self.document(self.input(request, ArtifactKind::SurfaceMesh)?, cancel)?,
            || {
                if cancel.is_canceled() {
                    Err("object geometry read canceled".into())
                } else {
                    Ok(())
                }
            },
        )?;
        let sparse = &cameras.sparse;
        let principal = [
            f64::from(sparse.image_width) / 2.0,
            f64::from(sparse.image_height) / 2.0,
        ];
        let frame_cameras = mesh
            .cameras
            .iter()
            .map(|camera| crate::object_identity::FrameCamera {
                frame_index: camera.frame_index,
                rotation: camera.rotation.map(f64::from),
                translation: camera.translation.map(f64::from),
                focal_pixels: f64::from(sparse.focal_length_pixels),
                principal_point: principal,
            })
            .collect();
        let points = mesh
            .points
            .iter()
            .map(|point| [f64::from(point.x), f64::from(point.y), f64::from(point.z)])
            .collect();
        Ok((frame_cameras, points, mesh.scale))
    }

    /// Built-in cross-view mask consistency (#62), read-only.
    pub(in crate::scene_artifacts) fn object_masks(
        &self,
        request: &OperationRequest,
        cancel: &CancellationToken,
    ) -> AttemptOutcome {
        if cancel.is_canceled() {
            return AttemptOutcome::Canceled;
        }
        let directory = format!("artifacts/native/{}", request.operation.id);
        match self.collision(&request.operation.id, &directory) {
            Ok(Some(path)) => {
                return AttemptOutcome::Unsupported(format!(
                    "object masks output would overwrite declared path {}",
                    path.as_str()
                ))
            }
            Err(message) => return AttemptOutcome::Failed(message),
            Ok(None) => {}
        }
        let result = (|| -> Result<ProducedArtifact, String> {
            let semantic_record = self.input(request, ArtifactKind::SemanticInventory)?;
            let inventory =
                SemanticInventoryArtifact::from_json(&self.document(semantic_record, cancel)?)?;
            let identity_record = self.input(request, ArtifactKind::ObjectIdentity)?;
            let identities = crate::object_identity::ObjectIdentityArtifact::from_json(
                &self.document(identity_record, cancel)?,
            )?;
            if identities.semantic_inventory != semantic_record.content_hash {
                return Err(
                    "object identities were derived from another semantic inventory".into(),
                );
            }
            let (cameras, points) = self.registered_geometry(request, cancel)?;
            if cancel.is_canceled() {
                return Err("object masks canceled".into());
            }
            let artifact = crate::object_masks::check_object_masks(
                &inventory,
                semantic_record.content_hash.clone(),
                &identities,
                identity_record.content_hash.clone(),
                &cameras,
                &points,
            );
            artifact.validate()?;
            let output = ProjectPath::new(format!("{directory}/artifact.json"))
                .map_err(|e| e.to_string())?;
            let document = artifact.to_json();
            write_atomically(&output.resolve(&self.root), document.as_bytes())?;
            let mut produced = ProducedArtifact::new(
                output,
                ContentHash::of_bytes(document.as_bytes()),
                Reproducibility::Deterministic,
            );
            use crate::object_masks::MaskConsistency;
            for (key, class) in [
                ("consistent_masks", MaskConsistency::Consistent),
                ("inconsistent_masks", MaskConsistency::Inconsistent),
                ("unverified_masks", MaskConsistency::Unverified),
                ("missing_masks", MaskConsistency::MissingMask),
            ] {
                produced.observations.insert(
                    key.into(),
                    artifact
                        .masks
                        .iter()
                        .filter(|mask| mask.consistency == class)
                        .count()
                        .to_string(),
                );
            }
            Ok(produced)
        })();
        match result {
            Ok(produced) => AttemptOutcome::Succeeded(produced),
            Err(_) if cancel.is_canceled() => AttemptOutcome::Canceled,
            Err(message) => AttemptOutcome::Failed(message),
        }
    }
}

impl BuiltInExecutor {
    /// Built-in multi-view object reference packages (#63), read-only.
    pub(in crate::scene_artifacts) fn object_references(
        &self,
        request: &OperationRequest,
        cancel: &CancellationToken,
    ) -> AttemptOutcome {
        if cancel.is_canceled() {
            return AttemptOutcome::Canceled;
        }
        let directory = format!("artifacts/native/{}", request.operation.id);
        match self.collision(&request.operation.id, &directory) {
            Ok(Some(path)) => {
                return AttemptOutcome::Unsupported(format!(
                    "object references output would overwrite declared path {}",
                    path.as_str()
                ))
            }
            Err(message) => return AttemptOutcome::Failed(message),
            Ok(None) => {}
        }
        let result = (|| -> Result<ProducedArtifact, String> {
            let semantic_record = self.input(request, ArtifactKind::SemanticInventory)?;
            let inventory =
                SemanticInventoryArtifact::from_json(&self.document(semantic_record, cancel)?)?;
            let identity_record = self.input(request, ArtifactKind::ObjectIdentity)?;
            let identities = crate::object_identity::ObjectIdentityArtifact::from_json(
                &self.document(identity_record, cancel)?,
            )?;
            let masks_record = self.input(request, ArtifactKind::ObjectMasks)?;
            let masks = crate::object_masks::ObjectMasksArtifact::from_json(
                &self.document(masks_record, cancel)?,
            )?;
            if identities.semantic_inventory != semantic_record.content_hash
                || masks.semantic_inventory != semantic_record.content_hash
                || masks.object_identity != identity_record.content_hash
            {
                return Err(
                    "object references inputs come from different semantic evidence".into(),
                );
            }
            let (cameras, points, scale) = self.registered_geometry_with_scale(request, cancel)?;
            if cancel.is_canceled() {
                return Err("object references canceled".into());
            }
            let artifact = crate::object_references::package_object_references(
                &inventory,
                semantic_record.content_hash.clone(),
                &identities,
                identity_record.content_hash.clone(),
                &masks,
                masks_record.content_hash.clone(),
                &cameras,
                &points,
                scale,
            );
            artifact.validate()?;
            let output = ProjectPath::new(format!("{directory}/artifact.json"))
                .map_err(|e| e.to_string())?;
            let document = artifact.to_json();
            write_atomically(&output.resolve(&self.root), document.as_bytes())?;
            let mut produced = ProducedArtifact::new(
                output,
                ContentHash::of_bytes(document.as_bytes()),
                Reproducibility::Deterministic,
            );
            produced
                .observations
                .insert("packages".into(), artifact.packages.len().to_string());
            produced
                .observations
                .insert("unpackaged".into(), artifact.unpackaged.len().to_string());
            Ok(produced)
        })();
        match result {
            Ok(produced) => AttemptOutcome::Succeeded(produced),
            Err(_) if cancel.is_canceled() => AttemptOutcome::Canceled,
            Err(message) => AttemptOutcome::Failed(message),
        }
    }
}

impl BuiltInExecutor {
    #[cfg(not(target_arch = "wasm32"))]
    /// Built-in scene placement of generated candidates (#69), read-only.
    pub(in crate::scene_artifacts) fn object_placement(
        &self,
        request: &OperationRequest,
        cancel: &CancellationToken,
    ) -> AttemptOutcome {
        if cancel.is_canceled() {
            return AttemptOutcome::Canceled;
        }
        let directory = format!("artifacts/native/{}", request.operation.id);
        match self.collision(&request.operation.id, &directory) {
            Ok(Some(path)) => {
                return AttemptOutcome::Unsupported(format!(
                    "object placement output would overwrite declared path {}",
                    path.as_str()
                ))
            }
            Err(message) => return AttemptOutcome::Failed(message),
            Ok(None) => {}
        }
        let result = (|| -> Result<ProducedArtifact, String> {
            let inventory = SemanticInventoryArtifact::from_json(&self.document(
                self.input(request, ArtifactKind::SemanticInventory)?,
                cancel,
            )?)?;
            let identities = crate::object_identity::ObjectIdentityArtifact::from_json(
                &self.document(self.input(request, ArtifactKind::ObjectIdentity)?, cancel)?,
            )?;
            let references = crate::object_references::ObjectReferencesArtifact::from_json(
                &self.document(self.input(request, ArtifactKind::ObjectReferences)?, cancel)?,
            )?;
            let generation_record = self.input(request, ArtifactKind::GeneratedObjects)?;
            let generation = crate::object_generation::ObjectGenerationArtifact::from_json(
                &self.document(generation_record, cancel)?,
            )?;
            let (cameras, points) = self.registered_geometry(request, cancel)?;
            if cancel.is_canceled() {
                return Err("object placement canceled".into());
            }
            let keyframes = self.generation_keyframes(generation_record, cancel)?;
            inventory.validate_against_keyframes(&keyframes)?;
            let images = keyframes
                .frames
                .iter()
                .map(|f| {
                    keyframes
                        .load_pixels_with_cancel(&self.root, f.frame_index, || cancel.is_canceled())
                })
                .collect::<Result<Vec<_>, _>>()?;
            let frames = keyframes
                .frames
                .iter()
                .zip(&images)
                .map(|(f, bytes)| {
                    (
                        f.frame_index,
                        f.width as usize,
                        f.height as usize,
                        bytes.as_slice(),
                    )
                })
                .collect::<Vec<_>>();
            let mut artifact = crate::generated_scene::place_generated_meshes(
                &inventory,
                &identities,
                &references,
                &generation,
                &self.root,
                &cameras,
                &points,
                &frames,
                || cancel.is_canceled(),
            )?;
            artifact.object_generation = generation_record.content_hash.clone();
            artifact.validate()?;
            let output = ProjectPath::new(format!("{directory}/artifact.json"))
                .map_err(|e| e.to_string())?;
            let document = artifact.to_json();
            write_atomically(&output.resolve(&self.root), document.as_bytes())?;
            let mut produced = ProducedArtifact::new(
                output,
                ContentHash::of_bytes(document.as_bytes()),
                Reproducibility::Deterministic,
            );
            use crate::object_placement::ContactState;
            produced.observations.insert(
                "placed_objects".into(),
                artifact.placements.len().to_string(),
            );
            produced.observations.insert(
                "unplaced_objects".into(),
                artifact.unplaced.len().to_string(),
            );
            for (key, state) in [
                ("in_contact", ContactState::InContact),
                ("floating", ContactState::Floating),
                ("sunken", ContactState::Sunken),
                ("no_contact_evidence", ContactState::NoContactEvidence),
            ] {
                produced.observations.insert(
                    key.into(),
                    artifact
                        .placements
                        .iter()
                        .filter(|placement| placement.contact == state)
                        .count()
                        .to_string(),
                );
            }
            use crate::placement_validation::PlacementVerdict;
            for (key, verdict) in [
                ("placement_accepted", PlacementVerdict::Accepted),
                ("placement_approximate", PlacementVerdict::Approximate),
                ("placement_contradicted", PlacementVerdict::Contradicted),
            ] {
                produced.observations.insert(
                    key.into(),
                    artifact
                        .placements
                        .iter()
                        .filter(|placement| placement.validation.verdict == verdict)
                        .count()
                        .to_string(),
                );
            }
            produced
                .observations
                .insert("up_source".into(), format!("{:?}", artifact.up_source));
            Ok(produced)
        })();
        match result {
            Ok(produced) => AttemptOutcome::Succeeded(produced),
            Err(_) if cancel.is_canceled() => AttemptOutcome::Canceled,
            Err(message) => AttemptOutcome::Failed(message),
        }
    }
}
