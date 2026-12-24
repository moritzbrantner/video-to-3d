//! Object detection over decoded keyframes.

use crate::outcome::{Exit, Outcome};
use crate::settings::semantic_sidecar;
use std::path::Path;
use video_to_3d_core::scene_runner::CancellationToken;

pub(crate) fn run(path: &Path, terms: &[String]) -> Outcome {
    use video_to_3d_core::scene_artifacts::{detect_keyframe_objects, KeyframesArtifact};
    use video_to_3d_core::semantic_inventory::{
        default_room_vocabulary, SemanticVocabulary, VocabularySource,
    };
    let document =
        std::fs::read_to_string(path).map_err(|e| (e.to_string(), Exit::InvalidProject))?;
    let frames = KeyframesArtifact::from_json(&document).map_err(|e| (e, Exit::InvalidProject))?;
    let artifact = detect_keyframe_objects(
        path.parent().unwrap_or_else(|| std::path::Path::new(".")),
        &frames,
        &semantic_sidecar(),
        "grounded-sam",
        "1",
        if terms.is_empty() {
            SemanticVocabulary {
                source: VocabularySource::Default,
                terms: default_room_vocabulary(),
            }
        } else {
            SemanticVocabulary {
                source: VocabularySource::Project,
                terms: terms.to_vec(),
            }
        },
        &CancellationToken::new(),
    )
    .map_err(|e| (e, Exit::OperationFailure))?
    .ok_or_else(|| ("object detection canceled".into(), Exit::Incomplete))?;
    Ok((
        serde_json::to_value(artifact).map_err(|e| (e.to_string(), Exit::Internal))?,
        Exit::Success,
    ))
}
