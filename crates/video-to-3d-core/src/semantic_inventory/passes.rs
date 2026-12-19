//! Open-vocabulary detectors can change existing masks when another term
//! joins the prompt. Run disjoint vocabularies independently on identical
//! frames, then keep the original tracks and all observation references.
use super::*;

impl SemanticInventoryArtifact {
    pub fn with_detail_pass(mut self, mut detail: Self) -> Result<Self, String> {
        self.validate()?;
        detail.validate()?;
        if self.status != SegmentationStatus::Available || detail.status != self.status {
            return Err("Both detection passes must be available".into());
        }
        if detail.provider != self.provider || detail.frames != self.frames {
            return Err(
                "Detection passes need the same provider, runtime and frame identities".into(),
            );
        }
        self.vocabulary.source = VocabularySource::Project;
        self.vocabulary.terms.append(&mut detail.vocabulary.terms);
        self.vocabulary.validate()?;

        let namespace = self.detail_namespace();
        self.append_tracks(detail, &namespace);
        self.validate()?;
        Ok(self)
    }

    /// Keep independently tracked windows separate. The primary pass is
    /// authoritative for the order, number and identity of source frames.
    pub fn with_detail_windows(self, windows: Vec<Self>) -> Result<Self, String> {
        let mut iter = windows.into_iter();
        let mut detail = iter.next().ok_or("Missing detail windows")?;
        detail.validate()?;
        for (index, mut window) in iter.enumerate() {
            window.validate()?;
            if window.status != SegmentationStatus::Available
                || window.provider != detail.provider
                || window.vocabulary != detail.vocabulary
            {
                return Err("Inconsistent detail window status, provider or vocabulary".into());
            }
            detail.frames.append(&mut window.frames);
            detail.append_tracks(window, &format!("window{}-", index + 2));
        }
        self.with_detail_pass(detail)
    }

    fn detail_namespace(&self) -> String {
        // A replay can start with the result of an earlier detail pass.
        let mut namespace = String::from("detail-");
        let mut sequence = 1;
        while self
            .observations
            .iter()
            .any(|o| o.id.starts_with(&namespace))
            || self.tracks.iter().any(|t| t.id.starts_with(&namespace))
        {
            sequence += 1;
            namespace = format!("detail{sequence}-");
        }
        namespace
    }

    fn append_tracks(&mut self, mut detail: Self, namespace: &str) {
        let prefix = |id: &mut String| id.insert_str(0, namespace);
        for o in &mut detail.observations {
            prefix(&mut o.id);
        }
        for t in &mut detail.tracks {
            prefix(&mut t.id);
            t.observations.iter_mut().for_each(prefix);
        }
        for gap in &mut detail.uncertainties {
            if let Some(id) = &mut gap.observation {
                prefix(id);
            }
        }
        self.observations.append(&mut detail.observations);
        self.tracks.append(&mut detail.tracks);
        self.uncertainties.append(&mut detail.uncertainties);
        self.measurements = self
            .measurements
            .take()
            .zip(detail.measurements)
            .map(|(a, b)| SemanticMeasurements {
                elapsed_seconds: a.elapsed_seconds + b.elapsed_seconds,
                peak_gpu_memory_bytes: a
                    .peak_gpu_memory_bytes
                    .zip(b.peak_gpu_memory_bytes)
                    .map(|(x, y)| x.max(y)),
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pass(term: &str) -> SemanticInventoryArtifact {
        let hash = ContentHash::of_bytes(&[1, 2, 3, 4]);
        let frame =
            |i| serde_json::json!({"frame_index":i,"content_hash":hash,"width":1,"height":1});
        let observation = |i| {
            serde_json::json!({"id":format!("o-{i}"),"frame_index":i,"label":term,
            "bbox":[0.,0.,1.,1.],"detection_confidence":1.,"mask_confidence":1.,
            "mask":{"encoding":"rle_row_major","width":1,"height":1,"counts":[0,1]}})
        };
        SemanticInventoryArtifact::from_json(&serde_json::json!({
            "schema_version":1,"status":"available",
            "provider":{"id":"fixture","revision":"1","runtime":{"name":"test","version":"1","device":"cpu"},
            "models":[{"role":"detector","id":"fixture","version":"1","url":"local"}]},
            "vocabulary":{"source":"project","terms":[term]},"frames":[frame(0),frame(1)],
            "observations":[observation(0),observation(1)],
            "tracks":[{"id":"track-0","label":term,"observations":["o-0","o-1"],"association_confidence":1.}],
            "uncertainties":[{"kind":"weak","frame_index":0,"observation":"o-0","label":term,"reason":"test"}],
            "measurements":{"elapsed_seconds":2.,"peak_gpu_memory_bytes":8}
        }).to_string()).unwrap()
    }

    #[test]
    fn keeps_primary_ids_and_remaps_references_in_independent_pass() {
        let mut detail = pass("hook");
        detail.measurements.as_mut().unwrap().peak_gpu_memory_bytes = Some(5);
        let all = pass("door").with_detail_pass(detail).unwrap();
        assert_eq!(all.tracks[0].observations, ["o-0", "o-1"]);
        assert_eq!(all.tracks[1].observations, ["detail-o-0", "detail-o-1"]);
        assert_eq!(
            all.uncertainties[1].observation.as_deref(),
            Some("detail-o-0")
        );
        let m = all.measurements.unwrap();
        assert_eq!((m.elapsed_seconds, m.peak_gpu_memory_bytes), (4., Some(8)));
    }

    #[test]
    fn replay_keeps_the_first_detail_pass_addressable() {
        let all = pass("door")
            .with_detail_pass(pass("hook"))
            .unwrap()
            .with_detail_pass(pass("handle"))
            .unwrap();
        assert_eq!(all.tracks[1].id, "detail-track-0");
        assert_eq!(all.tracks[2].id, "detail2-track-0");
        assert_eq!(
            all.uncertainties[2].observation.as_deref(),
            Some("detail2-o-0")
        );
    }

    #[test]
    fn windows_must_cover_the_original_frames_in_order_without_reusing_ids() {
        let mut primary = pass("door");
        let first = pass("desk");
        let mut second = first.clone();
        for f in &mut second.frames {
            f.frame_index += 2;
        }
        for o in &mut second.observations {
            o.frame_index += 2;
        }
        second.uncertainties[0].frame_index = 2;
        primary.frames.extend(second.frames.clone());
        let join = |w| primary.clone().with_detail_windows(w);
        assert!(join(vec![]).is_err());
        assert!(join(vec![first.clone()]).is_err());
        assert!(join(vec![second.clone(), first.clone()]).is_err());
        assert!(join(vec![first.clone(), first.clone()]).is_err());
        let all = join(vec![first, second]).unwrap();
        assert_eq!(all.tracks[2].id, "detail-window2-track-0");
        assert_eq!(all.tracks[2].observations[1], "detail-window2-o-1");
        assert_eq!(all.measurements.unwrap().elapsed_seconds, 6.);
    }

    #[test]
    fn rejects_changed_source_or_incompatible_passes() {
        let mut changed = pass("hook");
        changed.frames[0].content_hash = ContentHash::of_bytes(&[4, 3, 2, 1]);
        assert!(pass("door").with_detail_pass(changed).is_err());
        let mut changed = pass("hook");
        changed.provider.revision = "2".into();
        assert!(pass("door").with_detail_pass(changed).is_err());
        assert!(pass("hook").with_detail_pass(pass("hook")).is_err());
    }
}
