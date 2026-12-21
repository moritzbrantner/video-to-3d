//! Retry one unexpectedly small fitting mask using two independent SAM
//! video tracks. The reserved image cannot be a seed, target or intermediate.
use super::*;
use correspondence::Sample;

#[derive(Deserialize)]
pub(super) struct Prediction {
    seeds: [String; 2],
    hashes: Vec<ContentHash>,
    counts: [Vec<u64>; 2],
}

pub(super) type Input<'a> = (
    &'a BTreeMap<String, Prediction>,
    &'a BTreeMap<usize, Crop<'a>>,
);

pub(super) struct Context<'a> {
    pub input: Input<'a>,
    pub samples: &'a [&'a Sample<'a>],
    pub masks: &'a [mv::View<'a>],
    pub frames: &'a [mv::FramePixels<'a>],
    pub request: &'a ReconstructionRequest,
    pub bounds: (V, V),
}

// Limit inference to short spans sharing the same side of the check frame.
// Ask for the strongest contraction, independent of check-mask scores.
fn contraction(areas: &[(usize, u64)]) -> Option<[usize; 3]> {
    let held = areas[areas.len() / 2].0;
    areas
        .iter()
        .enumerate()
        .filter_map(|(i, &(target, area))| {
            if target == held {
                return None;
            }
            let mut neighbors = areas
                .iter()
                .enumerate()
                .filter_map(|(j, &(frame, _))| {
                    let distance = target.abs_diff(frame);
                    (frame != held
                        && (frame < held) == (target < held)
                        && (1..=16).contains(&distance))
                    .then_some((distance, j))
                })
                .collect::<Vec<_>>();
            neighbors.sort_unstable();
            let [(_, a), (_, b), ..] = neighbors[..] else {
                return None;
            };
            let ratio = area as f64 / areas[a].1.min(areas[b].1) as f64;
            (ratio < 0.5).then_some((ratio, [i, a, b]))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, ids)| ids)
}

fn decode(counts: &[u64], n: usize) -> Option<Vec<bool>> {
    if counts.len() > n + 1
        || counts.iter().try_fold(0u64, |sum, &v| sum.checked_add(v))? != n as u64
    {
        return None;
    }
    Some(
        counts
            .iter()
            .enumerate()
            .flat_map(|(i, &len)| std::iter::repeat_n(i % 2 == 1, len as usize))
            .collect(),
    )
}

// Exclude every enclosed background component, even if both tracks fill it.
fn exterior(mask: &[bool], w: usize) -> Vec<bool> {
    let mut seen = vec![false; mask.len()];
    let mut stack = vec![];
    for (i, &hit) in mask.iter().enumerate() {
        if !hit && (i < w || i + w >= mask.len() || i % w == 0 || i % w == w - 1) {
            stack.push(i);
        }
    }
    while let Some(i) = stack.pop() {
        if mask[i] || std::mem::replace(&mut seen[i], true) {
            continue;
        }
        if i >= w {
            stack.push(i - w);
        }
        if i + w < mask.len() {
            stack.push(i + w);
        }
        if i % w > 0 {
            stack.push(i - 1);
        }
        if i % w < w - 1 {
            stack.push(i + 1);
        }
    }
    seen
}

fn merge(
    original: &[bool],
    parent: &[bool],
    w: usize,
    counts: &[Vec<u64>; 2],
) -> Result<(Vec<u64>, usize), &'static str> {
    let a = decode(&counts[0], original.len()).ok_or("invalid video mask")?;
    let b = decode(&counts[1], original.len()).ok_or("invalid video mask")?;
    let mut shared = 0;
    let mut union = 0;
    let mut retained = 0;
    let mut area = 0;
    let outside = exterior(original, w);
    let mut runs = vec![0u64];
    let mut added = 0;
    for i in 0..original.len() {
        let both = a[i] && b[i];
        shared += usize::from(both);
        union += usize::from(a[i] || b[i]);
        area += usize::from(original[i]);
        retained += usize::from(original[i] && both);
        let extra = both && parent[i] && outside[i];
        added += usize::from(extra);
        if (extra || original[i]) != (runs.len() % 2 == 0) {
            runs.push(0);
        }
        *runs.last_mut().unwrap() += 1;
    }
    if shared * 4 < union * 3 || retained * 5 < area * 4 {
        return Err("video tracks disagree");
    }
    if added == 0 || added > area * 2 || area + added >= parent.iter().filter(|&&b| b).count() {
        return Err("unsupported expansion");
    }
    Ok((runs, added))
}

impl Context<'_> {
    pub fn retry(&self, mesh: &mut mv::HullMesh, parallax: Option<&Value>) -> Value {
        let areas = self
            .samples
            .iter()
            .map(|s| {
                (
                    s.view.frame,
                    s.obs
                        .mask
                        .as_ref()
                        .unwrap()
                        .counts
                        .iter()
                        .skip(1)
                        .step_by(2)
                        .sum(),
                )
            })
            .collect::<Vec<_>>();
        let Some([i, a, b]) = contraction(&areas) else {
            return Value::Null;
        };
        let target = &self.samples[i].obs.id;
        let seeds = [a, b].map(|j| self.samples[j].obs.id.as_str());
        let frames = [i, a, b].map(|j| areas[j].0);
        let mut report = json!({"target":target,"seeds":seeds,"frames":frames,"accepted":false});
        let center =
            mesh.vertices.iter().map(|&v| V::from(v)).sum::<V>() / mesh.vertices.len() as f64;
        let eyes = self
            .samples
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != self.samples.len() / 2)
            .map(|(_, s)| s.view.eye);
        if !mv::footprint::diverse(center, eyes.clone()) {
            report["reason"] = json!("limited angles");
            return report;
        }
        let Some(prediction) = self.input.0.get(target) else {
            report["reason"] = json!("requested");
            return report;
        };
        let start = *frames.iter().min().unwrap();
        let end = *frames.iter().max().unwrap();
        if prediction.seeds != seeds
            || prediction.hashes.len() != end - start + 1
            || self.request.frames[start..=end]
                .iter()
                .zip(&prediction.hashes)
                .any(|(f, h)| ContentHash::of_bytes(&f.rgba) != *h)
        {
            report["reason"] = json!("mismatched video evidence");
            return report;
        }
        let n = parallax
            .and_then(|p| serde_json::from_value::<[f64; 3]>(p["normal"].clone()).ok())
            .map(V::from)
            .unwrap_or_else(|| eyes.map(|e| (e - center).normalize()).sum::<V>())
            .try_normalize(1e-8);
        let Some(n) = n else {
            report["reason"] = json!("unknown direction");
            return report;
        };
        let (min, max) = mesh
            .vertices
            .iter()
            .map(|&v| n.dot(&V::from(v)))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), x| {
                (l.min(x), h.max(x))
            });
        let clip = mv::DepthInterval {
            normal: n,
            min,
            max,
            taper: None,
        };
        match self.trial(i, prediction, mesh, clip, &mut report) {
            Ok(candidate) => {
                report["previous_outline"] =
                    json!(mv::check_outline(&self.masks[self.masks.len() / 2], mesh).1);
                report["accepted"] = json!(true);
                *mesh = candidate;
            }
            Err(reason) => report["reason"] = json!(reason),
        }
        report
    }

    fn trial(
        &self,
        i: usize,
        prediction: &Prediction,
        mesh: &mv::HullMesh,
        clip: mv::DepthInterval,
        report: &mut Value,
    ) -> Result<mv::HullMesh, &'static str> {
        let sample = self.samples[i];
        let crop = &self.input.1[&sample.view.frame];
        let node = crop
            .nodes
            .iter()
            .find(|p| p.obs.id == sample.obs.id)
            .ok_or("missing source")?;
        let source = node.parent.map_or(crop.root, |j| &crop.nodes[j].obs);
        let mut obs = sample.obs.clone();
        let mask = obs.mask.as_mut().unwrap();
        let parent = decode(
            &source.mask.as_ref().unwrap().counts,
            self.masks[i].pixels().len(),
        )
        .ok_or("invalid parent")?;
        let (counts, added) = merge(
            self.masks[i].pixels(),
            &parent,
            mask.width as usize,
            &prediction.counts,
        )?;
        mask.counts = counts;
        obs.bbox = mask.foreground_bounds().ok_or("empty expansion")?;
        let cameras = self
            .samples
            .iter()
            .map(|s| s.view.camera())
            .collect::<Vec<_>>();
        let masks = self
            .samples
            .iter()
            .zip(&cameras)
            .enumerate()
            .map(|(j, (s, c))| mv::View::new(c, if j == i { &obs } else { s.obs }).unwrap())
            .collect::<Vec<_>>();
        let mut trial = mv::HullOutcome::default();
        mv::reconstruct_on_grid(
            &masks,
            self.masks,
            &[],
            false,
            &mut trial,
            self.frames,
            mv::Carving::SoftIntersection(Some(clip)),
        )?;
        let candidate = trial.mesh.ok_or("no shared volume")?;
        let before = scores(self.masks, mesh);
        let after = scores(self.masks, &candidate);
        report["before"] = json!(before);
        report["after"] = json!(after);
        report["added"] = json!(added);
        // Preserve the original check, including explicit background holes.
        // Validate support against the original masks, before any expansion.
        if after[0] <= before[0] || after[1] < before[1] || after[0].min(after[1]) < 0.55 {
            return Err("outline mismatch");
        }
        if candidate.validation.verdict != PlacementVerdict::Accepted
            || !within_parent(&candidate.vertices, self.bounds, None)
            || !mv::component::single_surface(&candidate.triangles, candidate.vertices.len())
        {
            return Err("invalid surface");
        }
        report["runs"] = json!(obs.mask.unwrap().counts);
        Ok(candidate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracking_stays_on_one_side_of_the_reserved_frame_even_when_out_of_order() {
        let mut sequence = [
            (1, 80),
            (4, 160),
            (6, 240),
            (15, 15),
            (10, 22),
            (20, 150),
            (24, 140),
        ];
        assert_eq!(contraction(&sequence), Some([4, 2, 1]));
        sequence[4].1 = 200;
        assert_eq!(contraction(&sequence), None);
        sequence[5].1 = 200;
        sequence[6].1 = 15;
        assert_eq!(contraction(&sequence), None);
        sequence[4] = (18, 220);
        assert_eq!(contraction(&sequence), Some([6, 5, 4]));
        sequence[6].0 = 38;
        assert_eq!(contraction(&sequence), None);
    }

    fn encode(pixels: &[bool]) -> Vec<u64> {
        let mut out = vec![];
        if pixels[0] {
            out.push(0);
        }
        out.extend(pixels.chunk_by(|a, b| a == b).map(|p| p.len() as u64));
        out
    }

    #[test]
    fn agreement_preserves_openings_source_pixels_and_parent_limits() {
        let mut ring = [false; 49];
        for i in [8, 9, 10, 15, 17, 22, 23, 24] {
            ring[i] = true;
        }
        let mut parent = [true; 49];
        parent[7] = false;
        let mut a = ring;
        for i in [7, 11, 16, 18, 25] {
            a[i] = true;
        }
        let mut b = a;
        b[8] = false;
        b[25] = false;
        let (runs, added) = merge(&ring, &parent, 7, &[encode(&a), encode(&b)]).unwrap();
        assert_eq!(added, 2);
        ring[11] = true;
        ring[18] = true;
        assert_eq!(decode(&runs, 49).unwrap(), ring);
        assert!(merge(&ring, &parent, 7, &[encode(&a), vec![0, 49]]).is_err());
        assert!(merge(&ring, &parent, 7, &[vec![u64::MAX, 1], encode(&b)]).is_err());
        assert!(merge(&ring, &parent, 7, &[vec![1, 47], encode(&b)]).is_err());
    }
}
