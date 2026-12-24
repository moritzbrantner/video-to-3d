//! Geometric separation of independently moving content from the static camera solve
//! (#88).
//!
//! A static scene point moves between two frames along the epipolar geometry of the
//! camera motion. A feature on a moving person, vehicle or animal generally does not.
//! Single epipolar outliers are mostly mismatches or noise, so content counts as dynamic
//! only when it disagrees with the dominant (static) essential geometry over at least
//! [`MIN_DYNAMIC_TRACK_FRAMES`] consecutive frames *and* moves as a group with other such
//! tracks. Its matches, and every match that touches its per-frame region, are removed
//! before seeding, registration and landmark triangulation, and kept as frame-indexed
//! dynamic evidence instead. A clip without such groups keeps its matches unchanged.

use super::types::{Feature, FeatureMatch};
use crate::two_view;
use serde::{Deserialize, Serialize};

/// Frames a track must disagree with the static geometry in, consecutively.
pub(crate) const MIN_DYNAMIC_TRACK_FRAMES: usize = 3;
/// Dynamic tracks that must move together (share a frame within the group radius).
const MIN_DYNAMIC_GROUP_TRACKS: usize = 3;
/// Group radius as a fraction of the image diagonal.
const DYNAMIC_GROUP_RADIUS_FRACTION: f32 = 0.12;
/// Largest deviation of one link's image motion from its track's mean motion.
const MAX_TRACK_MOTION_DEVIATION_PIXELS: f32 = 4.0;
/// Largest difference between the mean image motions of tracks that move together.
const MAX_GROUP_MOTION_DIFFERENCE_PIXELS: f32 = 6.0;
/// Pixels added around each region's observed features.
const DYNAMIC_REGION_PADDING_PIXELS: u32 = 6;
/// A pair's essential geometry is trusted as the static reference only when it explains
/// at least this share of the pair's matches.
const MIN_STATIC_INLIER_RATIO: f32 = 0.5;

/// One feature position of a dynamic track, in its own frame.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DynamicObservation {
    pub frame_index: usize,
    pub x: u32,
    pub y: u32,
}

/// A feature track that disagrees with the static camera geometry in every link.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DynamicTrack {
    /// Consecutive frames, in frame order.
    pub observations: Vec<DynamicObservation>,
}

/// The padded image-space extent of one group of dynamic tracks in one frame. Inclusive.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DynamicRegion {
    pub frame_index: usize,
    pub min_x: u32,
    pub min_y: u32,
    pub max_x: u32,
    pub max_y: u32,
    /// Dynamic tracks observed inside the region in this frame.
    pub tracks: usize,
}

impl DynamicRegion {
    fn contains(&self, x: u32, y: u32) -> bool {
        (self.min_x..=self.max_x).contains(&x) && (self.min_y..=self.max_y).contains(&y)
    }
}

/// Independently moving content separated from the static solve. Empty (and omitted from
/// the serialized stats) for a static-only clip.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DynamicContentStats {
    pub tracks: Vec<DynamicTrack>,
    /// Sorted by frame, then position.
    pub regions: Vec<DynamicRegion>,
    /// Adjacent matches removed from the static solve: the dynamic tracks' own links and
    /// every other match with an end inside a dynamic region.
    pub excluded_matches: usize,
}

impl DynamicContentStats {
    pub fn is_empty(&self) -> bool {
        self.tracks.is_empty()
    }

    /// The camera-stage diagnostic, when dynamic content was separated.
    pub(crate) fn warning(&self) -> Option<String> {
        let first = self.regions.first()?.frame_index;
        let last = self.regions.last()?.frame_index;
        let mut frames: Vec<usize> = self
            .regions
            .iter()
            .map(|region| region.frame_index)
            .collect();
        frames.dedup();
        Some(format!(
            "Independently moving content: {} feature track(s) disagree with the static camera geometry over at least {MIN_DYNAMIC_TRACK_FRAMES} consecutive frames and move together in {} region(s) across {} frame(s) ({}–{}). They and {} adjacent match(es) touching those regions were excluded from camera seeding, registration and sparse landmarks and are kept as frame-indexed dynamic evidence. Dense depth is not yet masked by these regions.",
            self.tracks.len(),
            self.regions.len(),
            frames.len(),
            first + 1,
            last + 1,
            self.excluded_matches,
        ))
    }
}

/// Splits `adjacent_matches` (pair `i` joins frames `i`, `i + 1`) into the static matches
/// the camera solve may use and the dynamic content it must not.
pub(crate) fn separate_dynamic_content(
    features: &[Vec<Feature>],
    adjacent_matches: Vec<Vec<FeatureMatch>>,
    width: u32,
    height: u32,
    focal: f64,
) -> (Vec<Vec<FeatureMatch>>, DynamicContentStats) {
    let outliers: Vec<Vec<bool>> = adjacent_matches
        .iter()
        .enumerate()
        .map(|(pair, matches)| static_outliers(features, pair, matches, width, height, focal))
        .collect();

    // Chain outlier links into tracks: (pair, match index) per link.
    let mut chains: Vec<Vec<(usize, usize)>> = Vec::new();
    for (pair, matches) in adjacent_matches.iter().enumerate() {
        for (index, feature_match) in matches.iter().enumerate() {
            if !outliers[pair][index] {
                continue;
            }
            let continues_earlier = pair > 0
                && adjacent_matches[pair - 1]
                    .iter()
                    .zip(&outliers[pair - 1])
                    .any(|(previous, &outlier)| outlier && previous.b == feature_match.a);
            if continues_earlier {
                continue;
            }
            let mut chain = vec![(pair, index)];
            let mut feature = feature_match.b;
            for next_pair in pair + 1..adjacent_matches.len() {
                let Some(next) = adjacent_matches[next_pair]
                    .iter()
                    .position(|candidate| candidate.a == feature)
                    .filter(|&next| outliers[next_pair][next])
                else {
                    break;
                };
                chain.push((next_pair, next));
                feature = adjacent_matches[next_pair][next].b;
            }
            if chain.len() + 1 >= MIN_DYNAMIC_TRACK_FRAMES {
                chains.push(chain);
            }
        }
    }
    // Chained mismatches jump around; a moving feature keeps a steady image motion.
    let (chains, candidates): (Vec<_>, Vec<_>) = chains
        .into_iter()
        .filter_map(|chain| {
            let track = track_observations(features, &adjacent_matches, &chain);
            let motion = steady_motion(&track)?;
            Some((chain, (track, motion)))
        })
        .unzip();

    let radius = DYNAMIC_GROUP_RADIUS_FRACTION * (width as f32).hypot(height as f32);
    let grouped: Vec<bool> = candidates
        .iter()
        .enumerate()
        .map(|(index, (track, motion))| {
            track.observations.iter().any(|observation| {
                let neighbours = candidates
                    .iter()
                    .enumerate()
                    .filter(|&(other, _)| other != index)
                    .filter(|(_, (other, other_motion))| {
                        (motion[0] - other_motion[0]).hypot(motion[1] - other_motion[1])
                            <= MAX_GROUP_MOTION_DIFFERENCE_PIXELS
                            && other.observations.iter().any(|candidate| {
                                candidate.frame_index == observation.frame_index
                                    && distance(candidate, observation) <= radius
                            })
                    })
                    .count();
                neighbours + 1 >= MIN_DYNAMIC_GROUP_TRACKS
            })
        })
        .collect();
    let mut grouped_chains = Vec::new();
    for ((chain, (_, motion)), grouped) in chains.into_iter().zip(candidates).zip(grouped) {
        if grouped {
            // A link the dominant geometry happens to explain still belongs to the track
            // when it continues the track's steady motion.
            let mut chain = extend_chain(chain, motion, features, &adjacent_matches);
            // Two chains split by such a link extend into each other. Matches are one to
            // one, so chains that share a link follow the same feature: keep one track.
            grouped_chains.retain(|other: &Vec<(usize, usize)>| {
                let shared = other.iter().any(|link| chain.contains(link));
                if shared {
                    chain.extend(other);
                    chain.sort_unstable();
                    chain.dedup();
                }
                !shared
            });
            grouped_chains.push(chain);
        }
    }
    let mut dynamic_links = vec![Vec::new(); adjacent_matches.len()];
    let mut tracks = Vec::new();
    for chain in &grouped_chains {
        for &(pair, index) in chain {
            dynamic_links[pair].push(index);
        }
        tracks.push(track_observations(features, &adjacent_matches, chain));
    }
    if tracks.is_empty() {
        return (adjacent_matches, DynamicContentStats::default());
    }

    let regions = dynamic_regions(&tracks, radius, width, height);
    let mut excluded_matches = 0;
    let static_matches = adjacent_matches
        .into_iter()
        .enumerate()
        .map(|(pair, matches)| {
            let before = matches.len();
            let kept: Vec<FeatureMatch> = matches
                .into_iter()
                .enumerate()
                .filter(|(index, feature_match)| {
                    !dynamic_links[pair].contains(index)
                        && !in_region(&regions, pair, &features[pair][feature_match.a])
                        && !in_region(&regions, pair + 1, &features[pair + 1][feature_match.b])
                })
                .map(|(_, feature_match)| feature_match)
                .collect();
            excluded_matches += before - kept.len();
            kept
        })
        .collect();
    (
        static_matches,
        DynamicContentStats {
            tracks,
            regions,
            excluded_matches,
        },
    )
}

/// Per match of `pair`, whether it disagrees with the pair's dominant essential geometry.
/// All `false` when that geometry cannot be trusted as the static reference.
fn static_outliers(
    features: &[Vec<Feature>],
    pair: usize,
    matches: &[FeatureMatch],
    width: u32,
    height: u32,
    focal: f64,
) -> Vec<bool> {
    let points: Vec<two_view::PixelCorrespondence> = matches
        .iter()
        .map(|feature_match| {
            let (a, b) = (
                &features[pair][feature_match.a],
                &features[pair + 1][feature_match.b],
            );
            two_view::PixelCorrespondence {
                source_feature_index: feature_match.a,
                descriptor_distance: feature_match.distance,
                source: [a.x as f64, a.y as f64],
                target: [b.x as f64, b.y as f64],
            }
        })
        .collect();
    match two_view::essential_inlier_mask(&points, width, height, focal) {
        Some(mask)
            if mask.iter().filter(|&&inlier| inlier).count() as f32
                >= MIN_STATIC_INLIER_RATIO * mask.len() as f32 =>
        {
            mask.into_iter().map(|inlier| !inlier).collect()
        }
        _ => vec![false; matches.len()],
    }
}

fn track_observations(
    features: &[Vec<Feature>],
    adjacent_matches: &[Vec<FeatureMatch>],
    chain: &[(usize, usize)],
) -> DynamicTrack {
    let (first_pair, first) = chain[0];
    let start = &features[first_pair][adjacent_matches[first_pair][first].a];
    let mut observations = vec![DynamicObservation {
        frame_index: first_pair,
        x: start.x,
        y: start.y,
    }];
    observations.extend(chain.iter().map(|&(pair, index)| {
        let feature = &features[pair + 1][adjacent_matches[pair][index].b];
        DynamicObservation {
            frame_index: pair + 1,
            x: feature.x,
            y: feature.y,
        }
    }));
    DynamicTrack { observations }
}

/// Extends a dynamic chain backward and forward through adjacent matches whose image
/// motion stays within [`MAX_TRACK_MOTION_DEVIATION_PIXELS`] of the track's `motion`.
fn extend_chain(
    mut chain: Vec<(usize, usize)>,
    motion: [f32; 2],
    features: &[Vec<Feature>],
    adjacent_matches: &[Vec<FeatureMatch>],
) -> Vec<(usize, usize)> {
    let steady = |pair: usize, feature_match: &FeatureMatch| {
        let (a, b) = (
            &features[pair][feature_match.a],
            &features[pair + 1][feature_match.b],
        );
        (b.x as f32 - a.x as f32 - motion[0]).hypot(b.y as f32 - a.y as f32 - motion[1])
            <= MAX_TRACK_MOTION_DEVIATION_PIXELS
    };
    loop {
        let (pair, index) = chain[0];
        let feature = adjacent_matches[pair][index].a;
        let Some(previous) = pair.checked_sub(1).and_then(|previous| {
            adjacent_matches[previous]
                .iter()
                .position(|candidate| candidate.b == feature)
                .filter(|&found| steady(previous, &adjacent_matches[previous][found]))
                .map(|found| (previous, found))
        }) else {
            break;
        };
        chain.insert(0, previous);
    }
    loop {
        let (pair, index) = chain[chain.len() - 1];
        let feature = adjacent_matches[pair][index].b;
        let next = pair + 1;
        let Some(found) = adjacent_matches.get(next).and_then(|matches| {
            matches
                .iter()
                .position(|candidate| candidate.a == feature)
                .filter(|&found| steady(next, &matches[found]))
        }) else {
            break;
        };
        chain.push((next, found));
    }
    chain
}

/// The track's mean per-frame image motion, when every link stays within
/// [`MAX_TRACK_MOTION_DEVIATION_PIXELS`] of it.
fn steady_motion(track: &DynamicTrack) -> Option<[f32; 2]> {
    let links: Vec<[f32; 2]> = track
        .observations
        .windows(2)
        .map(|pair| {
            [
                pair[1].x as f32 - pair[0].x as f32,
                pair[1].y as f32 - pair[0].y as f32,
            ]
        })
        .collect();
    let count = links.len() as f32;
    let mean = [
        links.iter().map(|link| link[0]).sum::<f32>() / count,
        links.iter().map(|link| link[1]).sum::<f32>() / count,
    ];
    links
        .iter()
        .all(|link| {
            (link[0] - mean[0]).hypot(link[1] - mean[1]) <= MAX_TRACK_MOTION_DEVIATION_PIXELS
        })
        .then_some(mean)
}

fn distance(a: &DynamicObservation, b: &DynamicObservation) -> f32 {
    (a.x as f32 - b.x as f32).hypot(a.y as f32 - b.y as f32)
}

/// Per frame, single-linkage groups of dynamic observations within `radius`, padded.
fn dynamic_regions(
    tracks: &[DynamicTrack],
    radius: f32,
    width: u32,
    height: u32,
) -> Vec<DynamicRegion> {
    let mut observations: Vec<DynamicObservation> = tracks
        .iter()
        .flat_map(|track| track.observations.iter().copied())
        .collect();
    observations.sort_by_key(|observation| (observation.frame_index, observation.y, observation.x));
    let mut regions = Vec::new();
    for frame in observations.chunk_by(|a, b| a.frame_index == b.frame_index) {
        let mut group: Vec<usize> = (0..frame.len()).collect();
        // Merge until stable; frames hold few dynamic observations.
        let mut changed = true;
        while changed {
            changed = false;
            for a in 0..frame.len() {
                for b in a + 1..frame.len() {
                    if group[a] != group[b] && distance(&frame[a], &frame[b]) <= radius {
                        let (keep, drop) = (group[a].min(group[b]), group[a].max(group[b]));
                        group
                            .iter_mut()
                            .filter(|g| **g == drop)
                            .for_each(|g| *g = keep);
                        changed = true;
                    }
                }
            }
        }
        let mut ids = group.clone();
        ids.sort_unstable();
        ids.dedup();
        for id in ids {
            let members: Vec<&DynamicObservation> = frame
                .iter()
                .zip(&group)
                .filter_map(|(observation, &g)| (g == id).then_some(observation))
                .collect();
            let pad = DYNAMIC_REGION_PADDING_PIXELS;
            regions.push(DynamicRegion {
                frame_index: frame[0].frame_index,
                min_x: members
                    .iter()
                    .map(|o| o.x)
                    .min()
                    .unwrap()
                    .saturating_sub(pad),
                min_y: members
                    .iter()
                    .map(|o| o.y)
                    .min()
                    .unwrap()
                    .saturating_sub(pad),
                max_x: (members.iter().map(|o| o.x).max().unwrap() + pad).min(width - 1),
                max_y: (members.iter().map(|o| o.y).max().unwrap() + pad).min(height - 1),
                tracks: members.len(),
            });
        }
    }
    regions.sort_by_key(|region| (region.frame_index, region.min_y, region.min_x));
    regions
}

fn in_region(regions: &[DynamicRegion], frame_index: usize, feature: &Feature) -> bool {
    regions
        .iter()
        .any(|region| region.frame_index == frame_index && region.contains(feature.x, feature.y))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_track_interrupted_by_one_explained_link_is_reported_once() {
        const FRAMES: usize = 8;
        const MOVING: usize = 4;
        let feature = |x: f64, y: f64| Feature {
            x: x.round() as u32,
            y: y.round() as u32,
            score: 1.0,
            descriptor: vec![0],
        };
        // The camera steps sideways, so static points only move along image rows. The
        // moving group also drops 3 px per frame, except on the link from frame 3 to 4.
        let features: Vec<Vec<Feature>> = (0..FRAMES)
            .map(|frame| {
                let drop = 3.0 * (frame - usize::from(frame > 3)) as f64;
                let still = (0..48).map(|index| {
                    let depth = 3.0 + ((index * 7) % 11) as f64 * 0.4;
                    let x = 60.0 + (index % 8) as f64 * 70.0 - 40.0 * frame as f64 / depth;
                    feature(x + 60.0, 40.0 + (index / 8) as f64 * 75.0)
                });
                let moving = (0..MOVING).map(|index| {
                    feature(
                        300.0 + 15.0 * index as f64 - 8.0 * frame as f64,
                        200.0 + drop,
                    )
                });
                still.chain(moving).collect()
            })
            .collect();
        let link: Vec<FeatureMatch> = (0..features[0].len())
            .map(|index| FeatureMatch {
                a: index,
                b: index,
                distance: 0.0,
            })
            .collect();

        let (kept, dynamic) =
            separate_dynamic_content(&features, vec![link; FRAMES - 1], 640, 480, 500.0);

        assert_eq!(dynamic.tracks.len(), MOVING);
        assert!(dynamic
            .tracks
            .iter()
            .all(|track| track.observations.len() == FRAMES));
        assert_eq!(dynamic.regions.len(), FRAMES);
        assert!(dynamic.regions.iter().all(|region| region.tracks == MOVING));
        assert!(kept.iter().all(|matches| matches.len() == 48));
    }
}
