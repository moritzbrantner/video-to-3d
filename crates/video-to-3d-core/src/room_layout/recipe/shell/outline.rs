//! Infer orthogonal returns from exposed features between groups of
//! objects on adjoining walls. Keep all measurements in the room gauge.
use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct Rect {
    pub lo: V,
    pub hi: V,
}

impl Rect {
    fn end(self, axis: V) -> f64 {
        self.lo.dot(&axis).max(self.hi.dot(&axis))
    }
    fn start(self, axis: V) -> f64 {
        -self.end(-axis)
    }
    pub fn center(self) -> V {
        (self.lo + self.hi) * 0.5
    }
    pub fn size(self) -> V {
        self.hi - self.lo
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Turn {
    pub side: i32,
    pub back: i32,
    pub cut: Rect,
    pub landmarks: usize,
}

fn estimate(
    room: Rect,
    side: i32,
    back: i32,
    boxes: &[Rect],
    e: &WallEvidence,
    height: f64,
) -> Option<Turn> {
    let x = depth(side);
    let y = depth(back);
    let rear = room.end(y);
    let outer = room.end(x);
    let end_group = boxes
        .iter()
        .filter(|b| b.end(y) > rear - 0.045 * height && b.size().z > 0.1 * height)
        .collect::<Vec<_>>();
    if end_group.len() < 2 {
        return None;
    }
    let edge = end_group.iter().map(|b| b.end(x)).reduce(f64::max)?;
    let limit = end_group
        .iter()
        .filter(|b| b.end(x) > edge - height * 0.2)
        .map(|b| b.start(y))
        .reduce(f64::min)?;
    if outer - edge < 0.09 * height {
        return None;
    }
    // An object against the other wall limits how far the return can
    // extend. The exposed band must be separate from both end groups.
    let stop = boxes
        .iter()
        .filter(|b| b.end(x) > outer - 0.06 * height)
        .map(|b| b.end(y))
        .reduce(f64::max)?;
    if limit - stop < height * 0.15 {
        return None;
    }
    let mut along = vec![];
    let mut heights = vec![];
    for &p in e.landmarks {
        let p = V::from(p) / e.scale - V::z() * e.floor;
        let v = p.dot(&y);
        if (p.dot(&x) - edge).abs() < 0.042 * height
            && v > stop
            && v < limit - 0.025 * height
            && (0.01..0.98).contains(&(p.z / height))
        {
            along.push(v);
            heights.push(p.z);
        }
    }
    let count = along.len();
    if count < 12 {
        return None;
    }
    along.sort_by(f64::total_cmp);
    heights.sort_by(f64::total_cmp);
    if heights[count * 9 / 10] - heights[count / 10] < 0.42 * height
        || along[count * 9 / 10] - along[count / 10] < 0.14 * height
    {
        return None;
    }
    let start = if along[count / 10] - stop < height * 0.10 {
        stop
    } else {
        along[count / 20]
    };
    // A projecting inset or return may be slightly behind the face.
    // Include its entire extent rather than clipping the mesh.
    let plane = boxes
        .iter()
        .filter(|b| b.end(y) > start + 1e-8)
        .map(|b| b.end(x))
        .reduce(f64::max)?;
    if plane - edge > 0.06 * height || plane >= outer - 0.06 * height {
        return None;
    }
    let a = x * plane + y * start;
    let b = x * outer + y * rear;
    Some(Turn {
        side,
        back,
        cut: Rect {
            lo: a.inf(&b),
            hi: a.sup(&b),
        },
        landmarks: count,
    })
}

pub(super) fn detect(
    room: Rect,
    directions: &[i32],
    accepted: &[Candidate],
    e: &WallEvidence,
    height: f64,
) -> Vec<Turn> {
    let boxes = e
        .extents
        .iter()
        .map(|&(lo, hi)| Rect { lo, hi })
        .collect::<Vec<_>>();
    let mut options = vec![];
    for &back in directions {
        for &side in directions {
            if depth(side).dot(&depth(back)) != 0. {
                continue;
            }
            if let Some(turn) = estimate(room, side, back, &boxes, e, height) {
                let blocked = accepted
                    .iter()
                    .flat_map(|a| &a.track.views)
                    .any(|v| inside(turn.cut, v.eye));
                if !blocked {
                    options.push(turn);
                }
            }
        }
    }
    options.sort_by_key(|t| std::cmp::Reverse(t.landmarks));
    let mut turns: Vec<Turn> = vec![];
    for t in options {
        if turns.iter().all(|other| {
            (other.cut.lo.sup(&t.cut.lo) - other.cut.hi.inf(&t.cut.hi))
                .xy()
                .max()
                > 0.05 * height
        }) {
            turns.push(t);
        }
    }
    turns
}

fn inside(c: Rect, p: V) -> bool {
    (0..2).all(|k| p[k] > c.lo[k] && p[k] < c.hi[k])
}

// Split at changes of width. This keeps plank rows and ceiling pieces
// disjoint and uses the same primitives as an unbroken room.
pub(super) fn spans(room: Rect, turns: &[Turn]) -> Vec<Rect> {
    let mut xs = vec![room.lo.x, room.hi.x];
    for t in turns {
        xs.extend([t.cut.lo.x, t.cut.hi.x]);
    }
    xs.sort_by(f64::total_cmp);
    let mut spans = vec![];
    for pair in xs.windows(2) {
        if pair[1] - pair[0] < 1e-8 {
            continue;
        }
        let mut r = room;
        r.lo.x = pair[0];
        r.hi.x = pair[1];
        for t in turns {
            let x = r.center().x;
            if x < t.cut.lo.x || x > t.cut.hi.x {
                continue;
            }
            if t.cut.hi.y == room.hi.y {
                r.hi.y = t.cut.lo.y;
            } else {
                r.lo.y = t.cut.hi.y;
            }
        }
        spans.push(r);
    }
    spans
}

pub(super) fn segment(room: Rect, angle: i32, plane: f64, turns: &[Turn]) -> (V, f64) {
    let x = right(angle);
    let mut lo = room.start(x);
    let mut hi = room.end(x);
    for t in turns.iter().filter(|t| t.back == angle || t.side == angle) {
        if t.cut.start(x) == lo {
            lo = t.cut.end(x);
        } else {
            hi = t.cut.start(x);
        }
    }
    (x * ((lo + hi) * 0.5) + depth(angle) * plane, hi - lo)
}

impl Turn {
    pub fn returns(self) -> [(i32, V, f64); 2] {
        [self.side, self.back].map(|angle| {
            let x = right(angle);
            let y = depth(angle);
            (
                angle,
                x * self.cut.center().dot(&x) + y * self.cut.start(y),
                self.cut.end(x) - self.cut.start(x),
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rect(x: f64, y: f64, w: f64, h: f64) -> Rect {
        let lo = V::new(x, y, 0.);
        Rect {
            lo,
            hi: lo + V::new(w, h, 0.),
        }
    }

    #[test]
    fn two_different_insets_have_continuous_edges_and_disjoint_floor_strips() {
        let room = rect(0., 0., 4., 5.);
        let turns = [
            Turn {
                side: 90,
                back: 0,
                cut: rect(0., 3., 1., 2.),
                landmarks: 24,
            },
            Turn {
                side: -90,
                back: 0,
                cut: rect(3., 4., 1., 1.),
                landmarks: 18,
            },
        ];
        let strips = spans(room, &turns);
        assert_eq!(strips.len(), 3);
        assert_eq!(
            strips.iter().map(|s| s.size().x * s.size().y).sum::<f64>(),
            17.
        );
        assert_eq!(segment(room, 0, 5., &turns), (V::new(2., 5., 0.), 2.));
        assert_eq!(segment(room, 90, 0., &turns), (V::new(0., 1.5, 0.), 3.));
        assert_eq!(segment(room, -90, 4., &turns), (V::new(4., 2., 0.), 4.));
        assert_eq!(
            turns[0].returns(),
            [(90, V::new(1., 4., 0.), 2.), (0, V::new(0.5, 3., 0.), 1.)]
        );
        for x in 0..40 {
            for y in 0..50 {
                let p = V::new(f64::from(x) + 0.5, f64::from(y) + 0.5, 0.) / 10.;
                let covered = strips.iter().filter(|s| inside(**s, p)).count();
                assert_eq!(
                    covered,
                    usize::from(!turns.iter().any(|t| inside(t.cut, p)))
                );
            }
        }
    }

    #[test]
    fn a_gap_needs_exposed_vertical_evidence_and_cannot_cut_an_object() {
        let room = rect(0., 0., 4., 5.);
        for (side, x) in [(90, 1.), (-90, 3.)] {
            let outer = if side == 90 { 0. } else { 3.8 };
            let mut boxes = vec![
                rect(1., 4.7, 1., 0.3),
                rect(2., 4.7, 1., 0.3),
                rect(outer, 2., 0.2, 1.),
            ];
            for b in &mut boxes {
                b.hi.z = 0.6;
            }
            let landmarks = (0..40)
                .map(|i| {
                    [
                        x,
                        3.05 + f64::from(i % 10) * 0.1,
                        0.12 + f64::from(i / 10) * 0.24,
                    ]
                })
                .collect::<Vec<_>>();
            let fit = |boxes: &[Rect], points: &[[f64; 3]]| {
                estimate(
                    room,
                    side,
                    0,
                    boxes,
                    &WallEvidence {
                        profiles: &[],
                        backs: &[],
                        extents: &[],
                        landmarks: points,
                        scale: 1.,
                        floor: 0.,
                    },
                    1.,
                )
            };
            let t = fit(&boxes, &landmarks).unwrap();
            // The sparse band starts beyond the snap tolerance at its
            // tenth percentile. A denser band reaches the adjacent group.
            assert_eq!(t.cut.lo.y, 3.05);
            let mut dense = landmarks.clone();
            for p in &mut dense {
                p[1] = 3. + (p[1] - 3.) * 0.5;
            }
            assert_eq!(fit(&boxes, &dense).unwrap().cut.lo.y, 3.);
            assert_eq!(t.cut.size().x, 1.);
            assert!(fit(&boxes, &landmarks[..11]).is_none());
            assert!(fit(&boxes, &[landmarks[0]; 40]).is_none());
            boxes.push(rect(outer, 4., 0.2, 0.7));
            assert!(fit(&boxes, &landmarks).is_none());
        }
    }
}
