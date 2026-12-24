//! Bounded spatial lookup: one posting per item, and a posting budget per query.

use std::collections::{BTreeSet, HashMap};

/// Most grid postings (owner triangles taken from [`LevelGrid`] buckets or
/// the exact list of kept triangles) one candidate lookup may process. A
/// lookup that needs more is cut off at the bound and its candidate is kept
/// (fail-closed): two strip-like triangulations crossing in one coarse bucket
/// would otherwise make ownership clipping quadratic. Ordinary grid meshes
/// need a few dozen postings per lookup; the bound stays at least twice the
/// clipping budget, so a fragment-heavy seam is still judged by it.
pub(super) const MAX_POSTINGS_PER_QUERY: usize = 512;
const _: () = assert!(
    MAX_POSTINGS_PER_QUERY >= 2 * super::coverage::MAX_UNCOVERED_PIECES
        && MAX_POSTINGS_PER_QUERY <= 1024
);
/// Indexed triangles span at most this many cells beyond their anchor cell
/// on every axis of their [`LevelGrid`] level, so both grids hold one
/// posting per triangle.
pub(super) const MAX_ANCHOR_CELL_SPAN: i64 = 3;
/// Most levels of a [`LevelGrid`]; level `l` has cells `2^l` times the base.
pub(super) const MAX_GRID_LEVELS: i32 = 48;
/// A multi-level uniform grid holding exactly one posting per item: an item
/// is stored at the finest level where its AABB spans at most
/// [`MAX_ANCHOR_CELL_SPAN`] cells beyond its anchor (lowest) cell on every
/// axis. A query visits, per used level, the cells its own AABB covers
/// widened downwards by that span, so large items cost no global scan.
pub(super) struct LevelGrid<const D: usize> {
    cell: f64,
    pub(super) cells: HashMap<(i32, [i64; D]), Vec<usize>>,
    /// One past the coarsest level in use.
    pub(super) levels: i32,
    /// Items whose bounds are not finite; every query returns them.
    unindexed: Vec<usize>,
}

impl<const D: usize> LevelGrid<D> {
    pub(super) fn new(cell: f64) -> Self {
        Self {
            cell,
            cells: HashMap::new(),
            levels: 0,
            unindexed: Vec::new(),
        }
    }

    fn range(&self, low: [f64; D], high: [f64; D], level: i32) -> Option<[(i64, i64); D]> {
        let size = self.cell * 2.0_f64.powi(level);
        let mut range = [(0, 0); D];
        for axis in 0..D {
            let (first, last) = ((low[axis] / size).floor(), (high[axis] / size).floor());
            if !first.is_finite() || !last.is_finite() || first > last {
                return None;
            }
            range[axis] = (first as i64, last as i64);
        }
        Some(range)
    }

    pub(super) fn insert(&mut self, item: usize, low: [f64; D], high: [f64; D]) {
        for level in 0..MAX_GRID_LEVELS {
            let Some(range) = self.range(low, high, level) else {
                break;
            };
            if range
                .iter()
                .all(|&(first, last)| last.saturating_sub(first) <= MAX_ANCHOR_CELL_SPAN)
            {
                self.cells
                    .entry((level, range.map(|(first, _)| first)))
                    .or_default()
                    .push(item);
                self.levels = self.levels.max(level + 1);
                return;
            }
        }
        self.unindexed.push(item);
    }

    /// Add every item whose cells may overlap the box to `out`; `false` when
    /// one level would need more than `max_cells` cells (the caller then
    /// needs its exact fallback). Unbounded postings: tests only.
    #[cfg(test)]
    pub(super) fn query(
        &self,
        low: [f64; D],
        high: [f64; D],
        max_cells: usize,
        out: &mut BTreeSet<usize>,
    ) -> bool {
        let mut budget = PostingBudget::new(usize::MAX);
        self.query_bounded(low, high, max_cells, &mut budget, out)
            .is_ok()
    }

    /// Add every item whose cells may overlap the box to `out`, taking each
    /// posting from `budget`. Fails with [`QueryLimit::Cells`] before any
    /// posting is taken when one level would need more than `max_cells`
    /// cells (the caller then needs its exact fallback), and with
    /// [`QueryLimit::Postings`] once the budget is spent: the bucket that
    /// does not fit is taken only up to the budget, never copied whole.
    pub(super) fn query_bounded(
        &self,
        low: [f64; D],
        high: [f64; D],
        max_cells: usize,
        budget: &mut PostingBudget,
        out: &mut BTreeSet<usize>,
    ) -> Result<(), QueryLimit> {
        let mut ranges = Vec::with_capacity(usize::try_from(self.levels).unwrap_or(0));
        for level in 0..self.levels {
            let range = self.range(low, high, level).ok_or(QueryLimit::Cells)?;
            let range =
                range.map(|(first, last)| (first.saturating_sub(MAX_ANCHOR_CELL_SPAN), last));
            let mut count = 1_usize;
            for &(first, last) in &range {
                let span = last
                    .checked_sub(first)
                    .and_then(|span| usize::try_from(span).ok())
                    .and_then(|span| span.checked_add(1))
                    .ok_or(QueryLimit::Cells)?;
                count = count.saturating_mul(span);
            }
            if count > max_cells {
                return Err(QueryLimit::Cells);
            }
            ranges.push((level, range));
        }
        budget.take_into(&self.unindexed, out)?;
        for (level, range) in ranges {
            let mut key = range.map(|(first, _)| first);
            loop {
                if let Some(items) = self.cells.get(&(level, key)) {
                    budget.take_into(items, out)?;
                }
                // Odometer over the D axes.
                let mut axis = 0;
                loop {
                    if axis == D {
                        break;
                    }
                    if key[axis] < range[axis].1 {
                        key[axis] += 1;
                        break;
                    }
                    key[axis] = range[axis].0;
                    axis += 1;
                }
                if axis == D {
                    break;
                }
            }
        }
        Ok(())
    }
}

/// Why a bounded lookup stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum QueryLimit {
    /// Too many grid cells on one level; no posting was taken.
    Cells,
    /// More postings than the lookup's budget.
    Postings,
}

/// Postings one candidate lookup may still process.
pub(super) struct PostingBudget {
    limit: usize,
    used: usize,
}

impl PostingBudget {
    pub(super) fn new(limit: usize) -> Self {
        Self { limit, used: 0 }
    }

    pub(super) fn per_query() -> Self {
        Self::new(MAX_POSTINGS_PER_QUERY)
    }

    /// Add `items` to `out`, or only the prefix the budget still allows and
    /// fail with [`QueryLimit::Postings`].
    pub(super) fn take_into(
        &mut self,
        items: &[usize],
        out: &mut BTreeSet<usize>,
    ) -> Result<(), QueryLimit> {
        let room = self.limit - self.used;
        if items.len() <= room {
            self.used += items.len();
            out.extend(items);
            Ok(())
        } else {
            self.used = self.limit;
            out.extend(&items[..room]);
            Err(QueryLimit::Postings)
        }
    }
}

/// Posting work of all lookups of one merge.
#[derive(Default)]
pub(super) struct PostingTally {
    pub(super) max_postings: usize,
    pub(super) bound_hits: usize,
}

impl PostingTally {
    pub(super) fn record<T>(&mut self, budget: &PostingBudget, result: &Result<T, QueryLimit>) {
        self.max_postings = self.max_postings.max(budget.used);
        if matches!(result, Err(QueryLimit::Postings)) {
            self.bound_hits += 1;
        }
    }
}
