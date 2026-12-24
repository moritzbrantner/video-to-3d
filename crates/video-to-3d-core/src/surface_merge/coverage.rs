//! The 3D test: how much of a triangle's area aligned, depth-consistent triangles cover.

use super::polygon::{cross2, polygon_area, split_polygon};
use super::GEOMETRIC_EPSILON;
use nalgebra::{Vector2, Vector3};

/// Fail closed rather than processing a pathological number of clipping fragments.
pub(super) const MAX_UNCOVERED_PIECES: usize = 128;
pub(super) const MIN_NORMAL_ALIGNMENT: f64 = 0.94;

pub(super) struct TriangleGeometry {
    pub(super) corners: [Vector3<f64>; 3],
    pub(super) normal: Vector3<f64>,
    pub(super) edges: [f64; 3],
}

impl TriangleGeometry {
    pub(super) fn new(corners: [Vector3<f64>; 3]) -> Option<Self> {
        if corners
            .iter()
            .any(|corner| !corner.iter().all(|v| v.is_finite()))
        {
            return None;
        }
        let normal = (corners[1] - corners[0]).cross(&(corners[2] - corners[0]));
        let length = normal.norm();
        if !length.is_finite() || length <= GEOMETRIC_EPSILON {
            return None;
        }
        Some(Self {
            corners,
            normal: normal / length,
            edges: [
                (corners[1] - corners[0]).norm(),
                (corners[2] - corners[1]).norm(),
                (corners[0] - corners[2]).norm(),
            ],
        })
    }

    pub(super) fn area(&self) -> f64 {
        (self.corners[1] - self.corners[0])
            .cross(&(self.corners[2] - self.corners[0]))
            .norm()
            * 0.5
    }

    pub(super) fn aabb(&self, padding: f64) -> ([f64; 3], [f64; 3]) {
        let low = std::array::from_fn(|axis| {
            self.corners
                .iter()
                .map(|point| point[axis])
                .fold(f64::INFINITY, f64::min)
                - padding
        });
        let high = std::array::from_fn(|axis| {
            self.corners
                .iter()
                .map(|point| point[axis])
                .fold(f64::NEG_INFINITY, f64::max)
                + padding
        });
        (low, high)
    }

    /// Subtract supported higher-priority triangles from the candidate's area.
    /// Each subtraction is a planar polygon clipping operation, but the removed
    /// region must also agree in normal and depth at EVERY polygon corner.
    /// No output geometry is generated: partial coverage always keeps the face.
    /// `(covered, partially covered)`; tests only.
    #[cfg(test)]
    pub(super) fn covered_by<'a>(
        &self,
        surfaces: impl Iterator<Item = &'a TriangleGeometry>,
        tolerance: f64,
    ) -> (bool, bool) {
        match self.coverage(surfaces, tolerance) {
            Coverage::Full => (true, true),
            Coverage::Partial => (false, true),
            Coverage::Uncovered => (false, false),
            Coverage::BudgetExhausted { partially_covered } => (false, partially_covered),
        }
    }

    /// [`Self::covered_by`], telling a subtraction stopped at
    /// `MAX_UNCOVERED_PIECES` fragments apart from an ordinary partial overlap.
    pub(super) fn coverage<'a>(
        &self,
        surfaces: impl Iterator<Item = &'a TriangleGeometry>,
        tolerance: f64,
    ) -> Coverage {
        let origin = self.corners[0];
        let u = (self.corners[1] - origin).normalize();
        let v = self.normal.cross(&u);
        let project = |point: Vector3<f64>| {
            let relative = point - origin;
            Vector2::new(relative.dot(&u), relative.dot(&v))
        };
        let area_epsilon = self.edges.iter().copied().fold(1.0e-12, f64::max)
            * self.edges.iter().copied().fold(1.0e-12, f64::max)
            * 1.0e-10;
        let mut remaining = vec![self.corners.map(&project).to_vec()];
        let mut partially_covered = false;
        for surface in surfaces {
            if self.normal.dot(&surface.normal).abs() < MIN_NORMAL_ALIGNMENT {
                continue;
            }
            let projected = surface.corners.map(&project);
            let winding = cross2(projected[1] - projected[0], projected[2] - projected[0]);
            if winding.abs() <= area_epsilon {
                continue;
            }
            let orientation = winding.signum();
            let mut next = Vec::new();
            for polygon in remaining {
                let mut inside = polygon;
                let mut outside = Vec::new();
                for edge in 0..3 {
                    let (included, excluded) = split_polygon(
                        &inside,
                        projected[edge],
                        projected[(edge + 1) % 3],
                        orientation,
                    );
                    if polygon_area(&excluded) > area_epsilon {
                        outside.push(excluded);
                    }
                    inside = included;
                    if inside.is_empty() {
                        break;
                    }
                }
                if polygon_area(&inside) > area_epsilon {
                    // Project back onto the candidate's plane and compare
                    // signed distances to the kept surface. Endpoint checks
                    // bound the entire linear distance over this convex piece.
                    let supported = inside.iter().all(|p| {
                        let point = origin + u * p.x + v * p.y;
                        (point - surface.corners[0]).dot(&surface.normal).abs() <= tolerance
                    });
                    if supported {
                        partially_covered = true;
                    } else {
                        outside.push(inside);
                    }
                }
                next.extend(outside);
                if next.len() > MAX_UNCOVERED_PIECES {
                    return Coverage::BudgetExhausted { partially_covered };
                }
            }
            remaining = next;
            if remaining.is_empty() {
                return Coverage::Full;
            }
        }
        if partially_covered {
            Coverage::Partial
        } else {
            Coverage::Uncovered
        }
    }
}

/// How much of a candidate the kept surfaces cover in the 3D test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Coverage {
    Full,
    Partial,
    Uncovered,
    /// The subtraction needed more than `MAX_UNCOVERED_PIECES` fragments and
    /// stopped before it could decide.
    BudgetExhausted {
        partially_covered: bool,
    },
}
