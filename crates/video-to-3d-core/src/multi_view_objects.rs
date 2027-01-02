//! A masked visual hull in the gauge of the accepted cameras. Multiple source
//! silhouettes carve the volume; the unobserved interior is a shape hypothesis.
use crate::object_identity::{
    project, FrameCamera, MotionClass, ObjectCategory, ObjectIdentityArtifact,
};
use crate::placement_validation::{
    validate_placement, PlacedMesh, PlacementValidation, PlacementVerdict,
};
use crate::semantic_inventory::{SemanticInventoryArtifact, SemanticObservation};
use nalgebra::Vector3;
use std::collections::{BTreeMap, BTreeSet};

type TriangleSurface = (Vec<[f64; 3]>, Vec<[u32; 3]>);

#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod component;
mod export;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod footprint;
#[cfg(not(target_arch = "wasm32"))]
mod surround;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use surround::unbounded_surround;
#[cfg(not(target_arch = "wasm32"))]
pub mod outlines;
mod plane;
pub(crate) mod stereo;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use export::{checked_surface, ColorGaps};
pub use export::{hull_glb, FramePixels};
use plane::plane_patch;

#[derive(Default)]
pub struct HullOutcome {
    pub object: String,
    pub label: String,
    pub reason: String,
    pub views: Vec<usize>,
    pub holdout_frame: Option<usize>,
    pub holdout_mask_iou: Option<f64>,
    pub mesh: Option<HullMesh>,
}

pub struct HullMesh {
    pub vertices: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub validation: PlacementValidation,
}

pub(crate) struct View<'a> {
    cam: &'a FrameCamera,
    obs: &'a SemanticObservation,
    mask: Vec<bool>,
    area: usize,
    width: usize,
    height: usize,
}

impl<'a> View<'a> {
    pub(crate) fn new(cam: &'a FrameCamera, obs: &'a SemanticObservation) -> Option<Self> {
        let rle = obs.mask.as_ref()?;
        let mask: Vec<_> = rle
            .counts
            .iter()
            .enumerate()
            .flat_map(|(i, n)| std::iter::repeat_n(i % 2 == 1, *n as usize))
            .collect();
        Some(Self {
            cam,
            obs,
            area: mask.iter().filter(|&&b| b).count(),
            mask,
            width: rle.width as usize,
            height: rle.height as usize,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn reduced_camera(&self) -> FrameCamera {
        let stride = ((self.width.max(self.height) as f64 / 160.)
            .max((self.area as f64).sqrt() / 48.))
        .round()
        .max(1.);
        FrameCamera {
            principal_point: self.cam.principal_point.map(|v| v / stride),
            focal_pixels: self.cam.focal_pixels / stride,
            ..*self.cam
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn reduced(&self, cam: &'a FrameCamera) -> Self {
        let stride = (self.cam.focal_pixels / cam.focal_pixels).round() as usize;
        let width = self.width / stride;
        let height = self.height / stride;
        let mut mask = Vec::with_capacity(width * height);
        for y in 0..height {
            let start = (y * stride + stride / 2) * self.width;
            for x in 0..width {
                mask.push(self.mask[start + x * stride + stride / 2]);
            }
        }
        Self {
            cam,
            obs: self.obs,
            area: mask.iter().filter(|&&v| v).count(),
            mask,
            width,
            height,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn pixels(&self) -> &[bool] {
        &self.mask
    }

    fn pixel(&self, xyz: [f64; 3]) -> Option<usize> {
        let ([u, v], _) = project(self.cam, xyz)?;
        if !(u >= 0. && v >= 0. && u < self.width as f64 && v < self.height as f64) {
            return None;
        }
        Some(v as usize * self.width + u as usize)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn surface_depth(&self, vertices: &[[f64; 3]], faces: &[[u32; 3]]) -> Vec<f64> {
        let mut depth = vec![f64::INFINITY; self.mask.len()];
        rasterize(
            self,
            vertices.iter().copied(),
            faces.iter().copied(),
            |i, z| depth[i] = depth[i].min(z),
        );
        depth
    }

    /// Camera-depth disagreement on supported mask pixels. Misses are
    /// infinite so a smaller candidate cannot win by hiding bad samples.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn depth_errors(&self, mesh: &HullMesh, points: &[[f64; 3]], errors: &mut Vec<f64>) {
        self.surface_errors(&mesh.vertices, &mesh.triangles, points, errors);
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn surface_errors(
        &self,
        vertices: &[[f64; 3]],
        faces: &[[u32; 3]],
        points: &[[f64; 3]],
        errors: &mut Vec<f64>,
    ) {
        let depth = self.surface_depth(vertices, faces);
        for &p in points {
            if let Some(i) = self.pixel(p).filter(|&i| self.mask[i]) {
                if let Some((_, z)) = project(self.cam, p) {
                    errors.push((depth[i] - z).abs());
                }
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn covers_part_of(&self, target: &Self, depths: &[f64]) -> bool {
        if self.width != target.width || self.height != target.height || self.area == 0 {
            return false;
        }
        let mut overlap = 0;
        let mut inside = 0;
        for (i, &covered) in self.mask.iter().enumerate() {
            if covered {
                overlap += usize::from(target.mask[i]);
                inside += usize::from(depths[i].is_finite());
            }
        }
        overlap * 20 <= self.area && inside * 10 >= self.area * 9
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn depth_pair(&self, p: [f64; 3], depths: &[f64]) -> Option<(f64, f64)> {
        let i = self.pixel(p)?;
        (self.mask[i] && depths[i].is_finite()).then(|| (self.cam.camera_point(p)[2], depths[i]))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn into_mask(self) -> Vec<bool> {
        self.mask
    }

    pub(crate) fn contains(&self, xyz: [f64; 3]) -> bool {
        self.pixel(xyz).is_some_and(|i| self.mask[i])
    }
}

/// Compare equally spaced visible pixels for closed surfaces. This prevents
/// back faces and arbitrary differences in tessellation from getting votes.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn validate_surface(
    placed: &PlacedMesh,
    triangles: &[[u32; 3]],
    views: &[View<'_>],
    checked: &[(&SemanticObservation, &FrameCamera)],
    points: &[[f64; 3]],
    support: &[[f64; 3]],
) -> PlacementValidation {
    validate_visible_surface(
        placed,
        triangles,
        views,
        checked,
        points,
        support,
        &std::collections::BTreeMap::new(),
    )
}

/// Judge a closed mesh that another provider proposed, such as a fitted
/// generator, by the same silhouette, landmark and depth checks as a carved
/// one. Returns mask overlap by frame next to the verdict. Nothing is moved.
#[cfg(not(target_arch = "wasm32"))]
pub fn check_solid(
    vertices: &[[f64; 3]],
    triangles: &[[u32; 3]],
    checked: &[(&SemanticObservation, &FrameCamera)],
    points: &[[f64; 3]],
) -> Result<(BTreeMap<usize, f64>, PlacementValidation), String> {
    if triangles
        .iter()
        .flatten()
        .any(|&i| i as usize >= vertices.len())
        || vertices.iter().flatten().any(|v| !v.is_finite())
    {
        return Err("The mesh has invalid vertices or faces".into());
    }
    let views: Vec<_> = checked
        .iter()
        .map(|(observation, camera)| View::new(camera, observation).ok_or("Missing mask"))
        .collect::<Result<_, _>>()?;
    let reference_frame = views.first().ok_or("No registered mask")?.cam.frame_index;
    let overlap = views
        .iter()
        .map(|v| (v.cam.frame_index, mask_iou(v, vertices, triangles)))
        .collect();
    let placed = PlacedMesh {
        rotation: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
        scale: 1.,
        translation: [0.; 3],
        vertices,
        reference_frame,
    };
    let validation = validate_surface(&placed, triangles, &views, checked, points, points);
    Ok((overlap, validation))
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn validate_visible_surface(
    placed: &PlacedMesh,
    triangles: &[[u32; 3]],
    views: &[View<'_>],
    checked: &[(&SemanticObservation, &FrameCamera)],
    points: &[[f64; 3]],
    support: &[[f64; 3]],
    hidden: &std::collections::BTreeMap<usize, Vec<bool>>,
) -> PlacementValidation {
    use crate::placement_validation::{validate_projections, MAX_VALIDATION_VERTICES};
    validate_projections(placed, checked, points, support, |_, camera| {
        let view = views
            .iter()
            .find(|v| v.cam.frame_index == camera.frame_index)
            .unwrap();
        let depth = view.surface_depth(placed.vertices, triangles);
        let blocked = hidden.get(&camera.frame_index);
        let covered = depth.iter().filter(|z| z.is_finite()).count();
        let step = covered.div_ceil(MAX_VALIDATION_VERTICES).max(1);
        depth
            .into_iter()
            .enumerate()
            .filter(|(i, z)| z.is_finite() && (view.mask[*i] || !blocked.is_some_and(|b| b[*i])))
            .step_by(step)
            .map(|(i, z)| {
                (
                    [(i % view.width) as f64 + 0.5, (i / view.width) as f64 + 0.5],
                    z,
                )
            })
            .collect()
    })
}

fn camera_axes(cam: &FrameCamera) -> [Vector3<f64>; 3] {
    [0, 1, 2].map(|i| Vector3::from_row_slice(&cam.rotation[3 * i..3 * i + 3]))
}

fn camera_center(cam: &FrameCamera) -> Vector3<f64> {
    let [right, down, forward] = camera_axes(cam);
    -(right * cam.translation[0] + down * cam.translation[1] + forward * cam.translation[2])
}

pub fn reconstruct_hulls(
    inventory: &SemanticInventoryArtifact,
    identities: &ObjectIdentityArtifact,
    cameras: &[FrameCamera],
    points: &[[f64; 3]],
) -> Vec<HullOutcome> {
    reconstruct_hulls_with_frames(inventory, identities, cameras, points, &[])
}

pub fn reconstruct_hulls_with_frames(
    inventory: &SemanticInventoryArtifact,
    identities: &ObjectIdentityArtifact,
    cameras: &[FrameCamera],
    points: &[[f64; 3]],
    frames: &[FramePixels<'_>],
) -> Vec<HullOutcome> {
    let by_id: BTreeMap<_, _> = inventory
        .observations
        .iter()
        .map(|o| (o.id.as_str(), o))
        .collect();
    let by_frame: BTreeMap<_, _> = cameras.iter().map(|c| (c.frame_index, c)).collect();
    let ambiguous: BTreeSet<_> = identities
        .ambiguities
        .iter()
        .flat_map(|a| &a.objects)
        .collect();
    identities
        .objects
        .iter()
        .map(|obj| {
            let mut outcome = HullOutcome {
                object: obj.id.clone(),
                label: obj.label.clone(),
                reason: String::new(),
                views: Vec::new(),
                holdout_frame: None,
                holdout_mask_iou: None,
                mesh: None,
            };
            let mut seen_frames = BTreeSet::new();
            let views: Vec<_> = obj
                .observations
                .iter()
                .filter_map(|id| {
                    let obs = *by_id.get(id.as_str())?;
                    let camera = *by_frame.get(&obs.frame_index)?;
                    if !seen_frames.insert(obs.frame_index) {
                        return None;
                    }
                    View::new(camera, obs)
                })
                .collect();
            outcome.views = views.iter().map(|v| v.cam.frame_index).collect();
            let attempt = if obj.motion == MotionClass::Moving {
                Err("The track moves relative to the registered cameras.")
            } else {
                reconstruct_one(
                    &views,
                    points,
                    obj.category == ObjectCategory::Structure,
                    &mut outcome,
                    frames,
                    Carving::Consensus,
                )
            };
            if let Err(reason) = attempt {
                outcome.reason = reason.into();
            }
            if ambiguous.contains(&obj.id) {
                if let Some(mesh) = &mut outcome.mesh {
                    if mesh.validation.verdict == PlacementVerdict::Accepted {
                        mesh.validation.verdict = PlacementVerdict::Approximate;
                    }
                    mesh.validation.needs_review = true;
                    mesh.validation
                        .reason
                        .push_str(" Object identity is disputed.");
                }
                outcome
                    .reason
                    .push_str(" Object identity is disputed; review the source track.");
            }
            outcome
        })
        .collect()
}

pub(crate) fn ray_at(camera: &FrameCamera, pixel: [f64; 2]) -> Vector3<f64> {
    let [right, down, forward] = camera_axes(camera);
    forward
        + right * ((pixel[0] - camera.principal_point[0]) / camera.focal_pixels)
        + down * ((pixel[1] - camera.principal_point[1]) / camera.focal_pixels)
}

pub(crate) fn camera_separation(
    center: Vector3<f64>,
    eyes: impl IntoIterator<Item = Vector3<f64>>,
) -> Result<f64, &'static str> {
    let rays: Vec<_> = eyes
        .into_iter()
        .map(|eye| (center - eye).normalize())
        .collect();
    let min_cos = rays
        .iter()
        .enumerate()
        .flat_map(|(i, a)| rays[..i].iter().map(move |b| a.dot(b)))
        .fold(1.0, f64::min);
    let separation = min_cos.clamp(-1., 1.).acos().to_degrees();
    if separation < 2. {
        return Err(
            "The registered cameras have too little angular separation to constrain shape.",
        );
    }
    Ok(separation)
}

// When SfM misses a thin or untextured object, intersect its measured silhouette
// centre rays. An ill-conditioned or visibly inconsistent intersection supplies no depth.
fn triangulated_depth(views: &[&View<'_>], reference: &FrameCamera) -> Option<f64> {
    let mut a = nalgebra::Matrix3::zeros();
    let mut b = Vector3::zeros();
    for v in views {
        let mut xy = [0.; 2];
        let mut count = 0;
        for i in (0..v.mask.len()).filter(|i| v.mask[*i]) {
            xy[0] += (i % v.width) as f64 + 0.5;
            xy[1] += (i / v.width) as f64 + 0.5;
            count += 1;
        }
        if count == 0 {
            return None;
        }
        let ray = ray_at(v.cam, xy.map(|sum| sum / count as f64)).normalize();
        let constraint = nalgebra::Matrix3::identity() - ray * ray.transpose();
        a += constraint;
        b += constraint * camera_center(v.cam);
    }
    let eig = a.symmetric_eigen().eigenvalues;
    if eig.min() < 1e-4 * eig.max() {
        return None;
    }
    let p: [f64; 3] = a.lu().solve(&b)?.into();
    for view in views {
        let ([x, y], _) = project(view.cam, p)?;
        let [x0, y0, x1, y1] = view.obs.bbox;
        if x < x0 || x > x1 || y < y0 || y > y1 {
            return None;
        }
    }
    Some(project(reference, p)?.1)
}

#[derive(Clone, Copy)]
pub(crate) enum Carving {
    #[cfg(not(target_arch = "wasm32"))]
    ConnectedIntersection,
    #[cfg(not(target_arch = "wasm32"))]
    SoftIntersection(Option<DepthInterval>),
    Consensus,
    #[cfg(not(target_arch = "wasm32"))]
    Intersection {
        clip: Option<DepthInterval>,
    },
}

/// Permitted signed coordinates along a unit normal in the camera gauge.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
pub(crate) struct DepthInterval {
    pub normal: Vector3<f64>,
    pub min: f64,
    pub max: f64,
    pub taper: Option<Taper>,
}

#[cfg(not(target_arch = "wasm32"))]
mod section;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use section::Taper;

pub(crate) fn reconstruct_one(
    views: &[View<'_>],
    points: &[[f64; 3]],
    architecture: bool,
    outcome: &mut HullOutcome,
    frames: &[FramePixels<'_>],
    carving: Carving,
) -> Result<(), &'static str> {
    reconstruct_on_grid(views, views, points, architecture, outcome, frames, carving)
}

// Preserve the lattice of the first fit. A changed mask centroid must
// not move the camera-space grid or recompute stereo anchors for the
// rest of an already supported surface.
pub(crate) fn reconstruct_on_grid(
    views: &[View<'_>],
    grid_views: &[View<'_>],
    points: &[[f64; 3]],
    architecture: bool,
    outcome: &mut HullOutcome,
    frames: &[FramePixels<'_>],
    carving: Carving,
) -> Result<(), &'static str> {
    debug_assert_eq!(views.len(), grid_views.len());
    // Reserve one view in temporal order, away from the endpoints used for baseline.
    // It constrains neither the volume bounds nor the carved shape.
    if views.len() < if architecture { 1 } else { 2 } {
        return Err("Too few registered masks to reconstruct this surface.");
    }
    let holdout = (views.len() >= 3).then_some(views.len() / 2);
    let fit: Vec<_> = grid_views
        .iter()
        .enumerate()
        .filter_map(|(i, v)| (Some(i) != holdout).then_some(v))
        .collect();
    let reference = fit
        .iter()
        .max_by_key(|v| v.mask.iter().filter(|p| **p).count())
        .ok_or("No reference mask.")?;
    let required = (fit.len() * 4).div_ceil(5);
    let support: Vec<_> = points
        .iter()
        .copied()
        .filter(|p| fit.iter().filter(|v| v.contains(*p)).count() >= required)
        .collect();
    let (vertices, triangles, method) = if architecture {
        let (vertices, triangles) = plane_patch(reference, &fit, required, &support)?;
        (vertices, triangles, String::from("mask-trimmed plane"))
    } else {
        let mut depths: Vec<_> = support
            .iter()
            .filter_map(|p| project(reference.cam, *p).map(|(_, d)| d))
            .collect();
        let (depth, method) = if depths.len() >= 3 {
            depths.sort_by(f64::total_cmp);
            (
                depths[depths.len() / 2],
                "visual hull anchored by observed depth",
            )
        } else {
            let depth = triangulated_depth(&fit, reference.cam).ok_or(
                "Neither observed landmarks nor a stable intersection of silhouette rays determines object depth.",
            )?;
            (depth, "visual hull anchored by triangulated silhouettes")
        };
        let [x0, y0, x1, y1] = reference.obs.bbox;
        let f = reference.cam.focal_pixels;
        let span = (x1 - x0).max(y1 - y0) * depth / f;
        if !span.is_finite() || span <= 0. {
            return Err("Mask and camera have no finite object extent.");
        }
        let stereo = stereo::depth_band(reference, &fit, frames, depth, span);
        let depth = stereo
            .as_ref()
            .map_or(depth, |band| (band.near + band.far) * 0.5);
        let span = (x1 - x0).max(y1 - y0) * depth / f;
        let thickness = stereo
            .as_ref()
            .map_or(span * 1.5, |band| band.far - band.near);
        let method = stereo.as_ref().map_or_else(
            || method.to_string(),
            |band| {
                format!(
                    "visual hull bounded by {} multi-view image patch depths",
                    band.matches
                )
            },
        );
        let [right, down, forward] = camera_axes(reference.cam);
        let [cx, cy] = reference.cam.principal_point;
        let center = camera_center(reference.cam)
            + depth
                * (forward
                    + right * ((x0 + x1) * 0.5 - cx) / f
                    + down * ((y0 + y1) * 0.5 - cy) / f);
        let separation = camera_separation(center, fit.iter().map(|v| camera_center(v.cam)))?;
        // A monocular arc may leave the cone intersection unbounded behind the object.
        // Restrict depth to a region around the corroborated landmarks and apparent size.
        // A fixed coarse grid can discard a thin leg that spans several camera pixels.
        // Keep roughly a source pixel per cell where the available image detail allows it.
        let mask_bounds = reference
            .obs
            .mask
            .as_ref()
            .and_then(|mask| mask.foreground_bounds())
            .unwrap_or(reference.obs.bbox);
        let pixel_extent = (mask_bounds[2] - mask_bounds[0]).max(mask_bounds[3] - mask_bounds[1]);
        let resolution = (pixel_extent * 1.5).ceil().clamp(40., 88.) as usize;
        // Thin sections need the full grid to avoid gaps at pixel boundaries.
        #[cfg(not(target_arch = "wasm32"))]
        let resolution = match carving {
            Carving::Intersection {
                clip: Some(DepthInterval { taper: Some(_), .. }),
            } => 88,
            _ => resolution,
        };
        let step = span * 1.5 / (resolution as f64 - 3.);
        let offset = (resolution - 1) as f64 / 2.;
        #[cfg(not(target_arch = "wasm32"))]
        let grid = match carving {
            Carving::Intersection { clip: Some(band) }
                if band.max.is_finite() && band.taper.is_none() =>
            {
                section::grid(&fit, band, resolution)
            }
            _ => None,
        };
        let world = |p: [f64; 3]| -> [f64; 3] {
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(ref grid) = grid {
                return grid.point(p, offset);
            }
            (center
                + step
                    * (right * (p[0] - offset)
                        + down * (p[1] - offset)
                        + forward * (p[2] - offset) * (thickness / (span * 1.5))))
                .into()
        };
        #[cfg(not(target_arch = "wasm32"))]
        let footprints = if let Carving::SoftIntersection(interval) = carving {
            Some((
                interval,
                views
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| Some(*i) != holdout)
                    .map(|(_, view)| footprint::Footprint::new(view))
                    .collect::<Vec<_>>(),
            ))
        } else {
            None
        };
        let mut occupied = vec![false; resolution * resolution * resolution];
        for z in 1..resolution - 1 {
            for y in 1..resolution - 1 {
                for x in 1..resolution - 1 {
                    let point = world([x as f64, y as f64, z as f64]);
                    #[cfg(not(target_arch = "wasm32"))]
                    if let Some((band, ref views)) = footprints {
                        occupied[x + resolution * (y + resolution * z)] = band.is_none_or(|b| {
                            (b.min..=b.max).contains(&b.normal.dot(&Vector3::from(point)))
                        })
                            && footprint::supported(views, point);
                        continue;
                    }
                    let mut available = 0;
                    let mut inside = 0;
                    for view in &fit {
                        if let Some(pixel) = view.pixel(point) {
                            let vote = view.mask[pixel];
                            available += 1;
                            inside += usize::from(vote);
                        }
                    }
                    occupied[x + resolution * (y + resolution * z)] = inside >= 2
                        && match carving {
                            Carving::Consensus => inside * 5 >= available * 4,
                            #[cfg(not(target_arch = "wasm32"))]
                            Carving::ConnectedIntersection | Carving::SoftIntersection(_) => {
                                inside == available
                            }
                            #[cfg(not(target_arch = "wasm32"))]
                            Carving::Intersection { clip } => {
                                clip.map_or(inside == available, |band| {
                                    let depth = band.normal.dot(&Vector3::from(point));
                                    depth >= band.min
                                        && depth <= band.max
                                        && band.taper.map_or(
                                            if grid.is_some() {
                                                inside * 5 >= fit.len() * 4
                                            } else {
                                                inside == available
                                            },
                                            |t| t.contains(point, &fit),
                                        )
                                })
                            }
                        };
                }
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        if grid.is_some()
            || matches!(
                carving,
                Carving::Intersection {
                    clip: Some(DepthInterval { taper: Some(_), .. }),
                }
            )
        {
            section::smooth_section(&mut occupied, resolution);
        }
        let (vertices, triangles) = match carving {
            #[cfg(not(target_arch = "wasm32"))]
            Carving::ConnectedIntersection | Carving::SoftIntersection(_) => {
                component::repair(occupied, resolution, world)
            }
            _ => surface_nets(&occupied, resolution, world),
        };
        #[cfg(not(target_arch = "wasm32"))]
        let vertices = if !matches!(carving, Carving::Consensus) {
            relax(vertices, &triangles, step)
        } else {
            vertices
        };
        (
            vertices,
            triangles,
            format!("{method} (camera rays span {separation:.1}°)"),
        )
    };
    if triangles.is_empty() {
        return Err(
            "The registered silhouettes have no shared volume in the observed depth range.",
        );
    }
    let checked: Vec<_> = views.iter().map(|v| (v.obs, v.cam)).collect();
    let placed = PlacedMesh {
        rotation: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
        scale: 1.,
        translation: [0.; 3],
        vertices: &vertices,
        reference_frame: reference.cam.frame_index,
    };
    let mut validation = match carving {
        Carving::Consensus => validate_placement(&placed, &checked, points),
        #[cfg(not(target_arch = "wasm32"))]
        Carving::ConnectedIntersection
        | Carving::SoftIntersection(_)
        | Carving::Intersection { .. } => {
            validate_surface(&placed, &triangles, views, &checked, points, points)
        }
    };
    if let Some(index) = holdout {
        let test = &views[index];
        let iou = heldout_mesh_iou(test.cam, test.obs, &vertices, &triangles)
            .ok_or("Missing held-out mask.")?;
        outcome.holdout_frame = Some(test.cam.frame_index);
        outcome.holdout_mask_iou = Some(iou);
        if iou < 0.4 {
            validation.verdict = PlacementVerdict::Contradicted;
            validation.needs_review = true;
            validation.reason = format!("Held-out silhouette IoU {iou:.2} is below 0.40.");
        }
        outcome.reason = format!(
            "{method} from {} views; held-out frame {} mask IoU {iou:.2}. {}",
            fit.len(),
            test.cam.frame_index,
            validation.reason
        );
    } else {
        if validation.verdict == PlacementVerdict::Accepted {
            validation.verdict = PlacementVerdict::Approximate;
        }
        validation.needs_review = true;
        validation
            .reason
            .push_str(" No independent mask remains to validate this object.");
        outcome.reason = format!("{method} from {} views. {}", fit.len(), validation.reason);
    }
    outcome.mesh = Some(HullMesh {
        vertices,
        triangles,
        validation,
    });
    Ok(())
}

/// Reduce lattice stair steps before reprojection. Local averaging cannot
/// move a vertex farther than half a cell from its original intersection.
#[cfg(not(target_arch = "wasm32"))]
fn relax(mut vertices: Vec<[f64; 3]>, faces: &[[u32; 3]], step: f64) -> Vec<[f64; 3]> {
    let initial = vertices.clone();
    let mut sums = vec![(Vector3::zeros(), 0.); vertices.len()];
    for _ in 0..5 {
        sums.fill((Vector3::zeros(), 0.));
        for &[a, b, c] in faces {
            for (i, j) in [(a, b), (b, c), (c, a)] {
                sums[i as usize].0 += Vector3::from(vertices[j as usize]);
                sums[i as usize].1 += 1.;
            }
        }
        for ((p, &origin), &(sum, count)) in vertices.iter_mut().zip(&initial).zip(&sums) {
            if count > 0. {
                let target = (Vector3::from(*p) + sum / count) * 0.5;
                let origin = Vector3::from(origin);
                *p = (origin + (target - origin).cap_magnitude(step * 0.5)).into();
            }
        }
    }
    vertices
}

// One surface vertex per boundary cell at the mean of its crossed edges.
// The four cells around each sign-changing lattice edge form a quad.
fn surface_nets(
    field: &[bool],
    n: usize,
    world: impl Fn([f64; 3]) -> [f64; 3],
) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let stride = [1, n, n * n];
    let mut ids = vec![u32::MAX; field.len()];
    let mut vertices = Vec::new();
    for z in 0..n - 1 {
        for y in 0..n - 1 {
            for x in 0..n - 1 {
                let base = x + n * (y + n * z);
                let mut sum = [0.; 3];
                let mut count = 0;
                for corner in 0..8 {
                    let d = [corner & 1, (corner >> 1) & 1, (corner >> 2) & 1];
                    let i = base + d[0] + n * (d[1] + n * d[2]);
                    for axis in 0..3 {
                        if d[axis] == 0 && field[i] != field[i + stride[axis]] {
                            for k in 0..3 {
                                sum[k] += d[k] as f64;
                            }
                            sum[axis] += 0.5;
                            count += 1;
                        }
                    }
                }
                if count > 0 {
                    ids[base] = vertices.len() as u32;
                    let origin = [x, y, z];
                    vertices.push(world(
                        [0, 1, 2].map(|k| origin[k] as f64 + sum[k] / count as f64),
                    ));
                }
            }
        }
    }
    let mut faces = Vec::new();
    // Edges from the empty border into the first occupied layer also
    // cross the surface. The two perpendicular cell offsets must exist.
    for z in 0..n - 1 {
        for y in 0..n - 1 {
            for x in 0..n - 1 {
                let i = x + n * (y + n * z);
                for axis in 0..3 {
                    if field[i] == field[i + stride[axis]] {
                        continue;
                    }
                    let xyz = [x, y, z];
                    if xyz[(axis + 1) % 3] == 0 || xyz[(axis + 2) % 3] == 0 {
                        continue;
                    }
                    let a = stride[(axis + 1) % 3];
                    let b = stride[(axis + 2) % 3];
                    let mut quad = [ids[i], ids[i - a], ids[i - a - b], ids[i - b]];
                    if !field[i] {
                        quad.reverse();
                    }
                    faces.push([quad[0], quad[1], quad[2]]);
                    faces.push([quad[0], quad[2], quad[3]]);
                }
            }
        }
    }
    (vertices, faces)
}

/// Raster overlap against a mask that was excluded from fitting.
pub(crate) fn heldout_mesh_iou(
    camera: &FrameCamera,
    observation: &SemanticObservation,
    vertices: &[[f64; 3]],
    faces: &[[u32; 3]],
) -> Option<f64> {
    Some(mask_iou(&View::new(camera, observation)?, vertices, faces))
}

pub(crate) fn mask_iou(view: &View<'_>, vertices: &[[f64; 3]], faces: &[[u32; 3]]) -> f64 {
    raster_iou(view, vertices.iter().copied(), faces.iter().copied())
}

fn raster_iou(
    view: &View<'_>,
    vertices: impl Iterator<Item = [f64; 3]>,
    faces: impl Iterator<Item = [u32; 3]>,
) -> f64 {
    silhouette(view, vertices, faces).0
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn check_outline(view: &View<'_>, mesh: &HullMesh) -> (f64, Vec<usize>) {
    let (iou, raster) = silhouette(
        view,
        mesh.vertices.iter().copied(),
        mesh.triangles.iter().copied(),
    );
    let mut runs = Vec::new();
    if raster.first() == Some(&true) {
        runs.push(0);
    }
    runs.extend(raster.chunk_by(|a, b| a == b).map(<[bool]>::len));
    (iou, runs)
}

fn silhouette(
    view: &View<'_>,
    vertices: impl Iterator<Item = [f64; 3]>,
    faces: impl Iterator<Item = [u32; 3]>,
) -> (f64, Vec<bool>) {
    let mut raster = vec![false; view.mask.len()];
    let mut intersection = 0;
    let mut union = view.area;
    rasterize(view, vertices, faces, |index, _| {
        if !raster[index] {
            raster[index] = true;
            intersection += usize::from(view.mask[index]);
            union += usize::from(!view.mask[index]);
        }
    });
    (intersection as f64 / union.max(1) as f64, raster)
}

// Use the same triangle coverage for mask overlap and color visibility.
// Reciprocal camera depth varies linearly across a projected triangle.
fn rasterize(
    view: &View<'_>,
    vertices: impl Iterator<Item = [f64; 3]>,
    faces: impl Iterator<Item = [u32; 3]>,
    mut visit: impl FnMut(usize, f64),
) {
    use crate::object_identity::project_local;
    let local: Vec<_> = vertices.map(|p| view.cam.camera_point(p)).collect();
    let uv: Vec<_> = local.iter().map(|&p| project_local(view.cam, p)).collect();
    let edge = |a: [f64; 2], b: [f64; 2], x: f64, y: f64| {
        (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
    };
    let mut draw = |[(a, za), (b, zb), (c, zc)]: [([f64; 2], f64); 3]| {
        let signed_area = edge(a, b, c[0], c[1]);
        if signed_area.abs() < 1e-9 {
            return;
        }
        let sign = signed_area.signum();
        let xs = a[0].min(b[0]).min(c[0]).floor().max(0.) as usize
            ..(a[0].max(b[0]).max(c[0]).ceil() as usize).min(view.width);
        let ys = a[1].min(b[1]).min(c[1]).floor().max(0.) as usize
            ..(a[1].max(b[1]).max(c[1]).ceil() as usize).min(view.height);
        for y in ys {
            for x in xs.clone() {
                let (u, v) = (x as f64 + 0.5, y as f64 + 0.5);
                let weights = [edge(b, c, u, v), edge(c, a, u, v), edge(a, b, u, v)];
                if weights.iter().all(|e| e * sign >= 0.) {
                    let inv_depth =
                        (weights[0] / za + weights[1] / zb + weights[2] / zc) / signed_area;
                    visit(y * view.width + x, inv_depth.recip());
                }
            }
        }
    };
    for face in faces {
        if let [Some(a), Some(b), Some(c)] = face.map(|i| uv[i as usize]) {
            draw([a, b, c]);
            continue;
        }
        // A close camera can pass one corner while the other end still
        // fills the frame. Clip before dividing by camera depth.
        let points = face.map(|i| local[i as usize]);
        const NEAR: f64 = 1e-7;
        let mut polygon = [([0.; 2], 0.); 4];
        let mut n = 0;
        for i in 0..3 {
            let a = points[i];
            let b = points[(i + 1) % 3];
            if a[2] >= NEAR {
                if let Some(p) = project_local(view.cam, a) {
                    polygon[n] = p;
                    n += 1;
                }
            }
            if (a[2] >= NEAR) != (b[2] >= NEAR) {
                let fraction = (NEAR - a[2]) / (b[2] - a[2]);
                let mut hit = std::array::from_fn(|k| a[k] + fraction * (b[k] - a[k]));
                hit[2] = NEAR;
                if let Some(p) = project_local(view.cam, hit) {
                    polygon[n] = p;
                    n += 1;
                }
            }
        }
        for i in 2..n {
            draw([polygon[0], polygon[i - 1], polygon[i]]);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests;
