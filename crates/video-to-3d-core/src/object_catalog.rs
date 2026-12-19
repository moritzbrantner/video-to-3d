//! Closed, editable shape hypotheses for stationary mask-supported fragments.
//! A label only proposes a family. Cross-view agreement decides the fit.
use crate::object_identity::{FrameCamera, SceneObject};
use crate::object_placement::{multi_view_fit::fit_shape, MeshBounds};
use crate::object_surface::ObjectSurfacePartition;
use crate::placement_validation::{validate_convex_placement, PlacedMesh, PlacementVerdict};
use crate::semantic_inventory::SemanticObservation;
use crate::{
    EvidenceOrigin, EvidenceRange, EvidenceScale, MeshTriangle, Point3, ReconstructionEvidenceView,
    ReconstructionProviderClass, ReconstructionProviderDescriptor, ReconstructionRequest,
    SurfaceEvidenceRegion,
};
use nalgebra::Vector3;
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
struct Template {
    name: &'static str,
    labels: &'static [&'static str],
    // Relative depth, width and height in the object frame. Squareness is
    // controlled independently in plan and elevation.
    dimensions: [f64; 3],
    powers: [i32; 2],
}

const CATALOG: &[Template] = &[
    Template {
        name: "sphere",
        labels: &["ball", "globe", "soccer ball", "basketball"],
        dimensions: [1.; 3],
        powers: [2, 2],
    },
    Template {
        name: "rounded cube",
        labels: &["die", "dice", "yellow die", "rubik's cube", "box"],
        dimensions: [1.; 3],
        powers: [10, 10],
    },
    Template {
        name: "cushion",
        labels: &["pillow", "cushion"],
        dimensions: [0.36, 1., 0.68],
        powers: [4, 3],
    },
    Template {
        name: "square cushion",
        labels: &["pillow", "cushion"],
        dimensions: [0.35, 1., 1.],
        powers: [4, 3],
    },
    Template {
        name: "flat cushion",
        labels: &["pillow", "cushion"],
        dimensions: [0.68, 1., 0.36],
        powers: [4, 3],
    },
    Template {
        name: "upright case",
        labels: &["suitcase", "luggage", "box", "cabinet"],
        dimensions: [0.4, 0.68, 1.],
        powers: [7, 7],
    },
    Template {
        name: "bin",
        labels: &["trash can", "wastebasket", "bin"],
        dimensions: [0.64, 0.64, 1.],
        powers: [2, 16],
    },
    Template {
        name: "panel",
        labels: &["television", "tv", "monitor", "screen", "sign", "keyboard"],
        dimensions: [0.065, 1., 0.58],
        powers: [16, 16],
    },
];

type Vertices = Vec<[f64; 3]>;
type Faces = Vec<[u32; 3]>;

impl Template {
    // Radially project a subdivided cube onto the superellipsoid. Shared
    // boundary indices eliminate polar singularities and unwelded seams.
    fn build(self, n: i32) -> (Vertices, Faces) {
        let mut positions = Vec::new();
        let mut faces = Vec::new();
        let mut indices = BTreeMap::new();
        // Approximately equal surface area per sample. Otherwise the thin
        // edges of a panel can outvote its entire front in the validator.
        let [x, y, z] = self.dimensions;
        let density = f64::from(n) * (3. / (x * y + y * z + z * x)).sqrt();
        let steps = self
            .dimensions
            .map(|d| 2 * ((d * density * 0.5).round() as i32).max(1));
        for axis in 0..3 {
            let u_axis = (axis + 1) % 3;
            let v_axis = (axis + 2) % 3;
            for sign in [-1, 1] {
                let mut index = |u, v| {
                    let mut key = [0; 3];
                    key[axis] = steps[axis] * sign;
                    key[u_axis] = 2 * u - steps[u_axis];
                    key[v_axis] = (2 * v - steps[v_axis]) * sign;
                    *indices.entry(key).or_insert_with(|| {
                        let p = [0, 1, 2].map(|i| f64::from(key[i]) / f64::from(steps[i]));
                        let [a, b] = self.powers;
                        let radius = ((p[0].abs().powi(a) + p[1].abs().powi(a))
                            .powf(f64::from(b) / f64::from(a))
                            + p[2].abs().powi(b))
                        .powf(1. / f64::from(b));
                        let i = positions.len() as u32;
                        positions.push(std::array::from_fn(|k| {
                            p[k] * self.dimensions[k] / (2. * radius)
                        }));
                        i
                    })
                };
                for u in 0..steps[u_axis] {
                    for v in 0..steps[v_axis] {
                        let [a, b, c, d] = [
                            index(u, v),
                            index(u + 1, v),
                            index(u + 1, v + 1),
                            index(u, v + 1),
                        ];
                        faces.extend([[a, b, c], [a, c, d]]);
                    }
                }
            }
        }
        (positions, faces)
    }
}

/// Reuse the same closed, provenance-checked primitive for offline catalog reviews.
pub(crate) fn review_shape(label: &str) -> Result<(Vertices, Faces), String> {
    let template = CATALOG
        .iter()
        .find(|t| t.labels.contains(&label))
        .ok_or("Unknown catalog label")?;
    let (vertices, faces) = template.build(30);
    verify_shape(&vertices, &faces)?;
    Ok((vertices, faces))
}

fn verify_shape(vertices: &[[f64; 3]], faces: &[[u32; 3]]) -> Result<(), String> {
    let points: Vec<_> = vertices
        .iter()
        .map(|&[x, y, z]| Point3 {
            x: x as f32,
            y: y as f32,
            z: z as f32,
            r: 0,
            g: 0,
            b: 0,
            confidence: 0.,
        })
        .collect();
    let triangles: Vec<_> = faces
        .iter()
        .map(|&[a, b, c]| MeshTriangle {
            a: a as usize,
            b: b as usize,
            c: c as usize,
            confidence: 0.,
        })
        .collect();
    ReconstructionEvidenceView::new(
        ReconstructionProviderDescriptor::new(
            "local-shape-catalog",
            ReconstructionProviderClass::GenerativeCompletion,
            Some("1".into()),
        )?,
        EvidenceScale::ProviderLocal,
        vec![],
        vec![SurfaceEvidenceRegion {
            origin: EvidenceOrigin::GenerativeCompletion,
            reference_frame: None,
            source_frames: vec![],
            points: EvidenceRange::new(0, points.len()),
        }],
        &points,
        &triangles,
    )
    .map(|_| ())
}

#[derive(Serialize)]
pub struct Match {
    pub object: String,
    pub observations: Vec<String>,
    pub review: Option<ReviewView>,
    pub label: String,
    pub template: Option<&'static str>,
    pub fitting_frames: Vec<usize>,
    pub heldout_frame: Option<usize>,
    pub heldout_iou: Option<f64>,
    pub fragment_iou: Option<f64>,
    pub reason: String,
    pub proposed: bool,
    pub detailed_fitting_views: usize,
    pub shared_color_samples: usize,
    pub median_rgb_error: Option<u8>,
    #[serde(skip)]
    pub(crate) model: Option<Model>,
}

#[derive(Serialize)]
pub struct ReviewView {
    pub camera: crate::EvidenceCamera,
    pub bbox: [f64; 4],
    pub focal_pixels: f64,
    pub depth: f64,
}

pub(crate) struct Model {
    pub vertices: Vertices,
    pub colors: Vec<[u8; 3]>,
    pub faces: Faces,
}

type Observation<'a> = (&'a SemanticObservation, &'a FrameCamera);

pub(crate) fn match_object(
    object: &SceneObject,
    views: &[Observation<'_>],
    points: &[[f64; 3]],
    partition: &ObjectSurfacePartition,
    evidence: &ReconstructionEvidenceView<'_>,
    request: &ReconstructionRequest,
) -> Match {
    let mut report = Match {
        object: object.id.clone(),
        observations: views.iter().map(|(obs, _)| obs.id.clone()).collect(),
        review: None,
        label: object.label.clone(),
        template: None,
        fitting_frames: vec![],
        heldout_frame: None,
        heldout_iou: None,
        fragment_iou: None,
        reason: String::new(),
        proposed: false,
        detailed_fitting_views: 0,
        shared_color_samples: 0,
        median_rgb_error: None,
        model: None,
    };
    let templates: Vec<_> = CATALOG
        .iter()
        .filter(|t| {
            t.labels
                .iter()
                .any(|label| object.label.eq_ignore_ascii_case(label))
        })
        .collect();
    if templates.is_empty() {
        report.reason = "No matching catalog family.".into();
        return report;
    }
    if views.len() < 3 {
        report.reason = format!("Only {} reliable masks. Three are needed.", views.len());
        return report;
    }
    let primary = views
        .iter()
        .map(|(_, c)| *c)
        .max_by_key(|c| c.frame_index)
        .unwrap();
    let up = [3, 4, 5].map(|i| -primary.rotation[i]);
    let mut best = None;
    for mut template in templates.into_iter().copied() {
        if template.name == "panel" {
            // Signs and displays span a wide range of aspect ratios. Only
            // the primary (always fitting) view informs this prior.
            let [x0, y0, x1, y1] = views
                .iter()
                .find(|(_, cam)| cam.frame_index == primary.frame_index)
                .unwrap()
                .0
                .bbox;
            template.dimensions[2] = ((y1 - y0) / (x1 - x0)).clamp(0.1, 3.);
        }
        let (vertices, faces) = template.build(14);
        if let Err(e) = verify_shape(&vertices, &faces) {
            report.reason = e;
            return report;
        }
        let Some(fit) = fit_shape(
            primary.frame_index,
            MeshBounds::of(&vertices).unwrap(),
            &vertices,
            &faces,
            views,
            up,
            points,
            None,
            &[],
            Some(&normals(&vertices, &faces)),
        ) else {
            continue;
        };
        if best
            .as_ref()
            .is_none_or(|(score, _, _, _, _)| fit.best_score > *score)
        {
            best = Some((fit.best_score, template, fit, vertices, faces));
        }
    }
    let Some((_, template, fit, vertices, faces)) = best else {
        report.reason = "Inadequate camera separation or unstable mask intersection.".into();
        return report;
    };
    report.template = Some(template.name);
    report.fitting_frames = fit.fitting_frames;
    report.heldout_frame = Some(fit.heldout_frame);
    report.heldout_iou = Some(fit.iou);
    let holdout = views
        .iter()
        .find(|(_, cam)| cam.frame_index == fit.heldout_frame)
        .unwrap();
    if let Some((_, depth)) = crate::object_identity::project(holdout.1, fit.translation) {
        report.review = evidence
            .cameras
            .iter()
            .find(|c| c.frame_index == fit.heldout_frame)
            .map(|camera| ReviewView {
                camera: camera.clone(),
                bbox: holdout.0.bbox,
                focal_pixels: holdout.1.focal_pixels,
                depth,
            });
    }
    let group = partition
        .objects
        .iter()
        .position(|(id, _)| id == &object.id)
        .unwrap();
    let mut compact = Vec::new();
    let mut fragment = Vec::new();
    let mut indices = BTreeMap::new();
    for (face, g) in evidence.triangles.iter().zip(&partition.groups) {
        if *g != Some(group) {
            continue;
        }
        fragment.push([face.a, face.b, face.c].map(|i| {
            *indices.entry(i).or_insert_with(|| {
                let p = evidence.points[i];
                compact.push([p.x, p.y, p.z].map(f64::from));
                compact.len() as u32 - 1
            })
        }));
    }
    report.fragment_iou =
        crate::multi_view_objects::heldout_mesh_iou(holdout.1, holdout.0, &compact, &fragment);
    // A dense template can sample the same handful of source pixels many
    // times. Count actual foreground pixels before trusting its appearance.
    report.detailed_fitting_views = views
        .iter()
        .filter(|(obs, cam)| {
            report.fitting_frames.contains(&cam.frame_index)
                && obs
                    .mask
                    .as_ref()
                    .is_some_and(|mask| mask.counts.iter().skip(1).step_by(2).sum::<u64>() >= 512)
        })
        .count();
    if report.detailed_fitting_views < 2 {
        report.reason =
            "Too little image detail. Two fitting masks need at least 512 foreground pixels each."
                .into();
        return report;
    }
    let placed = PlacedMesh {
        rotation: std::array::from_fn(|i| fit.matrix[(i / 3, i % 3)]),
        scale: fit.scale,
        translation: fit.translation,
        vertices: &vertices,
        reference_frame: primary.frame_index,
    };
    let normals = normals(&vertices, &faces);
    let validation = validate_convex_placement(&placed, &normals, views, points);
    if validation.verdict != PlacementVerdict::Accepted {
        report.reason = validation
            .views
            .iter()
            .filter(|v| v.verdict == crate::placement_validation::ViewVerdict::Contradicts)
            .map(|v| format!("frame {} {}", v.frame_index + 1, v.reason))
            .collect::<Vec<_>>()
            .join(", ");
        if report.reason.is_empty() {
            report.reason = validation.reason;
        }
    } else if fit.iou < 0.55 || report.fragment_iou.is_none_or(|iou| fit.iou < iou + 0.05) {
        report.reason =
            "Requires 55% mask overlap and a gain of at least five percentage points.".into();
    } else {
        let world: Vec<_> = vertices.iter().map(|&v| placed.to_scene(v)).collect();
        report.reason = "Unable to sample source colors.".into();
        let colors = sample_colors(&placed, &normals, &world, views, request, &mut report);
        if let Some(colors) = colors {
            report.model = Some(Model {
                vertices: world,
                colors,
                faces,
            });
            report.reason =
                "Catalog shape matches multiple views. Support and unseen surfaces need review."
                    .into();
            report.proposed = true;
        }
    }
    report
}

fn normals(vertices: &[[f64; 3]], faces: &[[u32; 3]]) -> Vec<Vector3<f64>> {
    let mut normals = vec![Vector3::zeros(); vertices.len()];
    for face in faces {
        let [a, b, c] = face.map(|i| Vector3::from(vertices[i as usize]));
        let normal = (b - a).cross(&(c - a));
        for &i in face {
            normals[i as usize] += normal;
        }
    }
    normals.into_iter().map(|n| n.normalize()).collect()
}

// Choose the most front-facing fitting observation per vertex. A reserved
// frame can reject the appearance but never contributes to the exported color.
fn sample_colors(
    placed: &PlacedMesh,
    normals: &[Vector3<f64>],
    world: &[[f64; 3]],
    views: &[Observation<'_>],
    request: &ReconstructionRequest,
    report: &mut Match,
) -> Option<Vec<[u8; 3]>> {
    let mut samples = vec![None; world.len()];
    let mut reserved = vec![None; world.len()];
    for &(obs, cam) in views {
        let held = Some(cam.frame_index) == report.heldout_frame;
        if !held && !report.fitting_frames.contains(&cam.frame_index) {
            continue;
        }
        let image = request.frames.get(cam.frame_index)?;
        let eye = -nalgebra::Matrix3::from_row_slice(&cam.rotation).transpose()
            * Vector3::from(cam.translation);
        let local = Vector3::from(placed.to_mesh(eye.into()));
        for (i, &v) in world.iter().enumerate() {
            let cosine = normals[i].dot(&(local - Vector3::from(placed.vertices[i])).normalize());
            if cosine <= 0.1 {
                continue;
            }
            let Some(([x, y], _)) = crate::object_identity::project(cam, v) else {
                continue;
            };
            if !crate::object_identity::inside(obs, [x, y]) {
                continue;
            }
            let offset = 4 * (y as usize * image.width as usize + x as usize);
            let rgb: [u8; 3] = image.rgba.get(offset..offset + 3)?.try_into().ok()?;
            if held {
                reserved[i] = Some(rgb);
            } else if samples[i].is_none_or(|(weight, _)| cosine > weight) {
                samples[i] = Some((cosine, rgb));
            }
        }
    }
    let mut errors: Vec<_> = samples
        .iter()
        .zip(reserved)
        .filter_map(|(sample, other)| {
            let (_, color) = (*sample)?;
            let target = other?;
            let error: u16 = (0..3)
                .map(|k| u16::from(color[k].abs_diff(target[k])))
                .sum();
            Some((error / 3) as u8)
        })
        .collect();
    errors.sort_unstable();
    report.shared_color_samples = errors.len();
    report.median_rgb_error = errors.get(errors.len() / 2).copied();
    if errors.len() < 12 || report.median_rgb_error.is_none_or(|err| err > 45) {
        report.reason =
            "Insufficient shared color samples or inconsistent held-out appearance.".into();
        return None;
    }
    // A flat median is deliberately detail-free on the unobserved side.
    let fill = std::array::from_fn(|k| {
        let mut channel: Vec<_> = samples.iter().flatten().map(|(_, rgb)| rgb[k]).collect();
        channel.sort_unstable();
        channel[channel.len() / 2]
    });
    Some(
        samples
            .into_iter()
            .map(|sample| sample.map_or(fill, |(_, c)| c))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_surfaces_have_welded_edges_and_outward_winding() {
        for template in CATALOG {
            let (vertices, faces) = template.build(14);
            verify_shape(&vertices, &faces).unwrap();
            let mut edges = BTreeMap::new();
            for face in &faces {
                let [a, b, c] = face.map(|i| Vector3::from(vertices[i as usize]));
                assert!((b - a).cross(&(c - a)).dot(&a) > 0., "{}", template.name);
                for i in 0..3 {
                    let edge = (face[i], face[(i + 1) % 3]);
                    assert!(edges.insert(edge, ()).is_none());
                }
            }
            assert!(edges.keys().all(|&(i, j)| edges.contains_key(&(j, i))));
            assert_eq!(vertices.len() + faces.len(), edges.len() / 2 + 2);
        }
    }
}
