//! Metric priors, placement constraints and presentation choices live in data.
//! Labels without a model use the multi-view silhouette path.
use super::*;

pub const DEFAULT_CATALOG: &str = include_str!("../../../../profiles/room-catalog.json");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Catalog {
    version: u8,
    prompts: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    detail_prompts: BTreeMap<String, Vec<String>>,
    models: Vec<Model>,
    #[serde(default)]
    pub(super) infill: Vec<Infill>,
}

#[derive(Deserialize, PartialEq, Eq, Clone, Copy)]
#[serde(rename_all = "snake_case")]
pub(super) enum Mode {
    Front,
    WallRun,
    Opening,
    Suspended,
    Composite,
    Feature,
    Sampled,
    Hull,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Model {
    pub labels: Vec<String>,
    pub fit: Mode,
    pub size: [f64; 3],
    #[serde(default)]
    pub builder: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub rank: u8,
    #[serde(default)]
    pub elevation: Option<f64>,
    #[serde(default)]
    pub depth: f64,
    #[serde(default)]
    pub diameter: f64,
    #[serde(default)]
    pub cap: f64,
    #[serde(default)]
    pub rows: Vec<Row>,
    pub assembly: Option<Assembly>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Assembly {
    pub size: [f64; 3],
    pub center: [f64; 2],
    pub feature: String,
    pub offset: [f64; 3],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Row {
    pub builder: String,
    pub name: String,
    pub sections: Vec<[f64; 3]>,
    #[serde(default)]
    pub extend: bool,
    pub join: Option<String>,
    pub stack: Option<Stack>,
    pub underlight_below: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Stack {
    pub supports: Vec<String>,
    pub depths: Vec<f64>,
    pub heights: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Infill {
    pub label: String,
    pub builder: String,
    pub name: String,
    pub support: String,
    pub neighbor: String,
    pub width: [f64; 2],
    pub height: [f64; 2],
    pub max_elevation: f64,
    pub rise: f64,
    pub projection: f64,
    pub clearance: f64,
    pub inset: Option<Inset>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Inset {
    pub label: String,
    pub trim: [f64; 2],
    pub max_aspect: f64,
    pub max_width_ratio: f64,
    pub height_ratio: [f64; 2],
    pub lift: f64,
    pub depth: f64,
}

impl Catalog {
    pub fn from_json(text: &str) -> Result<Self, String> {
        let c: Self =
            serde_json::from_str(text).map_err(|e| format!("Invalid room catalog: {e}"))?;
        if c.version != 1 {
            return Err("Invalid room catalog version".into());
        }
        for terms in c.prompts.values() {
            crate::semantic_inventory::validate_terms(terms)?;
        }
        for (profile, terms) in &c.detail_prompts {
            let primary = c
                .prompts
                .get(profile)
                .ok_or("Unknown detail prompt profile")?;
            crate::semantic_inventory::validate_terms(terms)?;
            if terms.iter().any(|term| primary.contains(term)) {
                return Err("Detail prompts must be distinct from primary labels".into());
            }
        }
        let mut labels = std::collections::BTreeSet::new();
        let positive = |x: &f64| *x > 0. && *x < 100.;
        for m in &c.models {
            let valid = match m.fit {
                Mode::Sampled => crate::object_catalog::has_review_shape(&m.builder),
                Mode::Front | Mode::Opening => positive(&m.depth),
                Mode::WallRun => {
                    !m.rows.is_empty()
                        && m.rows.iter().all(|r| {
                            !r.builder.is_empty()
                                && !r.sections.is_empty()
                                && r.sections
                                    .iter()
                                    .all(|[z, h, d]| *z >= 0. && positive(h) && positive(d))
                                && r.stack.as_ref().is_none_or(|s| {
                                    [&s.depths, &s.heights]
                                        .iter()
                                        .all(|v| !v.is_empty() && v.iter().all(positive))
                                })
                        })
                }
                Mode::Suspended => positive(&m.diameter) && m.cap >= 0. && m.cap < 0.35,
                Mode::Composite => m.assembly.as_ref().is_some_and(|a| {
                    a.size.iter().all(positive)
                        && c.find(&a.feature).is_some_and(|f| f.fit == Mode::Feature)
                }),
                _ => true,
            };
            if !valid
                || m.labels.is_empty()
                || !m
                    .labels
                    .iter()
                    .all(|s| !s.trim().is_empty() && labels.insert(s))
                || !m.size.iter().all(positive)
                || (matches!(
                    m.fit,
                    Mode::Front | Mode::Suspended | Mode::Composite | Mode::Opening
                ) && m.builder.is_empty())
            {
                return Err(format!("Invalid or duplicate model for {:?}", m.labels));
            }
        }
        for r in &c.infill {
            let Some(m) = c.find(&r.label) else {
                return Err("Unknown infill label".into());
            };
            if ![&r.support, &r.neighbor]
                .iter()
                .all(|k| m.rows.iter().any(|row| &row.builder == *k))
                || ![r.width, r.height]
                    .iter()
                    .all(|[lo, hi]| positive(lo) && lo <= hi && positive(hi))
                || r.clearance < 0.
                || r.builder.is_empty()
                || r.inset.as_ref().is_some_and(|i| {
                    !positive(&i.max_aspect)
                        || !positive(&i.max_width_ratio)
                        || !positive(&i.height_ratio[0])
                        || i.height_ratio[0] >= i.height_ratio[1]
                        || i.trim.iter().any(|v| *v < 0.)
                        || i.trim[0] >= r.width[0]
                        || i.trim[1] >= r.height[0]
                        || !positive(&i.depth)
                })
            {
                return Err(format!("Invalid infill for {}", r.label));
            }
        }
        Ok(c)
    }
    pub(super) fn find(&self, label: &str) -> Option<&Model> {
        self.models
            .iter()
            .find(|m| m.labels.iter().any(|s| s == label))
    }
}

impl Model {
    pub fn unconstrained() -> Self {
        Self {
            labels: vec![],
            fit: Mode::Hull,
            size: [1.; 3],
            builder: String::new(),
            name: None,
            rank: 0,
            elevation: None,
            depth: 0.,
            diameter: 0.,
            cap: 0.,
            rows: vec![],
            assembly: None,
        }
    }
}
