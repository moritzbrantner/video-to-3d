//! Operations on semantic evidence: one module per operation, or per group of
//! operations over the same inputs.

mod clean_plate;
mod generation;
mod inventory;
mod objects;
mod review;

pub use clean_plate::{CLEAN_PLATE_ENVIRONMENT, CLEAN_PLATE_PROTOCOL, DEFAULT_CLEAN_PLATE_SIDECAR};
pub use generation::{
    generate_object_candidates, DEFAULT_GENERATION_SIDECAR, GENERATION_ENVIRONMENT,
    GENERATION_PROTOCOL,
};
pub use inventory::{
    detect_keyframe_objects, DEFAULT_SIDECAR, SIDECAR_ENVIRONMENT, SIDECAR_PROTOCOL,
};
