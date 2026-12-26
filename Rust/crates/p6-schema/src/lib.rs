//! Layer 4: schema.
//!
//! The lens and edge registries from `core/registries.py`, `core/schema.py`,
//! the named accessors of `core/slots.py`, the edge half of
//! `core/population_distance.py` and the deferred `edge_params_for` helper of
//! `core/graph_types.py`.
//!
//! Belongs here: immutable schema tables, typed slot/edge layouts, population
//! encoding builders, edge parameter payloads and edge similarity. Does NOT
//! belong here: image data, geometry, graph matching or I/O. Nothing below this
//! layer imports `p6-schema`, and every table is immutable data addressed by
//! pure functions taking `&Config` (and, for keypoints, `KeypointProfile`
//! through `Config`) explicitly.

pub mod edge_layout;
pub mod edge_params;
pub mod edge_similarity;
mod edge_tables;
pub mod lens_layout;
mod lens_tables;
pub mod population_axes;

pub use edge_layout::*;
pub use edge_params::*;
pub use edge_similarity::*;
pub use lens_layout::*;
pub use population_axes::*;

use thiserror::Error;

/// Errors from schema lookups and parameter construction.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum SchemaError {
    /// A class is not present in the requested registry table.
    #[error("unknown class: {0}")]
    UnknownClass(String),
    /// A class has no registered slot-name table.
    #[error("class {0} has no registered slot-name table")]
    NoSlotNames(String),
    /// A class has no slot with the requested name.
    #[error("class {class} has no slot named {slot}")]
    UnknownSlot { class: String, slot: String },
    /// A slot is a categorical lookup key and has no quantised bin.
    #[error("slot {0} is a lookup key and cannot be quantised")]
    LookupKeyNotQuantised(String),
    /// A class has no unit table (or the table is empty).
    #[error("class {0} has no unit table")]
    NoUnitTable(String),
    /// Named edge values include slots not in the class unit table.
    #[error("edge class {class}: unknown slot(s) {slots:?}")]
    UnknownEdgeSlots { class: String, slots: Vec<String> },
    /// Named edge values omit slots from the class unit table.
    #[error("edge class {class}: slot(s) not named {slots:?}")]
    MissingEdgeSlots { class: String, slots: Vec<String> },
    /// Slot weight count does not match the requested slot count.
    #[error("slot weights for {class}: {got} != {expected}")]
    WeightLengthMismatch {
        class: String,
        got: usize,
        expected: usize,
    },
    /// A signature is too short for the named slot and no default was given.
    #[error("signature too short for {class}.{slot} at index {index}: {got} slots")]
    SlotOutOfRange {
        class: String,
        slot: String,
        index: usize,
        got: usize,
    },
    /// A lower-layer math error.
    #[error(transparent)]
    Math(#[from] p6_math::MathError),
}
