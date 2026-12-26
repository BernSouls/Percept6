//! Edge slot layouts, ranges, cycles, identity/reversal specs, family
//! compatibility and shared subspaces from `core/schema.py`.

use std::collections::{BTreeMap, BTreeSet};

use p6_math::population::{soft_bump_bins, PopAxis, Quantiser, DEFAULT_SIGMA_BINS};
use p6_model::{EdgeCategory, EdgeType};
use serde::{Deserialize, Serialize};

use crate::edge_params::EdgeParams;
use crate::edge_tables::{
    EdgeReversalRow, EdgeSlotRow, CIRCULAR_EDGE_CYCLE_LENGTHS, CONSTITUTIONAL_EDGE_RANGES,
    EDGE_FAMILY_COMPATIBILITY, EDGE_IDENTITY_SLOTS, EDGE_INDEX_ONLY, EDGE_REVERSAL,
    EDGE_ROTATION_TABLE, EDGE_SCHEMAS, EDGE_SPECIFICITY, EDGE_UNIT_TABLE, GENERIC_PROXIMITY_EDGES,
    U30_EDGE_BIN_RANGES, U30_EDGE_IDENTITY_SLOTS, U30_EDGE_UNIT_TABLE,
};
use crate::lens_layout::{population_centre, quantise, slot_from_row, SlotSpec};
use crate::lens_tables::SlotSpecRow;
use crate::SchemaError;

/// Sentinel for an unmeasured edge slot (Python: `schema.UNKNOWN`).
pub const UNKNOWN: f64 = -999.0;

/// Matching-time floor of the generic-edge specificity cap.
pub const EDGE_SPECIFICITY_FLOOR: f64 = 0.25;

/// Slot domain: how the similarity reads a slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeSlotDomain {
    Linear,
    Circular,
    Ordinal,
    Categorical,
}

/// Endpoint-swap transformation of one edge slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeReversal {
    Same,
    ReflectLinear,
    ReflectCircular,
    Swap(usize),
    Rotate(i32),
}

impl EdgeReversal {
    /// Python schema literal for this rule (used by parity tests).
    pub fn python_literal(self) -> String {
        match self {
            Self::Same => "same".to_string(),
            Self::ReflectLinear => "reflect_linear".to_string(),
            Self::ReflectCircular => "reflect_circular".to_string(),
            Self::Swap(target) => format!("swap:{target}"),
            Self::Rotate(offset) => format!("rotate:{offset}"),
        }
    }
}

/// One edge parameter slot of `EDGE_SCHEMAS`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EdgeSlot {
    pub tag: String,
    pub domain: EdgeSlotDomain,
    pub n_bins: f64,
    pub reversal: EdgeReversal,
    pub is_identity: bool,
}

/// Swaps and reflection slots of one edge class.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EdgeReversalSpec {
    pub swaps: Vec<(usize, usize)>,
    pub reflects: Vec<usize>,
}

fn schema_row(class_name: &str) -> Option<&'static [EdgeSlotRow]> {
    EDGE_SCHEMAS
        .iter()
        .find(|(name, _)| *name == class_name)
        .map(|(_, rows)| *rows)
}

fn unit_row(class_name: &str) -> Option<&'static [SlotSpecRow]> {
    EDGE_UNIT_TABLE
        .iter()
        .find(|(name, _)| *name == class_name)
        .map(|(_, rows)| *rows)
}

fn u30_row(class_name: &str) -> Option<&'static [SlotSpecRow]> {
    U30_EDGE_UNIT_TABLE
        .iter()
        .find(|(name, _)| *name == class_name)
        .map(|(_, rows)| *rows)
}

fn edge_ranges_row(class_name: &str) -> Option<&'static [f64]> {
    CONSTITUTIONAL_EDGE_RANGES
        .iter()
        .find(|(name, _)| *name == class_name)
        .map(|(_, ranges)| *ranges)
}

fn edge_cycles_row(class_name: &str) -> Option<&'static [(usize, i64)]> {
    CIRCULAR_EDGE_CYCLE_LENGTHS
        .iter()
        .find(|(name, _)| *name == class_name)
        .map(|(_, cycles)| *cycles)
}

fn edge_identity_row(class_name: &str) -> Option<&'static [usize]> {
    EDGE_IDENTITY_SLOTS
        .iter()
        .find(|(name, _)| *name == class_name)
        .map(|(_, slots)| *slots)
}

fn u30_identity_row(class_name: &str) -> Option<&'static [usize]> {
    U30_EDGE_IDENTITY_SLOTS
        .iter()
        .find(|(name, _)| *name == class_name)
        .map(|(_, slots)| *slots)
}

fn u30_ranges_row(class_name: &str) -> Option<&'static [f64]> {
    U30_EDGE_BIN_RANGES
        .iter()
        .find(|(name, _)| *name == class_name)
        .map(|(_, ranges)| *ranges)
}

fn reversal_row(class_name: &str) -> Option<&'static EdgeReversalRow> {
    EDGE_REVERSAL.iter().find(|row| row.class == class_name)
}

fn rows_to_slots(rows: &[SlotSpecRow]) -> Vec<SlotSpec> {
    rows.iter().map(slot_from_row).collect()
}

fn rows_to_axes(rows: &[SlotSpecRow]) -> Vec<PopAxis> {
    rows.iter()
        .map(|row| PopAxis {
            name: row.name.to_string(),
            n_bins: row.n_bins,
            circular: row.circular,
            sigma_bins: DEFAULT_SIGMA_BINS,
            weight: 1.0,
        })
        .collect()
}

/// Edge schema classes, sorted.
pub fn edge_schema_classes() -> Vec<String> {
    EDGE_SCHEMAS
        .iter()
        .map(|(name, _)| (*name).to_string())
        .collect()
}

/// Legacy edge unit-table classes, sorted.
pub fn edge_unit_classes() -> Vec<String> {
    EDGE_UNIT_TABLE
        .iter()
        .map(|(name, _)| (*name).to_string())
        .collect()
}

/// U30 category classes, sorted.
pub fn u30_classes() -> Vec<String> {
    U30_EDGE_UNIT_TABLE
        .iter()
        .map(|(name, _)| (*name).to_string())
        .collect()
}

/// Union of schema and legacy unit-table classes, sorted.
pub fn edge_classes_union() -> Vec<String> {
    let mut names: BTreeSet<String> = BTreeSet::new();
    for (name, _) in EDGE_SCHEMAS {
        names.insert((*name).to_string());
    }
    for (name, _) in EDGE_UNIT_TABLE {
        names.insert((*name).to_string());
    }
    names.into_iter().collect()
}

/// The schema slots of one edge class (legacy EDGE_SCHEMAS), or `None`.
pub fn edge_slot_schemas(class_name: &str) -> Option<Vec<EdgeSlot>> {
    schema_row(class_name).map(|rows| {
        rows.iter()
            .map(|row| EdgeSlot {
                tag: row.tag.to_string(),
                domain: row.domain,
                n_bins: row.n_bins,
                reversal: row.reversal,
                is_identity: row.is_identity,
            })
            .collect()
    })
}

/// The legacy unit table of one edge class, in slot order.
pub fn edge_slot_specs(class_name: &str) -> Vec<SlotSpec> {
    unit_row(class_name).map(rows_to_slots).unwrap_or_default()
}

/// The U30 unit table of one edge class, in slot order.
pub fn u30_edge_slot_specs(class_name: &str) -> Vec<SlotSpec> {
    u30_row(class_name).map(rows_to_slots).unwrap_or_default()
}

/// The legacy unit-table entry of one slot, by name.
pub fn edge_slot_spec(class_name: &str, slot_name: &str) -> Option<SlotSpec> {
    edge_slot_specs(class_name)
        .into_iter()
        .find(|spec| spec.name == slot_name)
}

/// The index of one legacy slot, resolved by name.
pub fn edge_slot(class_name: &str, slot_name: &str) -> Result<usize, SchemaError> {
    edge_slot_specs(class_name)
        .iter()
        .position(|spec| spec.name == slot_name)
        .ok_or_else(|| SchemaError::UnknownSlot {
            class: class_name.to_string(),
            slot: slot_name.to_string(),
        })
}

/// The legacy unit-table index of one edge from named continuous values.
pub fn edge_quantise(
    class_name: &str,
    values: &BTreeMap<String, Option<f64>>,
) -> Result<Vec<f64>, SchemaError> {
    quantise_with(class_name, values, unit_row(class_name))
}

/// The U30 unit-table index of one edge from named continuous values.
pub fn u30_edge_quantise(
    class_name: &str,
    values: &BTreeMap<String, Option<f64>>,
) -> Result<Vec<f64>, SchemaError> {
    quantise_with(class_name, values, u30_row(class_name))
}

fn quantise_with(
    class_name: &str,
    values: &BTreeMap<String, Option<f64>>,
    rows: Option<&'static [SlotSpecRow]>,
) -> Result<Vec<f64>, SchemaError> {
    let Some(rows) = rows else {
        return Err(SchemaError::NoUnitTable(class_name.to_string()));
    };
    if rows.is_empty() {
        return Err(SchemaError::NoUnitTable(class_name.to_string()));
    }
    let specs = rows_to_slots(rows);
    let known: BTreeSet<&str> = specs.iter().map(|spec| spec.name.as_str()).collect();
    let unknown: Vec<String> = values
        .keys()
        .filter(|key| !known.contains(key.as_str()))
        .cloned()
        .collect();
    if !unknown.is_empty() {
        return Err(SchemaError::UnknownEdgeSlots {
            class: class_name.to_string(),
            slots: unknown,
        });
    }
    let missing: Vec<String> = specs
        .iter()
        .filter(|spec| !values.contains_key(&spec.name))
        .map(|spec| spec.name.clone())
        .collect();
    if !missing.is_empty() {
        return Err(SchemaError::MissingEdgeSlots {
            class: class_name.to_string(),
            slots: missing,
        });
    }
    let mut out = Vec::with_capacity(specs.len());
    for spec in &specs {
        match values.get(&spec.name) {
            None | Some(None) => out.push(UNKNOWN),
            Some(Some(value)) => {
                if spec.is_lookup_key() {
                    out.push(*value);
                } else {
                    out.push(f64::from(quantise(spec, *value)?));
                }
            }
        }
    }
    Ok(out)
}

/// The legacy graded population from named continuous values.
pub fn edge_population(class_name: &str, values: &BTreeMap<String, Option<f64>>) -> Vec<Vec<f64>> {
    population_with(class_name, values, unit_row(class_name))
}

/// The U30 graded population from named continuous values.
pub fn u30_edge_population(
    class_name: &str,
    values: &BTreeMap<String, Option<f64>>,
) -> Vec<Vec<f64>> {
    population_with(class_name, values, u30_row(class_name))
}

fn population_with(
    _class_name: &str,
    values: &BTreeMap<String, Option<f64>>,
    rows: Option<&'static [SlotSpecRow]>,
) -> Vec<Vec<f64>> {
    let Some(rows) = rows else {
        return Vec::new();
    };
    if rows.is_empty() {
        return Vec::new();
    }
    let specs = rows_to_slots(rows);
    let axes = rows_to_axes(rows);
    if specs.len() != axes.len() {
        return Vec::new();
    }
    let mut axes_by_name: BTreeMap<&str, &PopAxis> = BTreeMap::new();
    for axis in &axes {
        axes_by_name.insert(axis.name.as_str(), axis);
    }
    let mut out = Vec::with_capacity(specs.len());
    for spec in &specs {
        let Some(axis) = axes_by_name.get(spec.name.as_str()) else {
            return Vec::new();
        };
        let n = axis.n_bins as usize;
        let value = values.get(&spec.name).and_then(|value| *value);
        if spec.is_lookup_key() || value.is_none() {
            out.push(vec![1.0 / n as f64; n]);
            continue;
        }
        let Some(x) = value else {
            unreachable!("None handled above");
        };
        if !x.is_finite() {
            return Vec::new();
        }
        out.push(soft_bump_bins(population_centre(spec, x), axis));
    }
    out
}

/// The bin's centre in the slot's own unit (the de-binning).
pub fn edge_slot_value(class_name: &str, slot_name: &str, b: f64) -> Result<f64, SchemaError> {
    let spec = edge_slot_spec(class_name, slot_name).ok_or_else(|| SchemaError::UnknownSlot {
        class: class_name.to_string(),
        slot: slot_name.to_string(),
    })?;
    if spec.is_lookup_key() {
        return Ok(b);
    }
    if b == UNKNOWN || !b.is_finite() {
        return Ok(f64::NAN);
    }
    let span = spec.hi - spec.lo;
    let n = f64::from(spec.n_bins);
    let x = b;
    let t = match spec.quantiser {
        Quantiser::SignedCentered => x / (n - 1.0).max(1.0),
        Quantiser::SignedLog => {
            let half = (n - 1.0) / 2.0;
            (x - half) / (n - 1.0).max(1.0)
        }
        Quantiser::Round => x / n,
        Quantiser::Floor | Quantiser::LogFloor => (x + 0.5) / n,
        Quantiser::LookupKey => unreachable!("lookup_key handled above"),
    };
    Ok(spec.lo + t * span)
}

/// Build an `EdgeParams` from named continuous values through the legacy table.
pub fn edge_params(
    class_name: &str,
    values: &BTreeMap<String, Option<f64>>,
    sign: i32,
    confidence: f64,
    ontology: &str,
    provenance: &str,
) -> Result<EdgeParams, SchemaError> {
    edge_params_with(
        class_name,
        values,
        sign,
        confidence,
        ontology,
        provenance,
        unit_row(class_name),
    )
}

/// The U30 writer: routes through the 8 canonical categories.
pub fn u30_edge_params(
    class_name: &str,
    values: &BTreeMap<String, Option<f64>>,
    sign: i32,
    confidence: f64,
) -> Result<EdgeParams, SchemaError> {
    edge_params_with(
        class_name,
        values,
        sign,
        confidence,
        "U30",
        "",
        u30_row(class_name),
    )
}

fn edge_params_with(
    class_name: &str,
    values: &BTreeMap<String, Option<f64>>,
    sign: i32,
    confidence: f64,
    ontology: &str,
    provenance: &str,
    rows: Option<&'static [SlotSpecRow]>,
) -> Result<EdgeParams, SchemaError> {
    let quantized = quantise_with(class_name, values, rows)?;
    let population = population_with(class_name, values, rows);
    Ok(EdgeParams {
        class_: class_name.to_string(),
        quantized,
        sign,
        confidence,
        identity_slots: None,
        population,
        ontology: ontology.to_string(),
        provenance: provenance.to_string(),
        origin: String::new(),
        ordinal: None,
    })
}

/// Graded axes of one legacy edge class, derived from its unit table.
pub fn edge_population_axes(class_name: &str) -> Option<Vec<PopAxis>> {
    unit_row(class_name).map(rows_to_axes)
}

/// Graded axes of one U30 category, derived from its unit table.
pub fn u30_edge_population_axes(class_name: &str) -> Option<Vec<PopAxis>> {
    u30_row(class_name).map(rows_to_axes)
}

/// Graded population of an edge-parameter tuple from its bins.
pub fn edge_population_for_bins(class_name: &str, quantized: &[f64]) -> Vec<Vec<f64>> {
    let Some(rows) = unit_row(class_name) else {
        return Vec::new();
    };
    let axes = rows_to_axes(rows);
    if axes.len() != quantized.len() {
        return Vec::new();
    }
    let specs = rows_to_slots(rows);
    let mut out = Vec::with_capacity(axes.len());
    for ((value, axis), spec) in quantized.iter().zip(&axes).zip(&specs) {
        if *value == UNKNOWN
            || !value.is_finite()
            || *value < 0.0
            || *value >= f64::from(axis.n_bins)
        {
            return Vec::new();
        }
        if spec.is_lookup_key() {
            let n = axis.n_bins as usize;
            out.push(vec![1.0 / n as f64; n]);
            continue;
        }
        out.push(soft_bump_bins(*value, axis));
    }
    out
}

/// Similarity ranges of one edge class, or `None` if unregistered.
pub fn get_edge_similarity_ranges(class_name: &str) -> Option<Vec<f64>> {
    edge_ranges_row(class_name).map(|ranges| ranges.to_vec())
}

/// The reversal specification of one edge class (empty when none).
pub fn edge_reversal_spec(class_name: &str) -> EdgeReversalSpec {
    reversal_row(class_name)
        .map(|row| EdgeReversalSpec {
            swaps: row.swaps.to_vec(),
            reflects: row.reflects.to_vec(),
        })
        .unwrap_or_default()
}

/// Circular cycle lengths of one edge class.
pub fn edge_circular_cycles(class_name: &str) -> BTreeMap<usize, i64> {
    edge_cycles_row(class_name)
        .map(|cycles| cycles.iter().copied().collect())
        .unwrap_or_default()
}

/// Rotation offsets of one edge class.
pub fn edge_rotation_table(class_name: &str) -> BTreeMap<usize, i32> {
    EDGE_ROTATION_TABLE
        .iter()
        .find(|(name, _)| *name == class_name)
        .map(|(_, entries)| entries.iter().copied().collect())
        .unwrap_or_default()
}

/// The legacy NAP identity slots of one edge class (empty when none).
pub fn edge_identity_slots(class_name: &str) -> Vec<usize> {
    edge_identity_row(class_name)
        .map(|slots| slots.to_vec())
        .unwrap_or_default()
}

/// The U30 lookup-key identity slots of one category (empty when none).
pub fn u30_edge_identity_slots(class_name: &str) -> Vec<usize> {
    u30_identity_row(class_name)
        .map(|slots| slots.to_vec())
        .unwrap_or_default()
}

/// The U30 bin-unit ranges of one category.
pub fn u30_edge_bin_ranges(class_name: &str) -> Option<Vec<f64>> {
    u30_ranges_row(class_name).map(|ranges| ranges.to_vec())
}

/// The reason a class is intentionally index-only, when declared.
pub fn edge_index_only_reason(class_name: &str) -> Option<&'static str> {
    EDGE_INDEX_ONLY
        .iter()
        .find(|(name, _)| *name == class_name)
        .map(|(_, reason)| *reason)
}

/// The measured specificity of an edge class, when present.
pub fn edge_specificity(class_name: &str) -> Option<f64> {
    EDGE_SPECIFICITY
        .iter()
        .find(|(name, _)| *name == class_name)
        .map(|(_, value)| *value)
}

/// The generic proximity edge classes.
pub fn generic_proximity_edges() -> Vec<&'static str> {
    GENERIC_PROXIMITY_EDGES.to_vec()
}

/// Matching-time weight of an edge class: specificity capped for generic edges.
pub fn edge_match_weight(class_name: &str) -> f64 {
    if !GENERIC_PROXIMITY_EDGES.contains(&class_name) {
        return 1.0;
    }
    let Some(spec) = edge_specificity(class_name) else {
        return 1.0;
    };
    spec.clamp(EDGE_SPECIFICITY_FLOOR, 1.0)
}

/// Shared slots `(idx_a, idx_b, tag)` between two edge classes.
pub fn get_shared_subspace(class_a: &str, class_b: &str) -> Vec<(usize, usize, String)> {
    let Some(schema_a) = schema_row(class_a) else {
        return Vec::new();
    };
    let Some(schema_b) = schema_row(class_b) else {
        return Vec::new();
    };
    if schema_a.is_empty() || schema_b.is_empty() {
        return Vec::new();
    }
    let mut shared = Vec::new();
    for (i, slot_a) in schema_a.iter().enumerate() {
        for (j, slot_b) in schema_b.iter().enumerate() {
            if slot_a.tag == slot_b.tag && slot_a.domain == slot_b.domain {
                shared.push((i, j, slot_a.tag.to_string()));
            }
        }
    }
    shared
}

/// Compatible edge types for polymorphic matching (singleton when unlisted).
pub fn get_compatible_types(class_a: &str) -> BTreeSet<String> {
    if let Some((_, compatible)) = EDGE_FAMILY_COMPATIBILITY
        .iter()
        .find(|(name, _)| *name == class_a)
    {
        return compatible.iter().map(|name| (*name).to_string()).collect();
    }
    let mut set = BTreeSet::new();
    set.insert(class_a.to_string());
    set
}

/// The schema class name of an edge type (exhaustive over `EdgeType`).
pub const fn edge_type_class_name(edge_type: EdgeType) -> &'static str {
    match edge_type {
        EdgeType::CoActivation => "EDGE_CO_ACTIVATION",
        EdgeType::Transition => "EDGE_TRANSITION",
        EdgeType::CoMotion => "EDGE_CO_MOTION",
        EdgeType::Contrast => "EDGE_CONTRAST",
        EdgeType::Periodicity => "EDGE_PERIODICITY",
        EdgeType::Persistence => "EDGE_PERSISTENCE",
        EdgeType::Topology => "EDGE_TOPOLOGY",
        EdgeType::Degree => "EDGE_DEGREE",
        EdgeType::Contact => "EDGE_CONTACT",
        EdgeType::Sequence => "EDGE_SEQUENCE",
        EdgeType::Synchrony => "EDGE_SYNCHRONY",
        EdgeType::OrientationContinuity => "EDGE_ORIENTATION_CONTINUITY",
        EdgeType::SurfaceGrouping => "EDGE_SURFACE_GROUPING",
        EdgeType::Curvature => "EDGE_CURVATURE",
        EdgeType::Occlusion => "EDGE_OCCLUSION",
        EdgeType::CoLocated => "EDGE_CO_LOCATED",
        EdgeType::OrientationBend => "EDGE_ORIENTATION_BEND",
        EdgeType::OrientationJunction => "EDGE_ORIENTATION_JUNCTION",
        EdgeType::ContourContinuity => "EDGE_CONTOUR_CONTINUITY",
        EdgeType::JunctionContour => "EDGE_JUNCTION_CONTOUR",
        EdgeType::CurveContainment => "EDGE_CURVE_CONTAINMENT",
        EdgeType::PartContainment => "EDGE_PART_CONTAINMENT",
        EdgeType::RegionContent => "EDGE_REGION_CONTENT",
        EdgeType::ContourOrientation => "EDGE_CONTOUR_ORIENTATION",
        EdgeType::JunctionOrientation => "EDGE_JUNCTION_ORIENTATION",
        EdgeType::Parallel => "EDGE_PARALLEL",
        EdgeType::Symmetry => "EDGE_SYMMETRY",
        EdgeType::BorderOwnershipEdge => "EDGE_BORDER_OWNERSHIP",
        EdgeType::CurvatureSignContinuity => "EDGE_CURVATURE_SIGN_CONTINUITY",
        EdgeType::AmodalLink => "EDGE_AMODAL_LINK",
        EdgeType::Cocircular => "EDGE_COCIRCULAR",
        EdgeType::SharedBoundary => "EDGE_SHARED_BOUNDARY",
        EdgeType::Concentricity => "EDGE_CONCENTRICITY",
        EdgeType::TextureBoundaryEdge => "EDGE_TEXTURE_BOUNDARY",
        EdgeType::SurfaceFold => "EDGE_SURFACE_FOLD",
        EdgeType::Radiality => "EDGE_RADIALITY",
        EdgeType::Spirality => "EDGE_SPIRALITY",
        EdgeType::ColorOpponentBorder => "EDGE_COLOR_OPPONENT_BORDER",
        EdgeType::MotionOpposition => "EDGE_MOTION_OPPOSITION",
        EdgeType::CrossScaleIdentity => "EDGE_CROSS_SCALE_IDENTITY",
        EdgeType::BinocularDisparity => "EDGE_BINOCULAR_DISPARITY",
        EdgeType::LineTermination => "EDGE_LINE_TERMINATION",
        EdgeType::BoundaryAttachment => "EDGE_BOUNDARY_ATTACHMENT",
        EdgeType::BoundarySuccessor => "EDGE_BOUNDARY_SUCCESSOR",
        EdgeType::IllusoryInducer => "EDGE_ILLUSORY_INDUCER",
        EdgeType::SourceFramePlacement => "EDGE_SOURCE_FRAME_PLACEMENT",
        EdgeType::DenseInPlace => "EDGE_DENSE_IN_PLACE",
        EdgeType::DenseProximity => "EDGE_DENSE_PROXIMITY",
    }
}

/// The U30 category class name (exhaustive over `EdgeCategory`).
pub const fn edge_category_class_name(category: EdgeCategory) -> &'static str {
    match category {
        EdgeCategory::Proximity => "EDGE_PROXIMITY",
        EdgeCategory::Continuity => "EDGE_CONTINUITY",
        EdgeCategory::Containment => "EDGE_CONTAINMENT",
        EdgeCategory::Occlusion => "EDGE_OCCLUSION",
        EdgeCategory::Junction => "EDGE_JUNCTION",
        EdgeCategory::Surface => "EDGE_SURFACE",
        EdgeCategory::Shape => "EDGE_SHAPE",
        EdgeCategory::Material => "EDGE_MATERIAL",
    }
}
