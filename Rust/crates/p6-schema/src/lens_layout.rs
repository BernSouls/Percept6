//! Lens signature layouts from `core/registries.py` and `core/slots.py`.
//!
//! Immutable static tables plus pure lookups that apply the keypoint
//! constitution from `Config::keypoint_profile` without mutating any table.

use std::collections::{BTreeMap, BTreeSet};

use p6_core::{Config, KeypointProfile};
use p6_math::population::{PopAxis, Quantiser};
use p6_model::TypedSignature;
use serde::{Deserialize, Serialize};

use crate::lens_tables::{
    SlotSpecRow, BINS_ONLY, CIRCULAR_CYCLE_LENGTHS, CONSTITUTIONAL_RANGES, GRADED_SUBSETS,
    NOT_POPULATIONS, POPULATION_SLOTS, SIGMA_FROM_CONFIG, SLOT_NAMES, SLOT_WEIGHTS,
    SLOT_WEIGHTS_BY_CONTEXT, SLOT_WEIGHT_PRIORS, UNDERIVED,
};
use crate::population_axes::population_axes_for;
use crate::SchemaError;

/// Sentinel for an unmeasured lens slot (Python: `registries.ABSENT`).
pub const ABSENT: f64 = -1.0e9;

/// True when a slot carries the ABSENT marker (no measurement).
pub fn is_absent(value: f64) -> bool {
    value == ABSENT
}

/// The keypoint lens class names (Python: `keypoint_classes.KEYPOINT_CLASSES`).
pub const KEYPOINT_CLASSES: [&str; 4] = ["CornerPoint", "Blob", "BoundaryArc", "Keypoint"];

/// One entry of a lens unit table (Python: `registries.SlotSpec`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlotSpec {
    /// Stable identifier of the slot.
    pub name: String,
    /// Unit of the continuous quantity.
    pub unit: String,
    /// Continuous lower bound.
    pub lo: f64,
    /// Continuous upper bound.
    pub hi: f64,
    /// Number of levels of the axis.
    pub n_bins: u32,
    /// True when the slot wraps.
    pub circular: bool,
    /// Bins-path quantiser convention.
    pub quantiser: Quantiser,
    /// Categorical keys for a `lookup_key` slot.
    pub keys: Vec<f64>,
}

impl SlotSpec {
    /// Physical span `hi - lo`.
    pub fn span(&self) -> f64 {
        self.hi - self.lo
    }

    /// True when the slot is a categorical lookup key.
    pub fn is_lookup_key(&self) -> bool {
        self.quantiser == Quantiser::LookupKey
    }
}

pub(crate) fn slot_from_row(row: &SlotSpecRow) -> SlotSpec {
    SlotSpec {
        name: row.name.to_string(),
        unit: row.unit.to_string(),
        lo: row.lo,
        hi: row.hi,
        n_bins: row.n_bins,
        circular: row.circular,
        quantiser: row.quantiser,
        keys: row.keys.to_vec(),
    }
}

pub(crate) fn spec_rows(class_name: &str) -> Option<&'static [SlotSpecRow]> {
    POPULATION_SLOTS
        .iter()
        .find(|(name, _)| *name == class_name)
        .map(|(_, rows)| *rows)
}

pub(crate) fn range_row(class_name: &str) -> Option<&'static [f64]> {
    CONSTITUTIONAL_RANGES
        .iter()
        .find(|(name, _)| *name == class_name)
        .map(|(_, ranges)| *ranges)
}

pub(crate) fn cycle_row(class_name: &str) -> Option<&'static [(usize, f64)]> {
    CIRCULAR_CYCLE_LENGTHS
        .iter()
        .find(|(name, _)| *name == class_name)
        .map(|(_, cycles)| *cycles)
}

fn names_row(class_name: &str) -> Option<&'static [&'static str]> {
    SLOT_NAMES
        .iter()
        .find(|(name, _)| *name == class_name)
        .map(|(_, names)| *names)
}

fn entries_contain(entries: &[(&str, &str)], class_name: &str) -> bool {
    entries.iter().any(|(name, _)| *name == class_name)
}

/// The value mapped onto `[0, 1]` over the slot's span.
pub fn normalised(spec: &SlotSpec, value: f64) -> f64 {
    let span = spec.hi - spec.lo;
    if span <= 0.0 {
        return 0.0;
    }
    if spec.circular {
        (value - spec.lo).rem_euclid(span) / span
    } else {
        let clamped = if value < spec.lo {
            spec.lo
        } else if value > spec.hi {
            spec.hi
        } else {
            value
        };
        (clamped - spec.lo) / span
    }
}

/// The continuous position the emitter's quantiser indexes (bins path).
pub fn bin_centre(spec: &SlotSpec, value: f64) -> f64 {
    let n = f64::from(spec.n_bins);
    let t = normalised(spec, value);
    let mut pos = match spec.quantiser {
        Quantiser::SignedCentered => t * (n - 1.0),
        Quantiser::SignedLog => {
            let half = (n - 1.0) / 2.0;
            half * (1.0 + (2.0 * t - 1.0))
        }
        Quantiser::LogFloor => {
            const EPS: f64 = 1.0e-4;
            let lo = EPS.ln();
            let hi = (1.0 + EPS).ln();
            let x = value.clamp(0.0, 1.0);
            ((x + EPS).ln() - lo) / (hi - lo) * n
        }
        Quantiser::Round | Quantiser::Floor | Quantiser::LookupKey => t * n,
    };
    if !spec.circular {
        let top = n - 1.0;
        pos = if pos < 0.0 {
            0.0
        } else if pos > top {
            top
        } else {
            pos
        };
    }
    pos
}

/// The continuous neuron position of a measured value (graded path).
pub fn population_centre(spec: &SlotSpec, value: f64) -> f64 {
    if !spec.circular && matches!(spec.quantiser, Quantiser::Floor | Quantiser::Round) {
        return normalised(spec, value) * f64::from(spec.n_bins.saturating_sub(1));
    }
    bin_centre(spec, value)
}

/// The bin a continuous centre falls in (single rounding convention).
pub fn bin_at_centre(spec: &SlotSpec, centre: f64) -> Result<u32, SchemaError> {
    if spec.quantiser == Quantiser::LookupKey {
        return Err(SchemaError::LookupKeyNotQuantised(spec.name.clone()));
    }
    if spec.n_bins == 0 {
        return Err(SchemaError::Math(p6_math::MathError::ZeroBins));
    }
    let n = i64::from(spec.n_bins);
    match spec.quantiser {
        Quantiser::SignedLog => {
            let half = (n - 1) as f64 / 2.0;
            let d = centre - half;
            if d.abs() < 1.0e-12 {
                return Ok(half as u32);
            }
            let step = d.abs().mul_add(1.0, 0.5).floor();
            let level = half + if d < 0.0 { -step } else { step };
            let clamped = level.clamp(0.0, (n - 1) as f64);
            Ok(clamped as u32)
        }
        Quantiser::Round | Quantiser::SignedCentered => {
            let q = centre.round_ties_even() as i64;
            if spec.circular {
                Ok(q.rem_euclid(n) as u32)
            } else {
                Ok(q.clamp(0, n - 1) as u32)
            }
        }
        Quantiser::Floor | Quantiser::LogFloor => {
            let q = centre.floor() as i64;
            if spec.circular {
                Ok(q.rem_euclid(n) as u32)
            } else {
                Ok(q.clamp(0, n - 1) as u32)
            }
        }
        Quantiser::LookupKey => unreachable!("lookup_key returned above"),
    }
}

/// The bins path for one slot: the bin index the emitter writes.
pub fn quantise(spec: &SlotSpec, value: f64) -> Result<u32, SchemaError> {
    bin_at_centre(spec, bin_centre(spec, value))
}

// ---------------------------------------------------------------------------
// Rich B1/B4 layouts
// ---------------------------------------------------------------------------

/// The fixed B1 base slots: `(name, lo, hi, period)`.
pub const B1_BASE_SLOTS: [(&str, f64, f64, Option<f64>); 15] = [
    ("E_peak", 0.0, 1.0, None),
    ("energy_conc", 0.0, 1.0, None),
    ("sf_peak_ratio", 0.0, 2.0, None),
    ("is_2d_peak", 0.0, 1.0, None),
    ("region_lum_mean", 0.0, 1.0, None),
    ("region_lum_rms", 0.0, 1.0, None),
    ("surround_lum_mean", 0.0, 1.0, None),
    ("lum_mean_diff", -1.0, 1.0, None),
    ("boundary_interior_ratio", 0.0, 1.0, None),
    ("simple_flag", 0.0, 1.0, None),
    ("on_simple_flag", 0.0, 1.0, None),
    ("off_simple_flag", 0.0, 1.0, None),
    (
        "cross_scale_phase",
        -std::f64::consts::PI,
        std::f64::consts::PI,
        Some(std::f64::consts::TAU),
    ),
    (
        "dtheta",
        -std::f64::consts::FRAC_PI_2,
        std::f64::consts::FRAC_PI_2,
        Some(std::f64::consts::PI),
    ),
    ("dlogsf", -1.0, 1.0, None),
];

/// B1 phase-difference slot names.
pub const B1_PHASE_DIFF_SLOTS: [&str; 14] = [
    "phase_diff_theta_plus",
    "phase_diff_theta_minus",
    "phase_diff_theta_plus2",
    "phase_diff_theta_minus2",
    "phase_diff_sf_plus",
    "phase_diff_sf_minus",
    "phase_diff_sf_plus2",
    "phase_diff_sf_minus2",
    "phase_grad_theta",
    "phase_grad_sf",
    "phase_diff_tp_sp",
    "phase_diff_tp_sm",
    "phase_diff_tm_sp",
    "phase_diff_tm_sm",
];

/// B1 phase-resultant slot names.
pub const B1_PHASE_R_SLOTS: [&str; 12] = [
    "phase_R_theta_plus",
    "phase_R_theta_minus",
    "phase_R_theta_plus2",
    "phase_R_theta_minus2",
    "phase_R_sf_plus",
    "phase_R_sf_minus",
    "phase_R_sf_plus2",
    "phase_R_sf_minus2",
    "on_phase_R",
    "off_phase_R",
    "on_phase_skew",
    "off_phase_skew",
];

/// B1 ON/OFF phase-difference slot names.
pub const B1_ONOFF_PHASE_DIFF_SLOTS: [&str; 5] = [
    "on_phase_diff_theta_plus",
    "on_phase_diff_theta_minus",
    "off_phase_diff_theta_plus",
    "off_phase_diff_theta_minus",
    "on_off_phase_diff",
];

/// Weight block name of a B1 rich slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightBlock {
    Base,
    Hist,
    Phase,
    Surround,
    SpHist,
    SpNonhist,
    QPhaseDiff,
    QThetaDiff,
    #[serde(rename = "onoff_subbin")]
    OnOffSubbin,
    SfCurv,
}

/// One B1 rich slot `(name, lo, hi, period, weight_block)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct B1Slot {
    pub name: String,
    pub lo: f64,
    pub hi: f64,
    pub period: Option<f64>,
    pub weight_block: WeightBlock,
}

/// One B4 rich slot `(name, lo, hi, period)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct B4Slot {
    pub name: String,
    pub lo: f64,
    pub hi: f64,
    pub period: Option<f64>,
}

fn push_b1(
    out: &mut Vec<B1Slot>,
    name: String,
    lo: f64,
    hi: f64,
    period: Option<f64>,
    block: WeightBlock,
) {
    out.push(B1Slot {
        name,
        lo,
        hi,
        period,
        weight_block: block,
    });
}

/// The unit table of `ORIENTATION_RICH_{nt}_{nsf}` in slot order.
pub fn b1_slot_layout(nt: u32, nsf: u32) -> Vec<B1Slot> {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};
    let mut out = Vec::new();
    for (name, lo, hi, period) in B1_BASE_SLOTS {
        push_b1(
            &mut out,
            name.to_string(),
            lo,
            hi,
            period,
            WeightBlock::Base,
        );
    }
    for prefix in ["hist", "on_hist", "off_hist"] {
        for k in 0..(nt * nsf) {
            push_b1(
                &mut out,
                format!("{prefix}_{k}"),
                0.0,
                1.0,
                None,
                WeightBlock::Hist,
            );
        }
    }
    push_b1(
        &mut out,
        "phase_R".to_string(),
        0.0,
        1.0,
        None,
        WeightBlock::Phase,
    );
    push_b1(
        &mut out,
        "phase_skew".to_string(),
        0.0,
        1.0,
        None,
        WeightBlock::Phase,
    );
    for name in B1_PHASE_DIFF_SLOTS {
        push_b1(
            &mut out,
            name.to_string(),
            -PI,
            PI,
            Some(TAU),
            WeightBlock::Phase,
        );
    }
    for name in B1_PHASE_R_SLOTS {
        push_b1(
            &mut out,
            name.to_string(),
            0.0,
            1.0,
            None,
            WeightBlock::Phase,
        );
    }
    for name in B1_ONOFF_PHASE_DIFF_SLOTS {
        push_b1(
            &mut out,
            name.to_string(),
            -PI,
            PI,
            Some(TAU),
            WeightBlock::Phase,
        );
    }
    push_b1(
        &mut out,
        "surround_theta".to_string(),
        0.0,
        PI,
        Some(PI),
        WeightBlock::Surround,
    );
    push_b1(
        &mut out,
        "surround_theta_conc".to_string(),
        0.0,
        1.0,
        None,
        WeightBlock::Surround,
    );
    push_b1(
        &mut out,
        "surround_logsf_mean".to_string(),
        -5.0,
        0.0,
        None,
        WeightBlock::Surround,
    );
    push_b1(
        &mut out,
        "surround_logsf_std".to_string(),
        0.0,
        2.0,
        None,
        WeightBlock::Surround,
    );
    push_b1(
        &mut out,
        "surround_on_mean".to_string(),
        0.0,
        1.0,
        None,
        WeightBlock::Surround,
    );
    push_b1(
        &mut out,
        "surround_off_mean".to_string(),
        0.0,
        1.0,
        None,
        WeightBlock::Surround,
    );
    for k in 0..(nt * 2) {
        push_b1(
            &mut out,
            format!("surround_hist_{k}"),
            0.0,
            1.0,
            None,
            WeightBlock::Surround,
        );
    }
    for q in 0..4 {
        for k in 0..(nt * 3) {
            push_b1(
                &mut out,
                format!("sp_hist_{q}_{k}"),
                0.0,
                1.0,
                None,
                WeightBlock::SpHist,
            );
        }
        push_b1(
            &mut out,
            format!("sp_theta_rel_{q}"),
            -FRAC_PI_2,
            FRAC_PI_2,
            Some(PI),
            WeightBlock::SpNonhist,
        );
        push_b1(
            &mut out,
            format!("sp_nonempty_{q}"),
            0.0,
            1.0,
            None,
            WeightBlock::SpNonhist,
        );
        push_b1(
            &mut out,
            format!("sp_R_{q}"),
            0.0,
            1.0,
            None,
            WeightBlock::SpNonhist,
        );
        push_b1(
            &mut out,
            format!("sp_dtheta_{q}"),
            -FRAC_PI_2,
            FRAC_PI_2,
            Some(PI),
            WeightBlock::SpNonhist,
        );
        push_b1(
            &mut out,
            format!("sp_dlogsf_{q}"),
            -1.0,
            1.0,
            None,
            WeightBlock::SpNonhist,
        );
    }
    for name in [
        "sp_phase_diff_01",
        "sp_phase_diff_23",
        "sp_phase_diff_02",
        "sp_phase_diff_13",
    ] {
        push_b1(
            &mut out,
            name.to_string(),
            -PI,
            PI,
            Some(TAU),
            WeightBlock::QPhaseDiff,
        );
    }
    for name in ["sp_theta_diff_01", "sp_theta_diff_23"] {
        push_b1(
            &mut out,
            name.to_string(),
            -FRAC_PI_2,
            FRAC_PI_2,
            Some(PI),
            WeightBlock::QThetaDiff,
        );
    }
    push_b1(
        &mut out,
        "on_dtheta".to_string(),
        -FRAC_PI_2,
        FRAC_PI_2,
        Some(PI),
        WeightBlock::OnOffSubbin,
    );
    push_b1(
        &mut out,
        "on_dlogsf".to_string(),
        -1.0,
        1.0,
        None,
        WeightBlock::OnOffSubbin,
    );
    push_b1(
        &mut out,
        "off_dtheta".to_string(),
        -FRAC_PI_2,
        FRAC_PI_2,
        Some(PI),
        WeightBlock::OnOffSubbin,
    );
    push_b1(
        &mut out,
        "off_dlogsf".to_string(),
        -1.0,
        1.0,
        None,
        WeightBlock::OnOffSubbin,
    );
    push_b1(
        &mut out,
        "sf_curvature".to_string(),
        -1.0,
        1.0,
        None,
        WeightBlock::SfCurv,
    );
    out
}

/// The unit table of `TEXTURE_RICH_{nt}_{nsf}` in slot order.
pub fn b4_slot_layout(nt: u32, nsf: u32) -> Vec<B4Slot> {
    let mut out = Vec::new();
    for it in 0..nt {
        for isf in 0..nsf {
            out.push(B4Slot {
                name: format!("ac_peak_{it}_{isf}"),
                lo: 0.0,
                hi: 1.0,
                period: None,
            });
            out.push(B4Slot {
                name: format!("ac_period_{it}_{isf}"),
                lo: 0.0,
                hi: 1.0,
                period: None,
            });
            out.push(B4Slot {
                name: format!("ac_dir_{it}_{isf}"),
                lo: 0.0,
                hi: 1.0,
                period: None,
            });
        }
    }
    for it in 0..nt {
        for isf in 0..nsf {
            out.push(B4Slot {
                name: format!("xchan_{it}_{isf}"),
                lo: 0.0,
                hi: 1.0,
                period: None,
            });
        }
    }
    for name in ["orient_conc", "sf_centroid", "roughness", "contrast_energy"] {
        out.push(B4Slot {
            name: name.to_string(),
            lo: 0.0,
            hi: 1.0,
            period: None,
        });
    }
    out
}

/// Closed-form arity of the B1 rich signature: `3*(nt*nsf) + 14*nt + 85`.
pub fn compute_b1_arity(nt: u32, nsf: u32) -> usize {
    3 * (nt as usize * nsf as usize) + 14 * nt as usize + 85
}

/// Closed-form arity of the B4 rich signature: `4*(nt*nsf) + 4`.
pub fn compute_b4_arity(nt: u32, nsf: u32) -> usize {
    4 * (nt as usize * nsf as usize) + 4
}

/// Canonical identifier for the B1 rich schema.
pub fn b1_class_name(nt: u32, nsf: u32) -> String {
    format!("ORIENTATION_RICH_{nt}_{nsf}")
}

/// Canonical identifier for the B4 rich schema.
pub fn b4_class_name(nt: u32, nsf: u32) -> String {
    format!("TEXTURE_RICH_{nt}_{nsf}")
}

// ---------------------------------------------------------------------------
// Slot names and accessors
// ---------------------------------------------------------------------------

fn rich_base_name(class_name: &str) -> Option<&'static str> {
    for base in ["ORIENTATION_RICH", "TEXTURE_RICH"] {
        if class_name == base || class_name.starts_with(&format!("{base}_")) {
            if class_name.ends_with("_CONTENT") {
                continue;
            }
            return Some(base);
        }
    }
    None
}

fn rich_shape(class_name: &str) -> Option<(u32, u32)> {
    let parts: Vec<&str> = class_name.rsplitn(3, '_').collect();
    if parts.len() < 2 {
        return None;
    }
    let nsf = parts[0].parse::<u32>().ok()?;
    let nt = parts[1].parse::<u32>().ok()?;
    Some((nt, nsf))
}

/// The slot names of a class, in slot order. Empty when no name table exists.
pub fn slot_names(class_name: &str) -> Vec<String> {
    if let Some(names) = names_row(class_name) {
        return names.iter().map(|name| (*name).to_string()).collect();
    }
    if let Some(base) = rich_base_name(class_name) {
        if let Some((nt, nsf)) = rich_shape(class_name) {
            if base == "ORIENTATION_RICH" {
                return b1_slot_layout(nt, nsf)
                    .into_iter()
                    .map(|slot| slot.name)
                    .collect();
            }
            return b4_slot_layout(nt, nsf)
                .into_iter()
                .map(|slot| slot.name)
                .collect();
        }
    }
    Vec::new()
}

/// True when the class has a registered or resolvable slot-name table.
pub fn has_slot_names(class_name: &str) -> bool {
    !slot_names(class_name).is_empty()
}

/// The slot position of a named slot, or a typed error.
pub fn slot_index(class_name: &str, name: &str) -> Result<usize, SchemaError> {
    let names = slot_names(class_name);
    if names.is_empty() {
        return Err(SchemaError::NoSlotNames(class_name.to_string()));
    }
    names
        .iter()
        .position(|candidate| candidate == name)
        .ok_or_else(|| SchemaError::UnknownSlot {
            class: class_name.to_string(),
            slot: name.to_string(),
        })
}

/// Read one slot of a signature by name.
pub fn slot_value(
    sig: &TypedSignature,
    class_name: &str,
    name: &str,
    default: Option<f64>,
) -> Result<f64, SchemaError> {
    let index = slot_index(class_name, name)?;
    if index >= sig.quantized.len() {
        if let Some(value) = default {
            return Ok(value);
        }
        return Err(SchemaError::SlotOutOfRange {
            class: class_name.to_string(),
            slot: name.to_string(),
            index,
            got: sig.quantized.len(),
        });
    }
    Ok(sig.quantized[index])
}

/// Read several slots of a signature by name, in the order asked.
pub fn slot_values(
    sig: &TypedSignature,
    class_name: &str,
    names: &[&str],
) -> Result<Vec<f64>, SchemaError> {
    names
        .iter()
        .map(|name| slot_value(sig, class_name, name, None))
        .collect()
}

/// The named slots of a signature, in the signature's own slot order.
pub fn slot_slice(
    sig: &TypedSignature,
    class_name: &str,
    names: &[&str],
) -> Result<Vec<f64>, SchemaError> {
    let mut wanted = BTreeSet::new();
    for name in names {
        wanted.insert(slot_index(class_name, name)?);
    }
    Ok(wanted
        .into_iter()
        .filter(|index| *index < sig.quantized.len())
        .map(|index| sig.quantized[index])
        .collect())
}

// ---------------------------------------------------------------------------
// Class-local slot rules and orientation accessors
// ---------------------------------------------------------------------------

const REGION_SHAPE_AXIS_SLOT: usize = 19;
const REGION_SHAPE_SYMMETRY_SLOT: usize = 18;
const REGION_SHAPE_UNDEFINED_AXIS: f64 = 12.0;
const REGION_SHAPE_NO_SYMMETRY: f64 = 2.0;

/// The class' own rule for one slot's distance, or `None` for the generic rule.
pub fn class_slot_distance(
    class_name: &str,
    index: usize,
    a: f64,
    b: f64,
    sig_a: &TypedSignature,
    sig_b: &TypedSignature,
) -> Option<f64> {
    match class_name {
        "REGION_SHAPE" => {
            if index != REGION_SHAPE_AXIS_SLOT {
                return None;
            }
            if a >= REGION_SHAPE_UNDEFINED_AXIS || b >= REGION_SHAPE_UNDEFINED_AXIS {
                return Some(0.0);
            }
            if sig_a.quantized.len() > REGION_SHAPE_SYMMETRY_SLOT
                && sig_b.quantized.len() > REGION_SHAPE_SYMMETRY_SLOT
                && (sig_a.quantized[REGION_SHAPE_SYMMETRY_SLOT] < REGION_SHAPE_NO_SYMMETRY
                    || sig_b.quantized[REGION_SHAPE_SYMMETRY_SLOT] < REGION_SHAPE_NO_SYMMETRY)
            {
                return Some(0.0);
            }
            None
        }
        _ => None,
    }
}

/// The orientation class of a signature, defaulting to `ORIENTATION`.
pub fn orientation_class(sig: &TypedSignature) -> String {
    if ORIENTATION_CLASSES.contains(&sig.class_.as_str()) {
        sig.class_.clone()
    } else {
        "ORIENTATION".to_string()
    }
}

/// The theta slot of whichever orientation class a signature is.
pub fn orientation_theta(sig: &TypedSignature, default: f64) -> Result<f64, SchemaError> {
    let class_name = orientation_class(sig);
    slot_value(sig, &class_name, "theta", Some(default))
}

/// The axial orientation in radians, for every orientation family.
pub fn orientation_theta_radians(
    sig: &TypedSignature,
    default: f64,
    config: &Config,
) -> Result<f64, SchemaError> {
    let cls = sig.class_.as_str();
    if cls == "ORIENTATION_GABOR" || cls == "ORIENTATION_GABOR_CONTENT" {
        let idx = slot_value(sig, cls, "theta_idx", Some(default))?;
        let nt = f64::from(config.params.frontend.gabor_n_theta);
        return Ok(idx * std::f64::consts::PI / nt);
    }
    if cls == "ORIENTATION_CONTENT" {
        let q = slot_value(sig, cls, "theta", Some(default))?;
        return Ok((q + 0.5) * std::f64::consts::PI / 24.0);
    }
    if ORIENTATION_CLASSES.contains(&cls) {
        let q = slot_value(sig, cls, "theta", Some(default))?;
        let n = circular_cycles(cls, config)
            .get(&0)
            .copied()
            .unwrap_or(24.0);
        return Ok((q + 0.5) * std::f64::consts::PI / n);
    }
    Ok(default)
}

/// The orientation class names whose slot 0 is a theta.
pub const ORIENTATION_CLASSES: [&str; 3] =
    ["ORIENTATION", "ORIENTATION_POL", "ORIENTATION_SEGMENT"];

// ---------------------------------------------------------------------------
// Registry lookups with the keypoint overlay
// ---------------------------------------------------------------------------

struct KeypointOverlay {
    ranges: Vec<f64>,
    weights: Vec<f64>,
    cycles: BTreeMap<usize, f64>,
}

fn keypoint_overlay(profile: KeypointProfile) -> Option<KeypointOverlay> {
    match profile {
        KeypointProfile::Disabled => None,
        KeypointProfile::Narrow => profile.spec().map(|spec| KeypointOverlay {
            ranges: spec.ranges.to_vec(),
            weights: spec.weights.to_vec(),
            cycles: spec
                .circular_cycle
                .into_iter()
                .map(|(slot, cycle)| (slot, f64::from(cycle)))
                .collect(),
        }),
        KeypointProfile::Wide => profile.spec().map(|spec| KeypointOverlay {
            ranges: spec.ranges.to_vec(),
            weights: spec.weights.to_vec(),
            cycles: spec
                .circular_cycle
                .into_iter()
                .map(|(slot, cycle)| (slot, f64::from(cycle)))
                .collect(),
        }),
    }
}

fn is_keypoint_class(class_name: &str) -> bool {
    KEYPOINT_CLASSES.contains(&class_name)
}

/// The unit table of one class, in slot order.
pub fn slot_specs(class_name: &str, _config: &Config) -> Vec<SlotSpec> {
    spec_rows(class_name)
        .map(|rows| rows.iter().map(slot_from_row).collect())
        .unwrap_or_default()
}

/// The unit-table entry of one slot of one class, by name.
pub fn slot_spec(class_name: &str, slot_name: &str, config: &Config) -> Option<SlotSpec> {
    slot_specs(class_name, config)
        .into_iter()
        .find(|spec| spec.name == slot_name)
}

/// Return the constitutional ranges of a class, or `None` if unregistered.
pub fn get_similarity_ranges(class_name: &str, config: &Config) -> Option<Vec<f64>> {
    constitutional_ranges(class_name, config)
}

/// Return the constitutional ranges of a class, or `None` if unregistered.
pub fn constitutional_ranges(class_name: &str, config: &Config) -> Option<Vec<f64>> {
    if is_keypoint_class(class_name) {
        if let Some(overlay) = keypoint_overlay(config.keypoint_profile) {
            return Some(overlay.ranges);
        }
    }
    range_row(class_name).map(|ranges| ranges.to_vec())
}

/// Return the circular cycle lengths of a class (empty when unregistered).
pub fn circular_cycles(class_name: &str, config: &Config) -> BTreeMap<usize, f64> {
    if is_keypoint_class(class_name) {
        if let Some(overlay) = keypoint_overlay(config.keypoint_profile) {
            return overlay.cycles;
        }
    }
    cycle_row(class_name)
        .map(|cycles| cycles.iter().copied().collect())
        .unwrap_or_default()
}

/// The slot-weight priors for a class, or `None` when none are declared.
pub fn slot_weight_priors(class_name: &str, config: &Config) -> Option<Vec<f64>> {
    if is_keypoint_class(class_name) {
        if let Some(overlay) = keypoint_overlay(config.keypoint_profile) {
            return Some(overlay.weights);
        }
    }
    SLOT_WEIGHT_PRIORS
        .iter()
        .find(|(name, _)| *name == class_name)
        .map(|(_, weights)| weights.to_vec())
}

fn lookup_weight_table(
    table: &[(&str, &[f64])],
    class_name: &str,
    n_slots: usize,
) -> Result<Option<Vec<f64>>, SchemaError> {
    let Some((_, weights)) = table.iter().find(|(name, _)| *name == class_name) else {
        return Ok(None);
    };
    if weights.len() != n_slots {
        return Err(SchemaError::WeightLengthMismatch {
            class: class_name.to_string(),
            got: weights.len(),
            expected: n_slots,
        });
    }
    Ok(Some(weights.to_vec()))
}

/// Context-specific -> class prior -> legacy weights -> uniform.
pub fn resolve_slot_weights(
    class_name: &str,
    n_slots: usize,
    context: Option<&str>,
    config: &Config,
) -> Result<Vec<f64>, SchemaError> {
    if let Some(ctx) = context {
        for (cls, key, weights) in SLOT_WEIGHTS_BY_CONTEXT {
            if *cls == class_name && *key == ctx {
                if weights.len() != n_slots {
                    return Err(SchemaError::WeightLengthMismatch {
                        class: class_name.to_string(),
                        got: weights.len(),
                        expected: n_slots,
                    });
                }
                return Ok(weights.to_vec());
            }
        }
    }
    if is_keypoint_class(class_name) {
        if let Some(overlay) = keypoint_overlay(config.keypoint_profile) {
            if overlay.weights.len() != n_slots {
                return Err(SchemaError::WeightLengthMismatch {
                    class: class_name.to_string(),
                    got: overlay.weights.len(),
                    expected: n_slots,
                });
            }
            return Ok(overlay.weights);
        }
    }
    if let Some(weights) = lookup_weight_table(SLOT_WEIGHT_PRIORS, class_name, n_slots)? {
        return Ok(weights);
    }
    if let Some(weights) = lookup_weight_table(SLOT_WEIGHTS, class_name, n_slots)? {
        return Ok(weights);
    }
    Ok(vec![1.0; n_slots])
}

/// Back-compatible slot-weight entry point; `n_slots` defaults to the range arity.
pub fn get_slot_weights(
    class_name: &str,
    n_slots: Option<usize>,
    context: Option<&str>,
    config: &Config,
) -> Result<Vec<f64>, SchemaError> {
    let count = match n_slots {
        Some(count) => count,
        None => {
            let ranges = constitutional_ranges(class_name, config)
                .ok_or_else(|| SchemaError::UnknownClass(class_name.to_string()))?;
            if ranges.is_empty() {
                return Err(SchemaError::UnknownClass(class_name.to_string()));
            }
            ranges.len()
        }
    };
    resolve_slot_weights(class_name, count, context, config)
}

/// Every class known to the lens registry tables, sorted.
pub fn registered_classes(config: &Config) -> Vec<String> {
    let mut names: BTreeSet<String> = BTreeSet::new();
    for (name, _) in POPULATION_SLOTS {
        names.insert((*name).to_string());
    }
    for (name, _) in crate::lens_tables::POPULATION_AXES {
        names.insert((*name).to_string());
    }
    for (name, _) in CONSTITUTIONAL_RANGES {
        names.insert((*name).to_string());
    }
    for (name, _) in CIRCULAR_CYCLE_LENGTHS {
        names.insert((*name).to_string());
    }
    if keypoint_overlay(config.keypoint_profile).is_some() {
        for class_name in KEYPOINT_CLASSES {
            names.insert(class_name.to_string());
        }
    }
    names.into_iter().collect()
}

/// The complete description of one lens class, derived from the tables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassSchema {
    /// Class name.
    pub name: String,
    /// Unit-table slots.
    #[serde(default)]
    pub slots: Vec<SlotSpec>,
    /// Graded tuning axes.
    #[serde(default)]
    pub axes: Vec<PopAxis>,
    /// Constitutional similarity ranges.
    #[serde(default)]
    pub ranges: Vec<f64>,
    /// Circular cycle lengths by slot index.
    #[serde(default)]
    pub cycles: BTreeMap<usize, f64>,
}

impl ClassSchema {
    /// Number of graded axes.
    pub fn n_axes(&self) -> usize {
        self.axes.len()
    }

    /// Bin count of every axis, in axis order.
    pub fn bins(&self) -> Vec<u32> {
        self.axes.iter().map(|axis| axis.n_bins).collect()
    }

    /// Indices of circular axes, in axis order.
    pub fn circular(&self) -> Vec<usize> {
        self.axes
            .iter()
            .enumerate()
            .filter(|(_, axis)| axis.circular)
            .map(|(index, _)| index)
            .collect()
    }

    /// The declared slot count from the static slot-name table.
    pub fn slot_count(&self) -> Option<usize> {
        names_row(&self.name)
            .filter(|names| !names.is_empty())
            .map(|names| names.len())
    }

    /// Declared ungraded leading slot indices (PEAK_CHAIN: 0, 1).
    pub fn graded_subset(&self) -> Vec<usize> {
        GRADED_SUBSETS
            .iter()
            .find(|(name, _)| *name == self.name)
            .map(|(_, slots)| slots.to_vec())
            .unwrap_or_default()
    }

    /// Structural disagreements; empty when the schema is coherent.
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        if entries_contain(BINS_ONLY, &self.name) || entries_contain(NOT_POPULATIONS, &self.name) {
            return out;
        }
        let n = self.axes.len();
        for (i, axis) in self.axes.iter().enumerate() {
            if axis.n_bins < 1 {
                out.push(format!("axis {i} ({}) has {} bins", axis.name, axis.n_bins));
            }
        }
        let empty_cycles = BTreeMap::new();
        let cycles = if self.graded_subset().is_empty() {
            &self.cycles
        } else {
            &empty_cycles
        };
        for (slot, cycle) in cycles {
            if *slot >= n {
                out.push(format!(
                    "cycles names axis {slot}, which does not exist (n={n})"
                ));
            } else if !self.axes[*slot].circular {
                out.push(format!("cycles names axis {slot}, which is not circular"));
            }
            let _ = cycle;
        }
        if self.graded_subset().is_empty() {
            for (i, axis) in self.axes.iter().enumerate() {
                if axis.circular && !cycles.contains_key(&i) {
                    out.push(format!("axis {i} is circular but has no cycle length"));
                }
            }
        }
        if let Some(slots) = self.slot_count() {
            if n > 0 {
                let ungraded = self.graded_subset().len();
                let want = slots.saturating_sub(ungraded);
                if n != want {
                    out.push(format!(
                        "axes has {n} entries, slots declares {slots} ({ungraded} ungraded)"
                    ));
                }
            }
        }
        out
    }

    /// The range-vs-bins relation, as information (not drift).
    pub fn range_notes(&self) -> Vec<String> {
        let mut out = Vec::new();
        for (i, axis) in self.axes.iter().enumerate() {
            if i >= self.ranges.len() {
                continue;
            }
            let want = self.ranges[i];
            let alt = if axis.circular {
                f64::from(axis.n_bins) / 2.0
            } else {
                f64::from(axis.n_bins)
            };
            if (want - alt).abs() > 1.0e-9 {
                out.push(format!(
                    "axis {i} ({}): range {:.3}, bins {}",
                    axis.name, want, axis.n_bins
                ));
            }
        }
        out
    }
}

/// The single schema entry point: one class, one schema, derived from the tables.
pub fn schema_of(class_name: &str, config: &Config) -> ClassSchema {
    ClassSchema {
        name: class_name.to_string(),
        slots: slot_specs(class_name, config),
        axes: population_axes_for(class_name, config),
        ranges: constitutional_ranges(class_name, config).unwrap_or_default(),
        cycles: circular_cycles(class_name, config),
    }
}

// The static config-dependent sigma table is consumed in `population_axes`;
// this reference keeps the generated table visibly part of the layout module.
pub(crate) fn axis_sigma_uses_config(class_name: &str, axis_name: &str) -> bool {
    SIGMA_FROM_CONFIG
        .iter()
        .any(|(cls, axis)| *cls == class_name && *axis == axis_name)
}

/// The recorded reason a class is bins-only, when declared.
pub fn bins_only_reason(class_name: &str) -> Option<&'static str> {
    BINS_ONLY
        .iter()
        .find(|(name, _)| *name == class_name)
        .map(|(_, reason)| *reason)
}

/// The recorded reason a class is not a population, when declared.
pub fn not_population_reason(class_name: &str) -> Option<&'static str> {
    NOT_POPULATIONS
        .iter()
        .find(|(name, _)| *name == class_name)
        .map(|(_, reason)| *reason)
}

/// The recorded reason a class has no derived axes, when declared.
pub fn underived_reason(class_name: &str) -> Option<&'static str> {
    UNDERIVED
        .iter()
        .find(|(name, _)| *name == class_name)
        .map(|(_, reason)| *reason)
}
