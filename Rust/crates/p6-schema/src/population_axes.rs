//! Graded population axes and encoding builders for lens classes.
//!
//! Source: `core/registries.py` population helpers. All axis tables are
//! immutable; the keypoint overlay is selected purely from `Config`.

use std::collections::BTreeMap;

use p6_core::{Config, KeypointProfile};
use p6_math::population::{soft_bump_bins, PopAxis};

use crate::lens_layout::{
    axis_sigma_uses_config, population_centre, slot_from_row, slot_spec, slot_specs, spec_rows,
    KEYPOINT_CLASSES,
};
use crate::lens_tables::{PopAxisRow, POPULATION_AXES};

fn axis_from_row(class_name: &str, row: &PopAxisRow, config: &Config) -> PopAxis {
    let sigma_bins = if axis_sigma_uses_config(class_name, row.name) {
        config.params.population.pop_orientation_sigma_bins
    } else {
        row.sigma_bins
    };
    PopAxis {
        name: row.name.to_string(),
        n_bins: row.n_bins,
        circular: row.circular,
        sigma_bins,
        weight: row.weight,
    }
}

fn keypoint_axes(class_name: &str, config: &Config) -> Option<Vec<PopAxis>> {
    let active = match config.keypoint_profile {
        KeypointProfile::Disabled => false,
        KeypointProfile::Narrow => true,
        KeypointProfile::Wide => true,
    };
    if !active || !KEYPOINT_CLASSES.contains(&class_name) {
        return None;
    }
    if !config.params.keypoint.kp_graded_population {
        return None;
    }
    let spec = config.params.keypoint.kp_graded_pop_variant.spec();
    Some(
        spec.into_iter()
            .map(|axis| PopAxis {
                name: axis.name.to_string(),
                n_bins: axis.n_bins,
                circular: axis.circular,
                sigma_bins: axis.sigma_bins,
                weight: axis.weight,
            })
            .collect(),
    )
}

fn base_axes(class_name: &str, config: &Config) -> Option<Vec<PopAxis>> {
    let rows = POPULATION_AXES
        .iter()
        .find(|(name, _)| *name == class_name)
        .map(|(_, rows)| *rows)?;
    Some(
        rows.iter()
            .map(|row| axis_from_row(class_name, row, config))
            .collect(),
    )
}

/// The declared population layout for a class, or `None` (bins only).
pub fn get_population_axes(class_name: &str, config: &Config) -> Option<Vec<PopAxis>> {
    if let Some(axes) = keypoint_axes(class_name, config) {
        return Some(axes);
    }
    base_axes(class_name, config)
}

/// The population axes for a class (empty when unregistered).
pub fn population_axes_for(class_name: &str, config: &Config) -> Vec<PopAxis> {
    get_population_axes(class_name, config).unwrap_or_default()
}

/// The class' `(slot, axis)` pairs, matched by slot name.
pub fn slot_axes(
    class_name: &str,
    config: &Config,
) -> Vec<(crate::lens_layout::SlotSpec, PopAxis)> {
    let slots = slot_specs(class_name, config);
    let axes = population_axes_for(class_name, config);
    if slots.is_empty() || axes.is_empty() {
        return Vec::new();
    }
    let mut by_name: BTreeMap<String, PopAxis> = BTreeMap::new();
    for axis in axes {
        by_name.insert(axis.name.clone(), axis);
    }
    let mut pairs = Vec::with_capacity(slots.len());
    for slot in slots {
        let Some(axis) = by_name.get(&slot.name) else {
            return Vec::new();
        };
        pairs.push((slot, axis.clone()));
    }
    pairs
}

/// One axis of a class, by name.
pub fn population_axis(class_name: &str, axis_name: &str, config: &Config) -> Option<PopAxis> {
    population_axes_for(class_name, config)
        .into_iter()
        .find(|axis| axis.name == axis_name)
}

/// One slot's activity vector for one measured value, addressed by name.
pub fn population_for_slot_value(
    class_name: &str,
    slot_name: &str,
    value: Option<f64>,
    config: &Config,
) -> Vec<f64> {
    let Some(spec) = slot_spec(class_name, slot_name, config) else {
        return Vec::new();
    };
    let Some(axis) = population_axis(class_name, slot_name, config) else {
        return Vec::new();
    };
    match value {
        None => vec![1.0 / f64::from(axis.n_bins); axis.n_bins as usize],
        Some(x) => {
            if !x.is_finite() {
                return Vec::new();
            }
            soft_bump_bins(population_centre(&spec, x), &axis)
        }
    }
}

/// A whole population from per-slot vectors addressed by name.
pub fn population_from_named_vectors(
    class_name: &str,
    vectors: &BTreeMap<String, Vec<f64>>,
    config: &Config,
) -> Vec<Vec<f64>> {
    let pairs = slot_axes(class_name, config);
    if pairs.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(pairs.len());
    for (spec, axis) in pairs {
        let Some(vector) = vectors.get(&spec.name) else {
            return Vec::new();
        };
        if vector.len() != axis.n_bins as usize {
            return Vec::new();
        }
        out.push(vector.clone());
    }
    out
}

/// One activity vector of a built population, by the slot's name.
pub fn population_slot_vector(
    population: &[Vec<f64>],
    class_name: &str,
    slot_name: &str,
) -> Vec<f64> {
    let Some(rows) = spec_rows(class_name) else {
        return Vec::new();
    };
    if population.is_empty() {
        return Vec::new();
    }
    let Some(position) = rows.iter().position(|row| row.name == slot_name) else {
        return Vec::new();
    };
    if position >= population.len() {
        return Vec::new();
    }
    population[position].clone()
}

/// The graded population of one node from its pre-quantisation values.
pub fn population_from_values(
    class_name: &str,
    values: &[Option<f64>],
    config: &Config,
) -> Vec<Vec<f64>> {
    let pairs = slot_axes(class_name, config);
    if pairs.is_empty() || values.len() != pairs.len() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(pairs.len());
    for (value, (spec, axis)) in values.iter().zip(&pairs) {
        let Some(x) = value else {
            out.push(vec![1.0 / f64::from(axis.n_bins); axis.n_bins as usize]);
            continue;
        };
        if !x.is_finite() {
            return Vec::new();
        }
        out.push(soft_bump_bins(population_centre(spec, *x), axis));
    }
    out
}

/// Continuous values clamped into the class' declared spans; `None` carried through.
pub fn population_values_in_span(class_name: &str, values: &[Option<f64>]) -> Vec<Option<f64>> {
    let Some(rows) = spec_rows(class_name) else {
        return Vec::new();
    };
    if rows.len() != values.len() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(values.len());
    for (value, row) in values.iter().zip(rows) {
        let spec = slot_from_row(row);
        let Some(x) = value else {
            out.push(None);
            continue;
        };
        if !x.is_finite() {
            return Vec::new();
        }
        let span = spec.hi - spec.lo;
        if span <= 0.0 {
            out.push(Some(spec.lo));
            continue;
        }
        let clamped = if spec.circular {
            spec.lo + (x - spec.lo).rem_euclid(span)
        } else {
            let top = spec.hi - 1.0e-9 * span.abs().max(1.0);
            let lower = if *x < spec.lo { spec.lo } else { *x };
            if lower > top {
                top
            } else {
                lower
            }
        };
        out.push(Some(clamped));
    }
    out
}
