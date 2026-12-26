//! Edge-specific graded similarity: U30 axis units, population distance,
//! NAP-gated same-schema similarity and polymorphic cross-family projection.
//!
//! Sources: the edge half of `core/population_distance.py` and the similarity
//! functions of `core/schema.py`.

use std::collections::BTreeSet;

use p6_core::config::PopDistAgg;
use p6_core::Config;
use p6_math::population::{
    population_similarity, population_similarity_masked, Aggregation, AxisUnit,
};
use p6_model::{EdgeCategory, EdgeType};

use crate::edge_layout::{
    edge_category_class_name, edge_circular_cycles, edge_identity_slots, edge_match_weight,
    edge_population_axes, edge_population_for_bins, edge_slot_schemas, get_compatible_types,
    get_edge_similarity_ranges, get_shared_subspace, u30_edge_bin_ranges, u30_edge_identity_slots,
    u30_edge_population_axes, u30_edge_slot_specs, UNKNOWN,
};
use crate::edge_params::{EdgeParams, EdgeParamsMixture};
use crate::SchemaError;

/// The graded axis declarations of one U30 edge class.
pub fn u30_axis_units(class_name: &str) -> Vec<AxisUnit> {
    u30_edge_slot_specs(class_name)
        .into_iter()
        .map(|spec| AxisUnit {
            name: spec.name,
            n_bins: spec.n_bins,
            lo: spec.lo,
            hi: spec.hi,
            circular: spec.circular,
            weight: 1.0,
            quantiser: spec.quantiser,
        })
        .collect()
}

/// `u30_axis_units` for an `EdgeCategory`.
pub fn category_axis_units(category: EdgeCategory) -> Vec<AxisUnit> {
    u30_axis_units(edge_category_class_name(category))
}

/// True when `ep` uses a U30 category layout.
pub fn is_u30_edge_params(ep: &EdgeParams) -> bool {
    if ep.ontology == "U30" {
        return true;
    }
    if !ep.ontology.is_empty() {
        return false;
    }
    let specs = u30_edge_slot_specs(&ep.class_);
    if specs.is_empty() || specs.len() != ep.quantized.len() {
        return false;
    }
    for (value, spec) in ep.quantized.iter().zip(&specs) {
        if *value == UNKNOWN {
            continue;
        }
        if !value.is_finite() || *value < 0.0 || *value >= f64::from(spec.n_bins) {
            return false;
        }
    }
    true
}

/// Convenience for two `EdgeParams`: `(similarity, coverage)` from populations.
pub fn edge_population_distance(
    ep_a: Option<&EdgeParams>,
    ep_b: Option<&EdgeParams>,
    class_name: Option<&str>,
    units: Option<&[AxisUnit]>,
) -> Result<(Option<f64>, f64), SchemaError> {
    let (Some(a), Some(b)) = (ep_a, ep_b) else {
        return Ok((None, 0.0));
    };
    let explicit = class_name.filter(|name| !name.is_empty());
    let fallback_a = if a.class_.is_empty() {
        None
    } else {
        Some(a.class_.as_str())
    };
    let fallback_b = if b.class_.is_empty() {
        None
    } else {
        Some(b.class_.as_str())
    };
    let Some(cls) = explicit.or(fallback_a).or(fallback_b) else {
        return Ok((None, 0.0));
    };
    if a.class_ != b.class_ {
        return Ok((None, 0.0));
    }
    let owned_units;
    let units = match units {
        Some(units) => units,
        None => {
            owned_units = u30_axis_units(cls);
            &owned_units
        }
    };
    if units.is_empty() || a.population.is_empty() || b.population.is_empty() {
        return Ok((None, 0.0));
    }
    let result = population_similarity_masked(
        Some(&a.population),
        Some(&b.population),
        units,
        None,
        Aggregation::Mean,
        1.0,
        true,
    )?;
    Ok(result)
}

fn lookup_key_slots(ep: &EdgeParams) -> BTreeSet<usize> {
    let specs = if is_u30_edge_params(ep) {
        u30_edge_slot_specs(&ep.class_)
    } else {
        crate::edge_layout::edge_slot_specs(&ep.class_)
    };
    if specs.len() != ep.quantized.len() {
        return BTreeSet::new();
    }
    specs
        .iter()
        .enumerate()
        .filter(|(_, spec)| spec.is_lookup_key())
        .map(|(index, _)| index)
        .collect()
}

fn categorical_slots(ep: &EdgeParams) -> BTreeSet<usize> {
    let mut ids: BTreeSet<usize> = match &ep.identity_slots {
        Some(slots) => slots.iter().copied().collect(),
        None => edge_identity_slots(&ep.class_).into_iter().collect(),
    };
    if is_u30_edge_params(ep) {
        ids = u30_edge_identity_slots(&ep.class_).into_iter().collect();
    }
    ids.extend(lookup_key_slots(ep));
    ids
}

fn categorical_axes_plain(a: &EdgeParams, b: &EdgeParams) -> usize {
    if a.class_ != b.class_ || a.quantized.len() != b.quantized.len() {
        return 0;
    }
    let ids: BTreeSet<usize> = if is_u30_edge_params(a) {
        u30_edge_identity_slots(&a.class_).into_iter().collect()
    } else if let Some(slots) = &a.identity_slots {
        slots.iter().copied().collect()
    } else if let Some(slots) = &b.identity_slots {
        slots.iter().copied().collect()
    } else {
        edge_identity_slots(&a.class_).into_iter().collect()
    };
    let mut count = 0;
    for index in ids {
        if index >= a.quantized.len() {
            continue;
        }
        let x = a.quantized[index];
        let y = b.quantized[index];
        if x != UNKNOWN && y != UNKNOWN && (x - y).abs() < 0.5 {
            count += 1;
        }
    }
    count
}

fn graded_axes_plain(a: &EdgeParams, b: &EdgeParams) -> usize {
    let cat_a = categorical_slots(a);
    let cat_b = categorical_slots(b);
    if a.class_ == b.class_ {
        if a.quantized.len() != b.quantized.len() {
            return 0;
        }
        let mut count = 0;
        for (index, (x, y)) in a.quantized.iter().zip(&b.quantized).enumerate() {
            if *x == UNKNOWN || *y == UNKNOWN {
                continue;
            }
            if cat_a.contains(&index) || cat_b.contains(&index) {
                continue;
            }
            count += 1;
        }
        return count;
    }
    if !get_compatible_types(&a.class_).contains(&b.class_) {
        return 0;
    }
    let mut count = 0;
    for (idx_a, idx_b, _tag) in get_shared_subspace(&a.class_, &b.class_) {
        if idx_a >= a.quantized.len() || idx_b >= b.quantized.len() {
            continue;
        }
        if a.quantized[idx_a] == UNKNOWN || b.quantized[idx_b] == UNKNOWN {
            continue;
        }
        if cat_a.contains(&idx_a) || cat_b.contains(&idx_b) {
            continue;
        }
        count += 1;
    }
    count
}

/// Values that can be viewed as one or more edge prototypes.
pub trait EdgeParamsCarrier {
    /// The prototypes carried by this value.
    fn edge_prototypes(&self) -> &[EdgeParams];
}

impl EdgeParamsCarrier for EdgeParams {
    fn edge_prototypes(&self) -> &[EdgeParams] {
        std::slice::from_ref(self)
    }
}

impl EdgeParamsCarrier for EdgeParamsMixture {
    fn edge_prototypes(&self) -> &[EdgeParams] {
        &self.protos
    }
}

/// Number of identity/lookup axes that agree on both sides (best mixture proto).
pub fn edge_categorical_axes<A: EdgeParamsCarrier + ?Sized, B: EdgeParamsCarrier + ?Sized>(
    ep1: Option<&A>,
    ep2: Option<&B>,
) -> usize {
    let (Some(ep1), Some(ep2)) = (ep1, ep2) else {
        return 0;
    };
    let mut best = 0;
    for a in ep1.edge_prototypes() {
        for b in ep2.edge_prototypes() {
            let count = categorical_axes_plain(a, b);
            if count > best {
                best = count;
            }
        }
    }
    best
}

/// Number of graded axes measured on both sides of an edge pair.
pub fn edge_graded_axes<A: EdgeParamsCarrier + ?Sized, B: EdgeParamsCarrier + ?Sized>(
    ep1: Option<&A>,
    ep2: Option<&B>,
) -> usize {
    let (Some(ep1), Some(ep2)) = (ep1, ep2) else {
        return 0;
    };
    let mut best = 0;
    for a in ep1.edge_prototypes() {
        for b in ep2.edge_prototypes() {
            let count = graded_axes_plain(a, b);
            if count > best {
                best = count;
            }
        }
    }
    best
}

/// Number of axes measured on both sides of an edge pair, excluding NAP gates.
pub fn edge_measured_axes(qp: Option<&EdgeParams>, cp: Option<&EdgeParams>) -> usize {
    let (Some(qp), Some(cp)) = (qp, cp) else {
        return 0;
    };
    if qp.class_ != cp.class_ || qp.quantized.len() != cp.quantized.len() {
        return 0;
    }
    let mut id_slots: BTreeSet<usize> = if let Some(slots) = &qp.identity_slots {
        slots.iter().copied().collect()
    } else if let Some(slots) = &cp.identity_slots {
        slots.iter().copied().collect()
    } else {
        edge_identity_slots(&qp.class_).into_iter().collect()
    };
    if is_u30_edge_params(qp) {
        id_slots = u30_edge_identity_slots(&qp.class_).into_iter().collect();
    }
    let mut count = 0;
    for (index, (a, b)) in qp.quantized.iter().zip(&cp.quantized).enumerate() {
        if *a == UNKNOWN || *b == UNKNOWN {
            continue;
        }
        if id_slots.contains(&index) {
            continue;
        }
        count += 1;
    }
    count
}

fn clamp_python(value: f64, lo: f64, hi: f64) -> f64 {
    if value < lo {
        lo
    } else if value > hi {
        hi
    } else {
        value
    }
}

fn aggregation_from_config(agg: PopDistAgg) -> Aggregation {
    match agg {
        PopDistAgg::Mean => Aggregation::Mean,
        PopDistAgg::Min => Aggregation::Min,
    }
}

impl EdgeParams {
    /// Graded Gaussian similarity respecting categorical NAP gates and circular slots.
    pub fn similarity(
        &self,
        other: Option<&EdgeParams>,
        use_confidence: bool,
        config: &Config,
    ) -> f64 {
        let Some(other) = other else {
            return 0.0;
        };
        if self.class_ != other.class_ || self.ontology != other.ontology {
            return 0.0;
        }
        if self.quantized.len() != other.quantized.len() {
            return 0.0;
        }
        if self.sign != other.sign {
            return 0.0;
        }

        let mut id_slots: BTreeSet<usize> = if let Some(slots) = &self.identity_slots {
            slots.iter().copied().collect()
        } else if let Some(slots) = &other.identity_slots {
            slots.iter().copied().collect()
        } else {
            edge_identity_slots(&self.class_).into_iter().collect()
        };
        if is_u30_edge_params(self) {
            id_slots = u30_edge_identity_slots(&self.class_).into_iter().collect();
        }

        for &index in &id_slots {
            if index < self.quantized.len() {
                let v_self = self.quantized[index];
                let v_other = other.quantized[index];
                if v_self != UNKNOWN && v_other != UNKNOWN && (v_self - v_other).abs() >= 0.5 {
                    return 0.0;
                }
            }
        }

        let matching = &config.params.matching;
        if matching.edge_unmeasured_is_not_evidence
            && !self
                .quantized
                .iter()
                .zip(&other.quantized)
                .any(|(a, b)| *a != UNKNOWN && *b != UNKNOWN)
        {
            return 0.0;
        }
        let n_measured_self = self.quantized.iter().filter(|v| **v != UNKNOWN).count();
        let n_measured_other = other.quantized.iter().filter(|v| **v != UNKNOWN).count();
        let base;
        if self.quantized == other.quantized {
            base = if n_measured_self > 0 || n_measured_other > 0 {
                1.0
            } else {
                0.2
            };
        } else {
            let axes = edge_population_axes(&self.class_)
                .or_else(|| u30_edge_population_axes(&self.class_));
            let mut base_opt: Option<f64> = None;
            if matching.matcher_use_population_distance
                && u30_edge_population_axes(&self.class_).is_some()
                && !self.population.is_empty()
                && !other.population.is_empty()
            {
                let units = u30_axis_units(&self.class_);
                let agg = aggregation_from_config(matching.matcher_pop_dist_agg);
                if let Ok((Some(value), _coverage)) = population_similarity_masked(
                    Some(&self.population),
                    Some(&other.population),
                    &units,
                    None,
                    agg,
                    matching.matcher_pop_dist_coverage_floor,
                    true,
                ) {
                    base_opt = Some(value);
                }
            }
            if let Some(axes) = axes.filter(|_| {
                base_opt.is_none()
                    && config.params.population.edge_population_coding_enabled
                    && id_slots.is_empty()
            }) {
                let pa = if self.population.is_empty() {
                    edge_population_for_bins(&self.class_, &self.quantized)
                } else {
                    self.population.clone()
                };
                let pb = if other.population.is_empty() {
                    edge_population_for_bins(&other.class_, &other.quantized)
                } else {
                    other.population.clone()
                };
                if !pa.is_empty() && !pb.is_empty() {
                    base_opt = population_similarity(&pa, &pb, &axes);
                }
            }
            if let Some(value) = base_opt {
                base = value;
            } else {
                let ranges = if is_u30_edge_params(self) {
                    u30_edge_bin_ranges(&self.class_)
                } else {
                    get_edge_similarity_ranges(&self.class_)
                };
                let Some(ranges) = ranges else {
                    return 0.0;
                };
                if ranges.len() != self.quantized.len() {
                    return 0.0;
                }
                let cycles = edge_circular_cycles(&self.class_);
                let mut total_sq = 0.0;
                let mut evaluated = 0_usize;
                for (index, (a, b)) in self.quantized.iter().zip(&other.quantized).enumerate() {
                    if id_slots.contains(&index) {
                        continue;
                    }
                    if *a == UNKNOWN || *b == UNKNOWN {
                        continue;
                    }
                    evaluated += 1;
                    let mut d = (*a - *b).abs();
                    if let Some(cycle) = cycles.get(&index) {
                        let n = *cycle as f64;
                        d = d.min(n - d);
                    }
                    let sigma = if ranges[index] > 0.0 {
                        ranges[index] / 3.0
                    } else {
                        1.0
                    };
                    total_sq += (d / sigma).powi(2);
                }
                base = if evaluated > 0 {
                    (-total_sq / evaluated as f64).exp()
                } else {
                    1.0
                };
            }
        }
        let conf_factor = if use_confidence {
            self.confidence.min(other.confidence)
        } else {
            1.0
        };
        base * conf_factor
    }
}

impl EdgeParamsMixture {
    /// Mass-weighted prototype similarity before normalisation.
    pub fn inner(&self, other: &EdgeParamsMixture, use_confidence: bool, config: &Config) -> f64 {
        let ma: f64 = self.mass.iter().sum();
        let mb: f64 = other.mass.iter().sum();
        if ma <= 0.0 || mb <= 0.0 {
            return 0.0;
        }
        let mut acc = 0.0;
        for (p, wp) in self.protos.iter().zip(&self.mass) {
            for (q, wq) in other.protos.iter().zip(&other.mass) {
                acc += (wp / ma) * (wq / mb) * p.similarity(Some(q), use_confidence, config);
            }
        }
        acc
    }

    /// Mixture similarity: exact primitive for single prototypes, geometric
    /// mean of prototype similarities otherwise.
    pub fn similarity(
        &self,
        other: Option<&EdgeParamsMixture>,
        use_confidence: bool,
        config: &Config,
    ) -> f64 {
        let Some(other) = other else {
            return 0.0;
        };
        if self.protos.len() == 1 && other.protos.len() == 1 {
            return self.protos[0].similarity(Some(&other.protos[0]), use_confidence, config);
        }
        let aa = self.inner(self, false, config);
        let bb = other.inner(other, false, config);
        let ab = self.inner(other, false, config);
        let geo = if aa > 0.0 && bb > 0.0 {
            ab / (aa * bb).sqrt()
        } else {
            0.0
        };
        let conf = if use_confidence {
            self.confidence().min(other.confidence())
        } else {
            1.0
        };
        clamp_python(geo, 0.0, 1.0) * conf
    }

    /// Similarity to a single `EdgeParams` (wrapped as a one-prototype mixture).
    pub fn similarity_to_params(
        &self,
        other: &EdgeParams,
        use_confidence: bool,
        config: &Config,
    ) -> f64 {
        let wrapped = EdgeParamsMixture {
            protos: vec![other.clone()],
            mass: vec![1.0],
            t_last: self.t_last,
        };
        self.similarity(Some(&wrapped), use_confidence, config)
    }
}

/// Relational edge similarity with cross-schema polymorphic support.
pub fn polymorphic_edge_similarity(
    ep1: Option<&EdgeParams>,
    ep2: Option<&EdgeParams>,
    use_confidence: bool,
    edge_types: Option<(EdgeType, EdgeType)>,
    return_none: bool,
    config: &Config,
) -> Option<f64> {
    let (ep1, ep2) = match (ep1, ep2) {
        (Some(ep1), Some(ep2)) => (ep1, ep2),
        (None, None) => {
            let structural = edge_types.is_some_and(|(left, right)| {
                left == right && config.params.matching.edge_unparameterised_structural_match
            });
            return Some(if structural { 1.0 } else { 0.0 });
        }
        (None, Some(_)) | (Some(_), None) => return Some(0.0),
    };

    if ep1.class_ == ep2.class_ {
        return Some(ep1.similarity(Some(ep2), use_confidence, config));
    }

    if !get_compatible_types(&ep1.class_).contains(&ep2.class_) {
        return if return_none { None } else { Some(0.0) };
    }

    let shared = get_shared_subspace(&ep1.class_, &ep2.class_);
    if shared.is_empty() {
        return Some(0.0);
    }

    let schema1 = edge_slot_schemas(&ep1.class_).unwrap_or_default();
    let schema2 = edge_slot_schemas(&ep2.class_).unwrap_or_default();
    let n_shared = shared.len();
    let denominator = schema1.len().min(schema2.len()).max(1);
    let dim_discount = n_shared as f64 / denominator as f64;
    let cross_family_prior = config.params.matching.edge_cross_family_prior;
    let ranges1 = get_edge_similarity_ranges(&ep1.class_).unwrap_or_default();
    let cycles1 = edge_circular_cycles(&ep1.class_);

    let mut total_sq = 0.0;
    let mut n_compared = 0_usize;
    for (idx_a, idx_b, _tag) in shared {
        if idx_a >= ep1.quantized.len() || idx_b >= ep2.quantized.len() {
            continue;
        }
        let va = ep1.quantized[idx_a];
        let vb = ep2.quantized[idx_b];
        if va == UNKNOWN || vb == UNKNOWN {
            continue;
        }
        n_compared += 1;
        let mut d = (va - vb).abs();
        if let Some(cycle) = cycles1.get(&idx_a) {
            let n = *cycle as f64;
            d = d.min(n - d);
        }
        let sigma = if idx_a < ranges1.len() && ranges1[idx_a] > 0.0 {
            ranges1[idx_a] / 3.0
        } else {
            1.0
        };
        total_sq += (d / sigma).powi(2);
    }

    let base_sim = if config.params.matching.edge_unmeasured_is_not_evidence {
        if n_compared == 0 {
            return Some(0.0);
        }
        (-total_sq / n_compared as f64).exp()
    } else {
        (-total_sq / n_shared.max(1) as f64).exp()
    };
    let conf_factor = if use_confidence {
        ep1.confidence.min(ep2.confidence)
    } else {
        1.0
    };
    let spec_w = edge_match_weight(&ep1.class_).min(edge_match_weight(&ep2.class_));
    Some(base_sim * dim_discount * cross_family_prior * conf_factor * spec_w)
}
