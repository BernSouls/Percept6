//! Edge parameter payloads, mixtures, reversal and deferred `edge_params_for`.
//!
//! Sources: `core/schema.py` (`EdgeParams`, `EdgeParamsMixture`,
//! `reverse_edge_params`) and `core/graph_types.py` (`edge_params_for`).

use std::collections::{BTreeMap, BTreeSet};

use p6_core::Config;
use p6_model::{EdgeKey, NodeId};
use serde::{Deserialize, Serialize};

use crate::edge_layout::{
    edge_circular_cycles, edge_identity_slots, edge_reversal_spec, edge_rotation_table,
    edge_slot_schemas, edge_slot_specs, u30_edge_slot_specs, UNKNOWN,
};
use crate::edge_similarity::is_u30_edge_params;
use crate::edge_tables::{U30_REFLECT_SLOTS, U30_ROTATE_SLOTS};

/// Per-edge structural arrangement and relational parameter container.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EdgeParams {
    /// Registered schema name.
    pub class_: String,
    /// Quantized integer bins (as floats).
    pub quantized: Vec<f64>,
    /// +1 = positive evidence, -1 = gating/occlusion.
    #[serde(default = "default_sign")]
    pub sign: i32,
    /// Certainty in [0, 1].
    #[serde(default = "default_confidence")]
    pub confidence: f64,
    /// Explicit identity slots, overriding the table when present.
    #[serde(default)]
    pub identity_slots: Option<Vec<usize>>,
    /// Graded parameter population, one vector per slot axis.
    #[serde(default)]
    pub population: Vec<Vec<f64>>,
    /// Slot ontology: "" legacy, "U30" canonical category.
    #[serde(default)]
    pub ontology: String,
    /// Writer provenance: "", "native" or "legacy".
    #[serde(default)]
    pub provenance: String,
    /// Producer class before U30 projection.
    #[serde(default)]
    pub origin: String,
    /// Ordinal coordinate among siblings (not a slot).
    #[serde(default)]
    pub ordinal: Option<f64>,
}

fn default_sign() -> i32 {
    1
}

fn default_confidence() -> f64 {
    1.0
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

fn u30_reflect_slots(class_name: &str) -> &'static [usize] {
    U30_REFLECT_SLOTS
        .iter()
        .find(|(name, _)| *name == class_name)
        .map(|(_, slots)| *slots)
        .unwrap_or(&[])
}

fn u30_rotate_slots(class_name: &str) -> &'static [usize] {
    U30_ROTATE_SLOTS
        .iter()
        .find(|(name, _)| *name == class_name)
        .map(|(_, slots)| *slots)
        .unwrap_or(&[])
}

fn reverse_u30_params(ep: &EdgeParams) -> EdgeParams {
    let specs = u30_edge_slot_specs(&ep.class_);
    let mut q = ep.quantized.clone();
    for &idx in u30_reflect_slots(&ep.class_) {
        if idx >= q.len() || idx >= specs.len() {
            continue;
        }
        if q[idx] == UNKNOWN || !q[idx].is_finite() {
            continue;
        }
        let n_levels = specs[idx].n_bins;
        if n_levels <= 1 {
            continue;
        }
        let max_bin = f64::from(n_levels - 1);
        q[idx] = clamp_python(max_bin - q[idx], 0.0, max_bin);
    }
    for &idx in u30_rotate_slots(&ep.class_) {
        if idx >= q.len() || idx >= specs.len() {
            continue;
        }
        if q[idx] == UNKNOWN || !q[idx].is_finite() {
            continue;
        }
        let n_levels = i64::from(specs[idx].n_bins);
        if n_levels <= 0 {
            continue;
        }
        let rounded = q[idx].round_ties_even() as i64;
        q[idx] = ((rounded + n_levels / 2).rem_euclid(n_levels)) as f64;
    }
    let mut out = ep.clone();
    out.quantized = q;
    out
}

/// Reverse relational edge parameters on backward traversal.
pub fn reverse_edge_params(ep: &EdgeParams) -> EdgeParams {
    if is_u30_edge_params(ep) {
        return reverse_u30_params(ep);
    }
    let Some(schema) = edge_slot_schemas(&ep.class_) else {
        return ep.clone();
    };
    let spec = edge_reversal_spec(&ep.class_);
    let rotates = edge_rotation_table(&ep.class_);
    let mut q = ep.quantized.clone();

    for (i, j) in spec.swaps {
        if i < q.len() && j < q.len() {
            q.swap(i, j);
        }
    }

    let cycles = edge_circular_cycles(&ep.class_);
    let specs = edge_slot_specs(&ep.class_);
    for idx in spec.reflects {
        if idx < q.len() && idx < schema.len() && q[idx] != UNKNOWN && q[idx].is_finite() {
            let n_levels: i64 = if idx < specs.len() {
                i64::from(specs[idx].n_bins)
            } else if let Some(cycle) = cycles.get(&idx) {
                *cycle
            } else {
                schema[idx].n_bins.round_ties_even() as i64
            };
            if n_levels <= 1 {
                continue;
            }
            let max_bin = (n_levels - 1) as f64;
            q[idx] = clamp_python(max_bin - q[idx], 0.0, max_bin);
        }
    }

    for (idx, offset) in rotates {
        if idx < q.len() && q[idx] != UNKNOWN && q[idx].is_finite() {
            let c = cycles.get(&idx).copied().unwrap_or(24);
            let rounded = q[idx].round_ties_even() as i64;
            q[idx] = ((rounded + i64::from(offset)).rem_euclid(c)) as f64;
        }
    }

    let mut out = ep.clone();
    out.quantized = q;
    out
}

/// Look up `EdgeParams` for `edges` in a canonical edge store.
///
/// Edges are visited in canonical `(min endpoint, max endpoint, type value)`
/// order; the canonical key wins, the raw orientation is the fallback, and the
/// first writer wins. Edges without params are skipped.
pub fn edge_params_for(
    edges: &BTreeSet<EdgeKey>,
    store: &BTreeMap<EdgeKey, EdgeParams>,
) -> BTreeMap<EdgeKey, EdgeParams> {
    if store.is_empty() {
        return BTreeMap::new();
    }
    let mut ordered: Vec<EdgeKey> = edges.iter().copied().collect();
    ordered.sort_by_key(|edge| edge.sort_key());
    let mut out = BTreeMap::new();
    for raw in ordered {
        let key = raw.canonical();
        if let Some(params) = store.get(&key).or_else(|| store.get(&raw)) {
            out.entry(key).or_insert_with(|| params.clone());
        }
    }
    out
}

/// Helper to build an edge store key from node numbers and an edge type.
pub fn edge_key(src: u64, dst: u64, edge_type: p6_model::EdgeType) -> EdgeKey {
    EdgeKey::new(NodeId(src), NodeId(dst), edge_type)
}

/// Bounded, time-decayed mixture of joint `EdgeParams` prototypes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EdgeParamsMixture {
    /// Joint prototypes.
    pub protos: Vec<EdgeParams>,
    /// Decayed mass of each prototype.
    pub mass: Vec<f64>,
    /// Last observation time.
    pub t_last: i64,
}

impl EdgeParamsMixture {
    /// Founder prototype's class.
    pub fn class_(&self) -> Option<&str> {
        self.protos.first().map(|proto| proto.class_.as_str())
    }

    /// Founder prototype's quantized tuple.
    pub fn quantized(&self) -> Option<&[f64]> {
        self.protos.first().map(|proto| proto.quantized.as_slice())
    }

    /// Founder prototype's identity slots.
    pub fn identity_slots(&self) -> Option<Vec<usize>> {
        self.protos
            .first()
            .and_then(|proto| proto.identity_slots.clone())
    }

    /// Dominant prototype, ties resolved to the lowest index.
    pub fn dominant(&self) -> Option<&EdgeParams> {
        let index = self.dominant_index()?;
        self.protos.get(index)
    }

    /// Index of the dominant prototype, ties resolved to the lowest index.
    pub fn dominant_index(&self) -> Option<usize> {
        let count = self.protos.len().min(self.mass.len());
        if count == 0 {
            return None;
        }
        let mut best = 0;
        let mut best_mass = self.mass[0];
        for (index, &mass) in self.mass.iter().enumerate().take(count).skip(1) {
            if mass > best_mass {
                best = index;
                best_mass = mass;
            }
        }
        Some(best)
    }

    /// Dominant prototype's sign.
    pub fn sign(&self) -> Option<i32> {
        self.dominant().map(|proto| proto.sign)
    }

    /// Mass-weighted prototype confidence (0 when total mass is non-positive).
    pub fn confidence(&self) -> f64 {
        let total: f64 = self.mass.iter().sum();
        if total > 0.0 {
            let acc: f64 = self
                .mass
                .iter()
                .zip(&self.protos)
                .map(|(mass, proto)| mass * proto.confidence)
                .sum();
            acc / total
        } else {
            0.0
        }
    }

    /// A single-prototype mixture.
    pub fn from_point(ep: EdgeParams, t: i64, mass: f64) -> Self {
        Self {
            protos: vec![ep],
            mass: vec![mass],
            t_last: t,
        }
    }

    /// Whether two prototypes are close enough to merge at tolerance `tol`.
    pub fn close(a: &EdgeParams, b: &EdgeParams, tol: f64) -> bool {
        if a.class_ != b.class_ || a.sign != b.sign || a.quantized.len() != b.quantized.len() {
            return false;
        }
        let cycles = edge_circular_cycles(&a.class_);
        let id_slots = edge_identity_slots(&a.class_);
        for (i, (x, y)) in a.quantized.iter().zip(&b.quantized).enumerate() {
            let fx = x.is_finite();
            let fy = y.is_finite();
            if fx != fy {
                return false;
            }
            if !fx || *x == UNKNOWN || *y == UNKNOWN {
                continue;
            }
            if id_slots.contains(&i) {
                if (*x - *y).abs() >= 0.5 {
                    return false;
                }
                continue;
            }
            let mut d = (*x - *y).abs();
            if let Some(cycle) = cycles.get(&i) {
                d = d.min(*cycle as f64 - d);
            }
            if d > tol {
                return false;
            }
        }
        true
    }

    /// Accumulate an observation, decaying strictly by elapsed time steps.
    pub fn observe(&mut self, ep: EdgeParams, t: i64, weight: f64, config: &Config) {
        let gamma = config.params.activation.edge_mix_gamma;
        let tol = config.params.activation.edge_mix_merge_tol;
        let cap = config.params.activation.edge_mix_max_modes as usize;

        let dt = (t - self.t_last).max(0);
        if dt > 0 {
            let factor = gamma.powf(dt as f64);
            for mass in &mut self.mass {
                *mass *= factor;
            }
            self.t_last = t;
        }

        let w = weight.max(1.0e-6);
        for (index, proto) in self.protos.iter().enumerate() {
            if Self::close(proto, &ep, tol) {
                if let Some(mass) = self.mass.get_mut(index) {
                    *mass += w;
                }
                return;
            }
        }
        self.protos.push(ep);
        self.mass.push(w);
        if self.protos.len() > cap {
            let count = self.protos.len().min(self.mass.len());
            let mut drop_index = 0;
            let mut drop_mass = self.mass[0];
            for (index, &mass) in self.mass.iter().enumerate().take(count).skip(1) {
                if mass < drop_mass {
                    drop_index = index;
                    drop_mass = mass;
                }
            }
            if drop_index < self.protos.len() {
                self.protos.remove(drop_index);
            }
            if drop_index < self.mass.len() {
                self.mass.remove(drop_index);
            }
        }
    }

    /// A copy with all joint prototypes reversed for inverted traversals.
    pub fn flipped_copy(&self) -> Self {
        Self {
            protos: self.protos.iter().map(reverse_edge_params).collect(),
            mass: self.mass.clone(),
            t_last: self.t_last,
        }
    }
}
