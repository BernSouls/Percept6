//! Lossless named attribute features on a signature, from
//! `core/graded_features.py`.
//!
//! Assignment lives in `p6-math::assignment`; the feature data and rules live
//! here. Signature similarity is passed as a closure so `p6-model` does not
//! depend on future schema tables.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use p6_math::assignment::linear_sum_assignment_maximize;
use p6_math::hash::serialize_u64;
use serde::{Deserialize, Serialize};

use crate::signature::TypedSignature;
use crate::ModelError;

/// Typed value carried in a feature attachment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FeatureValue {
    /// Python `None`.
    None,
    /// Boolean.
    Bool(bool),
    /// Signed 64-bit integer.
    Int(i64),
    /// Finite binary64 float.
    Float(f64),
    /// UTF-8 string.
    Str(String),
    /// Raw bytes.
    Bytes(Vec<u8>),
    /// Tuple or list of values (same encoding in the payload format).
    List(Vec<FeatureValue>),
}

/// One named attribute feature attached to a signature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NamedFeature {
    /// Feature name, for example `"orient_conc"`.
    pub name: String,
    /// Lens that produced the feature.
    pub source_lens: String,
    /// Source signature; retains its full quantized bins and population.
    pub signature: TypedSignature,
    /// Canonical typed `(name, value)` attachment entries.
    #[serde(default)]
    pub attachment: Vec<(String, FeatureValue)>,
}

impl NamedFeature {
    /// Feature key equality, matching Python's `NamedFeature.key()`.
    pub fn key_eq(&self, other: &NamedFeature) -> bool {
        self.name == other.name
            && self.source_lens == other.source_lens
            && self.signature.kind == other.signature.kind
            && self.signature.class_ == other.signature.class_
            && self.signature.relation == other.signature.relation
            && self.signature.quantized == other.signature.quantized
            && population_vectors(&self.signature) == population_vectors(&other.signature)
            && self.attachment == other.attachment
    }

    /// Ordering of Python's sorted feature keys.
    pub fn key_cmp(&self, other: &NamedFeature) -> Ordering {
        self.name
            .cmp(&other.name)
            .then_with(|| self.source_lens.cmp(&other.source_lens))
            .then_with(|| self.signature.kind.name().cmp(other.signature.kind.name()))
            .then_with(|| self.signature.class_.cmp(&other.signature.class_))
            .then_with(|| self.signature.relation.cmp(&other.signature.relation))
            .then_with(|| cmp_f64_slice(&self.signature.quantized, &other.signature.quantized))
            .then_with(|| {
                cmp_f64_matrix(
                    population_vectors(&self.signature),
                    population_vectors(&other.signature),
                )
            })
            .then_with(|| cmp_attachment(&self.attachment, &other.attachment))
    }
}

fn population_vectors(signature: &TypedSignature) -> &[Vec<f64>] {
    match &signature.population {
        Some(payload) => payload.vectors(),
        None => &[],
    }
}

fn cmp_f64(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b).unwrap_or(Ordering::Equal)
}

fn cmp_f64_slice(a: &[f64], b: &[f64]) -> Ordering {
    for (x, y) in a.iter().zip(b.iter()) {
        let ordering = cmp_f64(*x, *y);
        if ordering != Ordering::Equal {
            return ordering;
        }
    }
    a.len().cmp(&b.len())
}

fn cmp_f64_matrix(a: &[Vec<f64>], b: &[Vec<f64>]) -> Ordering {
    for (x, y) in a.iter().zip(b.iter()) {
        let ordering = cmp_f64_slice(x, y);
        if ordering != Ordering::Equal {
            return ordering;
        }
    }
    a.len().cmp(&b.len())
}

fn variant_rank(value: &FeatureValue) -> u8 {
    match value {
        FeatureValue::None => 0,
        FeatureValue::Bool(_) => 1,
        FeatureValue::Int(_) => 2,
        FeatureValue::Float(_) => 3,
        FeatureValue::Str(_) => 4,
        FeatureValue::Bytes(_) => 5,
        FeatureValue::List(_) => 6,
    }
}

fn cmp_feature_value(a: &FeatureValue, b: &FeatureValue) -> Ordering {
    let rank = variant_rank(a).cmp(&variant_rank(b));
    if rank != Ordering::Equal {
        return rank;
    }
    match (a, b) {
        (FeatureValue::None, FeatureValue::None) => Ordering::Equal,
        (FeatureValue::Bool(x), FeatureValue::Bool(y)) => x.cmp(y),
        (FeatureValue::Int(x), FeatureValue::Int(y)) => x.cmp(y),
        (FeatureValue::Float(x), FeatureValue::Float(y)) => cmp_f64(*x, *y),
        (FeatureValue::Str(x), FeatureValue::Str(y)) => x.cmp(y),
        (FeatureValue::Bytes(x), FeatureValue::Bytes(y)) => x.cmp(y),
        (FeatureValue::List(x), FeatureValue::List(y)) => {
            for (left, right) in x.iter().zip(y.iter()) {
                let ordering = cmp_feature_value(left, right);
                if ordering != Ordering::Equal {
                    return ordering;
                }
            }
            x.len().cmp(&y.len())
        }
        _ => Ordering::Equal,
    }
}

fn cmp_attachment(a: &[(String, FeatureValue)], b: &[(String, FeatureValue)]) -> Ordering {
    for ((ka, va), (kb, vb)) in a.iter().zip(b.iter()) {
        let ordering = ka.cmp(kb).then_with(|| cmp_feature_value(va, vb));
        if ordering != Ordering::Equal {
            return ordering;
        }
    }
    a.len().cmp(&b.len())
}

/// Typed, lossless binary64 encoding used only for feature-aware IDs.
pub fn serialize_feature_payload(features: &[NamedFeature]) -> Result<Vec<u8>, ModelError> {
    let keys = features
        .iter()
        .map(|feature| {
            let quantized = FeatureValue::List(
                feature
                    .signature
                    .quantized
                    .iter()
                    .map(|&value| FeatureValue::Float(value))
                    .collect(),
            );
            let population = FeatureValue::List(
                population_vectors(&feature.signature)
                    .iter()
                    .map(|axis| {
                        FeatureValue::List(
                            axis.iter()
                                .map(|&value| FeatureValue::Float(value))
                                .collect(),
                        )
                    })
                    .collect(),
            );
            let attachment = FeatureValue::List(
                feature
                    .attachment
                    .iter()
                    .map(|(name, value)| {
                        FeatureValue::List(vec![FeatureValue::Str(name.clone()), value.clone()])
                    })
                    .collect(),
            );
            FeatureValue::List(vec![
                FeatureValue::Str(feature.name.clone()),
                FeatureValue::Str(feature.source_lens.clone()),
                FeatureValue::Str(feature.signature.kind.name().to_string()),
                FeatureValue::Str(feature.signature.class_.clone()),
                FeatureValue::Str(feature.signature.relation.clone()),
                quantized,
                population,
                attachment,
            ])
        })
        .collect();
    pack_value(&FeatureValue::List(keys))
}

fn pack_value(value: &FeatureValue) -> Result<Vec<u8>, ModelError> {
    match value {
        FeatureValue::None => Ok(vec![b'n']),
        FeatureValue::Bool(flag) => Ok(vec![b'b', u8::from(*flag)]),
        FeatureValue::Int(number) => {
            let data = number.to_string();
            let mut out = vec![b'i'];
            out.extend_from_slice(&serialize_u64(data.len() as u64));
            out.extend_from_slice(data.as_bytes());
            Ok(out)
        }
        FeatureValue::Float(number) => {
            if !number.is_finite() {
                return Err(ModelError::NonFiniteFeatureFloat(*number));
            }
            let mut out = vec![b'f'];
            out.extend_from_slice(&number.to_le_bytes());
            Ok(out)
        }
        FeatureValue::Str(text) => {
            let data = text.as_bytes();
            let mut out = vec![b's'];
            out.extend_from_slice(&serialize_u64(data.len() as u64));
            out.extend_from_slice(data);
            Ok(out)
        }
        FeatureValue::Bytes(data) => {
            let mut out = vec![b'y'];
            out.extend_from_slice(&serialize_u64(data.len() as u64));
            out.extend_from_slice(data);
            Ok(out)
        }
        FeatureValue::List(items) => {
            let mut out = vec![b't'];
            out.extend_from_slice(&serialize_u64(items.len() as u64));
            for item in items {
                out.extend_from_slice(&pack_value(item)?);
            }
            Ok(out)
        }
    }
}

/// Merge features onto a signature: deduplicate by key (new wins), sorted by key.
pub fn with_features(mut signature: TypedSignature, features: &[NamedFeature]) -> TypedSignature {
    let mut combined = std::mem::take(&mut signature.named_features);
    combined.extend(features.iter().cloned());
    let mut deduped: Vec<NamedFeature> = Vec::with_capacity(combined.len());
    for feature in combined {
        if let Some(existing) = deduped
            .iter_mut()
            .find(|candidate| candidate.key_eq(&feature))
        {
            *existing = feature;
        } else {
            deduped.push(feature);
        }
    }
    deduped.sort_by(NamedFeature::key_cmp);
    signature.named_features = deduped;
    signature
}

/// Feature-aware signature similarity from `core/graded_features.py`.
///
/// `similarity` compares two source signatures; it is supplied by the caller
/// so this crate does not depend on schema registries.
pub fn feature_similarity<F>(
    a: &TypedSignature,
    b: &TypedSignature,
    base: f64,
    similarity: F,
) -> Result<f64, ModelError>
where
    F: Fn(&TypedSignature, &TypedSignature) -> f64,
{
    if !a.compatible(b) {
        return Ok(base);
    }
    let mut fa: BTreeMap<(String, String), Vec<&NamedFeature>> = BTreeMap::new();
    let mut fb: BTreeMap<(String, String), Vec<&NamedFeature>> = BTreeMap::new();
    for feature in &a.named_features {
        fa.entry((feature.name.clone(), feature.source_lens.clone()))
            .or_default()
            .push(feature);
    }
    for feature in &b.named_features {
        fb.entry((feature.name.clone(), feature.source_lens.clone()))
            .or_default()
            .push(feature);
    }
    if fa.is_empty() && fb.is_empty() {
        return Ok(base);
    }
    let keys: BTreeSet<(String, String)> = fa.keys().chain(fb.keys()).cloned().collect();
    let mut vals: Vec<f64> = Vec::with_capacity(keys.len());
    for key in keys {
        let left = fa.get(&key).map(Vec::as_slice).unwrap_or(&[]);
        let right = fb.get(&key).map(Vec::as_slice).unwrap_or(&[]);
        if left.is_empty() || right.is_empty() {
            vals.push(0.0);
        } else if left.len() == 1 && right.len() == 1 {
            vals.push(similarity(&left[0].signature, &right[0].signature));
        } else {
            let matrix: Vec<Vec<f64>> = left
                .iter()
                .map(|x| {
                    right
                        .iter()
                        .map(|y| similarity(&x.signature, &y.signature))
                        .collect()
                })
                .collect();
            let pairs = linear_sum_assignment_maximize(&matrix)?;
            let total: f64 = pairs.iter().map(|&(row, col)| matrix[row][col]).sum();
            vals.push(total / left.len().max(right.len()) as f64);
        }
    }
    let total: f64 = vals.iter().sum();
    Ok(0.5 * base + 0.5 * total / vals.len() as f64)
}
