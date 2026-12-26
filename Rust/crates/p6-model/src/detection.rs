//! Detections from `core/types.py`.
//!
//! `alpha` and `rho` use the typed [`DetectionValue`] tree instead of Python
//! `Any`. Values that `core/types.py::_serialize_any` rejects (for example
//! `None`) cannot be represented.

use p6_math::hash::{
    hash_64_signed, serialize_bytes, serialize_float, serialize_i64, serialize_set,
    serialize_tuple, serialize_u64,
};
use serde::{Deserialize, Serialize};

use crate::signature::TypedSignature;
use crate::ModelError;

/// Heterogeneous role value carried by a detection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DetectionValue {
    /// Boolean.
    Bool(bool),
    /// Signed 64-bit integer.
    Int(i64),
    /// Float at fixed-point precision.
    Float(f64),
    /// UTF-8 string.
    Str(String),
    /// Raw bytes.
    Bytes(Vec<u8>),
    /// Embedded typed signature; serialized with its canonical bytes.
    Signature(Box<TypedSignature>),
    /// Ordered tuple.
    Tuple(Vec<DetectionValue>),
    /// Order-independent set.
    Set(Vec<DetectionValue>),
    /// List; serialized as an order-independent set, like Python's `_serialize_any`.
    List(Vec<DetectionValue>),
}

fn serialize_any(value: &DetectionValue) -> Result<Vec<u8>, ModelError> {
    match value {
        DetectionValue::Bool(flag) => Ok(serialize_i64(i64::from(*flag))),
        DetectionValue::Int(number) => Ok(serialize_i64(*number)),
        DetectionValue::Float(number) => Ok(serialize_float(*number)?),
        DetectionValue::Str(text) => Ok(serialize_bytes(text.as_bytes())),
        DetectionValue::Bytes(data) => Ok(serialize_bytes(data)),
        DetectionValue::Signature(signature) => Ok(TypedSignature::serialize(signature)?),
        DetectionValue::Tuple(items) => Ok(serialize_tuple(&serialize_items(items)?)),
        DetectionValue::List(items) | DetectionValue::Set(items) => {
            Ok(serialize_set(serialize_items(items)?))
        }
    }
}

fn serialize_items(items: &[DetectionValue]) -> Result<Vec<Vec<u8>>, ModelError> {
    items.iter().map(serialize_any).collect()
}

/// Frozen value object emitted by lenses and binders.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Detection {
    /// Lens name (`k`).
    pub k: String,
    /// Source layer index.
    pub source_layer: i64,
    /// Scale index.
    pub scale: i64,
    /// Signature.
    pub sigma: TypedSignature,
    /// Anchor or payload value.
    pub alpha: DetectionValue,
    /// Strength.
    pub z: f64,
    /// Time step.
    pub t: i64,
    /// Role payload entries (a tuple of values in Python).
    #[serde(default)]
    pub rho: Vec<DetectionValue>,
    /// Substrate hash.
    #[serde(default)]
    pub substrate_hash: u64,
}

impl Detection {
    /// Build a detection with an empty `rho` and zero `substrate_hash`.
    pub fn new(
        k: impl Into<String>,
        source_layer: i64,
        scale: i64,
        sigma: TypedSignature,
        alpha: DetectionValue,
        z: f64,
        t: i64,
    ) -> Self {
        Self {
            k: k.into(),
            source_layer,
            scale,
            sigma,
            alpha,
            z,
            t,
            rho: Vec::new(),
            substrate_hash: 0,
        }
    }

    /// Set the substrate hash.
    pub fn with_substrate_hash(mut self, substrate_hash: u64) -> Self {
        self.substrate_hash = substrate_hash;
        self
    }

    /// Canonical detection bytes from `core/types.py::serialize_detection`.
    pub fn serialize(&self) -> Result<Vec<u8>, ModelError> {
        serialize_detection(self)
    }

    /// Signed 64-bit hash of the canonical bytes (Python `hash(det)`).
    pub fn hash_signed(&self) -> Result<i64, ModelError> {
        Ok(hash_64_signed(&self.serialize()?))
    }
}

/// Canonical detection serialization from `core/types.py`.
pub fn serialize_detection(det: &Detection) -> Result<Vec<u8>, ModelError> {
    let parts = vec![
        serialize_bytes(det.k.as_bytes()),
        serialize_i64(det.source_layer),
        serialize_i64(det.scale),
        serialize_bytes(&TypedSignature::serialize(&det.sigma)?),
        serialize_any(&det.alpha)?,
        serialize_float(det.z)?,
        serialize_i64(det.t),
        serialize_tuple(&serialize_items(&det.rho)?),
        serialize_u64(det.substrate_hash),
    ];
    Ok(serialize_tuple(&parts))
}
