//! Typed signatures from `core/types.py`.
//!
//! Replaces the runtime `PopulationPayloadMissing` counter with an explicit
//! `Option<PopulationPayload>` field. Named features ride on the signature as
//! a typed list instead of a dynamic `_named_features` attribute; both the
//! population and the named features stay excluded from identity bytes.

use serde::{Deserialize, Serialize};

use p6_math::hash::{
    hash_128, hash_64_signed, serialize_bytes, serialize_float, serialize_i64, serialize_tuple,
    serialize_u64,
};

use crate::features::NamedFeature;
use crate::{ModelError, SigHash};

/// Signature kind: coarse canonical bins or an opaque hashed payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SignatureKind {
    Canonical,
    Opaque,
}

impl SignatureKind {
    /// Python kind string (`"CANONICAL"` or `"OPAQUE"`).
    pub const fn name(self) -> &'static str {
        match self {
            Self::Canonical => "CANONICAL",
            Self::Opaque => "OPAQUE",
        }
    }

    /// Small discriminator used first in the binary encoding.
    const fn tag(self) -> i64 {
        match self {
            Self::Canonical => 0,
            Self::Opaque => 1,
        }
    }
}

/// Graded activity vectors, one per declared population axis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PopulationPayload(pub Vec<Vec<f64>>);

impl PopulationPayload {
    /// The per-axis activity vectors.
    pub fn vectors(&self) -> &[Vec<f64>] {
        &self.0
    }

    /// Number of graded axes carried.
    pub fn axis_count(&self) -> usize {
        self.0.len()
    }
}

/// Typed signature: identity fields plus non-identity population and features.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TypedSignature {
    /// Signature kind.
    pub kind: SignatureKind,
    /// Opaque payload tag (OPAQUE only).
    #[serde(default)]
    pub type_tag: String,
    /// Opaque hash value (OPAQUE only).
    #[serde(default)]
    pub hash_value: u64,
    /// Signature class (CANONICAL only).
    #[serde(default)]
    pub class_: String,
    /// Relation name (CANONICAL only).
    #[serde(default)]
    pub relation: String,
    /// Quantized bins (CANONICAL only).
    #[serde(default)]
    pub quantized: Vec<f64>,
    /// Graded population payload; excluded from identity bytes.
    #[serde(default)]
    pub population: Option<PopulationPayload>,
    /// Named attribute features; excluded from identity bytes.
    #[serde(default)]
    pub named_features: Vec<NamedFeature>,
}

impl TypedSignature {
    /// Build a CANONICAL signature.
    pub fn canonical(
        class_: impl Into<String>,
        relation: impl Into<String>,
        quantized: Vec<f64>,
    ) -> Self {
        Self {
            kind: SignatureKind::Canonical,
            type_tag: String::new(),
            hash_value: 0,
            class_: class_.into(),
            relation: relation.into(),
            quantized,
            population: None,
            named_features: Vec::new(),
        }
    }

    /// Build an OPAQUE signature.
    pub fn opaque(type_tag: impl Into<String>, hash_value: u64) -> Self {
        Self {
            kind: SignatureKind::Opaque,
            type_tag: type_tag.into(),
            hash_value,
            class_: String::new(),
            relation: String::new(),
            quantized: Vec::new(),
            population: None,
            named_features: Vec::new(),
        }
    }

    /// Canonical identity bytes, ignoring population and named features.
    pub fn serialize(&self) -> Result<Vec<u8>, ModelError> {
        let body = match self.kind {
            SignatureKind::Canonical => {
                let quantized = self
                    .quantized
                    .iter()
                    .map(|&value| serialize_float(value))
                    .collect::<Result<Vec<_>, _>>()?;
                vec![
                    serialize_i64(self.kind.tag()),
                    serialize_bytes(self.class_.as_bytes()),
                    serialize_bytes(self.relation.as_bytes()),
                    serialize_tuple(&quantized),
                ]
            }
            SignatureKind::Opaque => vec![
                serialize_i64(self.kind.tag()),
                serialize_bytes(self.type_tag.as_bytes()),
                serialize_u64(self.hash_value),
            ],
        };
        Ok(serialize_tuple(&body))
    }

    /// Signed 64-bit hash of the canonical bytes (Python `hash(sig)`).
    pub fn hash_signed(&self) -> Result<i64, ModelError> {
        Ok(hash_64_signed(&self.serialize()?))
    }

    /// Structural compatibility: both CANONICAL with equal class, relation and arity.
    pub fn compatible(&self, other: &TypedSignature) -> bool {
        self.kind == SignatureKind::Canonical
            && other.kind == SignatureKind::Canonical
            && self.class_ == other.class_
            && self.relation == other.relation
            && self.quantized.len() == other.quantized.len()
    }

    /// Node-identity hash from `core/hashing.py::_node_signature_hash`.
    ///
    /// OPAQUE signatures encode `hash_value` as 8 bytes; CANONICAL signatures
    /// use the 16-byte SHA-256 prefix of the canonical bytes.
    pub fn node_hash(&self) -> Result<Vec<u8>, ModelError> {
        match self.kind {
            SignatureKind::Opaque => Ok(serialize_u64(self.hash_value)),
            SignatureKind::Canonical => Ok(hash_128(&self.serialize()?).to_vec()),
        }
    }

    /// 128-bit digest of the canonical bytes.
    pub fn digest_128(&self) -> Result<SigHash, ModelError> {
        Ok(SigHash::from_bytes(hash_128(&self.serialize()?)))
    }
}
