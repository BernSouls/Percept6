//! Layer 3: typed model.
//!
//! Edge vocabulary, signatures, detections, named features, place keys and
//! subgraphs from `core/types.py`, `core/graded_features.py`,
//! `core/place_key.py`, `core/graph_types.py` and `core/junction_families.py`.
//! Depends only on `p6-math`; config values are always passed explicitly and
//! no global state exists.

pub mod detection;
pub mod edge_type;
pub mod features;
pub mod place_key;
pub mod signature;
pub mod subgraph;

pub use detection::{serialize_detection, Detection, DetectionValue};
pub use edge_type::{
    EdgeCategory, EdgeType, JunctionFamily, JUNCTION_FAMILY_EXTENSIONS, JUNCTION_FAMILY_KINDS,
};
pub use features::{
    feature_similarity, serialize_feature_payload, with_features, FeatureValue, NamedFeature,
};
pub use place_key::{
    is_place_lens, node_key, place_lenses, salted_sig_hash, sig_hash_of, PlaceAnchor,
    PlaceKeyConfig, DEFAULT_PLACE_LENSES,
};
pub use signature::{PopulationPayload, SignatureKind, TypedSignature};
pub use subgraph::{
    anchor_positions_for, canonical_edge_key, AnchorSource, EdgeKey, LookupSource, Subgraph,
};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors for invalid model values.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum ModelError {
    /// A math-layer encoding or assignment error.
    #[error(transparent)]
    Math(#[from] p6_math::MathError),
    /// A detection alpha value that has no place-anchor encoding.
    #[error("detection alpha value cannot be used as a place anchor")]
    UnsupportedAnchor,
    /// A feature payload float must be finite.
    #[error("cannot serialize non-finite feature float: {0}")]
    NonFiniteFeatureFloat(f64),
}

/// Graph node identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NodeId(pub u64);

/// Place identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PlaceId(pub u64);

/// Edge identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EdgeId(pub u64);

/// Canonical 128-bit signature hash (first 16 bytes of SHA-256).
///
/// Stored big-endian so [`SigHash::to_hex`] matches Python's `.hex()`.
/// Serialized as a 32-character hex string because JSON numbers cannot hold
/// every `u128` value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SigHash(pub u128);

impl Serialize for SigHash {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_hex())
    }
}

impl<'de> Deserialize<'de> for SigHash {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        let bytes = text.as_bytes();
        if bytes.len() != 32 {
            return Err(serde::de::Error::custom(
                "SigHash hex string must have 32 characters",
            ));
        }
        let mut digest = [0_u8; 16];
        for (index, slot) in digest.iter_mut().enumerate() {
            *slot = u8::from_str_radix(&text[index * 2..index * 2 + 2], 16)
                .map_err(serde::de::Error::custom)?;
        }
        Ok(Self::from_bytes(digest))
    }
}

impl SigHash {
    /// Build from the 16 digest bytes.
    pub fn from_bytes(bytes: [u8; 16]) -> Self {
        Self(u128::from_be_bytes(bytes))
    }

    /// Return the 16 digest bytes.
    pub fn to_bytes(self) -> [u8; 16] {
        self.0.to_be_bytes()
    }

    /// Lowercase 32-character hex string, equal to Python's `digest.hex()`.
    pub fn to_hex(self) -> String {
        format!("{:032x}", self.0)
    }
}
