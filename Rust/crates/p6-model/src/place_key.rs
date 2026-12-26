//! Place keys from `core/place_key.py`.
//!
//! One node per physical place: the signature hash is salted with the
//! detection's own anchor. Config values (the place-layer flag and lens list)
//! are passed explicitly through [`PlaceKeyConfig`]; no globals are read.

use p6_math::hash::hash_128;
use serde::{Deserialize, Serialize};

use crate::detection::{Detection, DetectionValue};
use crate::ModelError;

/// Lenses minted per place when no configured list is given.
pub const DEFAULT_PLACE_LENSES: [&str; 8] = [
    "Orientation",
    "Texture",
    "Color",
    "Contour",
    "Boundary",
    "CornerPoint",
    "Blob",
    "BoundaryArc",
];

/// The place lenses: the configured list if non-empty, else the default.
pub fn place_lenses(configured: &[String]) -> Vec<&str> {
    if configured.is_empty() {
        DEFAULT_PLACE_LENSES.to_vec()
    } else {
        configured.iter().map(String::as_str).collect()
    }
}

/// True when `lens` is one of the place lenses.
pub fn is_place_lens(lens: &str, configured: &[String]) -> bool {
    place_lenses(configured).contains(&lens)
}

/// Explicit place-key configuration (`FE_PLACE_LAYER`, `PLACE_LAYER_LENSES`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct PlaceKeyConfig {
    /// `FE_PLACE_LAYER`: salting is active.
    #[serde(default)]
    pub place_layer_on: bool,
    /// `PLACE_LAYER_LENSES`; empty means use [`DEFAULT_PLACE_LENSES`].
    #[serde(default)]
    pub place_lenses: Vec<String>,
}

impl PlaceKeyConfig {
    /// Build a config from explicit values.
    pub fn new(place_layer_on: bool, place_lenses: Vec<String>) -> Self {
        Self {
            place_layer_on,
            place_lenses,
        }
    }

    /// The dark flag, `FE_PLACE_LAYER`.
    pub fn place_layer_on(&self) -> bool {
        self.place_layer_on
    }

    /// Effective place lens list.
    pub fn place_lenses(&self) -> Vec<&str> {
        place_lenses(&self.place_lenses)
    }

    /// True when `lens` is a place lens.
    pub fn is_place_lens(&self, lens: &str) -> bool {
        is_place_lens(lens, &self.place_lenses)
    }
}

/// Typed anchor replacing Python's `Any` in `_anchor_bytes`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PlaceAnchor {
    /// Python tuple: `T(a|b|...)`.
    Tuple(Vec<PlaceAnchor>),
    /// Python list: `L(a|b|...)`.
    List(Vec<PlaceAnchor>),
    /// Python bool: `b1` / `b0`.
    Bool(bool),
    /// Python integer: `i%d`.
    Int(i64),
    /// Python float: `f%.6f`.
    Float(f64),
    /// String or fallback: `s<text>`.
    Str(String),
}

impl PlaceAnchor {
    /// Canonical bytes from `core/place_key.py::_anchor_bytes`.
    pub fn anchor_bytes(&self) -> Vec<u8> {
        match self {
            Self::Tuple(items) => container_bytes(b'T', items),
            Self::List(items) => container_bytes(b'L', items),
            Self::Bool(flag) => vec![b'b', if *flag { b'1' } else { b'0' }],
            Self::Int(value) => format!("i{value}").into_bytes(),
            Self::Float(value) => format!("f{}", format_python_float(*value)).into_bytes(),
            Self::Str(text) => {
                let mut out = vec![b's'];
                out.extend_from_slice(text.as_bytes());
                out
            }
        }
    }
}

fn container_bytes(tag: u8, items: &[PlaceAnchor]) -> Vec<u8> {
    let mut out = vec![tag, b'('];
    for (index, item) in items.iter().enumerate() {
        if index > 0 {
            out.push(b'|');
        }
        out.extend_from_slice(&item.anchor_bytes());
    }
    out.push(b')');
    out
}

fn format_python_float(value: f64) -> String {
    if value.is_nan() {
        "nan".to_string()
    } else if value.is_infinite() {
        if value > 0.0 {
            "inf".to_string()
        } else {
            "-inf".to_string()
        }
    } else {
        format!("{value:.6}")
    }
}

impl TryFrom<&DetectionValue> for PlaceAnchor {
    type Error = ModelError;

    fn try_from(value: &DetectionValue) -> Result<Self, Self::Error> {
        match value {
            DetectionValue::Bool(flag) => Ok(Self::Bool(*flag)),
            DetectionValue::Int(number) => Ok(Self::Int(*number)),
            DetectionValue::Float(number) => Ok(Self::Float(*number)),
            DetectionValue::Str(text) => Ok(Self::Str(text.clone())),
            DetectionValue::Tuple(items) => items
                .iter()
                .map(Self::try_from)
                .collect::<Result<Vec<_>, _>>()
                .map(Self::Tuple),
            DetectionValue::List(items) => items
                .iter()
                .map(Self::try_from)
                .collect::<Result<Vec<_>, _>>()
                .map(Self::List),
            DetectionValue::Bytes(_) | DetectionValue::Signature(_) | DetectionValue::Set(_) => {
                Err(ModelError::UnsupportedAnchor)
            }
        }
    }
}

/// Salted node-identity hash; returns `sig_hash` unchanged when salting is off.
pub fn salted_sig_hash(
    lens: &str,
    sig_hash: &[u8],
    anchor: &PlaceAnchor,
    config: &PlaceKeyConfig,
) -> Vec<u8> {
    if !config.place_layer_on() || !config.is_place_lens(lens) {
        return sig_hash.to_vec();
    }
    let mut data = Vec::new();
    data.extend_from_slice(b"place|");
    data.extend_from_slice(sig_hash);
    data.push(b'|');
    data.extend_from_slice(&anchor.anchor_bytes());
    hash_128(&data).to_vec()
}

/// Node key `(lens, salted_sig_hash)` for a mint site.
pub fn node_key(
    lens: &str,
    sig_hash: &[u8],
    anchor: &PlaceAnchor,
    config: &PlaceKeyConfig,
) -> (String, Vec<u8>) {
    (
        lens.to_string(),
        salted_sig_hash(lens, sig_hash, anchor, config),
    )
}

/// Salted signature hash for a detection (the call sites' shared entry point).
pub fn sig_hash_of(det: &Detection, config: &PlaceKeyConfig) -> Result<Vec<u8>, ModelError> {
    let anchor = PlaceAnchor::try_from(&det.alpha)?;
    let sig_hash = det.sigma.node_hash()?;
    Ok(salted_sig_hash(&det.k, &sig_hash, &anchor, config))
}
