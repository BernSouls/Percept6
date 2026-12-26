//! Deterministic hash-stable serialization and SHA-256 hashing.
//!
//! Replaces `core/hashing.py`. Belongs here: byte encodings, hash slices and
//! the typed value tree for heterogeneous role values. Does NOT belong here:
//! signatures, detections or schema types (they arrive as `Prehashed` bytes).

use sha2::{Digest, Sha256};

use crate::MathError;

const I64_MIN_F: f64 = -9_223_372_036_854_775_808.0;
const I64_MAX_EXCLUSIVE_F: f64 = 9_223_372_036_854_775_808.0;
const U64_MAX_EXCLUSIVE_F: f64 = 18_446_744_073_709_551_616.0;

/// Little-endian 64-bit signed integer (8 bytes).
pub fn serialize_i64(value: i64) -> Vec<u8> {
    value.to_le_bytes().to_vec()
}

/// Little-endian 64-bit unsigned integer (8 bytes).
pub fn serialize_u64(value: u64) -> Vec<u8> {
    value.to_le_bytes().to_vec()
}

/// Fixed-point float at 1e-6 resolution, rounded half away from zero.
///
/// Non-finite values and values outside the 64-bit encoding range are errors.
pub fn serialize_float(value: f64) -> Result<Vec<u8>, MathError> {
    if !value.is_finite() {
        return Err(MathError::NonFiniteFloat(value));
    }
    let scaled = value * 1_000_000.0;
    let rounded = if value >= 0.0 {
        (scaled + 0.5).floor()
    } else {
        (scaled - 0.5).ceil()
    };
    if (I64_MIN_F..I64_MAX_EXCLUSIVE_F).contains(&rounded) {
        Ok(serialize_i64(rounded as i64))
    } else if (0.0..U64_MAX_EXCLUSIVE_F).contains(&rounded) {
        Ok(serialize_u64(rounded as u64))
    } else {
        Err(MathError::FloatOutOfRange(value))
    }
}

/// Length-prefixed byte string.
pub fn serialize_bytes(bytes: &[u8]) -> Vec<u8> {
    let mut out = serialize_u64(bytes.len() as u64);
    out.extend_from_slice(bytes);
    out
}

/// Length-prefixed tuple of already-serialized elements.
pub fn serialize_tuple(elements: &[Vec<u8>]) -> Vec<u8> {
    let mut out = serialize_u64(elements.len() as u64);
    for element in elements {
        out.extend_from_slice(element);
    }
    out
}

/// Length-prefixed, order-independent set: elements sorted lexicographically.
pub fn serialize_set(mut elements: Vec<Vec<u8>>) -> Vec<u8> {
    elements.sort();
    let mut out = serialize_u64(elements.len() as u64);
    for element in &elements {
        out.extend_from_slice(element);
    }
    out
}

/// Typed value tree replacing Python's dynamic `serialize_value` dispatch.
///
/// `Prehashed` is the boundary for values from higher layers that carry their
/// own canonical bytes (for example a signature).
#[derive(Debug, Clone, PartialEq)]
pub enum HashValue {
    /// Boolean; encoded as integer 0 or 1.
    Bool(bool),
    /// Signed 64-bit integer.
    Int(i64),
    /// Unsigned 64-bit integer.
    Uint(u64),
    /// Fixed-point float at 1e-6 resolution.
    Float(f64),
    /// UTF-8 string, length-prefixed.
    Str(String),
    /// Raw bytes, length-prefixed.
    Bytes(Vec<u8>),
    /// Already-canonical serialized bytes, passed through unchanged.
    Prehashed(Vec<u8>),
    /// Ordered tuple.
    Tuple(Vec<HashValue>),
    /// Ordered list (same encoding as a tuple, as in Python).
    List(Vec<HashValue>),
    /// Order-independent set, sorted after serialization.
    Set(Vec<HashValue>),
    /// Python's `None` marker: the single byte `0x00`.
    None,
}

/// Universal deterministic serialization for a [`HashValue`].
pub fn serialize_value(value: &HashValue) -> Result<Vec<u8>, MathError> {
    match value {
        HashValue::Bool(flag) => Ok(serialize_i64(i64::from(*flag))),
        HashValue::Int(number) => Ok(serialize_i64(*number)),
        HashValue::Uint(number) => Ok(serialize_u64(*number)),
        HashValue::Float(number) => serialize_float(*number),
        HashValue::Str(text) => Ok(serialize_bytes(text.as_bytes())),
        HashValue::Bytes(bytes) => Ok(serialize_bytes(bytes)),
        HashValue::Prehashed(bytes) => Ok(bytes.clone()),
        HashValue::Tuple(items) | HashValue::List(items) => {
            Ok(serialize_tuple(&serialize_items(items)?))
        }
        HashValue::Set(items) => Ok(serialize_set(serialize_items(items)?)),
        HashValue::None => Ok(vec![0]),
    }
}

fn serialize_items(items: &[HashValue]) -> Result<Vec<Vec<u8>>, MathError> {
    items.iter().map(serialize_value).collect()
}

/// First 8 bytes of SHA-256, read as a little-endian unsigned 64-bit integer.
pub fn hash_64(data: &[u8]) -> u64 {
    let digest = Sha256::digest(data);
    let mut head = [0u8; 8];
    head.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(head)
}

/// `hash_64` masked to a non-negative signed 64-bit value (Python `__hash__`).
pub fn hash_64_signed(data: &[u8]) -> i64 {
    (hash_64(data) & 0x7FFF_FFFF_FFFF_FFFF) as i64
}

/// First 16 bytes of SHA-256 (canonical 128-bit hash).
pub fn hash_128(data: &[u8]) -> [u8; 16] {
    let digest = Sha256::digest(data);
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest[..16]);
    out
}
