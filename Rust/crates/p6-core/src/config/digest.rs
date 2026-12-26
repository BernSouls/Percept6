//! Deterministic configuration identity.
//!
//! Replaces `core/digests.py`'s `repr(values)` and Python-source hashing with
//! a canonical JSON walk over the typed `Config`. Belongs here: canonical
//! encoding and SHA-256. Does NOT belong here: knowledge of individual
//! parameters.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Canonical JSON for any serializable value: sorted object keys (serde_json's
/// default map is ordered) and `-0.0` folded onto `0.0`, so equal configs
/// always hash equally.
pub fn canonical_json<T: Serialize>(value: &T) -> String {
    let mut value = serde_json::to_value(value).expect("value must be JSON-serializable");
    normalize(&mut value);
    serde_json::to_string(&value).expect("canonical JSON value must serialize")
}

/// Lower-case SHA-256 hex digest of the canonical JSON of `value`.
pub fn digest_hex<T: Serialize>(value: &T) -> String {
    let digest = Sha256::digest(canonical_json(value).as_bytes());
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        write!(hex, "{byte:02x}").expect("writing to a String cannot fail");
    }
    hex
}

/// Fold negative zero onto positive zero at every numeric leaf.
fn normalize(value: &mut Value) {
    match value {
        Value::Number(number) => {
            if number
                .as_f64()
                .is_some_and(|f| f == 0.0 && f.is_sign_negative())
            {
                *value = Value::from(0.0);
            }
        }
        Value::Array(items) => items.iter_mut().for_each(normalize),
        Value::Object(fields) => fields.values_mut().for_each(normalize),
        _ => {}
    }
}
