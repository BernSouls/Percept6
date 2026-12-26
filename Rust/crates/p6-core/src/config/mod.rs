//! Layer 1: configuration.
//!
//! Owns every tunable number, the immutable keypoint constitution and the
//! configuration digest. Belongs here: typed settings, profiles, hashing of
//! settings. Does NOT belong here: geometry, image data, or any rule that
//! compares two signatures.

mod digest;
mod params;
mod profiles;

pub use digest::{canonical_json, digest_hex};
pub use params::*;
pub use profiles::*;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// The complete immutable configuration of a Percept6 run.
///
/// Two runs with the same `Config` (same digest) behave identically: every
/// downstream function takes `&Config`; nothing is registered or patched later.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Keypoint constitution. Replaces the runtime registry mutation of
    /// `core/keypoint_classes.py`.
    pub keypoint_profile: KeypointProfile,
    /// All numeric and boolean tuning knobs, grouped by subsystem.
    pub params: Params,
}

/// Errors from loading a configuration.
#[derive(Debug, Error)]
pub enum ConfigError {
    /// The TOML text is malformed or does not match the typed schema.
    #[error("invalid configuration: {0}")]
    Toml(#[from] toml::de::Error),
}

impl Config {
    /// Parse the built-in `defaults.toml`: the exact live values of
    /// `parameters/_text.py`.
    ///
    /// Panics only if the embedded file is broken; the tests guard that.
    pub fn load_default() -> Self {
        Self::from_toml_str(include_str!("defaults.toml"))
            .expect("embedded config/defaults.toml must match the typed schema")
    }

    /// Parse a configuration from TOML text. Unknown keys are errors.
    pub fn from_toml_str(text: &str) -> Result<Self, ConfigError> {
        Ok(toml::from_str(text)?)
    }

    /// Canonical JSON (stable key order, `-0.0` folded onto `0.0`).
    pub fn canonical_json(&self) -> String {
        canonical_json(self)
    }

    /// Deterministic SHA-256 hex digest of the whole configuration.
    pub fn digest(&self) -> String {
        digest_hex(self)
    }
}
