//! Keypoint constitution.
//!
//! Replaces `core/keypoint_classes.py`. In Python the constitution is patched
//! into live registry tables by `register()` / `unregister()`; here it is an
//! immutable enum chosen once in `Config`, and pure methods return static
//! specs. Belongs here: keypoint profiles and their population tuning.
//! Does NOT belong here: mutating any table or reading any global flag.

use serde::{Deserialize, Serialize};

/// Display names of the keypoint lenses plus the fallback name for an unknown
/// kind (Python: `keypoint_classes.KEYPOINT_CLASSES`).
pub const KEYPOINT_CLASSES: [&str; 4] = ["CornerPoint", "Blob", "BoundaryArc", "Keypoint"];

/// Slots in a keypoint signature: theta, coherence, scale, kind, dim.
pub const KEYPOINT_SLOTS: usize = 5;

/// Immutable keypoint constitution (Python: `keypoint_classes.VARIANTS`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeypointProfile {
    /// No graded keypoint constitution (Python: `KP_GRADED_SIMILARITY` off).
    #[default]
    Disabled,
    /// sigma_theta = 1 bin = 15 deg; a 15 deg rotation is 1 sigma.
    Narrow,
    /// sigma_theta = 4 bins = 60 deg; edge wobble is nearly free.
    Wide,
}

impl KeypointProfile {
    /// All profiles, in a stable order.
    pub const ALL: [Self; 3] = [Self::Disabled, Self::Narrow, Self::Wide];

    /// Profile from the Python variant name (`"narrow"` / `"wide"`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "narrow" => Some(Self::Narrow),
            "wide" => Some(Self::Wide),
            _ => None,
        }
    }

    /// Stable name used in config files and digests.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::Narrow => "narrow",
            Self::Wide => "wide",
        }
    }

    /// True when the graded keypoint arm is active (Python: `KP_GRADED_SIMILARITY`).
    pub const fn is_active(self) -> bool {
        !matches!(self, Self::Disabled)
    }

    /// The immutable slot spec for this profile; `Disabled` has none.
    ///
    /// Ranges are axis spans in the slot's own unit, weights are slot weights,
    /// and the cycle marks slot 0 as circular with a 12-bin period (15 deg/bin).
    pub const fn spec(self) -> Option<KeypointSpec> {
        match self {
            Self::Disabled => None,
            Self::Narrow => Some(KeypointSpec {
                ranges: [3.0, 4.0, 3.0, 1.0, 1.0],
                weights: [4.0, 1.0, 2.0, 1.0, 1.0],
                circular_cycle: Some((0, 12)),
                note: "sigma_theta = 1 bin = 15 deg; a 15 deg rotation is 1 sigma",
            }),
            Self::Wide => Some(KeypointSpec {
                ranges: [12.0, 4.0, 3.0, 1.0, 1.0],
                weights: [4.0, 1.0, 2.0, 1.0, 1.0],
                circular_cycle: Some((0, 12)),
                note: "sigma_theta = 4 bins = 60 deg; edge wobble is nearly free",
            }),
        }
    }
}

/// Typed slot payload of one keypoint profile (no string-keyed tuple lookups).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeypointSpec {
    /// Axis span per slot in the slot's own unit (theta: bins, coherence: bins,
    /// scale: px sigma, kind/dim: categorical).
    pub ranges: [f64; KEYPOINT_SLOTS],
    /// Weight per slot in the graded kernel.
    pub weights: [f64; KEYPOINT_SLOTS],
    /// `(slot, cycle_length)` of the single circular slot, if any.
    pub circular_cycle: Option<(usize, u32)>,
    /// One-line meaning of the tuning.
    pub note: &'static str,
}

/// Population tuning variant for keypoint classes
/// (Python: `keypoint_classes.POPULATION_SPECS`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum KeypointPopulationVariant {
    /// theta sigma 1 bin, theta weight 8, scale weight 1.
    Theta1Heavy,
    /// theta sigma 1 bin, theta weight 4, scale weight 2.
    Theta1Balanced,
    /// theta sigma 2 bins, theta weight 8, scale weight 1.
    Theta2Heavy,
    /// theta sigma 2 bins, theta weight 4, scale weight 2 (FIT winner).
    #[default]
    Theta2Balanced,
}

impl KeypointPopulationVariant {
    /// All variants, in a stable order.
    pub const ALL: [Self; 4] = [
        Self::Theta1Heavy,
        Self::Theta1Balanced,
        Self::Theta2Heavy,
        Self::Theta2Balanced,
    ];

    /// Variant from the Python name (`"theta2-balanced"` ...).
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "theta1-heavy" => Some(Self::Theta1Heavy),
            "theta1-balanced" => Some(Self::Theta1Balanced),
            "theta2-heavy" => Some(Self::Theta2Heavy),
            "theta2-balanced" => Some(Self::Theta2Balanced),
            _ => None,
        }
    }

    /// Stable name used in config files and digests.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Theta1Heavy => "theta1-heavy",
            Self::Theta1Balanced => "theta1-balanced",
            Self::Theta2Heavy => "theta2-heavy",
            Self::Theta2Balanced => "theta2-balanced",
        }
    }

    /// The three tuning curves: theta (circular, 12 bins), coherence (4), scale (4).
    pub const fn spec(self) -> [PopulationAxisSpec; 3] {
        let (theta_sigma, theta_weight, scale_weight) = match self {
            Self::Theta1Heavy => (1.0, 8.0, 1.0),
            Self::Theta1Balanced => (1.0, 4.0, 2.0),
            Self::Theta2Heavy => (2.0, 8.0, 1.0),
            Self::Theta2Balanced => (2.0, 4.0, 2.0),
        };
        [
            PopulationAxisSpec {
                name: "theta",
                n_bins: 12,
                circular: true,
                sigma_bins: theta_sigma,
                weight: theta_weight,
            },
            PopulationAxisSpec {
                name: "coherence",
                n_bins: 4,
                circular: false,
                sigma_bins: 1.0,
                weight: 1.0,
            },
            PopulationAxisSpec {
                name: "scale",
                n_bins: 4,
                circular: false,
                sigma_bins: 1.0,
                weight: scale_weight,
            },
        ]
    }
}

/// One population tuning curve (name, bin count, circularity, sigma in bins, weight).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PopulationAxisSpec {
    /// Axis name: `theta`, `coherence` or `scale`.
    pub name: &'static str,
    /// Number of bins on this axis.
    pub n_bins: u32,
    /// True for a circular axis (theta over [0, pi)).
    pub circular: bool,
    /// Tuning width in bins.
    pub sigma_bins: f64,
    /// Similarity weight of the axis.
    pub weight: f64,
}
