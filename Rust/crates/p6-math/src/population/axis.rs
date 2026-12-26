//! Axis declarations: tuning-curve axes and physical-distance axes.
//!
//! Belongs here: axis types and their unit/topology helpers. Does NOT belong
//! here: bump profiles, similarity, distance formulas or U30 tables.

use serde::{Deserialize, Serialize};

use crate::MathError;

/// Default tuning width in bins.
pub const DEFAULT_SIGMA_BINS: f64 = 1.0;

/// One tuning-curve axis of a population code (Python: `population.PopAxis`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PopAxis {
    /// Stable axis name.
    pub name: String,
    /// Number of tuning curves.
    pub n_bins: u32,
    /// True if the axis wraps (last bin adjacent to first).
    pub circular: bool,
    /// Tuning width in bins.
    pub sigma_bins: f64,
    /// Contribution to the combined similarity (>= 0).
    pub weight: f64,
}

impl PopAxis {
    /// Validated constructor: `n_bins > 0`, `sigma_bins > 0`, `weight >= 0`.
    pub fn new(
        name: impl Into<String>,
        n_bins: u32,
        circular: bool,
        sigma_bins: f64,
        weight: f64,
    ) -> Result<Self, MathError> {
        let name = name.into();
        if n_bins == 0 {
            return Err(MathError::InvalidAxis {
                axis: name,
                field: "n_bins",
                requirement: "> 0",
            });
        }
        if sigma_bins.is_nan() || sigma_bins <= 0.0 {
            return Err(MathError::InvalidAxis {
                axis: name,
                field: "sigma_bins",
                requirement: "> 0",
            });
        }
        if weight.is_nan() || weight < 0.0 {
            return Err(MathError::InvalidAxis {
                axis: name,
                field: "weight",
                requirement: ">= 0",
            });
        }
        Ok(Self {
            name,
            n_bins,
            circular,
            sigma_bins,
            weight,
        })
    }

    /// Axis with the default tuning width (one bin) and neutral weight (1.0).
    pub fn with_defaults(
        name: impl Into<String>,
        n_bins: u32,
        circular: bool,
    ) -> Result<Self, MathError> {
        Self::new(name, n_bins, circular, DEFAULT_SIGMA_BINS, 1.0)
    }
}

/// How an axis's bins were quantized (Python: the `quantiser` string).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Quantiser {
    /// Graded quantity quantized by floor.
    Floor,
    /// Graded quantity quantized by nearest level (wrapping on circular axes).
    Round,
    /// Odd level count whose zero sits on the middle level.
    SignedCentered,
    /// Signed log-compressed level (CONTOUR curvature sequence).
    SignedLog,
    /// The emitter's log quantizer over [0, 1].
    LogFloor,
    /// Categorical lookup key: topology, not a graded distance.
    LookupKey,
}

/// One graded axis plus the physical span its distance needs
/// (Python: `population_distance.AxisUnit`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AxisUnit {
    /// Stable axis name.
    pub name: String,
    /// Number of bins.
    pub n_bins: u32,
    /// Physical lower bound of the span.
    pub lo: f64,
    /// Physical upper bound of the span.
    pub hi: f64,
    /// True if the axis wraps.
    pub circular: bool,
    /// Weight in a masked aggregate.
    pub weight: f64,
    /// Quantizer kind.
    pub quantiser: Quantiser,
}

impl AxisUnit {
    /// A graded axis with quantiser `Floor` and weight 1.0.
    pub fn new(name: impl Into<String>, n_bins: u32, lo: f64, hi: f64, circular: bool) -> Self {
        Self {
            name: name.into(),
            n_bins,
            lo,
            hi,
            circular,
            weight: 1.0,
            quantiser: Quantiser::Floor,
        }
    }

    /// Set the axis weight.
    pub fn with_weight(mut self, weight: f64) -> Self {
        self.weight = weight;
        self
    }

    /// Mark the axis as a categorical lookup key.
    pub fn lookup_key(mut self) -> Self {
        self.quantiser = Quantiser::LookupKey;
        self
    }

    /// Physical span `hi - lo`.
    pub fn span(&self) -> f64 {
        self.hi - self.lo
    }

    /// True when this axis is a categorical lookup key.
    pub fn is_key(&self) -> bool {
        self.quantiser == Quantiser::LookupKey
    }

    /// One bin of slack on the normalised distance scale.
    pub fn default_sigma(&self) -> f64 {
        if self.circular {
            2.0 / f64::from(self.n_bins.max(2))
        } else {
            1.0 / f64::from(self.n_bins.saturating_sub(1).max(1))
        }
    }

    /// Largest mover's distance the axis can express (its normaliser).
    pub fn max_w1(&self) -> f64 {
        if self.circular {
            self.span() / 2.0
        } else {
            let n = self.n_bins.max(2);
            self.span() * f64::from(n - 1) / f64::from(n)
        }
    }
}
