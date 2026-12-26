//! Typed configuration parameters, grouped by subsystem.
//!
//! Each sub-struct mirrors one section of `defaults.toml`; every field name is
//! the lower-case form of the original UPPER_SNAKE parameter in
//! `parameters/_text.py`, so tests map Python names 1-to-1 without a
//! hand-written table. Belongs here: settings only. Does NOT belong here:
//! formulas, geometry, or numeric defaults (those live in `defaults.toml`).
//!
//! Intentional consolidation: Python's `KP_GRADED_SIMILARITY` and
//! `KP_GRADED_VARIANT` collapse into `Config::keypoint_profile`.

mod activation;
mod colour;
mod contour;
mod features;
mod frontend;
mod keypoint;
mod lens;
mod matching;
mod orientation;
mod ownership;
mod population;
mod spine;
mod surface;

pub use activation::ActivationParams;
pub use colour::{ColourParams, GreyForm};
pub use contour::ContourParams;
pub use features::FeaturesParams;
pub use frontend::FrontEndParams;
pub use keypoint::KeypointParams;
pub use lens::LensParams;
pub use matching::{DenseNormaliser, MatchingParams, PopDistAgg};
pub use orientation::OrientationParams;
pub use ownership::{BoLogoddsWeights, DepthSourceTrust, OwnershipParams};
pub use population::{PopulationParams, SimilarityMode};
pub use spine::{PlaceLayerLens, SpineParams};
pub use surface::SurfaceParams;

use serde::{Deserialize, Serialize};

/// All live tuning parameters of Percept6: 292 of the 294 Python names (the
/// other two are folded into `Config::keypoint_profile`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// Edge activation, settling, mixing and threshold channels.
    pub activation: ActivationParams,
    /// Lens wiring: spine, place layer and graph links.
    pub spine: SpineParams,
    /// Gabor bank, retinal ON/OFF and luminance adaptation.
    pub frontend: FrontEndParams,
    /// Field pyramid, divisive normalisation and lens pooling.
    pub lens: LensParams,
    /// Orientation lens, continuity and association fields.
    pub orientation: OrientationParams,
    /// Contour tracing, peaks, curvature, end-stopping and illusory contours.
    pub contour: ContourParams,
    /// Ownership, occlusion, depth and interior-field cues.
    pub ownership: OwnershipParams,
    /// Colour opponent, retinex and grey-world settings.
    pub colour: ColourParams,
    /// Surface grouping, region shape and symmetry descriptors.
    pub surface: SurfaceParams,
    /// Matcher distances, graph caps and retrieval bounds.
    pub matching: MatchingParams,
    /// Population coding switches and tuning curves.
    pub population: PopulationParams,
    /// Keypoint population arm tuning.
    pub keypoint: KeypointParams,
    /// Feature gates, graded soft-gate and anchor bands.
    pub features: FeaturesParams,
}
