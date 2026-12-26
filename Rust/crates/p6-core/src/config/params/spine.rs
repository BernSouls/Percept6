//! Lens wiring: which lenses feed the identity spine, the place layer and the
//! contour graph. Mirrors the spine block of `parameters/_text.py`.

use serde::{Deserialize, Serialize};

/// Lenses minted per place, in order (Python: `PLACE_LAYER_LENSES`).
///
/// Attribute lenses are deliberately absent: an attribute describes what a
/// place is like, so folding its detections is correct.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlaceLayerLens {
    /// Orientation field lens.
    #[serde(rename = "Orientation")]
    Orientation,
    /// Polarity-aware orientation lens.
    #[serde(rename = "OrientationPol")]
    OrientationPol,
    /// Texture lens.
    #[serde(rename = "Texture")]
    Texture,
    /// Colour lens.
    #[serde(rename = "Color")]
    Color,
    /// Contour lens.
    #[serde(rename = "Contour")]
    Contour,
    /// Boundary lens.
    #[serde(rename = "Boundary")]
    Boundary,
    /// Corner keypoint lens.
    #[serde(rename = "CornerPoint")]
    CornerPoint,
    /// Blob keypoint lens.
    #[serde(rename = "Blob")]
    Blob,
    /// Boundary-arc keypoint lens.
    #[serde(rename = "BoundaryArc")]
    BoundaryArc,
}

/// Spine and graph-wiring switches.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpineParams {
    /// Enable the higher-order lens tier.
    pub higher_lens_enabled: bool,
    /// Share one identity spine across lenses.
    pub spine_identity_unified: bool,
    /// Split junction detections by family.
    pub junction_family_split: bool,
    /// Route orientation lenses into the spine.
    pub orientation_spine_wired: bool,
    /// Extra `(lens, spine)` pairs to wire (empty by default).
    pub orientation_spine_extra: Vec<(String, String)>,
    /// Anchor orientation lenses on pixels.
    pub orientation_pixel_anchors: bool,
    /// Use sub-pixel Gabor anchor positions.
    pub fe_subpixel_gabor_anchor: bool,
    /// Run the keypoint front end.
    pub fe_keypoints: bool,
    /// Mint place-layer lenses.
    pub fe_place_layer: bool,
    /// Lenses minted per place, in order.
    pub place_layer_lenses: Vec<PlaceLayerLens>,
    /// Anchor window as a fraction of the field size.
    pub orientation_anchor_window_frac: f64,
    /// Receptive-field radius as a fraction of the anchor scale.
    pub orientation_anchor_rf_frac: f64,
    /// Ratio at which a neighbour anchor follows its receptive field.
    pub orientation_anchor_follow_rf_ratio: f64,
    /// Map contours onto the spine.
    pub contour_spine_map: bool,
    /// Bind the complete position map.
    pub binder_complete_position_map: bool,
    /// Emit graph contour-successor edges.
    pub graph_contour_successor: bool,
    /// K for contour-landmark nearest neighbours.
    pub contour_landmark_knn_k: usize,
    /// K for material-clique nearest neighbours.
    pub material_clique_knn_k: usize,
    /// Minimum material divergence before a boundary is emitted (0 = off).
    pub material_divergence_floor: f64,
    /// Worker threads for field computation.
    pub field_threads: usize,
}
