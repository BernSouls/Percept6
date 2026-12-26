//! Edge vocabulary from `core/types.py` and junction families from
//! `core/junction_families.py` and `lenses/derived_common.py`.

use serde::{Deserialize, Serialize};

/// The 48 physical edge types. Discriminants equal the Python enum values.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum EdgeType {
    CoActivation = 0,
    Transition = 1,
    CoMotion = 2,
    Contrast = 3,
    Periodicity = 4,
    Persistence = 5,
    Topology = 6,
    Degree = 7,
    Contact = 8,
    Sequence = 9,
    Synchrony = 13,
    OrientationContinuity = 14,
    SurfaceGrouping = 15,
    Curvature = 16,
    Occlusion = 17,
    CoLocated = 18,
    OrientationBend = 19,
    OrientationJunction = 20,
    ContourContinuity = 21,
    JunctionContour = 22,
    CurveContainment = 23,
    PartContainment = 24,
    RegionContent = 25,
    ContourOrientation = 27,
    JunctionOrientation = 28,
    Parallel = 31,
    Symmetry = 34,
    BorderOwnershipEdge = 37,
    CurvatureSignContinuity = 38,
    AmodalLink = 39,
    Cocircular = 40,
    SharedBoundary = 41,
    Concentricity = 42,
    TextureBoundaryEdge = 43,
    SurfaceFold = 44,
    Radiality = 45,
    Spirality = 46,
    ColorOpponentBorder = 47,
    MotionOpposition = 48,
    CrossScaleIdentity = 49,
    BinocularDisparity = 50,
    LineTermination = 51,
    BoundaryAttachment = 52,
    BoundarySuccessor = 53,
    IllusoryInducer = 54,
    SourceFramePlacement = 55,
    DenseInPlace = 56,
    DenseProximity = 57,
}

impl EdgeType {
    /// Every edge type in declaration order.
    pub const ALL: [EdgeType; 48] = [
        Self::CoActivation,
        Self::Transition,
        Self::CoMotion,
        Self::Contrast,
        Self::Periodicity,
        Self::Persistence,
        Self::Topology,
        Self::Degree,
        Self::Contact,
        Self::Sequence,
        Self::Synchrony,
        Self::OrientationContinuity,
        Self::SurfaceGrouping,
        Self::Curvature,
        Self::Occlusion,
        Self::CoLocated,
        Self::OrientationBend,
        Self::OrientationJunction,
        Self::ContourContinuity,
        Self::JunctionContour,
        Self::CurveContainment,
        Self::PartContainment,
        Self::RegionContent,
        Self::ContourOrientation,
        Self::JunctionOrientation,
        Self::Parallel,
        Self::Symmetry,
        Self::BorderOwnershipEdge,
        Self::CurvatureSignContinuity,
        Self::AmodalLink,
        Self::Cocircular,
        Self::SharedBoundary,
        Self::Concentricity,
        Self::TextureBoundaryEdge,
        Self::SurfaceFold,
        Self::Radiality,
        Self::Spirality,
        Self::ColorOpponentBorder,
        Self::MotionOpposition,
        Self::CrossScaleIdentity,
        Self::BinocularDisparity,
        Self::LineTermination,
        Self::BoundaryAttachment,
        Self::BoundarySuccessor,
        Self::IllusoryInducer,
        Self::SourceFramePlacement,
        Self::DenseInPlace,
        Self::DenseProximity,
    ];

    /// Python enum name, used in serialization and edge keys.
    pub const fn name(self) -> &'static str {
        match self {
            Self::CoActivation => "CO_ACTIVATION",
            Self::Transition => "TRANSITION",
            Self::CoMotion => "CO_MOTION",
            Self::Contrast => "CONTRAST",
            Self::Periodicity => "PERIODICITY",
            Self::Persistence => "PERSISTENCE",
            Self::Topology => "TOPOLOGY",
            Self::Degree => "DEGREE",
            Self::Contact => "CONTACT",
            Self::Sequence => "SEQUENCE",
            Self::Synchrony => "SYNCHRONY",
            Self::OrientationContinuity => "ORIENTATION_CONTINUITY",
            Self::SurfaceGrouping => "SURFACE_GROUPING",
            Self::Curvature => "CURVATURE",
            Self::Occlusion => "OCCLUSION",
            Self::CoLocated => "CO_LOCATED",
            Self::OrientationBend => "ORIENTATION_BEND",
            Self::OrientationJunction => "ORIENTATION_JUNCTION",
            Self::ContourContinuity => "CONTOUR_CONTINUITY",
            Self::JunctionContour => "JUNCTION_CONTOUR",
            Self::CurveContainment => "CURVE_CONTAINMENT",
            Self::PartContainment => "PART_CONTAINMENT",
            Self::RegionContent => "REGION_CONTENT",
            Self::ContourOrientation => "CONTOUR_ORIENTATION",
            Self::JunctionOrientation => "JUNCTION_ORIENTATION",
            Self::Parallel => "PARALLEL",
            Self::Symmetry => "SYMMETRY",
            Self::BorderOwnershipEdge => "BORDER_OWNERSHIP_EDGE",
            Self::CurvatureSignContinuity => "CURVATURE_SIGN_CONTINUITY",
            Self::AmodalLink => "AMODAL_LINK",
            Self::Cocircular => "COCIRCULAR",
            Self::SharedBoundary => "SHARED_BOUNDARY",
            Self::Concentricity => "CONCENTRICITY",
            Self::TextureBoundaryEdge => "TEXTURE_BOUNDARY_EDGE",
            Self::SurfaceFold => "SURFACE_FOLD",
            Self::Radiality => "RADIALITY",
            Self::Spirality => "SPIRALITY",
            Self::ColorOpponentBorder => "COLOR_OPPONENT_BORDER",
            Self::MotionOpposition => "MOTION_OPPOSITION",
            Self::CrossScaleIdentity => "CROSS_SCALE_IDENTITY",
            Self::BinocularDisparity => "BINOCULAR_DISPARITY",
            Self::LineTermination => "LINE_TERMINATION",
            Self::BoundaryAttachment => "BOUNDARY_ATTACHMENT",
            Self::BoundarySuccessor => "BOUNDARY_SUCCESSOR",
            Self::IllusoryInducer => "ILLUSORY_INDUCER",
            Self::SourceFramePlacement => "SOURCE_FRAME_PLACEMENT",
            Self::DenseInPlace => "DENSE_IN_PLACE",
            Self::DenseProximity => "DENSE_PROXIMITY",
        }
    }

    /// Integer enum value.
    pub const fn value(self) -> u16 {
        self as u16
    }

    /// Look up an edge type by its integer value.
    pub fn from_value(value: u16) -> Option<Self> {
        Self::ALL.into_iter().find(|edge| edge.value() == value)
    }

    /// Look up an edge type by its Python enum name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|edge| edge.name() == name)
    }

    /// Directedness of the edge type.
    pub const fn is_undirected(self) -> bool {
        match self {
            Self::CoActivation
            | Self::CoMotion
            | Self::Periodicity
            | Self::Degree
            | Self::Contact
            | Self::Synchrony
            | Self::OrientationContinuity
            | Self::SurfaceGrouping
            | Self::Curvature
            | Self::CoLocated
            | Self::OrientationBend
            | Self::OrientationJunction
            | Self::ContourContinuity
            | Self::RegionContent
            | Self::Cocircular
            | Self::Parallel
            | Self::Symmetry
            | Self::CurvatureSignContinuity
            | Self::AmodalLink
            | Self::SharedBoundary
            | Self::TextureBoundaryEdge
            | Self::Radiality
            | Self::Spirality
            | Self::ColorOpponentBorder
            | Self::LineTermination
            | Self::BoundarySuccessor => true,
            Self::Transition
            | Self::Contrast
            | Self::Persistence
            | Self::Topology
            | Self::Sequence
            | Self::Occlusion
            | Self::JunctionContour
            | Self::CurveContainment
            | Self::PartContainment
            | Self::ContourOrientation
            | Self::JunctionOrientation
            | Self::BorderOwnershipEdge
            | Self::Concentricity
            | Self::SurfaceFold
            | Self::MotionOpposition
            | Self::CrossScaleIdentity
            | Self::BinocularDisparity
            | Self::BoundaryAttachment
            | Self::IllusoryInducer
            | Self::SourceFramePlacement
            | Self::DenseInPlace
            | Self::DenseProximity => false,
        }
    }

    /// Legacy category disposition (`LEGACY_TO_CATEGORY`).
    pub const fn legacy_to_category(self) -> Option<EdgeCategory> {
        match self {
            Self::Occlusion
            | Self::BorderOwnershipEdge
            | Self::BinocularDisparity
            | Self::LineTermination
            | Self::MotionOpposition => Some(EdgeCategory::Occlusion),
            Self::BoundaryAttachment
            | Self::JunctionContour
            | Self::JunctionOrientation
            | Self::CurveContainment
            | Self::PartContainment
            | Self::RegionContent
            | Self::ContourOrientation => Some(EdgeCategory::Containment),
            Self::BoundarySuccessor
            | Self::IllusoryInducer
            | Self::OrientationContinuity
            | Self::ContourContinuity
            | Self::CurvatureSignContinuity
            | Self::OrientationBend
            | Self::AmodalLink
            | Self::Curvature => Some(EdgeCategory::Continuity),
            Self::CoMotion | Self::SurfaceGrouping | Self::SharedBoundary | Self::SurfaceFold => {
                Some(EdgeCategory::Surface)
            }
            Self::CoLocated
            | Self::Contact
            | Self::Topology
            | Self::Degree
            | Self::CrossScaleIdentity => Some(EdgeCategory::Proximity),
            Self::OrientationJunction => Some(EdgeCategory::Junction),
            Self::Parallel
            | Self::Symmetry
            | Self::Cocircular
            | Self::Concentricity
            | Self::Radiality
            | Self::Spirality => Some(EdgeCategory::Shape),
            Self::TextureBoundaryEdge | Self::ColorOpponentBorder => Some(EdgeCategory::Material),
            Self::CoActivation
            | Self::Transition
            | Self::Contrast
            | Self::Periodicity
            | Self::Persistence
            | Self::Sequence
            | Self::Synchrony
            | Self::SourceFramePlacement
            | Self::DenseInPlace
            | Self::DenseProximity => None,
        }
    }

    /// Membership in `REPRODUCIBLE_EDGE_TYPES`.
    pub const fn is_reproducible(self) -> bool {
        match self {
            Self::Transition
            | Self::Sequence
            | Self::Periodicity
            | Self::Synchrony
            | Self::SourceFramePlacement
            | Self::DenseInPlace
            | Self::DenseProximity => false,
            Self::CoActivation
            | Self::CoMotion
            | Self::Contrast
            | Self::Persistence
            | Self::Topology
            | Self::Degree
            | Self::Contact
            | Self::OrientationContinuity
            | Self::SurfaceGrouping
            | Self::Curvature
            | Self::Occlusion
            | Self::CoLocated
            | Self::OrientationBend
            | Self::OrientationJunction
            | Self::ContourContinuity
            | Self::JunctionContour
            | Self::CurveContainment
            | Self::PartContainment
            | Self::RegionContent
            | Self::ContourOrientation
            | Self::JunctionOrientation
            | Self::Parallel
            | Self::Symmetry
            | Self::BorderOwnershipEdge
            | Self::CurvatureSignContinuity
            | Self::AmodalLink
            | Self::Cocircular
            | Self::SharedBoundary
            | Self::Concentricity
            | Self::TextureBoundaryEdge
            | Self::SurfaceFold
            | Self::Radiality
            | Self::Spirality
            | Self::ColorOpponentBorder
            | Self::MotionOpposition
            | Self::CrossScaleIdentity
            | Self::BinocularDisparity
            | Self::LineTermination
            | Self::BoundaryAttachment
            | Self::BoundarySuccessor
            | Self::IllusoryInducer => true,
        }
    }

    /// Membership in `HEBBIAN_BOOST_TYPES`.
    pub const fn is_hebbian_boost(self) -> bool {
        match self {
            Self::Transition
            | Self::Sequence
            | Self::SourceFramePlacement
            | Self::DenseInPlace
            | Self::DenseProximity => false,
            Self::CoActivation
            | Self::CoMotion
            | Self::Contrast
            | Self::Periodicity
            | Self::Persistence
            | Self::Topology
            | Self::Degree
            | Self::Contact
            | Self::Synchrony
            | Self::OrientationContinuity
            | Self::SurfaceGrouping
            | Self::Curvature
            | Self::Occlusion
            | Self::CoLocated
            | Self::OrientationBend
            | Self::OrientationJunction
            | Self::ContourContinuity
            | Self::JunctionContour
            | Self::CurveContainment
            | Self::PartContainment
            | Self::RegionContent
            | Self::ContourOrientation
            | Self::JunctionOrientation
            | Self::Parallel
            | Self::Symmetry
            | Self::BorderOwnershipEdge
            | Self::CurvatureSignContinuity
            | Self::AmodalLink
            | Self::Cocircular
            | Self::SharedBoundary
            | Self::Concentricity
            | Self::TextureBoundaryEdge
            | Self::SurfaceFold
            | Self::Radiality
            | Self::Spirality
            | Self::ColorOpponentBorder
            | Self::MotionOpposition
            | Self::CrossScaleIdentity
            | Self::BinocularDisparity
            | Self::LineTermination
            | Self::BoundaryAttachment
            | Self::BoundarySuccessor
            | Self::IllusoryInducer => true,
        }
    }
}

/// The 8 physical edge categories (U30 ontology).
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum EdgeCategory {
    Proximity = 1001,
    Continuity = 1002,
    Containment = 1003,
    Occlusion = 1004,
    Junction = 1005,
    Surface = 1006,
    Shape = 1007,
    Material = 1008,
}

impl EdgeCategory {
    /// Every category in declaration order.
    pub const ALL: [EdgeCategory; 8] = [
        Self::Proximity,
        Self::Continuity,
        Self::Containment,
        Self::Occlusion,
        Self::Junction,
        Self::Surface,
        Self::Shape,
        Self::Material,
    ];

    /// Python enum name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Proximity => "PROXIMITY",
            Self::Continuity => "CONTINUITY",
            Self::Containment => "CONTAINMENT",
            Self::Occlusion => "OCCLUSION",
            Self::Junction => "JUNCTION",
            Self::Surface => "SURFACE",
            Self::Shape => "SHAPE",
            Self::Material => "MATERIAL",
        }
    }

    /// Integer enum value.
    pub const fn value(self) -> u16 {
        self as u16
    }

    /// Look up a category by value.
    pub fn from_value(value: u16) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|category| category.value() == value)
    }

    /// Look up a category by name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|category| category.name() == name)
    }

    /// Tier from `EDGE_CATEGORY_TIER`.
    pub const fn tier(self) -> u8 {
        match self {
            Self::Proximity => 0,
            Self::Continuity | Self::Junction => 1,
            Self::Containment | Self::Occlusion | Self::Surface => 2,
            Self::Shape | Self::Material => 3,
        }
    }

    /// True for whole -> part containment and near -> far occlusion.
    pub const fn is_directed(self) -> bool {
        match self {
            Self::Containment | Self::Occlusion => true,
            Self::Proximity
            | Self::Continuity
            | Self::Junction
            | Self::Surface
            | Self::Shape
            | Self::Material => false,
        }
    }

    /// True when the category canonicalizes `(min, max)` endpoints.
    pub const fn is_undirected(self) -> bool {
        !self.is_directed()
    }
}

/// Physical junction kinds: the U20 base families, the two extensions from
/// `core/junction_families.py`, and the residual `Junction` kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum JunctionFamily {
    /// Residual non-family junction kind.
    Junction,
    Corner,
    T,
    Y,
    L,
    Arrow,
}

/// U20 base junction families after the U30 split.
pub const JUNCTION_FAMILY_KINDS: [JunctionFamily; 3] =
    [JunctionFamily::Corner, JunctionFamily::T, JunctionFamily::Y];

/// Extension kinds from `core/junction_families.py`.
pub const JUNCTION_FAMILY_EXTENSIONS: [JunctionFamily; 2] =
    [JunctionFamily::L, JunctionFamily::Arrow];

impl JunctionFamily {
    /// Every emitted kind, residual first, matching `JUNCTION_EMITTED_KINDS`.
    pub const ALL: [JunctionFamily; 6] = [
        Self::Junction,
        Self::Corner,
        Self::T,
        Self::Y,
        Self::L,
        Self::Arrow,
    ];

    /// Kind name as emitted by the Junction lens.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Junction => "Junction",
            Self::Corner => "Corner",
            Self::T => "T",
            Self::Y => "Y",
            Self::L => "L",
            Self::Arrow => "Arrow",
        }
    }

    /// Look up a kind by name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.name() == name)
    }

    /// True for the residual `Junction` kind.
    pub const fn is_residual(self) -> bool {
        match self {
            Self::Junction => true,
            Self::Corner | Self::T | Self::Y | Self::L | Self::Arrow => false,
        }
    }

    /// True for the U20 base families `Corner`, `T`, `Y`.
    pub const fn is_base_family(self) -> bool {
        match self {
            Self::Corner | Self::T | Self::Y => true,
            Self::Junction | Self::L | Self::Arrow => false,
        }
    }

    /// True for the extensions `L` and `Arrow`.
    pub const fn is_extension(self) -> bool {
        match self {
            Self::L | Self::Arrow => true,
            Self::Junction | Self::Corner | Self::T | Self::Y => false,
        }
    }
}
