"""Public single-view path into the graded structural matcher."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import mechanisms.contracts.contracts as CT
import mechanisms.fixed_features.frontend as frontend
from mechanisms.channels_placemap.continuity import build_channel_geometries
from mechanisms.contracts.contracts import COLOUR_CONSTANCY_MODES, ChannelGeometry, PlaceMap
from mechanisms.similarity_scoring.correspondence import match_pair
from mechanisms.channels_placemap.placemap import build_place_map


@dataclass(frozen=True)
class ViewConfig:
    """Settings for a view representation, not score or benchmark switches."""

    #: [Build F2] None resolves per descriptor version: v1 -> "none",
    #: v2 -> clutter-gated "border_illuminant".
    colour_constancy: Literal["none", "grey_world", "retinex",
                              "border_illuminant"] | None = None
    #: [Build B3] M70 active graph is hybrid local + sparse typed long-range.
    edge_graph_mode: Literal["all_pairs", "knn", "hybrid"] = "hybrid"
    #: [Build F] SURFACE luminance-only default; v2 descriptor opt-in.
    surface_lum_only: bool = True
    descriptor_version: str = CT.DEFAULT_DESCRIPTOR_VERSION

    def __post_init__(self) -> None:
        if self.descriptor_version not in CT.DESCRIPTOR_VERSIONS:
            raise ValueError(f"unknown descriptor_version {self.descriptor_version!r}")
        cc = self.colour_constancy
        if cc is None:
            #: [Part 3] v1-only: the v2 border_illuminant default died
            #: with the v2 descriptor (version validation above already
            #: restricts to "v1").
            cc = "none"
            object.__setattr__(self, "colour_constancy", cc)
        if cc not in COLOUR_CONSTANCY_MODES:
            raise ValueError(f"unknown colour_constancy {cc!r}")
        if self.edge_graph_mode not in ("all_pairs", "knn", "hybrid"):
            raise ValueError(f"unknown edge_graph_mode {self.edge_graph_mode!r}")


@dataclass(frozen=True)
class ViewGraph:
    places: PlaceMap
    channels: dict[str, ChannelGeometry]


def build_view(path: str, *, view_id: str, object_id: str,
               config: ViewConfig = ViewConfig()) -> ViewGraph:
    """Build shared Places and their four separate channel geometries."""
    view = frontend.load_view(path)
    places = build_place_map(path, view_id=view_id, object_id=object_id,
                             colour_constancy=config.colour_constancy,
                             surface_lum_only=config.surface_lum_only,
                             descriptor_version=config.descriptor_version,
                             view_input=view)
    channels = build_channel_geometries(places, path,
                                        edge_graph_mode=config.edge_graph_mode,
                                        view_fields=view.fields)
    return ViewGraph(places, channels)


def match_views(query: ViewGraph, candidate: ViewGraph, *, vsim=None,
                motif_model=None, motif_weight: float = 0.25,
                query_weighting: bool = False,
                query_self=None,
                repetition_weighting: bool = True, region=None,
                proposal_pool: str = "trimmed",
                coverage_mode: str = "multiply",
                vote_mode: str = "per_channel",
                c_out=None, llr_profile=None) -> dict:
    """Score ONE shared correspondence with optional fitted M70 modules."""
    return match_pair(
        query.places, candidate.places,
        geoms_a=query.channels, geoms_b=candidate.channels,
        vsim=vsim, motif_model=motif_model, motif_weight=motif_weight,
        query_weighting=query_weighting, query_self=query_self,
        repetition_weighting=repetition_weighting, region=region,
        proposal_pool=proposal_pool, coverage_mode=coverage_mode,
        vote_mode=vote_mode, c_out=c_out, llr_profile=llr_profile)
