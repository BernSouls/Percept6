"""Public single-view path into the graded structural matcher."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from matching.m70 import frontend
from matching.m70.continuity import build_channel_geometries
from matching.m70.contracts import COLOUR_CONSTANCY_MODES, ChannelGeometry, PlaceMap
from matching.m70.correspondence import match_pair
from matching.m70.placemap import build_place_map


@dataclass(frozen=True)
class ViewConfig:
    """Settings for a view representation, not score or benchmark switches."""

    colour_constancy: Literal["none", "grey_world", "retinex"] = "none"
    edge_graph_mode: Literal["all_pairs", "knn"] = "all_pairs"

    def __post_init__(self) -> None:
        if self.colour_constancy not in COLOUR_CONSTANCY_MODES:
            raise ValueError(f"unknown colour_constancy {self.colour_constancy!r}")
        if self.edge_graph_mode not in ("all_pairs", "knn"):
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
                             colour_constancy=config.colour_constancy, view_input=view)
    channels = build_channel_geometries(places, path,
                                        edge_graph_mode=config.edge_graph_mode,
                                        view_fields=view.fields)
    return ViewGraph(places, channels)


def match_views(query: ViewGraph, candidate: ViewGraph) -> dict:
    """Score the shared correspondence using channel readouts and relations."""
    return match_pair(query.places, candidate.places,
                      geoms_a=query.channels, geoms_b=candidate.channels)
