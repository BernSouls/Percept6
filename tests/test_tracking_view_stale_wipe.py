"""[Commit 2] tracked_view_input stale-prune must not wipe replenished
nodes.

Live-tracking additions (nid<0 Shi-Tomasi replenishments) ride
anchors/node_positions but were never subgraph members; the prune
seeded its keep-set from subgraph nodes alone, so ONE stale node
wiped every newly added node (20 new + 1 out-of-frame -> 0/20).
Genuinely stale nodes still drop; an explicit keep_ids still wins.
"""
import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from motion_ego_rigidity.tracking_view import tracked_view_input

IMG = np.zeros((128, 128, 3), np.uint8)
NEW_IDS = list(range(-1, -21, -1))          # 20 replenishment ids


def _positions():
    pos = {nid: (10.0 + 5.0 * (abs(nid) % 10), 15.0 + 7.0 * (abs(nid) // 10))
           for nid in NEW_IDS}
    pos[0] = (-5.0, 10.0)                   # the one out-of-frame node
    return pos


def _ns_graph():
    anch = {0: (10.0, 10.0), 1: (20.0, 10.0), 2: (60.0, 60.0)}
    return NS(subgraph=NS(nodes=frozenset({0, 1, 2}),
                          anchor_of_node=dict(anch)),
              node_positions=dict(anch),
              t_junction_positions=[], vertex_junction_positions=[])


@dataclasses.dataclass
class _Sub:
    nodes: frozenset = frozenset()
    edges: frozenset = frozenset()
    edge_params: dict = dataclasses.field(default_factory=dict)
    weights: dict = dataclasses.field(default_factory=dict)
    node_weights: dict = dataclasses.field(default_factory=dict)
    anchor_of_node: dict = dataclasses.field(default_factory=dict)
    signature_overrides: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class _DcGraph:
    subgraph: _Sub = dataclasses.field(default_factory=_Sub)
    sigs: dict = dataclasses.field(default_factory=dict)
    node_anchor: dict = dataclasses.field(default_factory=dict)
    node_positions: dict = dataclasses.field(default_factory=dict)


def _dc_graph():
    anch = {0: (10.0, 10.0), 1: (20.0, 10.0), 2: (60.0, 60.0)}
    return _DcGraph(subgraph=_Sub(nodes=frozenset({0, 1, 2}),
                                  anchor_of_node=dict(anch)),
                    node_positions=dict(anch))


def _check(view, label):
    npos = view.graph.node_positions
    anch = view.graph.subgraph.anchor_of_node
    nodes = set(view.graph.subgraph.nodes)
    survived = [n for n in NEW_IDS if n in npos and n in anch and n in nodes]
    assert len(survived) == 20, f"{label}: {len(survived)}/20 new nodes survive"
    assert 0 not in npos and 0 not in anch, f"{label}: stale node 0 must drop"
    assert 1 in anch and 2 in anch, f"{label}: live enrollment nodes stay"


def test_stale_prune_keeps_new_nodes_namespace_graph():
    pos = _positions()
    view = tracked_view_input(_ns_graph(), IMG, pos,
                              live_ids=set(pos) | {0, 1, 2},
                              support_radius=16.0)
    _check(view, "namespace")


def test_stale_prune_keeps_new_nodes_dataclass_graph():
    pos = _positions()
    view = tracked_view_input(_dc_graph(), IMG, pos,
                              live_ids=set(pos) | {0, 1, 2},
                              support_radius=16.0)
    _check(view, "dataclass")


def test_explicit_keep_ids_still_wins():
    # keep_ids contract unchanged: an explicit child keep-set prunes
    # everything else (incl. new nodes) exactly as before.
    pos = _positions()
    view = tracked_view_input(_dc_graph(), IMG, pos,
                              live_ids=set(pos) | {0, 1, 2},
                              keep_ids={1, 2}, support_radius=16.0)
    assert set(view.graph.subgraph.nodes) == {1, 2}
    assert 0 not in view.graph.node_positions
