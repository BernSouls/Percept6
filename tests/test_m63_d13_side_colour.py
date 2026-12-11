"""M63 / D13 -- _side_colour MUST look up each node's place by ID from place_of_node.

Old bug: it zipped side.nodes (ALL nodes) with side.places (ANCHORED nodes only) by index, so when
any node lacked an anchor the coordinates shifted onto the wrong node IDs. This test builds a side
where node 2 has no place and requires node 2 to be SKIPPED (not given node 3's coordinates). It
FAILS on the old index-zip code.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Topology"))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import guard
guard.activate()
sys.path.insert(0, str(ROOT / "work" / "tools"))

import numpy as np
from matching import placement_matcher as PM
from matching import placement_content as PC


class _Side:
    def __init__(self, nodes, place_of_node, spacing_by_node):
        self.nodes = nodes
        self.place_of_node = place_of_node
        self.spacing_by_node = spacing_by_node
        #: the OLD code read side.places (anchored only); provide it too so the old path is taken
        self.places = tuple(place_of_node[u] for u in nodes if u in place_of_node)


def test_side_colour_skips_unanchored_nodes(monkeypatch):
    side = _Side(
        nodes=[1, 2, 3],
        place_of_node={1: (0.0, 0.0), 3: (10.0, 10.0)},  # node 2 has NO place
        spacing_by_node={1: 5.0, 3: 5.0},
    )
    captured = {}

    def fake_features(img, places):
        captured["places"] = [(p["x"], p["y"], p["s"]) for p in places]
        return [np.array([1.0, 0.0, 0.0]) for _ in places]  # identity unit vectors

    def fake_unit(rows):
        return rows

    monkeypatch.setattr(PC, "features", fake_features)
    monkeypatch.setattr(PC, "unit", fake_unit)
    PM._COLOUR_CACHE.clear()

    feats = PM._side_colour("fake-img", side)

    #: node 2 must be SKIPPED (no place); ids returned are exactly the anchored nodes
    assert set(feats.keys()) == {1, 3}, "unanchored node 2 was not skipped: %r" % (set(feats.keys()),)
    #: the places passed to features must be node 1 -> (0,0) and node 3 -> (10,10), in node order
    assert captured["places"] == [(0.0, 0.0, 5.0), (10.0, 10.0, 5.0)], (
        "coordinates shifted onto wrong nodes (D13): %r" % (captured["places"],))
