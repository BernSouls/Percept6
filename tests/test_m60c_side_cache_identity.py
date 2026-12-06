"""M60-C / CACHE: two graphs over the SAME pixels must not share one placement Side.

`build_side` is documented as "a pure function of (graph, image_u8, object_of,
intra_only) plus the frozen parameter bundle". The on-disk layer
(`matching/placement_side_cache.py`) claimed to store "the object this function would
have returned", but its key was the IMAGE's key alone:

    key = sha256(graph_key(image) | bundle_digest | object_of | intra_only | version)

The image is the same for every graph built from those pixels, so a joined/full
subgraph and the places-only view of the same image COLLIDED and were served each
other's payload.

Measured on `apple1-022-000.png`: a 2879-node full graph and its 1506-node
places-only view both produced 768 places, and the second call returned the first
call's `Side` object -- two different graphs, one payload. On a real pair this is a
wrong-place read: `pair_details` builds a side from a joined subgraph while
`joint_mcs` aligns the places-only one.

Every test here fails on the old key.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matching import placement_side_cache as SC  # noqa: E402

IMG = ROOT / "data" / "ETH-80-master" / "1" / "1" / "apple1-022-000.png"


def _graph(nodes, anchors, edges):
    return SimpleNamespace(subgraph=SimpleNamespace(
        nodes=frozenset(nodes),
        anchor_of_node=dict(anchors),
        edges=tuple(edges)))


def test_two_different_graphs_get_different_keys():
    """The core defect: the key must separate graphs that share pixels."""
    px = np.zeros((8, 8, 3), dtype=np.uint8)
    a = _graph([0, 1], {0: (1.0, 2.0), 1: (3.0, 4.0)}, [])
    b = _graph([0], {0: (1.0, 2.0)}, [])
    assert SC.key_for(px, "b", None, False, graph=a) != SC.key_for(
        px, "b", None, False, graph=b), (
        "two graphs over the same pixels produced the same side-cache key")


def test_anchor_positions_are_part_of_the_identity():
    """Same nodes, same edges, different GEOMETRY is a different payload."""
    px = np.zeros((8, 8, 3), dtype=np.uint8)
    a = _graph([0], {0: (1.0, 2.0)}, [])
    b = _graph([0], {0: (9.0, 2.0)}, [])
    assert SC.key_for(px, "b", None, False, graph=a) != SC.key_for(
        px, "b", None, False, graph=b)


def test_edges_are_part_of_the_identity():
    """The payload is read off edges, so the edge set must key it."""
    px = np.zeros((8, 8, 3), dtype=np.uint8)
    a = _graph([0, 1], {0: (1.0, 1.0), 1: (2.0, 2.0)}, [(0, 1, "EDGE_TOPOLOGY")])
    b = _graph([0, 1], {0: (1.0, 1.0), 1: (2.0, 2.0)}, [])
    assert SC.key_for(px, "b", None, False, graph=a) != SC.key_for(
        px, "b", None, False, graph=b)


def test_identical_graphs_still_share_a_key():
    """The fix must not destroy the point of the cache."""
    px = np.zeros((8, 8, 3), dtype=np.uint8)
    a = _graph([0, 1], {0: (1.0, 1.0), 1: (2.0, 2.0)}, [(0, 1, "EDGE_TOPOLOGY")])
    b = _graph([1, 0], {1: (2.0, 2.0), 0: (1.0, 1.0)}, [(0, 1, "EDGE_TOPOLOGY")])
    assert SC.key_for(px, "b", None, False, graph=a) == SC.key_for(
        px, "b", None, False, graph=b), "the identity is order-dependent"


@pytest.mark.skipif(not os.path.exists(IMG), reason="corpus not fetched")
def test_a_real_joined_and_places_only_side_are_not_the_same_object():
    """The end-to-end shape of the defect, on a real image."""
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching import placement_matcher as PM

    FE.apply_recipe()
    px, g, _ = FE.cell(str(IMG), "core")
    full = g.subgraph
    places = PJ.places_only(g.subgraph)
    if len(full.nodes) == len(places.nodes):
        pytest.skip("this image's places-only view is the full graph")

    def as_g(sub):
        return SimpleNamespace(subgraph=sub, sigs=g.sigs)

    a = PM.build_side_cached(as_g(full), px)
    b = PM.build_side_cached(as_g(places), px)
    assert a is not b, (
        "two structurally different graphs returned ONE Side object: the on-disk "
        "key cannot tell them apart")
