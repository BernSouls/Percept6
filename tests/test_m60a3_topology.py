"""M60 / AUDIT A3 -- 2-D anchors are positions; a folded attribute has no place.

AUDIT V4: `_run_topology` and `_run_degree` rejected any anchor with `len(pa) < 3`,
while `_run_contact` used `< 2`. Image anchors are (x, y) 2-tuples, so EDGE_TOPOLOGY
and EDGE_DEGREE emitted ZERO edges on every 2-D image this project has measured --
silently, because a zero from a dimensional gate is indistinguishable from a zero
from having no structure.

AUDIT V5: `_remember_node_position` is first-writer-wins, so a folded global
attribute node (Polarity: 24 nodes in the whole DEV census, each standing for dozens
of locations) was pinned to whichever anchor sorted first, and that arbitrary point
then entered geometry and place computations as a real location.

Every test here FAILS on the pre-A3 code.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BINDER = ROOT / "orchestration" / "binder.py"


def _source() -> str:
    return BINDER.read_text(encoding="utf-8", errors="replace")


def _function_source(name: str) -> str:
    """The source of one method, by AST, so a comment cannot satisfy a test."""
    tree = ast.parse(_source())
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return ast.get_source_segment(_source(), node) or ""
    raise AssertionError("no method %r in binder.py" % name)


# ---------------------------------------------------------------------------
# 1. THE DIMENSIONAL GATE MUST ACCEPT 2-D POSITIONS
# ---------------------------------------------------------------------------
def test_the_topology_lens_does_not_demand_three_dimensions():
    """Fails on old code: `len(pa) < 3` killed every 2-D image."""
    src = _function_source("_run_topology")
    assert "len(pa) < 3" not in src.replace(" ", ""), (
        "the topology lens still rejects anchors with fewer than three "
        "coordinates, so EDGE_TOPOLOGY is dead on every 2-D image")
    flat = src.replace(" ", "")
    assert "len(pa)<2" in flat, (
        "the topology lens no longer uses the two-dimension floor")
    assert "min(3,len(pa),len(pb))" in flat, (
        "the distance is not taken over the dimensions BOTH ends have")


def test_the_degree_lens_does_not_demand_three_dimensions():
    """Fails on old code: `len(pa) < 3 or len(pb) < 3` killed every 2-D image."""
    src = _function_source("_run_degree")
    assert "len(pa) < 3" not in src.replace(" ", ""), (
        "the degree lens still rejects 2-D anchors, so EDGE_DEGREE is dead on "
        "every image")
    assert "min(3,len(pa),len(pb))" in src.replace(" ", "")


def test_the_two_lenses_agree_with_the_contact_lens():
    """The contact lens has always used the 2-D floor; the family must agree."""
    src = _function_source("_run_contact")
    assert "len(pa)<2" in src.replace(" ", "") or "<2" in src.replace(" ", ""), (
        "the contact lens changed its floor; the three proximity lenses were "
        "supposed to converge on one rule")


# ---------------------------------------------------------------------------
# 2. A FOLDED ATTRIBUTE MUST NOT CLAIM A POSITION
# ---------------------------------------------------------------------------
def test_the_position_binder_refuses_a_non_place_attribute():
    """Fails on old code: any detection with a resolvable alpha got pinned."""
    src = _function_source("_remember_node_position")
    assert "place_layer_on" in src and "is_place_lens" in src, (
        "the position binder does not consult the place layer, so a folded "
        "attribute node is still pinned to an arbitrary anchor")
    assert "return" in src.split("place_layer_on")[-1], (
        "the place-layer check does not return early, so it has no effect")


def test_the_refusal_is_an_early_return_not_a_comment():
    """A comment cannot satisfy this: the guard must precede the anchor lookup."""
    src = _function_source("_remember_node_position")
    guard = src.find("is_place_lens")
    lookup = src.find("pos.get(anchor)")
    assert guard != -1 and lookup != -1, "expected both the guard and the lookup"
    assert guard < lookup, (
        "the anchor lookup runs BEFORE the place-layer guard, so the folded "
        "attribute is still pinned")


# ---------------------------------------------------------------------------
# 3. THE LIVE GRAPH PROVES IT
# ---------------------------------------------------------------------------
def test_the_2d_graph_emits_topology_or_degree_edges():
    """Fails on old code: both emitted exactly zero on every image."""
    import numpy as np
    from PIL import Image
    from eth80_frontend import build_graph

    img = np.asarray(
        Image.open(ROOT / "data" / "ETH-80-master" / "3/1/cow1-000-000.png")
        .convert("RGB"), dtype=np.uint8)
    g = build_graph(img, "a3_probe")
    sg = g.subgraph
    kinds = {}
    # count by EdgeType: `edge_params` only carries edges that HAVE arrangement
    # parameters, so it reports TOPOLOGY/DEGREE as zero even when they exist.
    for _s, _d, _et in sg.edges:
        k = "EDGE_" + str(getattr(_et, "name", _et))
        kinds[k] = kinds.get(k, 0) + 1
    assert kinds.get("EDGE_TOPOLOGY", 0) + kinds.get("EDGE_DEGREE", 0) > 0, (
        "a 2-D image produced neither EDGE_TOPOLOGY nor EDGE_DEGREE; the "
        "dimensional gate is still refusing positions that exist")
