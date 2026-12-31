"""Commit G pins: CHAIN_MIN_POLYLINE single source + live behaviour.

Pre-G: contracts/_text.py carried CHAIN_MIN_POLYLINE = 8 (no readers
anywhere) while contours_ownership.chain_polylines used a local
literal 3 as the default min_points -- the live value.  G
single-sources the live value in _text (3 = minimum carrying a
non-degenerate turn angle) and imports it in chain_polylines;
behaviour is bit-identical (defaults stay 3; explicit min_points=2
callers in chain_flanks unchanged).
"""
from __future__ import annotations

import inspect
import types

import contracts._text as P
import contours_ownership.chain_polylines as CP


def _det(n):
    return types.SimpleNamespace(
        alpha=1,
        sigma=types.SimpleNamespace(quantized=(4, 0, 0, 1, 0, 0)),
        rho=tuple(("member", f"m{i}", i, "+") for i in range(n)))


POS = {f"m{i}": (10.0 * i, 5.0 * i * i) for i in range(6)}


def test_G_chain_min_polyline_single_source():
    assert P.CHAIN_MIN_POLYLINE == 3
    assert CP.CHAIN_MIN_POLYLINE == P.CHAIN_MIN_POLYLINE
    assert inspect.signature(
        CP.chain_polyline).parameters["min_points"].default == 3
    assert inspect.signature(
        CP.chain_polyline_for_detection).parameters["min_points"].default == 3


def test_G_live_default_behaviour_unchanged():
    # below the default minimum: rejected; at it: accepted
    assert CP.chain_polyline(_det(2), POS) is None
    pts = CP.chain_polyline(_det(3), POS)
    assert pts is not None and len(pts) == 3
    # explicit-minimum callers (chain_flanks passes 2) unaffected
    pts2 = CP.chain_polyline(_det(2), POS, min_points=2)
    assert pts2 is not None and len(pts2) == 2
