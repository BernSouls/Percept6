"""M63 / D19 -- texture-boundary edge params must pass ABSENT (None) through, never 0.0.

Defect: the binder built EDGE_TEXTURE_BOUNDARY params with `float(_f[i] or 0.0)`, coercing an
UNMEASURED difference (None) to 0.0. A 0.0 texture/luminance/chroma difference reads as an EXACT
MATCH, so the matcher scored an absent measurement as full agreement. The fix passes None through;
edge_quantise writes None as UNKNOWN (the reader skips it). This FAILS on old code.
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

from core.schema import edge_params, edge_quantise
from core.schema import UNKNOWN


def test_unmeasured_texture_diff_is_unknown_not_zero():
    #: _f[0] (tex) unmeasured -> None; the fixed code passes None through
    vals = {"tex_diff": None, "lum_diff": 0.3, "hue_diff": 0.1, "chroma_diff": 0.2}
    out = edge_quantise("EDGE_TEXTURE_BOUNDARY", vals)
    #: tex_diff is slot 0: it must be UNKNOWN, not 0.0 (the old coercion)
    assert out[0] == UNKNOWN, "unmeasured tex_diff was coerced to 0.0 (D19): %r" % (out[0],)
    #: a MEASURED 0.0 is a real value, distinct from UNKNOWN
    vals_zero = {"tex_diff": 0.0, "lum_diff": 0.3, "hue_diff": 0.1, "chroma_diff": 0.2}
    out_zero = edge_quantise("EDGE_TEXTURE_BOUNDARY", vals_zero)
    assert out_zero[0] != UNKNOWN, "a measured 0.0 must not be written as UNKNOWN"
    assert out[0] != out_zero[0], "UNKNOWN and a measured 0.0 must be distinct"


def test_edge_params_carries_absent_slot():
    ep = edge_params("EDGE_TEXTURE_BOUNDARY",
                     {"tex_diff": None, "lum_diff": 0.3, "hue_diff": 0.1, "chroma_diff": 0.2})
    assert ep.quantized[0] == UNKNOWN, (
        "edge_params wrote 0.0 for an unmeasured tex_diff (D19): %r" % (ep.quantized[0],))
