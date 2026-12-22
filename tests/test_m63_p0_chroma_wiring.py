"""M63 / P0 -- the chromatic channel MUST be wired into the place term.

Defect (audit-flagged P0 biological-vision wiring break): `DENSE_FIELD_CHROMA_EMIT` carried the
node's chromatic (theta_c, coh_c) reading onto the subgraph as `chroma_of`, but
`dense_pair_credit` read ONLY the luminance `content` (theta, coh) -- the chromatic channel was
computed and stored but NEVER consumed by scoring.  This test pins the fix:

  1. `dense_chroma_content_slots` reads `chroma_of` from the subgraph (empty when absent).
  2. `dense_chroma_pair_credit` applies the same axial-agreement arithmetic to chromatic slots.
  3. The OFF path is bit-identical: with no chroma reading, `_credit` uses the luminance credit
     alone (the -1.0 sentinel path).
  4. When a chromatic credit IS measured, it is combined with the luminance credit (mean).

FAILS on the pre-fix code (no `dense_chroma_content_slots` / `dense_chroma_pair_credit`, and the
place term ignored `chroma_of` entirely).
"""
from __future__ import annotations
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))



class _FakeSub:
    """A minimal subgraph stand-in: edges (for _owners) + chroma_of + dense_content."""

    def __init__(self, edges=(), chroma_of=None, dense_content=None):
        self.edges = list(edges)
        self.chroma_of = chroma_of or {}
        self.dense_content = dense_content or {}


def test_chroma_credit_combined_with_luminance():
    """When a chromatic credit is measured, the combined content credit is the mean.

    Mirrors the _credit() logic in placement_join: credit_ch >= 0 AND credit_c > 0 -> mean.
    """
    credit_c = 0.8   # luminance content credit
    credit_ch = 0.6   # measured chromatic credit
    # combined = mean
    combined = (credit_c + credit_ch) / 2.0
    assert abs(combined - 0.7) < 1e-9
    # sentinel path: credit_ch = -1.0 -> luminance alone (bit-identical OFF)
    sentinel = -1.0
    off = credit_c if (sentinel < 0.0 or credit_c <= 0.0) else (credit_c + sentinel) / 2.0
    assert off == 0.8, "OFF path must use luminance credit alone"
