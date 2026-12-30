"""[Phase A] v2-width dead-branch audit pins for memory_attention.

Production is v1 (runner descriptor_version="v1": COLOUR=61,
BOUNDARY=58; the compact v2 descriptor is DELETED in contracts).
The seven `shape[1] == 8` / `== 17` checks therefore only ever fire
on legacy 8/17-dim stub mats (kept verbatim, pinned by z7f/z7g).

Fixes pinned here (must FAIL pre-fix, PASS post-fix):
- :644 snapshot_richness BOUNDARY term: v1 58-dim magnitude
  weighting restored (unit-sum axial hists 31:47 weighted by the
  mean sector density; v1 slot 16 is a sector cell, NOT strength).
Characterization pins (pass pre/post; guard the documented v1
semantics against future edits):
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from p6ext.memory_attention import PlaceSnapshot, snapshot_richness  # noqa: E402


def _anchors(n_side=12):
    return np.array([(x * 12.0, y * 12.0)
                     for y in range(n_side) for x in range(n_side)])


def _snap58(rng, sector_lo, sector_hi, hist_conc):
    n = 144
    B = rng.normal(0, 0.01, (n, 58))
    B[:, :24] = rng.uniform(sector_lo, sector_hi, (n, 24))
    B[:, 31:39] = rng.dirichlet([hist_conc] * 8, size=n)
    B[:, 39:47] = rng.dirichlet([hist_conc] * 8, size=n)
    B[:, 47] = -5.0
    return PlaceSnapshot(
        anchors=_anchors(),
        mats={"BOUNDARY": B,
              "COLOUR": 10.0 + rng.normal(0, 0.01, (n, 61)),
              "SURFACE": 0.3 + rng.normal(0, 0.001, (n, 33))},
        support_radius=20.0, gated=True)


def test_boundary58_flat_noise_jitter_suppressed():
    rng = np.random.default_rng(7)
    flat = _snap58(rng, 0.03, 0.08, 1.0)       # jittery unit-sum hists
    rich_flat = snapshot_richness(flat)
    # pre-fix the jitter alone contributed ~0.6+; post-fix the
    # sector-mean proxy (~0.05) collapses it toward zero.
    assert rich_flat < 0.30, rich_flat


def test_boundary58_structured_stays_rich():
    rng = np.random.default_rng(7)
    flat = _snap58(rng, 0.03, 0.08, 1.0)
    structured = _snap58(rng, 20.0, 45.0, 0.6)
    assert snapshot_richness(structured) > 4.0 * snapshot_richness(flat)
    assert snapshot_richness(structured) > 2.5


def test_boundary17_legacy_weighting_unchanged():
    rng = np.random.default_rng(3)
    n = 144
    Bf = np.hstack([rng.dirichlet([1.0] * 16, size=n),
                    np.full((n, 1), 0.01)])
    Bs = Bf.copy(); Bs[:, 16] = 0.9
    mk = lambda B: PlaceSnapshot(  # noqa: E731
        anchors=_anchors(),
        mats={"BOUNDARY": B,
              "COLOUR": 10.0 + rng.normal(0, 0.01, (n, 61)),
              "SURFACE": 0.3 + rng.normal(0, 0.001, (n, 33))},
        support_radius=20.0, gated=True)
    assert snapshot_richness(mk(Bf)) < snapshot_richness(mk(Bs))
