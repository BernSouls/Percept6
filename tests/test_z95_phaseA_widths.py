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

from p6ext.memory_attention import (  # noqa: E402
    PlaceSnapshot, _colour_pair_valid, _colour_prototype,
    _colour_stripped, snapshot_richness)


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


def test_colour_pair_valid_v1_width_passes_all():
    # v1 COLOUR slots 6/7 are sector-3 (a*, b*), NOT conf/abstain:
    # flag-like values there must not filter pairs.  (Fails pre-fix:
    # the old `< 8` guard proceeded on 61-dim mats.)
    rng = np.random.default_rng(1)
    n = 6
    a = rng.normal(0, 1, (n, 61)); b = rng.normal(0, 1, (n, 61))
    a[:, 6] = 0.0; b[:, 6] = 0.0        # would fail v2 conf >= 0.2
    a[:, 7] = 99.0; b[:, 7] = 99.0      # would fail v2 abstain < 0.5
    ok = _colour_pair_valid(a, b, np.arange(n), np.arange(n))
    assert ok.all()


def test_colour_pair_valid_v2_stub_still_filters():
    a = np.zeros((3, 8)); b = np.zeros((3, 8))
    a[:, 6] = 0.9; b[:, 6] = 0.9; a[:, 7] = 0.0; b[:, 7] = 0.0
    a[:, 0] = 4.0; b[:, 0] = 4.0        # chroma norm >= 3 both sides
    a[1, 7] = 1.0                        # abstained row
    a[2, 6] = 0.05                       # low-conf row
    ok = _colour_pair_valid(a, b, np.arange(3), np.arange(3))
    assert ok.tolist() == [True, False, False]


def test_colour_stripped_and_prototype_v1_identity():
    rng = np.random.default_rng(2)
    m = rng.normal(0, 1, (5, 61))
    assert np.array_equal(_colour_stripped(m), m)
    m2 = m.copy(); m2[:, 7] = 99.0; m2[:, 6] = 0.0  # v2-flag-like
    snap = PlaceSnapshot(anchors=np.zeros((5, 2)),
                         mats={"COLOUR": m2}, support_radius=10.0,
                         gated=True)
    proto = _colour_prototype(snap)
    assert proto is not None and len(proto) == 61
    assert np.allclose(proto, np.median(m2, axis=0))
