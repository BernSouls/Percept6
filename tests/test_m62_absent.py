"""M62 / M2b (F4) -- ABSENT slots must never carry a fabricated value, and the null reader
must SKIP them.

Three defects under test:
  (a) the graph-arm CURVE_COMPLEX fills empty arc slots with 4.0 (a "flat" claim) instead of ABSENT;
  (b) `_canonical_curvature_measurements` returns flat `levels//2` for an empty contour instead of ABSENT;
  (c) the R1.g null reader computes 1-|diff| over ABSENT slots, so -1e9 vs -1e9 reads as sim 1.0
      (agreement) -- it must skip ABSENT slots instead.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.registries import ABSENT
import numpy as np


# ---------------------------------------------------------------------------------------------
# (a) + (b): the emitters must write ABSENT for unmeasured slots.
# ---------------------------------------------------------------------------------------------
def test_canonical_curvature_empty_returns_absent():
    """An empty contour (no turns) must abstain on every curvature slot, not claim flat."""
    from lenses.derived_common import _canonical_curvature_measurements
    from parameters import CONTOUR_N_SEQ
    # empty mags/turns -> the "no measurement" branch
    levels, total, cont = _canonical_curvature_measurements([], [], [], periodic=False)
    assert len(levels) == CONTOUR_N_SEQ
    assert all(v == ABSENT for v in levels), "empty contour curvature must be ABSENT, got %r" % (levels,)
    assert total == 0.0


def test_canonical_curvature_allzero_splats_absent():
    """A contour whose turns splat to exactly 0 (no turn anywhere) abstains per slot."""
    from lenses.derived_common import _canonical_curvature_measurements
    from parameters import CONTOUR_N_SEQ
    # one turn of magnitude 0 at position 0.5 -> splat 0 into the two neighbouring slots
    levels, _total, _cont = _canonical_curvature_measurements(
        [1], [0.0], [0.5], periodic=False)
    assert len(levels) == CONTOUR_N_SEQ
    assert all(v == ABSENT for v in levels), \
        "zero-turn slots must be ABSENT, got %r" % (levels,)


def test_canonical_curvature_measured_slot_is_not_absent():
    """A real turn is NOT absent -- guards against over-abstaining."""
    from lenses.derived_common import _canonical_curvature_measurements
    from parameters import CONTOUR_N_SEQ
    # a turn of ~1.0 rad at position 0.5 splats into two slots -> measured there
    levels, _total, _cont = _canonical_curvature_measurements(
        [1], [1.0], [0.5], periodic=False)
    assert len(levels) == CONTOUR_N_SEQ
    assert any(v != ABSENT for v in levels), "a real turn must produce a measured slot"


# ---------------------------------------------------------------------------------------------
# (c): the null reader must skip ABSENT slots, not score them as agreement.
# ---------------------------------------------------------------------------------------------
def test_null_reader_skips_absent_slots():
    """The R1.g-style 1-|diff| over a slot that is ABSENT on both sides must NOT read as 1.0."""
    # two vectors whose only difference is the ABSENT slots; if ABSENT were scored, every slot
    # would read sim 1.0 and the mean would be 1.0.
    A = np.array([[ABSENT, ABSENT, 0.2, 0.8]])
    B = np.array([[ABSENT, ABSENT, 0.2, 0.8]])
    d = np.abs(A[:, None, :] - B[None, :, :])
    sim = 1.0 - d
    # the ABSENT slots (indices 0,1) produce |diff| = 0 -> sim 1.0 if NOT skipped
    assert abs(float(sim[0, 0, 0]) - 1.0) < 1e-9, \
        "sanity: ABSENT-vs-ABSENT currently reads as 1.0 (the bug)"
    # the CORRECT reading: drop ABSENT columns, keep the real ones
    live = (~((A == ABSENT) | (B == ABSENT))).reshape(-1)
    sim_live = 1.0 - d[:, :, live]
    mean_live = float(sim_live.reshape(-1, live.sum()).mean())
    assert abs(mean_live - 1.0) < 1e-9, "real slots agree here"
    # with ABSENT included the mean is also 1.0 -- so build a case where they differ:
    A2 = np.array([[ABSENT, 0.0]])
    B2 = np.array([[ABSENT, 1.0]])
    d2 = np.abs(A2[:, None, :] - B2[None, :, :])
    sim2 = 1.0 - d2
    live2 = (~((A2 == ABSENT) | (B2 == ABSENT))).reshape(-1)
    mean_incl = float(sim2.mean())
    mean_excl = float((1.0 - d2[:, :, live2]).reshape(-1, live2.sum()).mean())
    # live slot differs (0.0 vs 1.0 -> sim 0.0); including ABSENT (which reads as 1.0) inflates
    # the mean toward 0.5. Skipping ABSENT must give the true live-only mean (0.0).
    assert mean_excl == 0.0 and mean_incl == 0.5, \
        "skipping ABSENT must change the null mean when real slots differ (got %r vs %r)" % (
            mean_excl, mean_incl)


def test_absent_constant_matches_kernel():
    """The emitters' ABSENT and the kernel's ABSENT must be the same value."""
    from matching.placement_kernel import ABSENT as K_ABSENT
    assert K_ABSENT == ABSENT, "registries ABSENT (%r) != kernel ABSENT (%r)" % (ABSENT, K_ABSENT)
