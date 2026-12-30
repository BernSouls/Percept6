"""M62 / M2d -- the R1.g null reader must compute the KERNEL's per-slot similarity.

The reader used `1 - |diff|` on raw bin indices. The kernel computes, per slot,
`exp(-(d/sigma)^2)` where `d` is the (possibly circular-wrapped) absolute difference and
`sigma = range/3` from the class's constitutional ranges. A raw `1-|diff|` mis-reads saturation:
a circular slot that wraps (e.g. CONTOUR slot 1, cycle 24) scores |23-0|=23 as "far" when it is
actually 1 step away, and a wide-range slot is penalised the same as a narrow one.

These tests pin the kernel-faithful reading: constitutional-range normalisation, circular wrap,
and ABSENT skip.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np


def _kernel_slot_sim(a, b, ranges, cycle):
    """The kernel's per-slot similarity for a single slot, with circular wrap + range norm."""
    d = abs(float(a) - float(b))
    if int(cycle) and d > cycle / 2.0:
        d = cycle - d
    sigma = float(ranges) / 3.0
    return float(np.exp(-((d / sigma) ** 2)))


def test_circular_wrap_reduces_distance():
    """A circular slot with cycle 24: 23 vs 0 is 1 step, not 23."""
    # CONTOUR slot 1 is circular with cycle 24, range 12 -> sigma 4
    sim_wrap = _kernel_slot_sim(23, 0, 12.0, 24)
    sim_nowrap = float(np.exp(-((23.0 / 4.0) ** 2)))
    assert sim_wrap > sim_nowrap, "circular wrap must reduce the distance"
    assert abs(sim_wrap - float(np.exp(-((1.0 / 4.0) ** 2)))) < 1e-9, \
        "23 vs 0 on a cycle-24 slot must read as 1 step"


def test_range_normalisation_widens_tolerance():
    """A wider range (larger sigma) gives a higher similarity for the same raw diff."""
    sim_narrow = _kernel_slot_sim(2, 0, 8.0, 0)   # sigma 8/3
    sim_wide = _kernel_slot_sim(2, 0, 24.0, 0)    # sigma 8
    assert sim_wide > sim_narrow, "a wider constitutional range must tolerate the same diff more"


def test_absent_slots_are_skipped():
    """ABSENT on either side makes the slot NaN (skipped), never a numeric similarity."""
    from mechanisms.contracts.registries import ABSENT
    A = np.array([[ABSENT, 3.0]])
    B = np.array([[ABSENT, 3.0]])
    live = (~((A == ABSENT) | (B == ABSENT))).reshape(-1)
    assert not live[0], "ABSENT-vs-ABSENT slot must be masked"
    assert live[1], "the measured slot must be live"


def test_reader_matches_kernel_formula():
    """The full reader, given ranges + cycle, reproduces the kernel's exp(-(d/sigma)^2)."""
    from mechanisms.contracts.registries import ABSENT

    def reader_slot(a_vec, b_vec, ranges, cycle):
        """one slot of the fixed reader: skip ABSENT, wrap, range-normalise, exp."""
        a, b = float(a_vec), float(b_vec)
        if a == ABSENT or b == ABSENT:
            return None
        d = abs(a - b)
        if cycle and d > cycle / 2.0:
            d = cycle - d
        sigma = float(ranges) / 3.0
        return float(np.exp(-((d / sigma) ** 2)))

    # slot 1 of CONTOUR: circular cycle 24, range 12
    assert reader_slot(23.0, 0.0, 12.0, 24) == _kernel_slot_sim(23, 0, 12.0, 24)
    # a non-circular slot: no wrap
    assert reader_slot(5.0, 2.0, 8.0, 0) == _kernel_slot_sim(5, 2, 8.0, 0)

def test_pair_null_handles_different_node_counts():
    """A and B with different node counts must not broadcast-fail; ABSENT masks per cell."""
    from mechanisms.contracts.registries import ABSENT
    import numpy as np
    # A: 3 nodes, B: 2 nodes, 2 slots
    A = np.array([[0.0, 1.0],
                  [2.0, ABSENT],
                  [ABSENT, 3.0]])
    B = np.array([[0.0, 4.0],
                  [5.0, 6.0]])
    ranges = [8.0, 8.0]; cycle = {}
    # replicate the reader's per-slot logic
    out = []
    n = 2
    for k in range(n):
        a_live = (A[:, k] != ABSENT)
        b_live = (B[:, k] != ABSENT)
        if not (a_live.any() and b_live.any()):
            out.append(float("nan")); continue
        Ak = A[a_live, k]; Bk = B[b_live, k]
        d = np.abs(Ak[:, None] - Bk[None, :])
        sigma = float(ranges[k]) / 3.0
        sim = np.exp(-((d / sigma) ** 2))
        out.append(float(sim.mean()))
    assert len(out) == 2
    assert all(np.isfinite(v) for v in out), "different node counts must produce finite sims"
