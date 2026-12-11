"""M63 / D12 -- dense_content_slot_diff MUST rotate each side into its OWN place frame.

Old bug: both `ta` and `tb` were subtracted by the SAME place_theta, so the frame cancelled
((tb-th)-(ta-th) = tb-ta) and the place rotation had no effect -- breaking rotational equivariance.
This test checks that when the two views put the same node at the same ABSOLUTE orientation but in
different place frames, the axial difference is 0. It FAILS on the old (single-theta) code.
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

from matching.placement_join import dense_content_slot_diff, dense_pair_credit


def test_rotation_equivariance_same_absolute_orientation():
    """Same absolute node orientation, different place frames -> axial diff must be 0."""
    th_a = 0.3
    th_b = 1.1
    theta = 0.7            # the node's absolute orientation
    #: in frame A the node reads theta; in frame B (rotated by th_b-th_a) it reads theta+(th_b-th_a)
    a = (theta, 0.9)
    b = (theta + (th_b - th_a), 0.9)
    d, w = dense_content_slot_diff(a, b, th_a, th_b)
    assert d < 1e-9, "frame rotation did not cancel (D12): d=%r" % d
    assert w > 0.0


def test_old_single_theta_would_not_cancel():
    """Sanity: with the OLD single-theta signature the same inputs give a NON-zero diff, proving
    the test is meaningful (the frame no longer cancels only because both thetas are passed)."""
    th = 0.3
    theta = 0.7
    a = (theta, 0.9)
    b = (theta + 0.8, 0.9)  # frame B rotated by 0.8
    #: single-theta (old) call: d = |(tb-th)-(ta-th)| = |tb-ta| = 0.8
    d_old, _ = dense_content_slot_diff(a, b, th)  # place_theta_b defaults to th -> same as old
    assert abs(d_old - 0.8) < 1e-9, "single-theta call should give d=0.8, got %r" % d_old
    #: two-theta (fixed) call: d = |(tb-th_b)-(ta-th_a)| = 0
    d_new, _ = dense_content_slot_diff(a, b, th, th + 0.8)
    assert d_new < 1e-9, "two-theta call should give d=0, got %r" % d_new


def test_credit_full_when_aligned_across_frames():
    th_a, th_b = 0.0, 0.5
    a = (0.2, 1.0)
    b = (0.2 + 0.5, 1.0)  # same absolute orientation, frame B rotated by 0.5
    c = dense_pair_credit(a, b, th_a, th_b)
    assert abs(c - 1.0) < 1e-9, "aligned-across-frames credit must be 1.0, got %r" % c
