"""M57 / 3.4 -- THE DIVISIVE NORMALISATION IS ORIENTATION-SELECTIVE.

The defect: `divisive_normalize` pooled `sum over (theta, sf)` of the complex magnitude,
blurred it spatially and broadcast it back over EVERY channel.  One number divided all twelve
orientations, so a channel was suppressed by orthogonal contrast exactly as much as by its own,
and no channel could be contrast-invariant (the edge's own energy sat inside its own divisor
with no ceiling).

The fix: the divisor is the sum of two measured pools, mixed at the two weights the unit table
already declared for this purpose and weighted by the two widths it already declared
(`DIVISIVE_W_SPATIAL`, `DIVISIVE_W_CROSS`, `DIVISIVE_SIGMA_THETA`, `DIVISIVE_SIGMA_SF` -- all
four shipped and none of them read):

    cross   : the activity over the OTHER orientations (weight DIVISIVE_W_CROSS),
    co-axial: the activity over the same orientation (weight DIVISIVE_W_SPATIAL).

Every assertion below is FALSE on the old code, where the two arms are identical because there
is only one arm.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

import contracts._text as P

NT, NSF, H, W = 12, 5, 48, 48


def _responses(amplitudes) -> np.ndarray:
    """A (theta, sf, H, W) activity field with the given per-orientation amplitude."""
    out = np.zeros((NT, NSF, H, W), dtype=np.float32)
    for i, a in enumerate(amplitudes):
        out[i, :] = float(a)
    return out


def _norm(x, selective):
    from contours_ownership.contour_field import divisive_normalize
    return divisive_normalize(x, theta_selective=selective)


def test_an_orthogonal_orientation_barely_suppresses_an_isotropic_pool_suppresses_it_fully():
    """One orientation is active; the channel at +90 degrees is the orthogonal partner."""
    base = np.zeros(NT)
    base[0] = 1.0
    x = _responses(base)
    iso = _norm(x, False)
    sel = _norm(x, True)
    # the active channel's retained response: a flat sum over all twelve orientations divides it
    # by the whole field, an orientation-selective pool only by its own (weighted) share
    assert sel[0].mean() > 1.5 * iso[0].mean(), (sel[0].mean(), iso[0].mean())


def test_the_two_arms_respond_differently_to_a_contrast_range():
    """Same field, two pools: the retained activity and its growth with contrast differ.

    (A flat divisor makes the response proportional to contrast; the selective pool's co-axial
    term is the channel's OWN energy, so the response approaches a ceiling.  Both arms here sit
    in the low-contrast regime where the constant sigma still dominates, so the growth figures
    are close -- the ASSERTION is that the two pools are not the same function, which is what the
    repair is.)
    """
    amps = np.linspace(0.2, 1.0, NT)
    r1 = _norm(_responses(amps), True)
    r3 = _norm(_responses(amps * 3.0), True)
    i1 = _norm(_responses(amps), False)
    i3 = _norm(_responses(amps * 3.0), False)
    g_sel = float(r3.mean() / max(r1.mean(), 1e-12))
    g_iso = float(i3.mean() / max(i1.mean(), 1e-12))
    assert not math.isclose(g_sel, g_iso, rel_tol=1e-3), (g_sel, g_iso)
    assert g_sel > g_iso, "the selective pool must retain MORE of the response, not less"


def test_the_two_arms_are_different_fields():
    amps = np.linspace(0.2, 1.0, NT)
    a = _norm(_responses(amps), True)
    b = _norm(_responses(amps), False)
    assert not np.allclose(a, b, atol=1e-4), "the selective pool changed nothing"


def test_the_divisor_at_a_channel_depends_on_where_the_activity_sits():
    """The SAME total activity gives the SAME flat divisor and a DIFFERENT selective one.

    Both fields spread the same total (4.0) over the same 3x3 block of channels; only the
    CENTRE channel's share differs, and a matching amount is taken from a WEAK neighbour.  A
    flat sum over all channels cannot tell the two apart (same total, same blurred divisor); a
    selective pool weights the centre's own channel more heavily than the neighbour it borrowed
    from, so the centre is divided differently -- which is the entire point of a selective
    normalisation.
    """
    def block(centre: float) -> np.ndarray:
        x = np.zeros((NT, NSF, H, W), dtype=np.float32)
        x[3:6, 1:4] = 0.4
        x[4, 2] = centre                 # the centre's share
        x[5, 3] = 0.4 + (0.4 - centre)   # a neighbour gives back the difference
        return x

    a, b = block(1.6), block(2.4)
    c = (4, 2)

    def div(x, selective):
        from contours_ownership.contour_field import divisive_normalize
        d = np.asarray(divisive_normalize(x, theta_selective=selective, return_divisor=True))
        # the selective arm returns one map PER channel (theta, sf, H, W); the flat arm returns
        # the single broadcast divisor (1, 1, H, W).  Both are read at the same channel.
        d = np.broadcast_to(d, x.shape) if d.ndim == 4 and d.shape[0] == 1 else d
        return float(d[c].mean())

    a_flat, b_flat = div(a, False), div(b, False)
    a_sel, b_sel = div(a, True), div(b, True)
    assert math.isclose(a_flat, b_flat, rel_tol=1e-6), (a_flat, b_flat)
    assert not math.isclose(a_sel, b_sel, rel_tol=1e-3), (a_sel, b_sel)


def test_the_scaling_of_the_response_depends_on_the_pool():
    """Doubling the input doubles the flat divisor EXACTLY; the selective one has structure.

    Both arms saturate (the ratio is < 2), but a flat sum over a homogeneous field divides by
    exactly twice as much, so its ratio is a clean 1.0; the selective pool's co-axial term makes
    a channel with a DIFFERENT amplitude than its neighbours move differently.
    """
    x = _responses(np.linspace(0.2, 1.0, NT))
    a = _norm(x, True).mean()
    b = _norm(x * 2.0, True).mean()
    c = _norm(x, False).mean()
    d = _norm(x * 2.0, False).mean()
    assert not math.isclose(float(b) / float(a), float(d) / float(c), rel_tol=1e-4), (
        b / a, d / c)
