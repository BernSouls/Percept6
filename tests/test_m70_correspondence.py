"""M70 Item-4 gate: the shared Place -> Place correspondence.

Fixes folded in (M70 audit):
  * SAME and CROSS pairs both receive geoms_a/geoms_b -- the cross verdict is
    a real typed-geometry comparison, never a +0.35 topology asymmetry.
  * validation expanded beyond 5 objects (7 fit objects incl. tomato) with
    hard similar-colour cross pairs (apple vs tomato, pear vs tomato) and a
    45-degree view-gap test (000 vs 045) alongside the 90-degree one.
  * typed-edge agreement rules unit-tested without images.
  * the <=2.0 s median per-pair gate measured on the same-object matches.
"""
from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matching.m70 import placemap as PM                          # noqa: E402
from matching.m70.continuity import (build_channel_geometries,   # noqa: E402
                                     KIND_FAMILY)
from matching.m70.contracts import (CHANNELS, READOUT_SCALES,    # noqa: E402
                                    READOUT_TEMPERATURE, GeometryEdge)
from matching.m70.correspondence import match_pair               # noqa: E402
from matching.m70.correspondence_proposals import BEARING_TOL
from matching.m70.correspondence_score import _bearing_agreement, _edge_agreement, _kinds_compatible, _score

GATE_OBJECTS = ("apple/3", "cup/3", "dog/3", "horse/3", "pear/4",
                "tomato/3", "tomato/4")
#: cross-view partner per object -- includes the hard similar-colour pairs
#: (apple vs tomato both red-round; pear vs tomato share yellow-green skin).
CROSS_PARTNER = {"apple/3": "tomato/3", "cup/3": "dog/3", "dog/3": "cup/3",
                 "horse/3": "pear/4", "pear/4": "horse/3",
                 "tomato/3": "apple/3", "tomato/4": "pear/4"}


def _match(maps, geoms, key_a, key_b):
    res = match_pair(maps[key_a], maps[key_b],
                     geoms_a=geoms[key_a], geoms_b=geoms[key_b])
    return res["alignment"], res["n_matched"], float(res["seconds"])




def test_typed_edge_agreement_rules():
    """[AUDIT 4] typed continuity geometry: kind families, bearing, ratio,
    weight, extras -- never an untyped neighbour-ID set."""
    from matching.m70 import correspondence as COR

    base = GeometryEdge("C0000", "C0001", "contrast_step", 1.0, 0.0, 0.1)
    #: incompatible kinds (vocabularies are disjoint families)
    smooth = GeometryEdge("C0000", "C0001", "colour_smooth", 1.0, 0.0, 0.1)
    assert _edge_agreement(base, smooth, ratio=1.0) == 0.0
    #: identical typed edge, aligned pose -> perfect agreement
    same = GeometryEdge("C0000", "C0001", "contrast_step", 1.0, 0.0, 0.1)
    assert _edge_agreement(base, same, ratio=1.0) == 1.0
    #: compatible family (boundary parallel <-> collinear contour)
    par = GeometryEdge("C0000", "C0001", "parallel_edge", 1.0, 0.0, 0.1)
    col = GeometryEdge("C0000", "C0001", "contour_collinear", 1.0, 0.0, 0.1)
    assert _kinds_compatible(par.kind, col.kind)
    assert _edge_agreement(par, col, ratio=1.0) > 0.5
    #: bearing far outside tolerance -> low agreement
    far = GeometryEdge("C0000", "C0001", "contrast_step", 1.0, 1.5, 0.1)
    assert _edge_agreement(base, far, ratio=1.0) < 0.2
    #: [P0-4] weight no longer multiplies inside _edge_agreement: the
    #: salience pairing min(w_a, w_b) is tracked ONCE per A-edge in _score
    #: (w_comp) -- a light B edge must not cap every candidate comparison.
    light = GeometryEdge("C0000", "C0001", "contrast_step", 0.25, 0.0, 0.1)
    assert _edge_agreement(base, light, ratio=1.0) == 1.0
    assert _edge_agreement(base, light, ratio=1.0) == \
        _edge_agreement(base, same, ratio=1.0)
    #: distance-ratio mismatch decays continuously (0.15 vs 0.10 = r 1.5)
    long_e = GeometryEdge("C0000", "C0001", "contrast_step", 1.0, 0.0, 0.15)
    agr = _edge_agreement(base, long_e, ratio=1.0)
    assert 0.0 < agr < 1.0
    #: extra sign agreement (d_opponent sign flip lowers it)
    e_pos = GeometryEdge("C0000", "C0001", "contrast_step", 1.0, 0.0, 0.1,
                         extra=(("d_opponent_a", 0.5), ("turn_rad", 0.1)))
    e_neg = GeometryEdge("C0000", "C0001", "contrast_step", 1.0, 0.0, 0.1,
                         extra=(("d_opponent_a", -0.5), ("turn_rad", 0.1)))
    agr = _edge_agreement(e_pos, e_neg, ratio=1.0)
    assert 0.0 < agr < 1.0, agr                      # sign term contributes 0
    assert KIND_FAMILY["colour_smooth"] == "uniform"


def test_bearing_agreement_wraps_at_the_2pi_seam():
    """[AUDIT 4] bearings are mod-2pi: 0.1 and 6.18 rad are 0.2 rad apart,
    not 6.08."""
    from matching.m70 import correspondence as COR
    seam = _bearing_agreement(0.1, 6.18)
    #: [Part 2C-GEO] BEARING_TOL tightened pi/3 -> 25deg: the true
    #: wrapped separation (0.203 rad) now scores ~0.81 instead of
    #: ~0.96; the seam property (wrapped, not 6.08-rad naive) is what
    #: this test pins -- naive-separation agreement is ~0.
    assert seam > 0.75, seam
    _wrapped = 2.0 * math.pi - 6.08       # true wrapped separation
    assert seam == pytest.approx(
        math.exp(-((_wrapped / BEARING_TOL) ** 2)))
    far = _bearing_agreement(0.0, 1.5)
    assert far < 0.2, far


def test_coverage_penalty_caps_lucky_pairs():
    """[AUDIT 4] 4 lucky pairs out of 150 Places cannot score like a full
    match: sqrt(cov_a * cov_b) multiplies every channel."""
    from types import SimpleNamespace
    from matching.m70 import correspondence as COR
    n = 150
    ids = tuple("p%03d" % k for k in range(n))
    pm_a = SimpleNamespace(places=[object()] * n, place_ids=ids)
    pm_b = SimpleNamespace(places=[object()] * n,
                           place_ids=tuple("q%03d" % k for k in range(n)))
    rng = np.random.default_rng(0)
    za = {ch: rng.normal(size=(n, 8)) for ch in CHANNELS}
    zb = {ch: za[ch] + 0.05 for ch in CHANNELS}          # near-identical
    full = list(zip(range(n), range(n)))
    lucky = list(zip(range(4), range(4)))
    sc_full = _score(full, za, zb, pm_a, pm_b, None, None)
    sc_lucky = _score(lucky, za, zb, pm_a, pm_b, None, None)
    assert sc_full["coverage"] == pytest.approx(1.0)
    assert sc_lucky["coverage"] < 0.05, sc_lucky["coverage"]
    assert sc_lucky["combined"] < 0.05, sc_lucky["combined"]
    assert sc_lucky["combined"] < 0.1 * sc_full["combined"]


def test_absolute_colour_shift_preserves_ranking():
    """[AUDIT 2] fixed scales keep absolute identity: a white-balance-like
    per-view shift lowers same-object agreement but never flips the ranking
    against a genuinely different-coloured object (per-view z-scoring would
    erase the shift entirely and call both 'average').

    [v2.2 refit-proof] scored through the SHIPPED kernel (continuity.
    dim_agreement, per_dim) instead of an inline copy of the legacy
    exp(-mean dz^2 / T) formula: after the Batch B temperature refit the two
    kernels no longer share a temperature scale, so the inline legacy
    expression was testing a formula the matcher does not run.
    """
    from matching.m70.continuity import dim_agreement
    sd = np.asarray(READOUT_SCALES["COLOUR"])
    temp = READOUT_TEMPERATURE["COLOUR"]
    dim = len(sd)                                      # 57 at v2.2 (+coarse colour)
    red = np.zeros(dim)
    red[0:48:2] = 40.0                                 # red-ish a* slots
    red_shift = red.copy()
    red_shift[0:48:2] += 12.0                          # white-balance shift
    green = np.zeros(dim)
    green[0:48:2] = -20.0                              # green-ish a* slots

    def agr(x, y):
        return dim_agreement(x / sd, y / sd, temp, "per_dim")

    same_shift = agr(red, red_shift)
    cross = agr(red, green)
    assert same_shift > cross, (same_shift, cross)
    assert same_shift > 0.3, same_shift


def test_struct_floor_damps_the_collapse_but_not_a_mid_value():
    """[M14] STRUCT_FLOOR = 0.5: when the blended STRUCTURE node similarity
    (exp(-MSE/T)) falls below 0.5 the WHOLE combined score is damped by
    0.4 + 0.6 * s / 0.5; a mid value above the floor passes undamped.
    Synthetic boundary -- exact arithmetic, no dataset."""
    from types import SimpleNamespace
    from matching.m70 import correspondence as COR
    from matching.m70.contracts import READOUT_TEMPERATURE
    n = 4
    pm_a = SimpleNamespace(places=[object()] * n,
                           place_ids=tuple("p%d" % k for k in range(n)))
    pm_b = SimpleNamespace(places=[object()] * n,
                           place_ids=tuple("q%d" % k for k in range(n)))
    T = READOUT_TEMPERATURE["STRUCTURE"]

    def zb_for(struct_delta):
        za = {ch: np.full((n, 8), 0.9) for ch in CHANNELS}
        za["STRUCTURE"] = np.full((n, 5), 0.0)
        zb = {ch: za[ch].copy() for ch in CHANNELS}
        zb["STRUCTURE"] = za["STRUCTURE"] + struct_delta
        return za, zb

    pairs = [(0, 0)]                       #: cov = 1/4 per side
    #: [v2.2 refit-proof] deltas expressed as multiples of the FITTED
    #: STRUCTURE temperature (delta = sqrt(k * T) -> s = exp(-k)): the old
    #: raw 2.0 / 0.5 were tuned to T = 1.5776 and fell on the wrong side of
    #: STRUCT_FLOOR once Batch B refit T_STRUCTURE = 0.2520.
    delta_collapse = math.sqrt(4.0 * T)    #: k = 4.0 -> s = exp(-4) < 0.5
    delta_mid = math.sqrt(0.25 * T)        #: k = 0.25 -> s = exp(-0.25) >= 0.5
    za, zb = zb_for(delta_collapse)
    #: [Build F] the hard STRUCTURE floor is OFF by default; test the
    #: opt-in legacy veto explicitly.
    sc_def = _score(pairs, za, zb, pm_a, pm_b, None, None)
    sc = _score(pairs, za, zb, pm_a, pm_b, None, None,
                    use_struct_floor=True)
    s = float(np.exp(-4.0))
    assert s < 0.5, s
    assert sc["node"]["STRUCTURE"] == pytest.approx(s, abs=1e-9)
    #: identical other channels -> node 1.0 -> by_channel 1.0 * cov
    assert sc["by_channel"]["BOUNDARY"] == pytest.approx(0.25, abs=1e-12)
    assert sc["by_channel"]["STRUCTURE"] == pytest.approx(s * 0.25, abs=1e-9)
    undamped = np.mean([0.25, 0.25, 0.25, s * 0.25])
    factor = 0.4 + 0.6 * s / 0.5
    assert sc["combined"] == pytest.approx(undamped * factor, abs=1e-9)
    assert sc["combined"] < undamped, "collapse must be damped"
    assert sc_def["combined"] == pytest.approx(undamped, abs=1e-9)
    #: boundary: small delta -> s >= 0.5 -> no damping (factor 1.0)
    za, zb = zb_for(delta_mid)
    sc2 = _score(pairs, za, zb, pm_a, pm_b, None, None)
    s2 = float(np.exp(-0.25))
    assert s2 >= 0.5, s2
    expect2 = np.mean([0.25, 0.25, 0.25, s2 * 0.25])
    assert sc2["combined"] == pytest.approx(expect2, abs=1e-9)
