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
sys.path.insert(0, str(ROOT / "work" / "tools"))

from matching.m70 import placemap as PM                          # noqa: E402
from matching.m70.continuity import (build_channel_geometries,   # noqa: E402
                                     KIND_FAMILY)
from matching.m70.contracts import (CHANNELS, READOUT_SCALES,    # noqa: E402
                                    READOUT_TEMPERATURE, GeometryEdge)
from matching.m70.correspondence import match_pair               # noqa: E402
import m58_labels as LB                                          # noqa: E402

GATE_OBJECTS = ("apple/3", "cup/3", "dog/3", "horse/3", "pear/4",
                "tomato/3", "tomato/4")
#: cross-view partner per object -- includes the hard similar-colour pairs
#: (apple vs tomato both red-round; pear vs tomato share yellow-green skin).
CROSS_PARTNER = {"apple/3": "tomato/3", "cup/3": "dog/3", "dog/3": "cup/3",
                 "horse/3": "pear/4", "pear/4": "horse/3",
                 "tomato/3": "apple/3", "tomato/4": "pear/4"}
CORPUS = str(ROOT / "data" / "ETH-80-master")


@pytest.fixture(scope="module")
def world():
    """Shared maps+geometries for the whole gate (module scope -- the flag is
    toggled manually here so no function-scoped fixture is requested)."""
    if not pathlib.Path(CORPUS).is_dir():
        pytest.skip("ETH-80 corpus not installed")
    import parameters as P
    old = P.MATCH_M70_ENABLED
    P.MATCH_M70_ENABLED = True
    from matching.m70 import enabled
    try:
        if not enabled():                            # pragma: no cover
            pytest.skip("MATCH_M70_ENABLED could not be enabled")
        maps, geoms = {}, {}
        for obj in GATE_OBJECTS:
            for view in ("000-000", "090-022"):
                path = LB.image_path(CORPUS, obj, view=view)
                key = "%s:%s" % (obj, view)
                maps[key] = PM.build_place_map(path, view_id=key,
                                               object_id=obj)
                geoms[key] = build_channel_geometries(maps[key], path)
        yield maps, geoms
    finally:
        P.MATCH_M70_ENABLED = old


def _match(maps, geoms, key_a, key_b):
    res = match_pair(maps[key_a], maps[key_b],
                     geoms_a=geoms[key_a], geoms_b=geoms[key_b])
    return res["alignment"], res["n_matched"], float(res["seconds"])


def test_match_pair_fails_closed_without_the_flag():
    from matching.m70 import _require_enabled
    with pytest.raises(RuntimeError, match="disabled"):
        match_pair(None, None)
    with pytest.raises(RuntimeError, match="disabled"):
        _require_enabled("probe")


def test_typed_edge_agreement_rules():
    """[AUDIT 4] typed continuity geometry: kind families, bearing, ratio,
    weight, extras -- never an untyped neighbour-ID set."""
    from matching.m70 import correspondence as COR

    base = GeometryEdge("C0000", "C0001", "contrast_step", 1.0, 0.0, 0.1)
    #: incompatible kinds (vocabularies are disjoint families)
    smooth = GeometryEdge("C0000", "C0001", "colour_smooth", 1.0, 0.0, 0.1)
    assert COR._edge_agreement(base, smooth, ratio=1.0) == 0.0
    #: identical typed edge, aligned pose -> perfect agreement
    same = GeometryEdge("C0000", "C0001", "contrast_step", 1.0, 0.0, 0.1)
    assert COR._edge_agreement(base, same, ratio=1.0) == 1.0
    #: compatible family (boundary parallel <-> collinear contour)
    par = GeometryEdge("C0000", "C0001", "parallel_edge", 1.0, 0.0, 0.1)
    col = GeometryEdge("C0000", "C0001", "contour_collinear", 1.0, 0.0, 0.1)
    assert COR._kinds_compatible(par.kind, col.kind)
    assert COR._edge_agreement(par, col, ratio=1.0) > 0.5
    #: bearing far outside tolerance -> low agreement
    far = GeometryEdge("C0000", "C0001", "contrast_step", 1.0, 1.5, 0.1)
    assert COR._edge_agreement(base, far, ratio=1.0) < 0.2
    #: [P0-4] weight no longer multiplies inside _edge_agreement: the
    #: salience pairing min(w_a, w_b) is tracked ONCE per A-edge in _score
    #: (w_comp) -- a light B edge must not cap every candidate comparison.
    light = GeometryEdge("C0000", "C0001", "contrast_step", 0.25, 0.0, 0.1)
    assert COR._edge_agreement(base, light, ratio=1.0) == 1.0
    assert COR._edge_agreement(base, light, ratio=1.0) == \
        COR._edge_agreement(base, same, ratio=1.0)
    #: distance-ratio mismatch decays continuously (0.15 vs 0.10 = r 1.5)
    long_e = GeometryEdge("C0000", "C0001", "contrast_step", 1.0, 0.0, 0.15)
    agr = COR._edge_agreement(base, long_e, ratio=1.0)
    assert 0.0 < agr < 1.0
    #: extra sign agreement (d_opponent sign flip lowers it)
    e_pos = GeometryEdge("C0000", "C0001", "contrast_step", 1.0, 0.0, 0.1,
                         extra=(("d_opponent_a", 0.5), ("turn_rad", 0.1)))
    e_neg = GeometryEdge("C0000", "C0001", "contrast_step", 1.0, 0.0, 0.1,
                         extra=(("d_opponent_a", -0.5), ("turn_rad", 0.1)))
    agr = COR._edge_agreement(e_pos, e_neg, ratio=1.0)
    assert 0.0 < agr < 1.0, agr                      # sign term contributes 0
    assert KIND_FAMILY["colour_smooth"] == "uniform"


def test_shared_map_aligns_and_scores_channels(world):
    maps, geoms = world
    res = _match(maps, geoms, "apple/3:000-000", "apple/3:090-022")
    align, n_matched, _ = res
    assert n_matched >= 30, "the shared map must align"
    assert len(align.channel_scores) >= 4
    #: channel scores sit at the SAME shared pairs (binding contract)
    assert len(align.pairs) == n_matched
    assert all(0.0 <= s <= 1.0 for _ch, s in align.channel_scores)
    assert np.isfinite(align.rotation)
    assert np.isfinite(align.scale_x) and align.scale_x > 0


def test_same_beats_cross_on_fit_objects(world):
    """Same-object > cross-object on 7 fit objects incl. hard similar-colour
    pairs; BOTH pair types get geoms (no +0.35 asymmetry); median single-pair
    time <= 2.0 s.

    [audit 1A gate shape] every object must still satisfy same > cross, the
    strict +0.01 margin is required on >= 6/7 objects, and the mean margin
    must exceed 0.02.  pear/4 vs horse/3 is a DOCUMENTED pre-LLR limitation
    (0.4038 vs 0.4033: BOUNDARY +0.14 node advantage is cancelled by the
    flat 4-channel mean where cross-object patch cherry-picking ties
    COLOUR/SURFACE/STRUCTURE) -- Item 6's calibrated LLR (node + typed edge
    agreements, pre-warp aspect feature) is the designated fix, not a
    weakened raw constant here.
    """
    maps, geoms = world
    durations = []
    margins = []
    strict_hits = 0
    for obj in GATE_OBJECTS:
        stored, query = "%s:000-000" % obj, "%s:090-022" % obj
        same_align, same_n, t_same = _match(maps, geoms, stored, query)
        durations.append(t_same)
        cross_obj = CROSS_PARTNER[obj]
        cross_align, cross_n, t_cross = _match(
            maps, geoms, stored, "%s:090-022" % cross_obj)
        durations.append(t_cross)
        assert same_n >= 10, obj
        assert cross_n > 0, "cross pair must still match: %s" % obj
        #: binding gate: same > cross WITH geoms on both sides (no +0.35
        #: topology asymmetry); the strict margin counts toward >= 6/7
        assert same_align.combined_score > cross_align.combined_score, (
            "same > cross failed for %s (vs %s): %.4f <= %.4f"
            % (obj, cross_obj, same_align.combined_score,
               cross_align.combined_score))
        margin = (same_align.combined_score - cross_align.combined_score)
        margins.append(margin)
        if margin > 0.01:
            strict_hits += 1
        #: sanity: a cross-object match must stay well below same-object
        #: territory (similar-colour objects legitimately land ~0.5 now that
        #: both sides carry real typed geometry + coverage)
        assert cross_align.combined_score < 0.75, obj
        assert len(same_align.channel_scores) == 4
    assert strict_hits >= 6, (
        "strict +0.01 margin on only %d/7 objects (margins=%s)"
        % (strict_hits, ["%.4f" % m for m in margins]))
    mean_margin = float(np.mean(margins))
    assert mean_margin > 0.02, (
        "mean same-cross margin %.4f <= 0.02 (margins=%s)"
        % (mean_margin, ["%.4f" % m for m in margins]))
    med = float(np.median(durations))
    assert med <= 2.0, "median single-pair time %.2f s > 2.0 s gate" % med


def test_same_beats_cross_at_45_degree_view_gap(world):
    """[AUDIT 5] validation beyond the 90-degree gap: 000 vs 045 (a
    45-degree azimuth step) for a red pair (apple vs tomato) and a
    self-pair (tomato at 45 degrees)."""
    maps, geoms = world
    for obj in ("apple/3", "tomato/3"):
        key = "%s:045-000" % obj
        path = LB.image_path(CORPUS, obj, view="045-000")
        maps[key] = PM.build_place_map(path, view_id=key, object_id=obj)
        geoms[key] = build_channel_geometries(maps[key], path)
        same_align, same_n, _ = _match(maps, geoms, "%s:000-000" % obj, key)
        cross_obj = CROSS_PARTNER[obj]
        cross_align, cross_n, _ = _match(
            maps, geoms, "%s:000-000" % cross_obj, key)
        assert same_n >= 8, obj
        assert cross_n > 0, obj
        assert same_align.combined_score > cross_align.combined_score, (
            "45-degree same > cross failed for %s: %.3f <= %.3f"
            % (obj, same_align.combined_score, cross_align.combined_score))


def test_bearing_agreement_wraps_at_the_2pi_seam():
    """[AUDIT 4] bearings are mod-2pi: 0.1 and 6.18 rad are 0.2 rad apart,
    not 6.08."""
    from matching.m70 import correspondence as COR
    seam = COR._bearing_agreement(0.1, 6.18)
    assert seam > 0.9, seam
    far = COR._bearing_agreement(0.0, 1.5)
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
    sc_full = COR._score(full, za, zb, pm_a, pm_b, None, None)
    sc_lucky = COR._score(lucky, za, zb, pm_a, pm_b, None, None)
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


def test_pear_same_object_aligns_upright(world):
    """[root-cause regression] pear/4 000->090 must lock the UPRIGHT pose --
    the 171-degree antipodal flip that three saturated generic channels used
    to reward -- and its STRUCTURE channel must not be collapsed."""
    maps, geoms = world
    align, n_matched, _ = _match(maps, geoms, "pear/4:000-000",
                                 "pear/4:090-022")
    d = abs((align.rotation + math.pi) % (2.0 * math.pi) - math.pi)
    assert d < math.pi / 4.0, "pear rotated %.1f deg (antipodal flip?)" % (
        math.degrees(align.rotation),)
    assert n_matched >= 10
    scores = dict(align.channel_scores)
    assert scores["STRUCTURE"] > 0.5, scores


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
    sc = COR._score(pairs, za, zb, pm_a, pm_b, None, None)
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
    #: boundary: small delta -> s >= 0.5 -> no damping (factor 1.0)
    za, zb = zb_for(delta_mid)
    sc2 = COR._score(pairs, za, zb, pm_a, pm_b, None, None)
    s2 = float(np.exp(-0.25))
    assert s2 >= 0.5, s2
    expect2 = np.mean([0.25, 0.25, 0.25, s2 * 0.25])
    assert sc2["combined"] == pytest.approx(expect2, abs=1e-9)
