"""Build K tests.

L2-fix: smoothed PAVA channel LLRs (monotone, bounded, ramped knots,
zero-signal neutrality, legacy default intact).
L3-fix: mean-1.0 normalized enrollment weights (non-degenerate
differentiation, saturation guard, pair-count audit).
L4-fix: reliability_only / smoothed_agreement condition confidence
(no hard zeroing) + the unified non-stacking invariant.
Multi-view benchmark: pool parity constants (verify3d and BAG see the
exact same enrolled view tags per condition, query view never enrolled).
"""
import math

import numpy as np
import pytest

CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")


def _saturated_fixture(seed=0, n_pos=72, n_neg=120):
    """FIT-like saturated channel: positives pile at ~0.97, negatives
    spread ~0.40 -- the Build J tail-detector pathology."""
    rng = np.random.default_rng(seed)
    pos = np.clip(rng.normal(0.97, 0.03, n_pos), 0.0, 1.0)
    neg = np.clip(rng.normal(0.40, 0.12, n_neg), 0.0, 1.0)
    vals = list(pos) + list(neg)
    labs = [True] * n_pos + [False] * n_neg
    objs = ["o%02d" % (i % 24) for i in range(n_pos + n_neg)]
    return vals, labs, objs


# ------------------------------------------------------------------- L2
def test_smoothed_llr_monotone_bounded_and_ramped():
    from matching.m70 import calibration as CAL
    vals, labs, objs = _saturated_fixture()
    legacy = CAL.fit_channel_llr(vals, labs, objs, objs, "COLOUR")
    smooth = CAL.fit_channel_llr(vals, labs, objs, objs, "COLOUR",
                                 smooth=True)
    # monotone knots (LLRCurve also enforces this at construction)
    for c in (legacy, smooth):
        assert all(b >= a - 1e-12 for a, b in zip(c.llr, c.llr[1:]))
    # bounded by the FIT-support-derived cap, and strictly tighter
    # than the legacy cliff on this saturated fixture
    _pc, _sk, cap = CAL._smooth_defaults(labs, None, None, None)
    assert smooth.max_abs <= cap + 1e-9
    assert smooth.max_abs < legacy.max_abs
    # ramped knots: >= 2 intermediate knots strictly between the
    # plateau and the max (legacy steps in a single jump)
    def intermediates(c):
        lo, hi = min(c.llr), max(c.llr)
        span = hi - lo
        return sum(1 for x in c.llr if lo + 0.1 * span < x < hi - 0.1 * span)
    assert intermediates(smooth) >= 2
    assert intermediates(smooth) > intermediates(legacy)
    # smooth interpolation at score time: no 0.01-grid step anywhere
    # near the legacy cliff jump
    grid = np.linspace(0.0, 1.0, 101)

    def max_step(c):
        s = [c.score(x) for x in grid]
        return max(abs(b - a) for a, b in zip(s, s[1:]))
    assert max_step(smooth) < max_step(legacy)
    # mid-range values earn partial credit under the smoothed curve
    # (legacy is still on its negative plateau at 0.55)
    assert smooth.score(0.55) > legacy.score(0.55)


def test_smoothed_llr_zero_signal_neutral_and_legacy_default():
    from matching.m70 import calibration as CAL
    rng = np.random.default_rng(1)
    shared = np.clip(rng.normal(0.5, 0.1, 96), 0, 1)
    vals = list(shared) + list(shared)          # identical distributions
    labs = [True] * 96 + [False] * 96
    objs = ["o%02d" % (i % 16) for i in range(192)]
    sm = CAL.fit_channel_llr(vals, labs, objs, objs, "SURFACE", smooth=True)
    assert sm.max_abs < 0.05                    # chance == ~0
    assert all(abs(sm.score(x)) < 0.05 for x in (0.0, 0.3, 0.5, 0.8, 1.0))
    # single-class input -> exact neutral curve even when smoothed
    dead = CAL.fit_channel_llr(vals, [True] * len(vals), objs, objs,
                               "SURFACE", smooth=True)
    assert dead.max_abs == 0.0 and dead.chance == 0.0
    # legacy default is untouched: unsmoothed fit still cliffs
    v2, l2, o2 = _saturated_fixture()
    leg = CAL.fit_channel_llr(v2, l2, o2, o2, "COLOUR")
    sm2 = CAL.fit_channel_llr(v2, l2, o2, o2, "COLOUR", smooth=True)
    assert leg.max_abs > 2.0 > sm2.max_abs
    # explicit overrides are honoured
    capped = CAL.fit_channel_llr(v2, l2, o2, o2, "COLOUR", smooth=True,
                                 max_abs_llr=0.5)
    assert capped.max_abs <= 0.5 + 1e-9
    with pytest.raises(ValueError):
        CAL.fit_channel_llr(v2, l2, o2, o2, "COLOUR", smooth=True,
                            max_abs_llr=-1.0)


# ------------------------------------------------------------------- L3
def _channel_scores(profile, n, seed, sigma=0.15):
    """Rows of channel agreements with a per-channel signal profile."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        rows.append({ch: float(np.clip(rng.normal(mu, sigma), 0, 1))
                     for ch, mu in profile.items()})
    return rows


def test_l3_mean_one_normalization_and_differentiation():
    from matching.m70 import pipeline as PL
    # object A: BOUNDARY discriminative (gap .18); object B: COLOUR.
    # Other channels gap .06 -- d's stay below the clip so the
    # weights differentiate instead of saturating.
    posA = _channel_scores({ch: 0.85 for ch in CHANNELS}, 40, 10)
    negA = _channel_scores({"BOUNDARY": 0.67, "COLOUR": 0.79,
                            "SURFACE": 0.79, "STRUCTURE": 0.79}, 40, 11)
    posB = _channel_scores({ch: 0.85 for ch in CHANNELS}, 40, 20)
    negB = _channel_scores({"BOUNDARY": 0.79, "COLOUR": 0.67,
                            "SURFACE": 0.79, "STRUCTURE": 0.79}, 40, 21)
    wA = PL.fit_channel_weights_from_scores(posA, negA, mean_normalize=True)
    wB = PL.fit_channel_weights_from_scores(posB, negB, mean_normalize=True)
    for w in (wA, wB):
        vals = [w[ch] for ch in CHANNELS]
        assert abs(float(np.mean(vals)) - 1.0) < 0.02
        assert all(PL.ENROLL_WEIGHT_MIN <= v <= PL.ENROLL_WEIGHT_MAX
                   for v in vals)
    # differentiation follows the object's own discriminative channel
    assert max(wA, key=wA.get) == "BOUNDARY"
    assert max(wB, key=wB.get) == "COLOUR"
    assert float(np.sum([abs(wA[ch] - wB[ch]) for ch in CHANNELS])) > 0.05
    # legacy (unnormalized) means sit off 1.0 -- normalization is the
    # fix.  [Build L / #6] mean_normalize=True is now the DEFAULT;
    # the legacy behaviour is the explicit opt-out.
    wA_leg = PL.fit_channel_weights_from_scores(posA, negA,
                                                mean_normalize=False)
    assert abs(float(np.mean(list(wA_leg.values()))) - 1.0) > 0.02


def test_l3_saturation_guard_and_counts_audit():
    from types import SimpleNamespace as NS
    from matching.m70 import pipeline as PL
    # every channel saturates identically (huge d everywhere): legacy
    # blends to one shared constant; normalized guard -> exact uniform
    pos = _channel_scores({ch: 0.99 for ch in CHANNELS}, 30, 30)
    neg = _channel_scores({ch: 0.01 for ch in CHANNELS}, 30, 31)
    w = PL.fit_channel_weights_from_scores(pos, neg, mean_normalize=True)
    assert all(abs(v - 1.0) < 1e-9 for v in w.values())
    # counts_out reports the ACTUAL scored pair counts per object
    def scorer(a, b):
        if (a.owner, a.tag, b.owner, b.tag) == ("o1", "x", "o1", "y"):
            return None                        # one pos abstention
        same = a.owner == b.owner
        base = 0.85 if same else 0.3
        return {ch: base for ch in CHANNELS}

    def V(owner, tag):
        return NS(owner=owner, tag=tag)

    obj = PL.StoredObject("o1", (V("o1", "x"), V("o1", "y"), V("o1", "z")))
    neg_obj = PL.StoredObject("o2", (V("o2", "x"), V("o2", "y")))
    counts = {}
    PL.fit_stored_object_weights(obj, [neg_obj], scorer=scorer,
                                 counts_out=counts, mean_normalize=True)
    assert counts["n_pos_pairs"] == 3 and counts["n_pos"] == 2
    assert counts["n_neg_pairs"] == 6 and counts["n_neg"] == 6


# ------------------------------------------------------------------- L4
def test_l4_reliability_only_and_smoothed_agreement():
    from matching.m70 import query_weighting as QW
    rel = {ch: 0.8 for ch in CHANNELS}
    # corrupted channel: high spread, low max LLR; clean channel: high
    cohort = [
        {"BOUNDARY": 2.5, "COLOUR": 0.3, "SURFACE": -2.0,
         "STRUCTURE": -0.19},
        {"BOUNDARY": 1.0, "COLOUR": -1.8, "SURFACE": 0.8,
         "STRUCTURE": -0.4},
        {"BOUNDARY": 0.2, "COLOUR": -0.5, "SURFACE": 0.1,
         "STRUCTURE": -0.1},
    ]
    # reliability_only: cohort AND knob are both ignored (K3a)
    conf_rel = QW.condition_confidence(
        rel, cohort_llrs=cohort, knob_scales={ch: 0.05 for ch in CHANNELS},
        mode="reliability_only")
    assert all(abs(conf_rel[ch] - 0.8) < 1e-12 for ch in CHANNELS)
    # smoothed_agreement: weak channels downweighted but never crushed
    conf_sm = QW.condition_confidence(rel, cohort_llrs=cohort,
                                      mode="smoothed_agreement")
    assert conf_sm["BOUNDARY"] > conf_sm["COLOUR"] > 0.0
    # STRUCTURE warm case (max LLR -0.1): legacy cohort mode zeroes it,
    # smoothed mode keeps it well above the floor-scaled value
    conf_leg = QW.condition_confidence(rel, cohort_llrs=cohort)
    assert conf_leg["STRUCTURE"] == 0.0
    assert conf_sm["STRUCTURE"] > 0.3 * rel["STRUCTURE"]
    # clean channel is not crushed by the corrupted ones
    assert conf_sm["BOUNDARY"] > 0.9 * rel["BOUNDARY"]
    # floor is a hard lower bound on the agreement factor
    conf_floor = QW.condition_confidence(
        rel, cohort_llrs=[{ch: -5.0 for ch in CHANNELS}],
        mode="smoothed_agreement")
    assert all(conf_floor[ch] >= 0.15 * rel[ch] - 1e-12 for ch in CHANNELS)
    # unknown mode fails loudly
    with pytest.raises(ValueError):
        QW.condition_confidence(rel, mode="bogus")


def _fake_readouts(n=4):
    rng = np.random.default_rng(0)
    dims = {"boundary": 39, "colour": 57, "surface": 33, "structure": 7}  # [Part 3] v1
    return [type("R", (), {k: rng.normal(size=d)
                            for k, d in dims.items()})()
            for _ in range(n)]


def test_l4_nonstacking_invariant_k3_modes():
    """Unified score with K3a/K3b confidences is EXACTLY the single
    multiplication prior*conf*combo*LLR, and legacy per-channel
    weights (vsim channel_weights / query-self channel_weights)
    cannot move it."""
    from types import SimpleNamespace as NS
    from matching.m70 import calibration as CAL
    from matching.m70 import correspondence as COR
    from matching.m70 import query_weighting as QW
    from matching.m70 import variable_similarity as VS

    curves = {ch: CAL.fit_channel_llr(
        [0.1 + 0.05 * i for i in range(10)] + [0.6 + 0.04 * i
                                               for i in range(10)],
        [False] * 10 + [True] * 10,
        ["o%d" % i for i in range(10)] * 2,
        ["o%d" % i for i in range(10)] * 2, ch, smooth=True)
        for ch in CHANNELS}
    n = 4
    places_a = [NS(anchor=(10.0 * i, 5.0 * i), place_id="a%d" % i,
                   figure_weight=1.0) for i in range(n)]
    places_b = [NS(anchor=(10.0 * i + 1.0, 5.0 * i), place_id="b%d" % i,
                   figure_weight=1.0) for i in range(n)]
    ro_a, ro_b = _fake_readouts(n), _fake_readouts(n)
    for r in ro_a + ro_b:
        r.colour = np.asarray(r.colour, dtype=float)
        r.colour[7] = 0.0
    pm_a = NS(places=places_a, place_ids=[p.place_id for p in places_a],
              readouts=ro_a, extent=100.0)
    pm_b = NS(places=places_b, place_ids=[p.place_id for p in places_b],
              readouts=ro_b, extent=100.0)
    rng = np.random.default_rng(3)
    dims = {"BOUNDARY": 39, "COLOUR": 57, "SURFACE": 33, "STRUCTURE": 7}  # [Part 3] v1
    za = {ch: rng.normal(size=(4, d)) for ch, d in dims.items()}
    zb = {ch: za[ch] + rng.normal(0, 0.3, size=(4, d)) for ch, d in dims.items()}
    zb["COLOUR"][:, 7] = 0.0
    pairs = [(i, i) for i in range(4)]
    prior = {"BOUNDARY": 1.5, "COLOUR": 0.5, "SURFACE": 1.0,
             "STRUCTURE": 0.7}
    combo = {ch: 1.0 for ch in CHANNELS}
    rel = {ch: 0.6 for ch in CHANNELS}
    cohort = [{ch: ({2.0 if ch == "BOUNDARY" else -0.4}) for ch in CHANNELS}]

    def run(conf, vsim=None, qw=None):
        return COR._score(pairs, za, zb, pm_a, pm_b, None, None,
                          vsim=vsim, query_self=qw,
                          vsim_mode=("learned_static" if vsim is not None
                                     else "fixed"),
                          unified_fusion=True, channel_curves=curves,
                          combo_weights=combo, model_prior=prior,
                          condition_confidence=conf)

    p_a = VS.default_params("v1")  # [Part 3] was "v2"
    p_b = VS.VariableSimilarity(
        weights=p_a.weights, tolerances=p_a.tolerances,
        edge_weights=p_a.edge_weights, edge_tolerances=p_a.edge_tolerances,
        channel_weights={"BOUNDARY": 4.0, "COLOUR": 0.0,
                         "SURFACE": 4.0, "STRUCTURE": 0.0},
        mode="fixed", descriptor_version="v1")  # [Part 3] was "v2"

    from dataclasses import replace as _rep
    qw0 = QW._neutral_self_weights(pm_a, "test")

    def fake_qw(mult):
        return _rep(qw0, channel_weights={ch: mult for ch in CHANNELS},
                    reliability=dict(rel))

    for mode in ("reliability_only", "smoothed_agreement"):
        conf = QW.condition_confidence(rel, cohort_llrs=cohort, mode=mode)
        base = run(conf)
        expect_s = COR._unified_channel_sum(
            base["by_channel"], base["fuse_channels"], curves, combo,
            prior, conf)
        assert abs(base["unified_sum"] - expect_s) < 1e-12
        assert abs(base["combined"]
                   - 1.0 / (1.0 + math.exp(-expect_s))) < 1e-12
        # legacy weights cannot stack on top in either K3 mode.
        # [Build L / #3b] the old fixture `vsim(default) == fixed`
        # no longer holds for COLOUR: fixed-mode dim_agreement reads
        # the conf/abstain metadata slots [6, 7], learned_static now
        # masks them -- they are different metrics BY DESIGN.  The
        # non-stacking invariant is therefore asserted directly:
        # rescaling/permuting vsim CHANNEL weights (the legacy
        # stacking path) cannot move the unified combined at all.
        p_a_scaled = VS.VariableSimilarity(
            weights=p_a.weights, tolerances=p_a.tolerances,
            edge_weights=p_a.edge_weights,
            edge_tolerances=p_a.edge_tolerances,
            channel_weights={ch: 4.0 * p_a.channel_weights.get(ch, 1.0)
                             for ch in CHANNELS},
            mode="fixed", descriptor_version="v1")  # [Part 3] was "v2"
        assert run(conf, vsim=p_a)["combined"] == \
            run(conf, vsim=p_a_scaled)["combined"]
        assert run(conf, vsim=p_b)["combined"] == \
            run(conf, vsim=p_a)["combined"]
        assert run(conf, qw=fake_qw(4.0))["combined"] == base["combined"]
        assert run(conf, qw=fake_qw(0.25))["combined"] == base["combined"]


# ------------------------------------------------- multi-view pool parity
def test_multiview_pool_parity_constants():
    """verify3d and multi-view BAG must see the EXACT same enrolled
    view pool per condition, and the query view is never enrolled."""
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "pc_eval_build_k", str(root / "scripts" / "pc_eval_build_k.py"))
    K = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(K)
    conds = K.MV_CONDITIONS
    assert set(conds) == {"interpolation", "extrapolation_4view",
                          "wide_delta90"}
    interp = conds["interpolation"]
    assert interp["query_tag"] == "045-000"
    assert set(interp["pool_tags"]) == {"000-000", "022-000", "068-000",
                                        "090-000"}
    assert interp["query_tag"] not in interp["pool_tags"]
    extrap = conds["extrapolation_4view"]
    assert extrap["query_tag"] == "090-000"
    assert set(extrap["pool_tags"]) == {"000-000", "022-000", "045-000",
                                        "068-000"}
    assert extrap["query_tag"] not in extrap["pool_tags"]
    wide = conds["wide_delta90"]
    assert wide["query_tag"] == "090-000"
    assert set(wide["pool_tags"]) == {"000-000"}     # NO 022/045/068 leak
    for c in conds.values():
        assert len(set(c["pool_tags"])) == len(c["pool_tags"])
    # the BAG pool helper reads exactly the same tag set verify uses
    assert K._pool_tags("interpolation") == tuple(interp["pool_tags"])
    assert K._pool_tags("wide_delta90") == ("000-000",)
