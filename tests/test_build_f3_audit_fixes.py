"""Build F3 audit fixes #1-#16: focused fast synthetic pins (no ETH-80).

Covers: #1 log-luminance activity (no Weber floor divide), #2 COLOUR
abstention exclusion downstream, #3 border-illuminant abstention +
Lab scale normalisation, #4 bent-beam cocircular sign (arc vs S-bend),
#5 SURFACE decoupled from chromatic DenseNode, #6 `_extra_agreement`
allowlist, #7 continuity (curv gate, mirror-reverse STRUCTURE v2,
`_sample_lab` validity, v2 surface floors), #8 per-view precompute
(wiring + timing), #9 pc_eval cache keys / dustbin candidates /
vote_conflict raw / motif LLR symmetry, #10 `w_cross` + cache key,
#11 linear-light illuminant, #12 motif v2 + bundle3d v1/v2,
#14 selective_clip linear thresholds, #16 texture barrier floor.
(#13 is folded into #2; #15 is documentation-only.)
"""
from __future__ import annotations

import math
import time
import types

import numpy as np
import pytest

from mechanisms.contracts.contracts import CHANNELS
import mechanisms.contracts.contracts as C
import mechanisms.channels_placemap.continuity as CT
import mechanisms.similarity_scoring.correspondence as COR
import mechanisms.channels_placemap.placemap as PM
import mechanisms.similarity_scoring.motifs as MO
from mechanisms.similarity_scoring.correspondence_proposals import _proposal_matrix, _vote_conflict
from mechanisms.similarity_scoring.correspondence_score import _extra_agreement
from mechanisms.channels_placemap.placemap_readouts import surface_activity_map
from mechanisms.channels_placemap.placemap_v2_precompute import _border_illuminant_gains, _rgb_to_lab, _view_precompute


# ------------------------------------------------------------------ #1
def test_surface_activity_is_pure_log_difference_no_floor():
    # log-luminance plane with a step: activity must be the log contrast
    # itself (~log(2) = 0.693 for a 2x step), NOT the old ~20x floor divide.
    grey_sm = np.full((32, 32), math.log(0.01))
    grey_sm[:, 16:] = math.log(0.02)
    act = surface_activity_map(grey_sm, support_r=4.0)
    assert np.isfinite(act).all()
    # away from the step the activity is ~0; at the step it saturates at
    # the log-ratio 0.693 (a pure difference), far below the old ~20x.
    # Gaussian-smoothed step: peak is a fraction of log(2) (pure log
    # difference) -- the old floor-divide read ~20x larger.
    assert 0.2 < float(act.max()) < math.log(2.0)
    assert float(act[:, :2].max()) < 1e-3  # ~0 far from the step


# ------------------------------------------------------------------ #2
#: [Part 3] v1 helpers (were _v2_reads/_v2_map with colour[7]
#: abstention, deleted with v2; sole remaining user is the pc_eval
#: smoke test below).
def _v1_reads(pid, seed=0):
    dims = C.readout_dims_for("v1")
    rng = np.random.default_rng(seed)
    vals = {}
    for ch in CHANNELS:
        sc = np.asarray(C.readout_scales_for("v1")[ch], dtype=float)
        vals[ch] = tuple(float(v) for v in (0.5 + rng.random(dims[ch])) * sc)
    return C.PlaceReadouts(pid, *(vals[ch] for ch in CHANNELS))


def _v1_map(view, reads, coords=None):
    n = len(reads)
    coords = coords or [(10.0 + 9.0 * (k % 4), 12.0 + 9.0 * (k // 4))
                        for k in range(n)]
    places = tuple(
        C.Place("%s:p%03d" % (view, k), view, "o/1", "sample",
                (float(x), float(y)), (20.0, 20.0), 80.0, 0.0, 0.0, 0.0,
                0.0, 3, 8)
        for k, (x, y) in enumerate(coords))
    return C.PlaceMap(view, "o/1", (20.0, 20.0), 80.0, 20.0,
                      places, tuple(reads))


def test_border_illuminant_abstains_on_black_border():
    lin = np.zeros((24, 24, 3))
    lin[6:18, 6:18] = (0.5, 0.2, 0.1)
    gains = _border_illuminant_gains(lin)
    # old code: target/max(means,1e-4) = 0 -> whole image black. Fixed:
    np.testing.assert_allclose(gains, 1.0)
    # a single dead channel also abstains
    lin2 = np.full((24, 24, 3), 0.5)
    lin2[..., 2] = 0.0
    np.testing.assert_allclose(_border_illuminant_gains(lin2), 1.0)


def test_rgb_to_lab_scale_normalisation_is_unified():
    rng = np.random.default_rng(0)
    rgb255 = rng.integers(0, 256, size=(6, 6, 3)).astype(np.uint8)
    for mode in ({}, {"grey_world": True}, {"border_illuminant": True}):
        L1 = _rgb_to_lab(rgb255, **mode)
        L2 = _rgb_to_lab(rgb255.astype(np.float64), **mode)
        L3 = _rgb_to_lab(rgb255.astype(np.float64) / 255.0, **mode)
        for a, b in zip(L1, L2):
            np.testing.assert_allclose(a, b, atol=1e-9)
        for a, b in zip(L1, L3):
            np.testing.assert_allclose(a, b, atol=1e-9)


# ------------------------------------------------------------------ #4
def test_bent_beam_arc_not_beaten_by_s_bend():
    """Cocircular sign audit (probe4 harness): at the curve centre the
    summed (both-direction) bent-beam facilitation of a TRUE circular arc
    must not be beaten by a curvature-flipping S-bend of equal length.
    Measured values (wl=8, R=119.8): arc 18.8865 > S-bend 18.8739 at
    authoring time; if the offset sign were flipped the S-bend would win
    and this pin would catch it."""
    from perception import contour_field as CF

    def make_channels(pts, H, W, n_theta=12):
        ch = np.zeros((n_theta, H, W), dtype=np.float32)
        for x, y, th in pts:
            ix, iy = int(round(x)), int(round(y))
            if 0 <= ix < W and 0 <= iy < H:
                u = (th % math.pi) / math.pi * n_theta
                i0 = int(math.floor(u)) % n_theta
                f = u - math.floor(u)
                ch[i0, iy, ix] += (1 - f)
                ch[(i0 + 1) % n_theta, iy, ix] += f
        return ch

    def arc_pts(R, L=80.0, C=(60.0, 60.0)):
        pts = []
        for s in np.arange(-L / 2, L / 2, 0.25):
            a = s / R
            pts.append((C[0] + R * math.sin(a),
                        C[1] + R - R * math.cos(a), a))
        return pts

    def sbend_pts(R, L=80.0, C=(60.0, 60.0)):
        pts, ds = [], 0.25
        p = np.array(C, float)
        th = 0.0
        pts.append((p[0], p[1], 0.0))
        for k in range(int((L / 2) / ds)):
            th += ds / R
            p = p + np.array([math.cos(th), math.sin(th)]) * ds
            pts.append((p[0], p[1], th))
        p = np.array(C, float)
        pts.append((p[0], p[1], 0.0))
        for k in range(int((L / 2) / ds)):
            s = -(k + 1) * ds
            th = -s / R
            p = p - np.array([math.cos(th), math.sin(th)]) * ds
            pts.append((p[0], p[1], th))
        return pts

    wl = 8.0
    K = int(round(CF._AF_LONGITUDINAL_MULT * wl))
    half = CF._af_fan_half_angle()
    R = K / (2 * half)
    totals = {}
    for name, pts in (("arc", arc_pts(R)), ("sbend", sbend_pts(R))):
        ch = make_channels(pts, 121, 121)
        tot = 0.0
        for d in (+1, -1):
            tgt = np.zeros((121, 121), dtype=np.float32)
            CF._bent_beam(tgt, ch, 0.0, wl, d, 12)
            tot += float(tgt[60, 60])
        totals[name] = tot
    assert totals["arc"] > 0
    assert totals["arc"] >= totals["sbend"]


# ------------------------------------------------------------------ #5
def test_dense_field_luminance_orientation_is_chroma_free():
    import mechanisms.fixed_features.local_difference as LD
    h = w = 40
    # isoluminant red/green vertical stripes: luminance ~flat, chroma step
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :20] = (255, 0, 0)      # linear lum 0.2126
    img[:, 20:] = (0, 148, 0)      # linear lum ~0.297*0.7152 = 0.2124
    field = LD.dense_field(img, scales=(0,))
    assert field.maps.get("activity_lum_0") is not None
    assert field.maps.get("activity_col_0") is not None
    lum = np.asarray(field.maps["activity_lum_0"], dtype=float)
    col = np.asarray(field.maps["activity_col_0"], dtype=float)
    # at the centre seam the chromatic activity dominates; luminance low
    seam = slice(18, 23)
    assert float(col[15:25, seam].mean()) > float(lum[15:25, seam].mean())


# ------------------------------------------------------------------ #6
def test_extra_agreement_allowlist():
    # derived extras are never compared
    assert _extra_agreement(
        {"figure_weight": 1.0}, {"figure_weight": 0.05}) == 0.0
    assert _extra_agreement(
        {"photo_continuity": 1.0}, {"photo_continuity": 0.0}) == 0.0
    assert _extra_agreement(
        {"geom_continuity": 1.0}, {"geom_continuity": 0.0}) == 0.0
    assert _extra_agreement(
        {"long_range": 1.0}, {"long_range": 0.0}) == 0.0
    # both-zero v2 flags are not evidence; a one-sided flag still reads
    assert _extra_agreement(
        {"t_junction": 0.0}, {"t_junction": 0.0}) == 0.0
    assert _extra_agreement(
        {"t_junction": 0.8}, {"t_junction": 0.8}) == pytest.approx(1.0)
    # structural cues still compare (pinned semantics preserved)
    assert _extra_agreement(
        {"reciprocal": 1.0}, {"reciprocal": 1.0}) == pytest.approx(1.0)
    assert _extra_agreement(
        {"reciprocal": 1.0}, {}) == 0.0


# ------------------------------------------------------------------ #7
def test_sample_lab_masks_invalid_pixels():
    L = np.full((5, 5), 50.0)
    A = np.zeros((5, 5))
    B = np.zeros((5, 5))
    A[2, 2] = 100.0  # clipped centre pixel
    valid = np.ones((5, 5), dtype=bool)
    valid[2, 2] = False
    _l, a, _b = CT._sample_lab(L, A, B, 2, 2, valid_col=valid)
    assert a == 0.0  # masked mean excludes the clipped centre
    _l2, a2, _b2 = CT._sample_lab(L, A, B, 2, 2)
    assert a2 == pytest.approx(100.0 / 9.0)


def test_view_precompute_equivalence_and_speed():
    rng = np.random.default_rng(1)
    grey = np.clip(0.2 + 0.05 * rng.random((64, 64)), 0, 1)
    rgb = np.dstack([grey, grey * 0.9, grey * 0.8])
    t0 = time.perf_counter()
    pc = _view_precompute(grey, rgb, 10.0)
    t1 = time.perf_counter() - t0
    assert set(("log_lum_s", "gx_lg", "gy_lg", "mag", "ang0",
                "gx_raw", "gy_raw", "surface_maps",
                "valid", "valid_col")) <= set(pc)
    # per-view precompute must be much cheaper than 20 per-place slice
    # recomputations would be -- sanity: single call << 0.5s on 64x64
    assert t1 < 0.5
    # masked smoothing: a black half must not bleed into the valid half's
    # log_lum_s (masked convolution), values stay finite everywhere.
    grey2 = grey.copy()
    grey2[:, :32] = 0.0
    pc2 = _view_precompute(grey2, rgb, 10.0)
    assert np.isfinite(pc2["log_lum_s"]).all()
    assert float(pc2["valid"][:, :32].sum()) == 0.0


def test_pc_eval_vote_conflict_raw_and_cache_keys():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "pc_eval", Path(__file__).resolve().parents[1]
        / "scripts" / "pc_eval_build_f.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    k1 = mod._places_cache_key("eth_apple_2", "base", 128, None, True, "v1")
    k2 = mod._places_cache_key("eth_apple_2", "base", 256, None, True, "v1")
    assert k1 != k2  # size in key
    dig = mod._code_digests()
    assert dig
    # smoke vote_conflict: raw float mean (0.25 + 0.75)/2 = 0.5, median 0.5
    # (binarised would give rate 1.0/count 2 -- the audited bug)
    views = {}
    # build minimal fake views via _v1_map + run smoke on a stubbed match
    reads_a = [_v1_reads("a:p%03d" % k, seed=40 + k) for k in range(3)]
    pm_a = _v1_map("a", reads_a)
    _pids = tuple(p.place_id for p in pm_a.places)
    vg = mod.ViewGraph(pm_a, {ch: C.ChannelGeometry(ch, "a", _pids, ())
                              for ch in CHANNELS})
    views[("eth_apple_2", "base")] = vg
    views[("eth_apple_2", "rot90")] = vg
    views[("eth_apple_3", "base")] = vg
    views[("eth_apple_3", "rot90")] = vg
    def _fake(vc, v):
        return {"scores": {"by_channel": {ch: v for ch in CHANNELS},
                           "combined": v}, "vote_conflict": vc}
    outs = iter([_fake(0.25, 0.5), _fake(0.75, 0.6),
                 _fake(0.25, 0.5), _fake(0.75, 0.6)])
    orig = mod._match_pair
    mod._match_pair = lambda a, b, llr_profile=None: next(outs)  # type: ignore
    try:
        smoke = mod.smoke_same_category(
            views, {"apple": [Path("2"), Path("3")]}, max_pairs=10)
    finally:
        mod._match_pair = orig  # type: ignore
    assert smoke["vote_conflict_rate"] == pytest.approx(0.5)
    assert smoke["vote_conflict_median"] == pytest.approx(0.5)
    assert smoke["vote_conflict_count"] == 4


def test_pc_eval_motif_llr_symmetric_pairing():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "pc_eval2", Path(__file__).resolve().parents[1]
        / "scripts" / "pc_eval_build_f.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    keys = {
        ("a", "base"): {"k1"}, ("a", "rot90"): {"k1"}, ("a", "warm"): {"k1"},
        ("b", "base"): {"k2"}, ("b", "rot90"): {"k2"}, ("b", "warm"): {"k2"},
    }
    stats = mod.motif_pair_llr(keys)
    # same: 2 objects x 3 view-combos = 6; cross: 1 pair x 3x3 = 9
    assert stats["n_same_pairs"] == 6
    assert stats["n_cross_pairs"] == 9
    assert "rot90:warm|cross" in stats["jaccard_by_viewpair"]


# ------------------------------------------------------------------ #10
def test_w_cross_has_no_w_th_factor():
    import inspect
    from perception import contour_field as CF
    src = inspect.getsource(CF.divisive_normalize)
    assert "w_th * (1.0 - w_co)" not in src
    assert "(1.0 - w_co)" in src


def test_field_cache_key_uses_all_triple_components():
    import inspect
    from perception import contour_field as CF
    src = inspect.getsource(CF.field_from_luminance)
    assert "for comp in v1_triple" in src


# ------------------------------------------------------------------ #11
def test_color_constancy_linear_light_and_scale_unified():
    import mechanisms.fixed_features.filters as F
    # identical content as uint8, float255, float01 -> identical output
    rgb = np.array([[[200, 80, 60], [120, 90, 70]],
                    [[60, 50, 200], [240, 230, 220]]], dtype=np.uint8)
    a = F.color_constancy(rgb, 0.25)
    b = F.color_constancy(rgb.astype(np.float64), 0.25)
    c = F.color_constancy(rgb.astype(np.float64) / 255.0, 0.25)
    np.testing.assert_allclose(a, b, atol=1e-6)
    np.testing.assert_allclose(a, c, atol=1e-6)
    # illuminant estimate is linear-light: pure red brightest half -> [1,0,0]
    est = F.illuminant_estimate(
        np.array([[[255, 0, 0], [0, 145, 0]]], dtype=np.uint8), 0.5)
    np.testing.assert_allclose(est, [1.0, 0.0, 0.0], atol=1e-6)


# ------------------------------------------------------------------ #12
def test_motif_similarity_v1_and_fails_loud_on_mixed():
    #: [Part 3] v1-only: identical v1 motifs score high (appearance not
    #: silently zeroed); mixed-version centres fail loud (v2 dims now
    #: raise in descriptor_version_for_dims).
    dims = C.readout_dims_for("v1")
    ro = tuple(tuple([0.1] * dims[ch]) for ch in CHANNELS)
    m1 = MO.Motif("c1", "blob", ("corner", "corner"), "junction_link",
                  "junction_link", "BOUNDARY", "BOUNDARY", 0.3, 1.2,
                  ("BOUNDARY",), ("k",), ro)
    m2 = MO.Motif("c2", "blob", ("corner", "corner"), "junction_link",
                  "junction_link", "BOUNDARY", "BOUNDARY", 0.3, 1.2,
                  ("BOUNDARY",), ("k",), ro)
    s = MO.motif_similarity(m1, m2)
    assert s > 0.9  # identical v1 motifs: appearance NOT silently zeroed
    rov2 = tuple(tuple([0.1] * d) for d in (17, 8, 10, 24))
    m3 = MO.Motif("c3", "blob", ("corner", "corner"), "junction_link",
                  "junction_link", "BOUNDARY", "BOUNDARY", 0.3, 1.2,
                  ("BOUNDARY",), ("k",), rov2)
    with pytest.raises(ValueError):
        MO.motif_similarity(m1, m3)

def test_bundle3d_accepts_v1_rejects_v2():
    from mechanisms.geometry_3d.bundle3d import PlaceBundle3D

    def mk(version):
        dims = C.readout_dims_for(version)
        kw = {ch.lower(): tuple([0.1] * dims[ch]) for ch in CHANNELS}
        return PlaceBundle3D(pin_id="p1", object_id="o/1", x=1.0, y=2.0,
                             z=None, sigma_z=None, observable_z=False,
                             observable_mask=(True,) * 4,
                             provenance=("t",), rep_count=1,
                             distinct_view_ids=("v0",), **kw)
    b1 = mk("v1")
    assert len(b1.boundary) == C.readout_dims_for("v1")["BOUNDARY"]
    #: [Part 3] v2 slot dims are no longer a descriptor version.
    with pytest.raises(ValueError):
        mk("v2")


# ------------------------------------------------------------------ #14
def test_selective_clip_thresholds_are_linear():
    from mechanisms.fixed_features.filters import srgb_to_linear
    lo = float(srgb_to_linear(np.array([248.0 / 255.0]))[0])
    hi = float(srgb_to_linear(np.array([1.0]))[0])
    assert lo == pytest.approx(0.9393, abs=0.002)
    assert lo < 248.0 / 255.0  # linear value is BELOW the sRGB code value
    assert hi == pytest.approx(1.0)


# ------------------------------------------------------------------ #16
def test_texture_barrier_absolute_floor():
    import mechanisms.enclosure.interior_field as IF
    # flat frame: gradients are float noise far below INTERIOR_EDGE_ABS_MIN
    arr = np.full((16, 16, 3), 0.5)
    out = IF._texture_orientation_barrier(arr)
    assert float(np.max(np.abs(out))) == 0.0 or \
        float(np.max(np.abs(out))) < 0.05


# ================================================================ Build F3b
# [Part 3] the v2-abstention tests/helpers that lived here were deleted
# with v2 (no abstention flag exists on v1 readouts); the proposal-
# matrix test below is version-agnostic and stays.

def test_f3b_proposal_matrix_ignores_masked_colour():
    scores = np.array([0.9, 0.8, np.nan, 0.7]).reshape(4, 1, 1)
    joint = np.array([[0.5]])
    # linear: mean of finite three
    assert _proposal_matrix(scores, joint, "linear")[0, 0] == \
        pytest.approx((0.9 + 0.8 + 0.7) / 3.0)
    # trimmed: drop lowest finite (0.7), geometric mean of the rest
    assert _proposal_matrix(scores, joint, "trimmed")[0, 0] == \
        pytest.approx(math.sqrt(0.9 * 0.8))
    # joint with NaNs: masked geometric mean (recomputed, not the object)
    pj = _proposal_matrix(scores, joint, "joint")
    assert pj is not joint
    assert pj[0, 0] == pytest.approx((0.9 * 0.8 * 0.7) ** (1.0 / 3.0))
    # finite path preserves the identity contract
    finite_scores = np.array([0.8, 0.8, 0.8, 0.8]).reshape(4, 1, 1)
    assert _proposal_matrix(finite_scores, joint, "joint") is joint
    # never mutates inputs
    assert np.isnan(scores[2, 0, 0])


def test_f3b_vote_conflict_denominator_excludes_removed_colour():
    key = (1, 0, 0)
    others = {ch: key for ch in CHANNELS if ch != "COLOUR"}
    # COLOUR removed entirely (no valid pairs -> no vote): denominator 3
    assert _vote_conflict(others, key) == 0.0
    one_bad = dict(others)
    one_bad["STRUCTURE"] = (5, 0, 0)
    assert _vote_conflict(one_bad, key) == pytest.approx(1.0 / 3.0)
    # COLOUR present-but-None still counts as missing (F3b semantics pin)
    present_none = dict(others)
    present_none["COLOUR"] = None
    assert _vote_conflict(present_none, key) == pytest.approx(0.25)


