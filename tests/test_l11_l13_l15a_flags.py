"""L11 / L13 / L15a (last positive roadmap links, opt-in).

All three features ship behind separate flags defaulting OFF:
  * L11 ``enable_anisotropic_kp`` -- keypoint dim + anisotropic
    covariance side-car (deform step, correspondence _refine,
    memory-attention greedy pairs).  Pixel units everywhere; a
    huge variance never divides a distance away.
  * L13 ``enable_amodal_bridges`` -- flank-material + T-junction
    amodal bridge candidates in chain formation.  Metadata ONLY:
    never merged into the raw chains.
  * L15a ``enable_instant_cut_set`` -- DeformGraph.cut_by_labels on
    confirmed splits (runner Site A 2D / Site B stage-2).

These are targeted fast unit tests only (no build_r, no traces).
"""
from __future__ import annotations

import inspect
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

# ---------------------------------------------------------------- helpers

def _grid_graph(spacing_frac=0.4):
    """Two rows of 7 points along x (edge direction = x)."""
    from p6ext.deform import DeformGraph
    from p6ext.projectors import Ortho
    pts = {}
    k = 0
    for y in (0.0, 20.0):
        for x in range(0, 61, 10):
            pts[k] = np.array([float(x), y, 0.0])
            k += 1
    g = DeformGraph(Ortho(1.0), spacing_frac=spacing_frac)
    g.build(pts)
    return g, pts


def _max_edge_strain(g):
    pos = g.positions()
    mx = 0.0
    for (i, j) in g._pairs():
        a, b = g.ids[i], g.ids[j]
        r0 = float(np.linalg.norm(g.rest[a] - g.rest[b]))
        r1 = float(np.linalg.norm(pos[a] - pos[b]))
        mx = max(mx, abs(r1 - r0) / max(r0, 1e-9))
    return mx


def _arc_peaks():
    peaks = []
    for xs in (range(10, 41, 5), range(70, 101, 5)):
        for x in xs:
            peaks.append({
                "x": x,
                "y": int(round(60.0 + 0.004 * (x - 55) ** 2)),
                "theta": math.atan2(2.0 * 0.004 * (x - 55), 1.0),
            })
    return peaks


def _arc_channels(mismatch=False):
    lum = np.empty((120, 120))
    lum[:60, :] = 50.0
    lum[60:, :] = 200.0
    if mismatch:  # flank step REVERSED on the right piece
        lum[:60, 55:] = 200.0
        lum[60:, 55:] = 50.0
    z = np.zeros_like(lum)
    return {"lum": lum, "rg": z.copy(), "by": z.copy()}


def _amodal(cands, a=None, b=None):
    out = [c for c in cands if c.get("kind") == "amodal_bridge"]
    if a is not None:
        out = [c for c in out if c["a"] == a and c["b"] == b]
    return out


def _fake_pm(anchors, tag):
    from matching.m70.contracts import CHANNELS, READOUT_DIMS
    places = [NS(anchor=tuple(a), place_id="%s%d" % (tag, i))
              for i, a in enumerate(anchors)]
    reads = tuple(
        NS(**{ch.lower(): tuple([0.1] * READOUT_DIMS[ch])
              for ch in CHANNELS}) for _ in anchors)
    return NS(places=places, readouts=reads,
              place_ids=[p.place_id for p in places],
              support_radius=20.0, extent=200.0)


# ------------------------------------------------------------ flags default

def test_all_new_flags_default_false():
    from matching.m70 import correspondence as COR
    from perception.chain_formation import (_find_bridges, form_chains,
                                            form_chains_detailed)
    from p6ext import memory_attention as MA
    from p6ext.deform import DeformGraph
    from p6ext.memory_attention import PlaceSnapshot
    from p6ext.runner import Stage1Runner

    def _p(fn, name):
        return inspect.signature(fn).parameters[name]

    # L11 surfaces
    assert _p(DeformGraph.step, "enable_anisotropic_kp").default is False
    assert _p(DeformGraph.step, "aniso_meta").default is None
    assert _p(COR.match_pair, "enable_anisotropic_kp").default is False
    assert _p(COR.match_pair, "kp_meta_a").default is None
    assert _p(COR._refine, "enable_anisotropic_kp").default is False
    assert _p(COR._refine, "kp_meta_a").default is None
    assert _p(MA.score_against, "enable_anisotropic_kp").default is False
    assert _p(MA._greedy_pairs, "enable_anisotropic_kp").default is False
    assert _p(MA._greedy_pairs, "aniso_meta").default is None
    snap = PlaceSnapshot(np.zeros((0, 2)), {}, 1.0, False)
    assert snap.aniso_meta is None
    # L13 surfaces (the ordinary form_chains wrapper stays untouched)
    assert _p(form_chains_detailed,
              "enable_amodal_bridges").default is False
    assert _p(form_chains_detailed, "channels").default is None
    assert _p(form_chains_detailed, "t_junctions").default is None
    assert _p(_find_bridges, "enable_amodal_bridges").default is False
    assert "enable_amodal_bridges" not in \
        inspect.signature(form_chains).parameters
    # runner flags
    init = inspect.signature(Stage1Runner.__init__).parameters
    for name in ("enable_anisotropic_kp", "enable_amodal_bridges",
                 "enable_instant_cut_set"):
        assert init[name].default is False, name
    r = Stage1Runner([])
    assert r.enable_anisotropic_kp is False
    assert r.enable_amodal_bridges is False
    assert r.enable_instant_cut_set is False


# ------------------------------------------------------------------- L11

def test_aniso_param_laws_and_fallbacks():
    from matching.m70 import correspondence as COR
    from p6ext import memory_attention as MA
    from p6ext.deform import _aniso_params as deform_params

    # dim 1: fixed 1/sqrt(10) ratio whatever the variances say.
    # [L11 audit fix] sigma_n = sigma_px * max(1, sqrt(var/ref_var)),
    # ref_var = 0.25: var_across == ref_var is the neutral point.
    (_n, _t, sn, st) = deform_params((math.pi / 2, 0.25, 1.0, 1), 1.0)
    assert sn == pytest.approx(1.0)                    # sqrt(.25/.25) = 1
    assert st / sn == pytest.approx(math.sqrt(10.0), rel=1e-12)  # 1/ratio
    # dim 2: ratio from the variance pair; sigma_n widened by var.
    (_n, _t, sn, st) = deform_params((0.0, 4.0, 1.0, 2), 1.0)
    assert sn == pytest.approx(4.0)                    # sqrt(4/.25) = 4
    assert st / sn == pytest.approx(1.0)               # sqrt(4/1) clipped
    (_n, _t, sn, st) = deform_params((0.0, 0.25, 1.0, 2), 1.0)
    assert st / sn == pytest.approx(2.0)
    # Degenerate var_across = 0 corner: ratio clamps at the dim-1
    # floor 1/sqrt(10) in ALL THREE files (never the old 1e-3).
    (_n, _t, _sn, st) = deform_params((0.0, 0.0, 1.0, 2), 1.0)
    assert st / _sn == pytest.approx(math.sqrt(10.0), rel=1e-12)
    # correspondence/memory share the same ratio law.
    for fn in (COR._aniso_params, MA._aniso_params):
        assert fn((0.3, 0.25, 1.0, 1))[2] == \
            pytest.approx(1.0 / math.sqrt(10.0), rel=1e-12)
        assert fn((0.3, 0.25, 1.0, 2))[2] == pytest.approx(0.5)
        assert fn((0.3, 9.0, 1.0, 2))[2] == pytest.approx(1.0)  # clip
        assert fn((0.3, 0.0, 1.0, 2))[2] == \
            pytest.approx(1.0 / math.sqrt(10.0), rel=1e-12)  # floor
    # isotropic fallbacks: missing / malformed / non-finite /
    # negative / dim not in (1, 2).
    for bad in (None, (0.0, 1.0), (0.0, 1.0, 1.0, 3),
                (0.0, float("nan"), 1.0, 1), (0.0, -1.0, 1.0, 1),
                (float("inf"), 1.0, 1.0, 2), "nope"):
        assert deform_params(bad, 1.0) is None, bad
        assert COR._aniso_params(bad) is None, bad
        assert MA._aniso_params(bad) is None, bad
    # pixel-unit distances: parallel (tangent) dim-1 displacement is
    # discounted; a HUGE var_across does NOT shrink anything.
    meta = (math.pi / 2, 0.25, 1.0, 1)      # normal = y, tangent = x
    assert COR._aniso_d_tilde((10.0, 0.0), meta) == \
        pytest.approx(10.0 / math.sqrt(10.0))
    assert COR._aniso_d_tilde((0.0, 10.0), meta) == pytest.approx(10.0)
    assert MA._aniso_distance((10.0, 0.0), meta) == \
        pytest.approx(10.0 / math.sqrt(10.0))
    huge = (math.pi / 2, 1e6, 1e6, 2)
    assert COR._aniso_d_tilde((0.0, 0.5), huge) == pytest.approx(0.5)
    assert COR._aniso_d_tilde((8.0, 0.0), huge) == pytest.approx(8.0)
    assert MA._aniso_distance((0.0, 0.5), huge) == pytest.approx(0.5)


def test_deform_flags_off_bit_identical():
    meta = {i: (math.pi / 2, 0.25, 1.0, 1) for i in range(14)}
    results = []
    for kw in (dict(),
               dict(aniso_meta=meta, enable_anisotropic_kp=False),
               dict(enable_anisotropic_kp=True)):   # on, but no meta
        g, pts = _grid_graph()
        obs = {i: (np.array([p[0] + (8.0 if p[0] >= 30 else 0.0),
                             p[1]]), 1.0)
               for i, p in pts.items()}
        pos, _info = g.step(obs, **kw)
        results.append((pos, set(g.cut_set), dict(g.count)))
    for pos, cut, count in results[1:]:
        assert cut == results[0][1] and count == results[0][2]
        assert set(pos) == set(results[0][0])
        for k in pos:
            assert np.array_equal(pos[k], results[0][0][k])


def test_deform_dim1_less_strain_no_false_tear_and_attenuation():
    # Hinge slide ALONG the edge direction (x): a dim-1 (edge)
    # keypoint localises along-edge poorly, so the data term there
    # is weak (sigma_t = sqrt(10) * sigma_n): the graph should
    # strain LESS than the dim-2 (corner, var ratio 1) graph and
    # must not tear falsely.
    strains = {}
    for name, meta in (
            ("dim1", {i: (math.pi / 2, 0.25, 1.0, 1) for i in range(14)}),
            ("dim2", {i: (math.pi / 2, 1.0, 1.0, 2) for i in range(14)})):
        g, pts = _grid_graph()
        obs = {i: (np.array([p[0] + (8.0 if p[0] >= 30 else 0.0),
                             p[1]]), 1.0)
               for i, p in pts.items()}
        for _ in range(5):
            g.step(obs, aniso_meta=meta, enable_anisotropic_kp=True)
        strains[name] = _max_edge_strain(g)
        assert g.cut_set == set(), (name, g.cut_set)  # no false tear
    assert strains["dim1"] < 0.8 * strains["dim2"], strains
    # Uniform along-edge shift: dim-1 follows it LESS (prior wins).
    dxs = {}
    for name, meta in (("iso", None),
                       ("dim1", {i: (math.pi / 2, 0.25, 1.0, 1)
                                 for i in range(14)})):
        g, pts = _grid_graph()
        obs = {i: (np.array([p[0] + 8.0, p[1]]), 1.0)
               for i, p in pts.items()}
        pos, _ = g.step(obs, aniso_meta=meta,
                        enable_anisotropic_kp=meta is not None)
        dxs[name] = float(np.mean([pos[i][0] - pts[i][0] for i in pts]))
    assert dxs["dim1"] < dxs["iso"], dxs


def test_refine_flags_off_identical_and_parallel_preference():
    from matching.m70 import correspondence as COR
    A = [(50., 50.), (20., 20.), (80., 20.), (20., 80.), (80., 80.),
         (50., 20.), (20., 50.), (80., 50.), (50., 80.)]
    # B[8] = across-near (10px in +y), B[9] = parallel-near (+10px x)
    B = [tuple(a) for a in A[1:]] + [(50., 60.), (60., 50.)]
    pa, pb = _fake_pm(A, "a"), _fake_pm(B, "b")
    ca = np.mean(A, axis=0)
    pbxy = np.array(B, float)
    meta = [None] * len(A)
    meta[0] = (math.pi / 2, 0.25, 1.0, 1)   # A0: edge, tangent = x
    pairs_off, A_off, t_off = COR._refine(
        pa, pb, np.eye(2), ca.copy(), ca, pbxy)
    pairs_off2, A_off2, t_off2 = COR._refine(
        pa, pb, np.eye(2), ca.copy(), ca, pbxy,
        enable_anisotropic_kp=False, kp_meta_a=meta)
    assert pairs_off == pairs_off2
    assert np.array_equal(A_off, A_off2) and np.array_equal(t_off, t_off2)
    assert dict(pairs_off)[0] == 8            # tie -> first candidate
    pairs_on, _A_on, _t_on = COR._refine(
        pa, pb, np.eye(2), ca.copy(), ca, pbxy,
        enable_anisotropic_kp=True, kp_meta_a=meta)
    assert dict(pairs_on)[0] == 9             # parallel dim-1 preferred
    # Huge var_across must not beat an exact 0.5px candidate (pixel
    # units, no /sigma_n): B[8] is 0.5px away, B[9] is 8px along.
    B2 = [tuple(a) for a in A[1:]] + [(50., 50.5), (58., 50.)]
    pb2 = _fake_pm(B2, "b")
    meta_huge = [None] * len(A)
    meta_huge[0] = (math.pi / 2, 1e6, 1e6, 2)
    pairs_h, _Ah, _th = COR._refine(
        pa, pb2, np.eye(2), ca.copy(), ca, np.array(B2, float),
        enable_anisotropic_kp=True, kp_meta_a=meta_huge)
    assert dict(pairs_h)[0] == 8


def test_memory_greedy_pairs_and_score_against_flags():
    import math as _math
    from p6ext.memory_attention import (AttentionConfig, PlaceSnapshot,
                                        _greedy_pairs, score_against,
                                        snapshot_from_pm)
    ref = np.array([[0., 0.], [100., 0.]])
    cand = np.array([[0., 10.], [10., 0.], [100., 0.5]])
    meta = [(_math.pi / 2, 0.25, 1.0, 1), None]
    ri_off, ci_off = _greedy_pairs(ref, cand, 15.0)
    ri_off2, ci_off2 = _greedy_pairs(
        ref, cand, 15.0, aniso_meta=meta, enable_anisotropic_kp=False)
    assert np.array_equal(ri_off, ri_off2)
    assert np.array_equal(ci_off, ci_off2)
    assert dict(zip(ri_off.tolist(), ci_off.tolist()))[0] == 0
    ri_on, ci_on = _greedy_pairs(ref, cand, 15.0, aniso_meta=meta,
                                 enable_anisotropic_kp=True)
    # same KD-tree radius/sort keys, d_tilde in the ref frame:
    # the parallel candidate (d_tilde 10/sqrt(10)) now wins row 0.
    assert dict(zip(ri_on.tolist(), ci_on.tolist()))[0] == 1
    # score_against: flag off identical even with meta attached;
    # snapshot_from_pm leaves the side-car None (no descriptor
    # mutation -- the field is written by no factory here).
    rng = np.random.default_rng(0)
    from p6ext.memory_attention import DESCRIPTOR_CUES

    def snap(anchors, base, ameta=None):
        mats = {c: base[c] + rng.normal(0, 0.01, (len(anchors), 4))
                for c in DESCRIPTOR_CUES}
        return PlaceSnapshot(np.asarray(anchors, float), mats, 10.0,
                             True, aniso_meta=ameta)

    anchors = [(20. * (i % 5), 20. * (i // 5)) for i in range(12)]
    base = {c: rng.normal(size=(1, 4)) for c in DESCRIPTOR_CUES}
    ref_s = snap(anchors, base,
                 ameta=[(math.pi / 2, 0.25, 1.0, 1)] * len(anchors))
    cand_s = snap([(x + 1, y) for x, y in anchors], base)
    cfg = AttentionConfig()
    s_off = score_against(ref_s, cand_s, cfg)
    s_off2 = score_against(ref_s, cand_s, cfg,
                           enable_anisotropic_kp=False)
    assert s_off.cue_scores == s_off2.cue_scores
    assert np.array_equal(s_off.cand_idx, s_off2.cand_idx)
    assert np.array_equal(s_off.ref_idx, s_off2.ref_idx)
    s_on = score_against(ref_s, cand_s, cfg, enable_anisotropic_kp=True)
    assert s_on.n_matched >= cfg.min_pairs

    from matching.m70.contracts import READOUT_DIMS, PlaceReadouts
    places = [NS(anchor=a) for a in anchors]
    reads = [PlaceReadouts("p%d" % i, *(
        tuple([0.1] * READOUT_DIMS[ch])
        for ch in ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")))
        for i in range(len(anchors))]
    pm = NS(places=places, readouts=reads, support_radius=9.0)
    assert snapshot_from_pm(pm, True, cfg).aniso_meta is None


def test_keypoint_sidecar_and_runner_extraction():
    from lenses.keypoints import Keypoint, aniso_meta_of, detect
    # Edge keypoints store tangent theta; the side-car reports the
    # NORMAL angle with var_x/var_y as (across, along).
    kp = Keypoint("edge", 10.0, 10.0, 1.0, 0.5, 0.5, 1.0,
                  0.2, 0.8, 1)
    th, va, vl, dim = aniso_meta_of(kp)
    assert th == pytest.approx(0.5 - math.pi / 2)
    assert (va, vl, dim) == (0.2, 0.8, 1)

    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(0)
    base = gaussian_filter(rng.normal(128, 40, (96, 96)), 1.0)
    yy, xx = np.mgrid[0:96, 0:96]
    img = np.clip(base + 80 * np.exp(-(((xx - 48) ** 2
                                        + (yy - 48) ** 2) / 400.0)),
                  0, 255)
    rgb = np.repeat(img[:, :, None], 3, axis=2).astype(np.uint8)
    edge_kps = [p for p in detect(rgb) if p.dim == 1]
    assert edge_kps
    p0 = edge_kps[0]

    from p6ext.runner import Stage1Runner
    r = Stage1Runner([])
    r._image = rgb
    obs = {"tid": (np.array([p0.x, p0.y]), 1.0)}
    got = r._kp_aniso_for_obs(obs, 20.0)     # tol = 0.5*20 = 10px
    assert got is not None and set(got) == {"tid"}
    assert got["tid"][3] == 1
    assert got["tid"] == pytest.approx(aniso_meta_of(p0))
    # A point > tol from EVERY detected keypoint: no attachment.
    all_kps = detect(rgb)
    far_xy = None
    for gy in range(4, 96, 8):
        for gx in range(4, 96, 8):
            if min(math.hypot(p.x - gx, p.y - gy)
                   for p in all_kps) > 4.0:
                far_xy = (float(gx), float(gy))
                break
        if far_xy is not None:
            break
    assert far_xy is not None
    obs_far = {"tid": (np.array(far_xy), 1.0)}
    assert r._kp_aniso_for_obs(obs_far, 4.0) is None   # tol = 2px


# ------------------------------------------------------------------- L13

def test_l13_amodal_metadata_only_and_gates():
    from perception.chain_formation import (LAST_BRIDGE_CANDIDATES,
                                            form_chains_detailed)
    import perception.chain_formation as CF
    peaks = _arc_peaks()
    ch_off, acc_off = form_chains_detailed(peaks, None, 10.0)
    assert _amodal(CF.LAST_BRIDGE_CANDIDATES) == []     # flag off: none
    ch_on, acc_on = form_chains_detailed(
        peaks, None, 10.0, enable_amodal_bridges=True,
        channels=_arc_channels())
    # Raw chains and legacy accepted bridges are EXACTLY the
    # flag-off output: amodal candidates never merge/overwrite.
    assert ch_on == ch_off and acc_on == acc_off
    assert len(ch_on) == 2
    assert all(6 not in c[0] or 7 not in c[0] for c in ch_on)
    good = _amodal(CF.LAST_BRIDGE_CANDIDATES, 6, 7)
    assert len(good) == 1
    rec = good[0]
    assert rec["accepted"] is True and rec["merged"] is False
    assert rec["reason"] is None and rec["score"] is not None
    assert rec["tangent_grade"] >= 0.5 and rec["flank_grade"] >= 0.5
    # Flank-material mismatch (step reversed across the gap) rejects.
    form_chains_detailed(peaks, None, 10.0, enable_amodal_bridges=True,
                         channels=_arc_channels(mismatch=True))
    bad = _amodal(CF.LAST_BRIDGE_CANDIDATES, 6, 7)
    assert len(bad) == 1 and bad[0]["accepted"] is False
    assert bad[0]["reason"] == "flank_mismatch"
    # No channels: abstain, never accept.
    form_chains_detailed(peaks, None, 10.0, enable_amodal_bridges=True,
                         channels=None)
    ab = _amodal(CF.LAST_BRIDGE_CANDIDATES, 6, 7)
    assert len(ab) == 1 and ab[0]["accepted"] is False
    assert ab[0]["reason"] == "flank_abstain"
    # T-junction verify (safe tuples): [L13 audit fix] contacts
    # within radius of BOTH tips sharing one top region pass; a
    # single near-tip contact no longer verifies anything; far or
    # malformed records reject without raising.  Tips: (40, 61)
    # and (70, 61).
    form_chains_detailed(peaks, None, 10.0, enable_amodal_bridges=True,
                         channels=_arc_channels(),
                         t_junctions=[(0, 1, (40.0, 61.0), 0.9),
                                      (2, 1, (70.0, 61.0), 0.9)])
    tj = _amodal(CF.LAST_BRIDGE_CANDIDATES, 6, 7)
    assert tj[0]["accepted"] is True and tj[0]["t_junction_ok"] is True
    # One-sided contact only: must now REJECT (both tips required).
    form_chains_detailed(peaks, None, 10.0, enable_amodal_bridges=True,
                         channels=_arc_channels(),
                         t_junctions=[(0, 1, (40.0, 61.0), 0.9)])
    tj1 = _amodal(CF.LAST_BRIDGE_CANDIDATES, 6, 7)
    assert tj1[0]["accepted"] is False
    assert tj1[0]["reason"] == "t_junction_mismatch"
    # Split bar (different top regions) with the contact segment
    # PARALLEL to the chord: rejected -- a bar crossing the hidden
    # contour puts its contact segment transversal to the chord.
    form_chains_detailed(peaks, None, 10.0, enable_amodal_bridges=True,
                         channels=_arc_channels(),
                         t_junctions=[(0, 1, (40.0, 61.0), 0.9),
                                      (2, 2, (70.0, 61.0), 0.9)])
    tj2 = _amodal(CF.LAST_BRIDGE_CANDIDATES, 6, 7)
    assert tj2[0]["accepted"] is False
    assert tj2[0]["reason"] == "t_junction_mismatch"
    # [Audit fix] split-bar via explicit tangents: distinct top
    # regions accepted ONLY when both contacts carry tan_top
    # transversal to the (horizontal) chord -- vertical tangents
    # pass, parallel tangents fail closed, one-sided tangents
    # fail closed.
    form_chains_detailed(peaks, None, 10.0, enable_amodal_bridges=True,
                         channels=_arc_channels(),
                         t_junctions=[(0, 1, (40.0, 61.0), 0.9,
                                       math.pi / 2),
                                      (2, 2, (70.0, 61.0), 0.9,
                                       math.pi / 2)])
    tj3 = _amodal(CF.LAST_BRIDGE_CANDIDATES, 6, 7)
    assert tj3[0]["accepted"] is True and tj3[0]["t_junction_ok"] is True
    form_chains_detailed(peaks, None, 10.0, enable_amodal_bridges=True,
                         channels=_arc_channels(),
                         t_junctions=[(0, 1, (40.0, 61.0), 0.9, 0.0),
                                      (2, 2, (70.0, 61.0), 0.9, 0.0)])
    tj4 = _amodal(CF.LAST_BRIDGE_CANDIDATES, 6, 7)
    assert tj4[0]["accepted"] is False
    assert tj4[0]["reason"] == "t_junction_mismatch"
    form_chains_detailed(peaks, None, 10.0, enable_amodal_bridges=True,
                         channels=_arc_channels(),
                         t_junctions=[(0, 1, (40.0, 61.0), 0.9,
                                       math.pi / 2),
                                      (2, 2, (70.0, 61.0), 0.9)])
    tj5 = _amodal(CF.LAST_BRIDGE_CANDIDATES, 6, 7)
    assert tj5[0]["accepted"] is False
    assert tj5[0]["reason"] == "t_junction_mismatch"
    form_chains_detailed(peaks, None, 10.0, enable_amodal_bridges=True,
                         channels=_arc_channels(),
                         t_junctions=[(0, 1, (0.0, 0.0), 0.9),
                                      ("bad",), None, (1, 2, "x", "y")])
    tjb = _amodal(CF.LAST_BRIDGE_CANDIDATES, 6, 7)
    assert tjb[0]["accepted"] is False
    assert tjb[0]["reason"] == "t_junction_mismatch"


def test_l13_tangent_mismatch_rejects():
    from perception.chain_formation import form_chains_detailed
    import perception.chain_formation as CF
    peaks = []
    for x in range(10, 41, 5):        # horizontal piece, theta = 0
        peaks.append({"x": x, "y": 60, "theta": 0.0})
    for y in range(30, 56, 5):        # vertical piece, theta = pi/2
        peaks.append({"x": 70, "y": y, "theta": math.pi / 2})
    form_chains_detailed(peaks, None, 10.0, enable_amodal_bridges=True,
                         channels=_arc_channels())
    recs = _amodal(CF.LAST_BRIDGE_CANDIDATES, 6, 12)
    assert recs and recs[0]["accepted"] is False
    assert recs[0]["reason"] == "tangent_mismatch"


# ------------------------------------------------------------------ L15a

def test_cut_by_labels_standalone():
    g, pts = _grid_graph()
    labels = {i: (0 if pts[i][0] < 30 else 1) for i in pts}
    for e in g._pairs():
        g.count[e] = 3
    added = g.cut_by_labels(labels)
    assert added > 0
    # Every differing-strict-label edge cut, counters reset, reskin
    # applied (edges() now excludes the cut set).
    assert g.cut_set
    for e in g.cut_set:
        assert g.count[e] == 0
    cur = {tuple(int(v) for v in e) for e in g._edges().tolist()}
    assert not (cur & g.cut_set)
    assert len(cur) < len(g._pairs())
    # Idempotent: a second identical call adds nothing new.
    assert g.cut_by_labels(labels) == 0
    # Empty / unbuilt / degenerate graphs abstain.
    from p6ext.deform import DeformGraph
    from p6ext.projectors import Ortho
    assert g.cut_by_labels({}) == 0
    assert g.cut_by_labels(None) == 0
    assert DeformGraph(Ortho(1.0)).cut_by_labels({0: 1}) == 0
    g1, _ = _grid_graph(spacing_frac=10.0)    # single control node
    assert len(g1.G) == 1
    assert g1.cut_by_labels({i: i % 2 for i in range(14)}) == 0
    assert g1.cut_set == set()


def test_cut_by_labels_majority_tie_and_w_fallback():
    # Dynamic node groups from the actual skinning.
    def groups_of(g):
        grp = {}
        for n, pid in enumerate(g.ids):
            grp.setdefault(int(g.I[n, 0]), []).append(pid)
        return grp

    # Strict majority cuts; a 50/50 node abstains.
    g, _pts = _grid_graph()
    grp = groups_of(g)
    big = max(grp, key=lambda nd: len(grp[nd]))
    assert len(grp[big]) >= 3
    nbr = next(j if i == big else i for (i, j) in g._pairs()
               if big in (i, j))
    tie_labels = {}
    half = len(grp[big]) // 2
    for k, pid in enumerate(grp[big][:2 * half]):
        tie_labels[pid] = k % 2        # exact 50/50 on the big node
    for pid in grp[nbr]:
        tie_labels[pid] = 1
    assert g.cut_by_labels(tie_labels) == 0
    assert all(big not in e for e in g.cut_set)

    g, _pts = _grid_graph()
    grp = groups_of(g)
    maj = {pid: 0 for pid in grp[big][:-1]}   # all but one: strict 0
    maj[grp[big][-1]] = 1
    for pid in grp[nbr]:
        maj[pid] = 1
    edge = tuple(sorted((big, nbr)))
    assert g.cut_by_labels(maj) > 0
    assert edge in g.cut_set

    # W-fallback: zero the primary weight of one track so its vote
    # goes to its highest-W remaining skin node.  Without the
    # fallback that node ties (abstains) and the edge survives.
    g, _pts = _grid_graph()
    grp = groups_of(g)
    pairs = {tuple(sorted(e)) for e in g._pairs()}
    chosen = None
    for n in range(len(g.ids)):
        if len(g.I[n]) < 2 or float(g.W[n, 0]) <= 0:
            continue
        prim, fb = int(g.I[n, 0]), int(g.I[n, 1])
        if prim == fb:
            continue
        if len([p for p in grp[prim] if p != g.ids[n]]) >= 1 \
                and len(grp[fb]) >= 2 \
                and tuple(sorted((prim, fb))) in pairs:
            chosen = (n, prim, fb)
            break
    assert chosen is not None
    n, prim, fb = chosen
    g.W[n, 0] = 0.0
    g.W[n, 1] = 1.0
    labels = {g.ids[n]: 0}
    labels[grp[fb][0]] = 0                       # fb: {0: fallback+this, 1: next}
    if len(grp[fb]) > 1:
        labels[grp[fb][1]] = 1
    for pid in grp[prim]:
        if pid != g.ids[n]:
            labels[pid] = 1                      # prim: strict 1
    assert tuple(sorted((prim, fb))) not in g.cut_set
    g.cut_by_labels(labels)
    assert tuple(sorted((prim, fb))) in g.cut_set


def _bent_runner(pts_xy, cut_flag):
    from p6ext.deform import DeformGraph
    from p6ext.projectors import Ortho
    from p6ext.runner import Stage1Runner
    r = Stage1Runner([], enable_rigidity_2d=True,
                     enable_instant_cut_set=cut_flag)
    r.controller.step = lambda obs_list: "t"
    lk_ids = ["t%d" % i for i in range(len(pts_xy))]
    tk_ids = ["tk%d" % i for i in range(len(pts_xy))]
    # TrackIDMap tids (deform rest keys) -> caller LK tids.
    r._lk_by_track2d = {tk_ids[i]: lk_ids[i] for i in range(len(pts_xy))}
    g = DeformGraph(Ortho(1.0), spacing_frac=0.4)
    g.build({tk_ids[i]: np.array([pts_xy[i, 0], pts_xy[i, 1], 0.0])
             for i in range(len(pts_xy))})
    r._deform = g
    return r, g, lk_ids, tk_ids


def test_l15a_site_a_lk_translation_and_t_plus_1():
    from p6ext.deform import DeformGraph  # noqa: F401 (used in helper)
    rng = np.random.default_rng(0)
    x = np.r_[np.linspace(-50, -3, 15), np.linspace(3, 50, 15)]
    base = np.c_[x, rng.uniform(-20, 20, 30)] + 64.0

    def bent(k):
        p = base.copy()
        p[15:, 0] += 8.0 * k
        return p

    img = np.zeros((128, 128, 3), np.uint8)

    def run(cut_flag):
        r, g, lk_ids, tk_ids = _bent_runner(base, cut_flag)
        prev = bent(0)
        cut_at_split = None
        for t in range(0, 5):
            cur = bent(t)
            r.step_frame(image=img, prev_xy=prev, cur_xy=cur,
                         bg_mask=np.zeros(30, bool),
                         tracked_ids=list(lk_ids),
                         view_id="tracked:%d" % t, object_id="part")
            prev = cur
            if t == 4:
                assert r.last_rigidity_2d.split_ready
                cut_at_split = set(g.cut_set)
        return r, g, tk_ids, cut_at_split

    _r_off, g_off, _tk, cut_off = run(False)
    assert cut_off == set() and g_off.cut_set == set()
    _r_on, g_on, tk_ids, cut_on = run(True)
    # LK->TrackIDMap translation hit: cuts exist only if the
    # inverse _lk_by_track2d mapping reached the graph (nothing
    # else in this harness ever touches _deform).
    assert cut_on and g_on.cut_set == cut_on
    # t+1 effect: the cut edges stay excluded from the very next
    # deform step (and cannot instantly rejoin -- join hysteresis
    # needs k_frames of low strain).
    before = set(g_on.cut_set)
    obs = {tk_ids[i]: (bent(5)[i], 1.0) for i in range(30)}
    g_on.step(obs)
    edges_now = {tuple(int(v) for v in e)
                 for e in g_on._edges().tolist()}
    assert not (edges_now & before)
    assert before <= g_on.cut_set


def test_l15a_site_b_stage2_split_cut():
    from p6ext.deform import DeformGraph
    from p6ext.projectors import Ortho
    from p6ext.runner import Stage1Runner

    def run(cut_flag):
        r = Stage1Runner([], enable_stage2=True,
                         enable_instant_cut_set=cut_flag)
        r._image = np.zeros((128, 128, 3), np.uint8)
        r._pm = NS(view_id="v1", object_id="part")
        tids = ["tk%d" % i for i in range(12)]
        canon = {t: np.array([float(i * 10 - 55),
                              float((i % 3) * 10), 0.0])
                 for i, t in enumerate(tids)}
        r._parts["part"] = {"canon": canon, "R_ref": np.eye(3),
                            "t_ref": np.zeros(3), "baseline": 1.0,
                            "cov_ref": {}}
        meas = {t: (NS(anchor=(float(i * 10 + 5), 40.0),
                       figure_weight=1.0), 5.0, None)
                for i, t in enumerate(tids)}
        s = np.array([canon[t][0] for t in tids])
        g = DeformGraph(Ortho(1.0), spacing_frac=0.4)
        g.build(canon)
        r._deform = g
        r._stage2_split("part", tids, s, 0.0, meas)
        return r, g

    r_off, g_off = run(False)
    assert r_off.split_log and g_off.cut_set == set()
    r_on, g_on = run(True)
    assert r_on.split_log and g_on.cut_set
    assert {"part:a", "part:b"} <= set(r_on._parts)


# ------------------------------------------------------- audit fixes

def test_l13_flat_flank_abstains_never_grade_one():
    from perception.chain_formation import _amodal_flank_grade
    # Completely flat flank on every channel: no informative
    # dimension -> None (caller abstains), NEVER grade 1.0 from
    # no evidence.
    v = np.array([100.0, 0.0, 0.0])
    assert _amodal_flank_grade(v, v, v, v) is None
    # One informative dimension still grades (dims 1-2 flat are
    # skipped, dim 0 agrees perfectly here).
    a = np.array([10.0, 5.0, 5.0])
    b = np.array([20.0, 5.0, 5.0])
    out = _amodal_flank_grade(a, b, a, b)
    assert out is not None and out[0] == pytest.approx(1.0)
    # Form-level: uniform channels -> flank_abstain, not accepted.
    from perception.chain_formation import form_chains_detailed
    import perception.chain_formation as CF
    lum = np.full((120, 120), 100.0)
    z = np.zeros_like(lum)
    form_chains_detailed(_arc_peaks(), None, 10.0,
                         enable_amodal_bridges=True,
                         channels={"lum": lum, "rg": z, "by": z})
    ab = _amodal(CF.LAST_BRIDGE_CANDIDATES, 6, 7)
    assert len(ab) == 1 and ab[0]["accepted"] is False
    assert ab[0]["reason"] == "flank_abstain"


def test_l13_flank_tip_steps_back_one_member(monkeypatch):
    import perception.chain_flanks as CFL
    import perception.chain_formation as CF

    def fake(det, anchors, wl, channels):
        # member i (presented order) carries its position in dim 1
        # (dim 0 is luminance -- constant 0 here; the position carrier
        # stays off dim 0 so its mean identifies the kept members).
        # "index" is the presented position, as chain_flank_fields
        # emits it [audit fix 2].
        return {"members": [
            {"index": i,
             "left": np.array([0.0, float(i), 0.0]),
             "right": np.array([0.0, -float(i), 0.0])}
            for i in range(len(det.rho))]}
    monkeypatch.setattr(CFL, "chain_flank_fields", fake)

    def piece(n):
        g = {"xl": [float(i) for i in range(n)], "yl": [0.0] * n}
        tree = [[1] if i == 0 else [n - 2] if i == n - 1
                else [i - 1, i + 1] for i in range(n)]
        return g, tree

    ch = {"lum": np.zeros((4, 16))}
    g, tree = piece(6)
    # >=4 members: step back ONE from the tip (tip at presented
    # position 5 / 0): average positions 1..4, tip excluded.
    left, _r = CF._amodal_flank_tip(g, tree, list(range(6)), 5, 10.0,
                                   ch, tip_last=True)
    assert left[1] == pytest.approx(2.5)      # old [-3:] gave 4.0
    left, _r = CF._amodal_flank_tip(g, tree, list(range(6)), 0, 10.0,
                                    ch, tip_last=False)
    assert left[1] == pytest.approx(2.5)      # old [:3] gave 1.0
    g, tree = piece(3)
    left, _r = CF._amodal_flank_tip(g, tree, [0, 1, 2], 2, 10.0, ch,
                                    tip_last=True)
    assert left[1] == pytest.approx(0.5)      # positions 0,1 (not tip)
    left, _r = CF._amodal_flank_tip(g, tree, [0, 1, 2], 0, 10.0, ch,
                                    tip_last=False)
    assert left[1] == pytest.approx(1.5)      # positions 1,2
    g, tree = piece(2)
    left, _r = CF._amodal_flank_tip(g, tree, [0, 1], 1, 10.0, ch,
                                    tip_last=True)
    assert left[1] == pytest.approx(0.5)      # <=2: fallback to all


def _flank_tip_piece(n=6):
    g = {"xl": [float(i) for i in range(n)], "yl": [0.0] * n}
    tree = [[1] if i == 0 else [n - 2] if i == n - 1
            else [i - 1, i + 1] for i in range(n)]
    return g, tree


def test_l13_flank_tip_dim0_is_luminance_arithmetic_mean(monkeypatch):
    # [Audit-2] dim 0 is LUMINANCE (chain_flanks sample returns
    # (lum, o0, o1)), not an axial angle: values straddling pi
    # average ARITHMETICALLY -- 0.05 and pi-0.05 are two very
    # different luminances whose mean is ~pi/2, not a seam-straddling
    # axis at ~0.
    import math as _math
    import perception.chain_flanks as CFL
    import perception.chain_formation as CF
    ths = [1.57, 0.05, _math.pi - 0.05, 0.05, _math.pi - 0.05, 1.57]

    def fake(det, anchors, wl, channels):
        return {"members": [
            {"index": i,
             "left": np.array([ths[i], float(i), 1.0]),
             "right": np.array([ths[i], float(i), 2.0])}
            for i in range(len(det.rho))]}
    monkeypatch.setattr(CFL, "chain_flank_fields", fake)
    g, tree = _flank_tip_piece(6)
    left, right = CF._amodal_flank_tip(
        g, tree, list(range(6)), 5, 10.0, {"lum": np.zeros((4, 16))},
        tip_last=True)
    # Kept members are presented 1..4 (tip 5 excluded by index).
    assert left[1] == pytest.approx(2.5)
    _want = float(np.mean(ths[1:5]))          # arithmetic, = pi/2
    assert left[0] == pytest.approx(_want)
    assert right[0] == pytest.approx(_want)
    assert left[2] == pytest.approx(1.0) and right[2] == pytest.approx(2.0)


def test_l13_flank_tip_incoherent_values_do_not_abstain(monkeypatch):
    # [Audit-2] luminance values [0, pi/2, 0, pi/2] on the kept members
    # average arithmetically to pi/4 -- there is no circular coherence
    # to lose, so the tip mean exists (the old axial reading abstained).
    import math as _math
    import perception.chain_flanks as CFL
    import perception.chain_formation as CF
    ths = [0.3, 0.0, _math.pi / 2, 0.0, _math.pi / 2, 0.3]

    def fake(det, anchors, wl, channels):
        return {"members": [
            {"index": i,
             "left": np.array([ths[i], float(i), 0.0]),
             "right": np.array([ths[i], float(i), 0.0])}
            for i in range(len(det.rho))]}
    monkeypatch.setattr(CFL, "chain_flank_fields", fake)
    g, tree = _flank_tip_piece(6)
    out = CF._amodal_flank_tip(
        g, tree, list(range(6)), 5, 10.0, {"lum": np.zeros((4, 16))},
        tip_last=True)
    assert out is not None
    left, _r = out
    assert left[0] == pytest.approx(_math.pi / 4)
    assert left[1] == pytest.approx(2.5)


def test_l13_flank_tip_skipped_tip_member_keeps_all(monkeypatch):
    # [Audit fix 2] chain_flank_fields skipped the TIP member
    # (presented index 5 absent): index-based exclusion keeps
    # all 4 nearest survivors (1..4); blind slicing _all[-5:-1]
    # would have dropped the good member at index 4 instead.
    import perception.chain_flanks as CFL
    import perception.chain_formation as CF

    def fake(det, anchors, wl, channels):
        return {"members": [
            {"index": i,
             "left": np.array([0.0, float(i), 0.0]),
             "right": np.array([0.0, float(i), 0.0])}
            for i in range(5)]}          # presented 5 (tip) skipped
    monkeypatch.setattr(CFL, "chain_flank_fields", fake)
    g, tree = _flank_tip_piece(6)
    left, _r = CF._amodal_flank_tip(
        g, tree, list(range(6)), 5, 10.0, {"lum": np.zeros((4, 16))},
        tip_last=True)
    assert left[1] == pytest.approx(2.5)      # survivors 1..4 kept


def test_l13_flank_grade_dim0_is_luminance():
    # [Audit-2] dim 0 compares ARITHMETICALLY (it is luminance):
    # 0.05 vs pi-0.05 are far-apart luminances -> err 2.0, rejected;
    # an orthogonal-looking swap [0, pi/2] vs [pi/2, 0] is likewise
    # just two swapped luminance pairs -> err 2.0, rejected.
    import math as _math
    from perception.chain_formation import _amodal_flank_grade
    a = np.array([0.05, 0.0, 2.0])
    b = np.array([_math.pi - 0.05, 0.0, 2.0])
    # straight assignment agrees perfectly (a vs a, b vs b)...
    assert _amodal_flank_grade(a, b, a, b)[0] == pytest.approx(1.0)
    # ...the cross assignment (piece B's flanks swapped) is rejected:
    # dim-0 luminances differ by pi-0.1 against a pooled sd of
    # (pi-0.1)/2 -> err 2.0.
    out = _amodal_flank_grade(a, b, b, a)
    assert out is not None
    assert out[1] == pytest.approx(2.0)
    assert out[0] < 0.2
    la = np.array([0.0, 1.0, 1.0])
    ra = np.array([_math.pi / 2, 1.0, 1.0])
    swap = _amodal_flank_grade(la, ra, ra, la)
    assert swap is not None
    assert swap[1] == pytest.approx(2.0)
    assert swap[0] < 0.2
    # one flank repeated on every side carries no variance anywhere:
    # flat-flank abstention (None), not a fabricated grade.
    assert _amodal_flank_grade(a, a, a, a) is None
    v = np.array([0.3, 5.0, 5.0])
    assert _amodal_flank_grade(v, v, v, v) is None


def test_l11_aniso_params_reject_bool():
    # [Audit fix 4] bool floats are not measurements: float(True)
    # == 1.0 must not pass as theta/variance/sigma_px.
    from p6ext.deform import _aniso_params
    base = (0.3, 0.25, 0.25, 1)
    assert _aniso_params(base, 1.0) is not None
    assert _aniso_params((True, 0.25, 0.25, 1), 1.0) is None
    assert _aniso_params((0.3, True, 0.25, 1), 1.0) is None
    assert _aniso_params((0.3, 0.25, False, 1), 1.0) is None
    assert _aniso_params(base, True) is None
    assert _aniso_params(base, float("inf")) is None


def test_cut_by_labels_voteless_fallback_votes():
    # A node with ZERO primary votes in this call still gets
    # labeled from strong skin entries (W > 0.1) of labeled tracks
    # whose primary vote goes elsewhere, under the same
    # strict-majority rule; a fallback tie still abstains.
    def primary_vote(g, n):
        if float(g.W[n, 0]) > 0.0:
            return int(g.I[n, 0])
        return int(g.I[n, int(np.argmax(g.W[n]))])

    def strong_at(g, V):
        out = []
        for n in range(len(g.ids)):
            if primary_vote(g, n) == V:
                continue
            for k in range(g.W.shape[1]):
                if int(g.I[n, k]) == V and float(g.W[n, k]) > 0.1:
                    out.append(n)
                    break
        return out

    def find_case(g, want_tie):
        for V in range(len(g.G)):
            strong = strong_at(g, V)
            if len(strong) < (2 if want_tie else 1):
                continue
            for (i, j) in g._pairs():
                U = j if i == V else i if j == V else None
                if U is None or U == V:
                    continue
                ugrp = [n for n in range(len(g.ids))
                        if primary_vote(g, n) == U]
                if not ugrp:
                    continue
                # U-group tracks must not skin V strongly (their
                # fallback votes would mix into V's tally).
                if any(n in strong for n in ugrp):
                    continue
                others = [n for n in strong if n not in ugrp]
                if want_tie and len(others) >= 2:
                    return V, U, ugrp, others[:2]
                if not want_tie and others:
                    return V, U, ugrp, others[:1]
        return None

    g, _pts = _grid_graph(spacing_frac=0.6)
    case = find_case(g, want_tie=False)
    assert case is not None
    V, U, ugrp, others = case
    labels = {g.ids[others[0]]: 0}
    for n in ugrp:
        labels[g.ids[n]] = 1
    # precondition: no labeled track primarily votes V.
    assert all(primary_vote(g, n) != V
               for n, pid in enumerate(g.ids) if pid in labels)
    g.cut_by_labels(labels)
    assert tuple(sorted((V, U))) in g.cut_set

    g, _pts = _grid_graph(spacing_frac=0.6)
    case = find_case(g, want_tie=True)
    assert case is not None
    V, U, ugrp, others = case
    labels = {g.ids[others[0]]: 0, g.ids[others[1]]: 1}
    for n in ugrp:
        labels[g.ids[n]] = 1
    g.cut_by_labels(labels)
    # 50/50 fallback tie on V: abstains, edge to U survives.
    assert tuple(sorted((V, U))) not in g.cut_set
    assert all(V not in e for e in g.cut_set)
