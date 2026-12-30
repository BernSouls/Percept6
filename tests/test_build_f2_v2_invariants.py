"""Build F2 invariants (Part 3: v1-only -- the v2 descriptor and its
scale-separation/flags/clipped-channel tests were deleted with it;
border-illuminant and vote-mode mechanisms survive on v1)."""
from __future__ import annotations

import importlib.util
import inspect
import math
import types
from pathlib import Path

import numpy as np
import pytest

from mechanisms.contracts.contracts import CHANNELS
import mechanisms.contracts.contracts as C
import mechanisms.similarity_scoring.calibration as CAL
import mechanisms.channels_placemap.continuity as CT
import mechanisms.similarity_scoring.correspondence as COR
import mechanisms.fixed_features.frontend as frontend
import mechanisms.channels_placemap.placemap as PM
import mechanisms.similarity_scoring.recognition as REC
from mechanisms.similarity_scoring.correspondence_score import _score
from mechanisms.channels_placemap.placemap_frame import figure_weight_map
from mechanisms.channels_placemap.placemap_v2_precompute import FIGURE_BORDER_FRAC, _rgb_to_lab, colour_fields


def _reads(pid, version="v1", seed=None, value=0.5, scales=False):
    dims = C.readout_dims_for(version)
    if seed is None:
        vals = {ch: tuple([float(value)] * dims[ch]) for ch in CHANNELS}
    else:
        rng = np.random.default_rng(seed)
        vals = {}
        for ch in CHANNELS:
            if scales:
                sc = np.asarray(C.readout_scales_for(version)[ch], dtype=float)
                vals[ch] = tuple(float(v) for v in
                                 (0.5 + rng.random(dims[ch])) * sc)
            else:
                vals[ch] = tuple(float(v) for v in rng.normal(size=dims[ch]))
    return C.PlaceReadouts(pid, *(vals[ch] for ch in CHANNELS))


def _map(view, coords, reads, version="v1", extent=80.0, support=20.0):
    places = []
    for k, (x, y) in enumerate(coords):
        pid = "%s:p%03d" % (view, k)
        places.append(C.Place(pid, view, "o/1", "sample", (float(x), float(y)),
                              (20.0, 20.0), extent, 0.0, 0.0, 0.0, 0.0,
                              3, 8))
    return C.PlaceMap(view, "o/1", (20.0, 20.0), extent, support,
                      tuple(places), tuple(reads))


def _fake_view(img, n_anchors=10000):
    h, w = img.shape[:2]
    anchors = {}
    sigs = {}
    u = 0
    for y in range(2, h - 1, 1):
        for x in range(2, w - 1, 1):
            if u >= n_anchors:
                break
            anchors[u] = (float(x), float(y))
            cls = "Corner" if (x + y) % 2 == 0 else "Blob"
            sigs[u] = (cls, types.SimpleNamespace(class_=cls.upper()))
            u += 1
        if u >= n_anchors:
            break
    nodes = []
    for y in range(8, h - 4, 10):
        for x in range(8, w - 4, 10):
            nodes.append(types.SimpleNamespace(
                x=float(x), y=float(y), activity=0.5, theta=0.2, coh=0.7,
                scale_index=0, chroma=(0.0, 0.0)))
    field = types.SimpleNamespace(nodes=tuple(nodes), maps={})
    graph = types.SimpleNamespace(
        subgraph=types.SimpleNamespace(anchor_of_node=anchors),
        sigs=sigs, node_positions={})
    return frontend.ViewInput(frontend.ViewFields(img, field), graph)


def _textured_scene():
    h = w = 64
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.full((h, w, 3), (180, 160, 140), dtype=np.uint8)
    obj = ((xx - 32) ** 2 + (yy - 32) ** 2) <= 16 ** 2
    vals = (70.0 + 30.0 * np.sin(xx[obj] * 0.5))[:, None] * np.array(
        [[1.0, 0.8, 0.6]])
    img[obj] = np.clip(vals, 0, 255).astype(np.uint8)
    ring = (((xx - 32) ** 2 + (yy - 32) ** 2) > 5 ** 2) & (
        ((xx - 32) ** 2 + (yy - 32) ** 2) <= 8 ** 2)
    img[ring] = (210, 70, 40)
    return img


def test_border_illuminant_beats_grey_world_and_clutter_abstains():
    h = w = 80
    yy, xx = np.mgrid[0:h, 0:w]
    scene = np.full((h, w, 3), (150, 150, 150), dtype=np.uint8)
    obj = ((xx - 40) ** 2 + (yy - 40) ** 2) <= 26 ** 2
    scene[obj] = (200, 30, 30)
    warm = np.clip(scene.astype(np.float64) * np.array([1.3, 1.0, 0.7]),
                   0, 255).astype(np.uint8)
    _L0, A0, B0 = colour_fields(scene, "none")
    _L1, A1, B1 = colour_fields(warm, "border_illuminant")
    _L2, A2, B2 = colour_fields(warm, "grey_world")
    err_border = float(np.hypot(A1[5, 5] - A0[5, 5], B1[5, 5] - B0[5, 5]))
    err_grey = float(np.hypot(A2[5, 5] - A0[5, 5], B2[5, 5] - B0[5, 5]))
    assert err_border < 0.5 * err_grey
    err_border_obj = float(np.hypot(A1[40, 40] - A0[40, 40],
                                    B1[40, 40] - B0[40, 40]))
    err_grey_obj = float(np.hypot(A2[40, 40] - A0[40, 40],
                                  B2[40, 40] - B0[40, 40]))
    assert err_border_obj < err_grey_obj
    rng = np.random.default_rng(1)
    clutter = warm.copy()
    b = 4
    clutter[:b] = rng.integers(0, 256, (b, w, 3), dtype=np.uint8)
    clutter[:, :b] = rng.integers(0, 256, (h, b, 3), dtype=np.uint8)
    clutter[:, -b:] = rng.integers(0, 256, (h, b, 3), dtype=np.uint8)
    clutter[-b:] = rng.integers(0, 256, (b, w, 3), dtype=np.uint8)
    #: [Part 3] v1: border_illuminant is opt-in via colour_constancy;
    #: on a cluttered border it still abstains to raw Lab ("none").
    pm = PM.build_place_map("unused", view_id="clut", object_id="o/1",
                            view_input=_fake_view(clutter),
                            colour_constancy="border_illuminant")
    assert pm.colour_constancy == "none"
    pm_u = PM.build_place_map("unused", view_id="uni", object_id="o/1",
                              view_input=_fake_view(warm),
                              colour_constancy="border_illuminant")
    assert pm_u.colour_constancy == "border_illuminant"


def test_vote_mode_default_per_channel_and_vote_conflict():
    assert inspect.signature(COR.match_pair).parameters[
        "vote_mode"].default == "per_channel"
    assert inspect.signature(REC.match_views).parameters[
        "vote_mode"].default == "per_channel"
    coords = [(12.0 + 9.0 * (k % 4), 14.0 + 9.0 * (k // 4))
              for k in range(12)]
    img = _textured_scene()
    vf = frontend.ViewFields(img, types.SimpleNamespace(nodes=(), maps={}))
    ra = [_reads("a:p%03d" % k, "v1", seed=400 + k, scales=True)
          for k in range(12)]
    rb = [C.PlaceReadouts("b:p%03d" % k, *[getattr(ra[k], ch.lower())
                                          for ch in CHANNELS])
          for k in range(12)]
    pm_a = _map("a", coords, ra, "v1")
    pm_b = _map("b", coords, rb, "v1")
    ga = CT.build_channel_geometries(pm_a, "unused", view_fields=vf)
    gb = CT.build_channel_geometries(pm_b, "unused", view_fields=vf)
    res = COR.match_pair(pm_a, pm_b, geoms_a=ga, geoms_b=gb)
    assert res["vote_mode"] == "per_channel"
    assert res["vote_conflict"] is not None
    assert 0.0 <= float(res["vote_conflict"]) <= 1.0


def test_pava_coverage_and_dustbin_llr_hooks():
    cov = CAL.LLRCurve("COVERAGE", "score", (0.0, 0.5, 1.0),
                       (0.0, 1.0), (1, 1), 0.0)
    dust = CAL.LLRCurve("DUSTBIN", "quality", (0.0, 0.5, 1.0),
                        (-2.0, 0.5), (1, 1), 0.0)
    profile = CAL.CalibratedLLRProfile(cov, dust)
    n = 6
    pm_a = types.SimpleNamespace(places=[object()] * n,
                                 place_ids=tuple("p%d" % k for k in range(n)))
    pm_b = types.SimpleNamespace(places=[object()] * n,
                                 place_ids=tuple("q%d" % k for k in range(n)))
    za = {ch: np.full((n, C.READOUT_DIMS[ch]), 0.5) for ch in CHANNELS}
    zb = {ch: za[ch].copy() for ch in CHANNELS}
    pairs = [(0, 0), (1, 1), (2, 2)]
    base = _score(pairs, za, zb, pm_a, pm_b, None, None,
                      coverage_mode="separate")
    got = _score(pairs, za, zb, pm_a, pm_b, None, None,
                     coverage_llr=cov)
    assert got["coverage_llr_applied"] is True
    assert got["coverage_base"] == pytest.approx(base["combined"], abs=1e-12)
    p0 = min(max(base["combined"], 1e-6), 1.0 - 1e-6)
    want = 1.0 / (1.0 + math.exp(-(math.log(p0 / (1.0 - p0))
                                   + cov.score(base["coverage"]))))
    assert got["combined"] == pytest.approx(want, abs=1e-9)
    pm_map = _map("a", [(10 + 8 * (k % 3), 12 + 8 * (k // 3))
                        for k in range(n)],
                  [_reads("a:p%03d" % k, "v1", value=0.5)
                   for k in range(n)], "v1")
    pm_map_b = _map("b", [(10 + 8 * (k % 3), 12 + 8 * (k // 3))
                          for k in range(n)],
                    [_reads("b:p%03d" % k, "v1", value=0.5)
                     for k in range(n)], "v1")
    res = COR.match_pair(pm_map, pm_map_b, llr_profile=profile)
    assert res["c_out"] == 0.0
    # Even an explicit/forgotten non-zero c_out is forced to 0 with dustbin LLR.
    res_forced = COR.match_pair(pm_map, pm_map_b, llr_profile=profile,
                                c_out=0.5)
    assert res_forced["c_out"] == 0.0
    assert res["dustbin_llr"] is True
    assert res["coverage_llr"] is True
    assert res["llr_profile"] is True
    vals, labels, oa, ob = [], [], [], []
    for i in range(8):
        for j in range(8):
            if i == j:
                continue
            same = (i // 4) == (j // 4)
            vals.append(0.2 + 0.5 * (i % 4) / 3.0 + (0.1 if same else 0.0))
            labels.append(bool(same))
            oa.append("obj%d" % i)
            ob.append("obj%d" % j)
    c1 = CAL.fit_coverage_llr(vals, labels, oa, ob)
    c2 = CAL.fit_dustbin_llr(vals, labels, oa, ob)
    for c in (c1, c2):
        assert len(c.llr) >= 2
        assert all(c.llr[k] <= c.llr[k + 1] + 1e-9
                   for k in range(len(c.llr) - 1))


def test_border_gate_is_one_shared_cielab_rule():
    h = w = 64
    img = np.full((h, w, 3), 60, dtype=np.uint8)
    bw = max(1, int(round(min(h, w) * FIGURE_BORDER_FRAC)))
    border = np.zeros((h, w), dtype=bool)
    border[:bw, :] = True
    border[-bw:, :] = True
    border[:, :bw] = True
    border[:, -bw:] = True
    yy, xx = np.mgrid[0:h, 0:w]
    # Linear values ~0.01 / 0.09: old RGB gate was <=0.10, Lab delta-E > 16.
    pat = np.where((yy + xx) % 2 == 0, 10, 97).astype(np.uint8)
    img[border] = pat[border][:, None]
    img[20:44, 20:44] = (180, 120, 80)
    _, uniform = figure_weight_map(img)
    assert uniform is False
    Lb, Ab, Bb = colour_fields(img, "border_illuminant")
    Ln, An, Bn = colour_fields(img, "none")
    assert Lb == pytest.approx(Ln, abs=1e-12)
    assert Ab == pytest.approx(An, abs=1e-12)
    assert Bb == pytest.approx(Bn, abs=1e-12)


def test_border_illuminant_does_not_rescale_global_peak():
    from mechanisms.fixed_features.filters import srgb_to_linear
    h = w = 64
    scene = np.full((h, w, 3), (200, 150, 100), dtype=np.uint8)
    scene[20:44, 20:44] = (255, 255, 255)
    lin_bg = srgb_to_linear(np.array([200, 150, 100], dtype=float) / 255.0)
    target = float(lin_bg.mean())
    enc = np.where(target <= 0.0031308, 12.92 * target,
                   1.055 * target ** (1.0 / 2.4) - 0.055)
    Lexp, _, _ = _rgb_to_lab(
        np.full((1, 1, 3), enc * 255.0, dtype=float))
    L, A, B = colour_fields(scene, "border_illuminant")
    assert float(L[2, 2]) == pytest.approx(float(Lexp[0, 0]), abs=0.5)
    assert float(A[2, 2]) == pytest.approx(0.0, abs=1e-3)
    assert float(B[2, 2]) == pytest.approx(0.0, abs=1e-3)


def _load_pc_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "pc_eval_build_f.py"
    spec = importlib.util.spec_from_file_location("pc_eval_build_f_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pc_motif_llr_is_real_same_vs_diff_fit_evidence():
    pc = _load_pc_script()
    labels = ["eth_cat%d_1" % i for i in range(8)]
    generic = {}
    for lab in labels:
        for v in ("base", "rot90", "warm"):
            generic[(lab, v)] = {("generic",)}
    g = pc.motif_pair_llr(generic)
    assert g["llr_curve"]["channel"] == "MOTIF"
    assert g["llr_curve"]["relation"] == "pair_key_jaccard"
    assert g["llr_curve"]["llr"] == [0.0] * len(g["llr_curve"]["llr"])
    assert g["abs_llr_distribution"]["max"] == 0.0

    keys = {}
    for i, lab in enumerate(labels):
        half = ("half", i // 2)
        for v in ("base", "rot90", "warm"):
            keys[(lab, v)] = {("generic",), ("lab", i), half,
                              ("v", i, v)}
    out = pc.motif_pair_llr(keys)
    assert out["n_same_pairs"] == 24
    #: [Build F3 / #9] symmetric cross pairing: C(8,2)=28 object pairs x
    #: 3x3 view combinations = 252 (was base-base only = 28).
    assert out["n_cross_pairs"] == 252
    assert out["mean_motif_jaccard_same"] > out["mean_motif_jaccard_cross"]
    assert len(out["llr_curve"]["llr"]) >= 2
    assert max(abs(x) for x in out["llr_curve"]["llr"]) > 0.0
