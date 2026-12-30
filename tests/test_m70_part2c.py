"""Part 2C regressions: pooled tensor coherence, feature-dim slicing at
distance consumers, per-channel topology averaging, tightened bearing
tolerance, SNR/coherence query reliability, STRUCTURE coverage floors,
and the typed_structure enablement smoke (placemap gate + continuity
candidates)."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matching.m70 import CHANNELS                                  # noqa: E402
from matching.m70 import contracts as C                            # noqa: E402
from matching.m70 import continuity as CT                          # noqa: E402
from matching.m70 import correspondence as COR                     # noqa: E402
from matching.m70 import placemap as PM                            # noqa: E402
from matching.m70 import query_weighting as QW                     # noqa: E402
from matching.m70.correspondence_proposals import BEARING_TOL, _place_feature
from matching.m70.correspondence_refine import _agreement_matrices, _pair_topology


# ------------------------------------------------- pooled tensor (2C-GEO)
#: [1A.2 restore] the three pooled-tensor unit tests deleted by
#: 4455453 with the v2 descriptor (the helper survived only inside
#: the deleted v2 branch); restored verbatim from 3290bcd.
def test_pooled_tensor_coherent_field():
    h = w = 40
    gx = np.ones((h, w))
    gy = np.zeros((h, w))
    zx = np.zeros((h, w))
    tang, coh, energy = CT._pooled_tensor_coherence(
        gx, gy, zx, zx, zx, zx, 20.0, 20.0, 6.0)
    # gradient along +x everywhere -> tangent along +y (pi/2), coh ~ 1
    assert coh > 0.95
    assert abs(tang - math.pi / 2.0) < 0.02
    assert energy > 0.0


def test_pooled_tensor_isotropic_noise_low_coherence():
    rng = np.random.default_rng(3)
    gx = rng.normal(size=(40, 40))
    gy = rng.normal(size=(40, 40))
    zx = np.zeros((40, 40))
    _tang, coh, _e = CT._pooled_tensor_coherence(
        gx, gy, zx, zx, zx, zx, 20.0, 20.0, 6.0)
    assert coh < 0.5


def test_pooled_tensor_zero_field_and_edge_window():
    zx = np.zeros((10, 10))
    assert CT._pooled_tensor_coherence(zx, zx, zx, zx, zx, zx,
                                       5.0, 5.0, 4.0) == (0.0, 0.0, 0.0)
    gx = np.ones((10, 10))
    tang, coh, energy = CT._pooled_tensor_coherence(
        gx, zx, zx, zx, zx, zx, 0.0, 0.0, 4.0)   # clipped window, no crash
    assert energy > 0.0 and coh > 0.95


def test_slice_feature_rows_widths():
    #: [Part 3] v1-only widths now (the v2 8->6 / 17 widths died with
    #: the v2 descriptor; unknown widths pass through untouched).
    #: [Part 4 extended + 1D.5a] widths 58/61/33/29 -> feature 57/57/33/29.
    assert CT._slice_feature_rows(np.zeros((2, 58))).shape == (2, 57)
    assert CT._slice_feature_rows(np.zeros((2, 61))).shape == (2, 57)
    assert CT._slice_feature_rows(np.zeros((2, 33))).shape == (2, 33)
    assert CT._slice_feature_rows(np.zeros((2, 29))).shape == (2, 29)
    assert CT._slice_feature_rows(np.zeros((2, 5))).shape == (2, 5)  # unknown


def _zmats(boundary16=0.0, boundary0=0.0, colour51=0.0):
    d = C.READOUT_DIMS_V1
    za = {ch: np.zeros((1, d[ch])) for ch in CHANNELS}
    zb = {ch: np.zeros((1, d[ch])) for ch in CHANNELS}
    zb["BOUNDARY"][0, 16] = boundary16
    zb["BOUNDARY"][0, 0] = boundary0
    zb["COLOUR"][0, 51] = colour51
    return za, zb


def test_agreement_matrices_metadata_never_enters_distance():
    za, zb = _zmats(boundary16=5.0, colour51=5.0)
    ch_mats, _feat, _comb = _agreement_matrices(za, zb, "per_dim")
    chans = tuple(CHANNELS)
    assert ch_mats[chans.index("BOUNDARY"), 0, 0] == pytest.approx(1.0)
    assert ch_mats[chans.index("COLOUR"), 0, 0] == pytest.approx(1.0)
    za, zb = _zmats(boundary0=5.0)
    ch_mats, _f, _c = _agreement_matrices(za, zb, "per_dim")
    assert ch_mats[chans.index("BOUNDARY"), 0, 0] < 0.99


# -------------------------------------- per-channel topology (2C-GEO)
def _edge(a, b, kind):
    return C.GeometryEdge(a=a, b=b, kind=kind, weight=1.0, bearing=0.0,
                          distance=0.5, extra=())


def test_pair_topology_per_channel_averaging():
    # BOUNDARY: one perfectly agreeing matched edge (mean 1.0).
    # COLOUR: three matched edges, all cross-family (mean 0.0).
    # Per-channel averaging -> (1 + 0)/2 = 0.5 (flat pool would be 0.25).
    idx_a = {ch: {} for ch in CHANNELS}
    idx_b = {ch: {} for ch in CHANNELS}
    match_ids = {"a1": "b1", "a2": "b2", "a3": "b3", "a4": "b4"}
    idx_a["BOUNDARY"]["p0"] = [_edge("p0", "a1", "contour_collinear")]
    idx_b["BOUNDARY"]["q0"] = [_edge("q0", "b1", "contour_collinear")]
    idx_a["COLOUR"]["p0"] = [_edge("p0", "a2", "colour_smooth"),
                             _edge("p0", "a3", "colour_smooth"),
                             _edge("p0", "a4", "colour_smooth")]
    idx_b["COLOUR"]["q0"] = [_edge("q0", "b2", "contour_collinear"),
                             _edge("q0", "b3", "contour_collinear"),
                             _edge("q0", "b4", "contour_collinear")]
    got = _pair_topology(0, 0, match_ids, ["p0"], ["q0"],
                             idx_a, idx_b, ratio=1.0)
    assert got == pytest.approx(0.5, abs=1e-9)


# ------------------------------------------------ bearing tol (2C-GEO)
def test_bearing_tol_tightened():
    assert BEARING_TOL < math.pi / 6.0
    off45 = math.exp(-((math.radians(45.0) / BEARING_TOL) ** 2))
    assert off45 < 0.1


# ------------------------------------- SNR/coherence reliability (2C-SNR)
def _place(pid, x, y):
    return C.Place(place_id=pid, view_id="v:0", object_id="o",
                   landmark="sample", anchor=(x, y), centroid=(50.0, 50.0),
                   extent=100.0, frame_angle=0.0,
                   r_norm=math.hypot(x - 50.0, y - 50.0) / 100.0,
                   theta=math.atan2(y - 50.0, x - 50.0) % (2 * math.pi),
                   curvature_norm=0.0, n_rings=3, n_sectors=8)


def test_query_self_weights_coherence_gate():
    n = 16
    rng = np.random.default_rng(7)
    s = (np.arange(n) - (n - 1) / 2.0)          # per-dim sd ~ 4.6 for all
    places = [_place("p%02d" % k, 50.0 + 3.0 * k, 50.0) for k in range(n)]
    reads = []
    for k in range(n):
        boundary = tuple(float(s[k]) for _ in range(58))      # coherent
        colour = tuple(0.25 for _ in range(61))                # constant
        # surface dims: same marginal sd as boundary, but INDEPENDENT
        # jitter around the same per-place level -> incoherent dims.
        surface = tuple(float(s[k] + v * float(np.std(s)))
                        for v in rng.normal(size=33))
        structure = tuple(float(s[k]) for _ in range(29))      # coherent
        reads.append(C.PlaceReadouts(place_id=places[k].place_id,
                                     boundary=boundary, colour=colour,
                                     surface=surface, structure=structure))
    pm = SimpleNamespace(places=places, readouts=reads)
    out = QW.query_self_weights(pm)
    rel = out.reliability
    assert rel["COLOUR"] == 0.0            # constant channel: no evidence
    assert rel["BOUNDARY"] > rel["SURFACE"]  # coherent beats jitter at
    #                                         # matched marginal variance


def test_query_self_feat_weights_stop_rewarding_jitter_dims():
    # [1C.3] per-dim feat weights are coherence-gated: dims carrying
    # the channel's common per-place signal outweight pure-jitter
    # dims of DOUBLE the marginal sd.  Pre-fix the raw sd/(sd+1)
    # bonus weighted by dispersion alone, so the jitter dims won.
    n = 24
    rng = np.random.default_rng(11)
    s = np.arange(n, dtype=float) - (n - 1) / 2.0
    sdv = float(np.std(s))
    # build in SCALE-NORMALIZED space (raw = scale * target) so the
    # designed sds are the sds the weighting code sees: coherent
    # scaled sd ~1, jitter scaled sd ~2 (pre-fix bonus strictly
    # larger for jitter -- the saturation regime is avoided).
    sc = np.asarray(C.readout_scales_for("v1")["SURFACE"], dtype=float)
    places = [_place("p%02d" % k, 10.0 + 3.0 * k, 40.0) for k in range(n)]
    reads = []
    for k in range(n):
        coherent = [0.15 * float(s[k])] * 17
        jitter = list(rng.normal(size=16) * (0.15 * sdv) * 2.0)
        surface = tuple(float(sc[d] * v)
                        for d, v in enumerate(coherent + jitter))
        reads.append(C.PlaceReadouts(
            place_id=places[k].place_id,
            boundary=tuple(0.1 for _ in range(58)),
            colour=tuple(0.25 for _ in range(61)),
            surface=surface,
            structure=tuple(0.1 for _ in range(29))))
    pm = SimpleNamespace(places=places, readouts=reads)
    out = QW.query_self_weights(pm)
    fw = out.feature_weights["SURFACE"]
    assert len(fw) == 33
    assert float(np.mean(fw[:17])) > float(np.mean(fw[17:]))


def test_query_self_edge_weights_use_breadth_not_count():
    # [1C.3] edge reliability is place coverage, not raw count:
    # 20 BOUNDARY edges concentrated on 2 places must lose to 5
    # COLOUR edges binding all 6 places.  Pre-fix ne/n saturated
    # BOUNDARY at 1.0 and it won.
    ids = ["p%d" % k for k in range(6)]
    places = [_place(pid, 10.0 + 10.0 * k, 20.0) for k, pid in enumerate(ids)]
    reads = [C.PlaceReadouts(place_id=pid,
                             boundary=tuple(0.1 * (k + 1) for _ in range(58)),
                             colour=tuple(0.2 * (k + 1) for _ in range(61)),
                             surface=tuple(0.3 * (k + 1) for _ in range(33)),
                             structure=tuple(0.4 * (k + 1) for _ in range(29)))
             for k, pid in enumerate(ids)]
    pm = SimpleNamespace(places=places, readouts=reads)

    def _e(a, b):
        return C.GeometryEdge(a=a, b=b, kind="corner_turn", weight=1.0,
                              bearing=0.0, distance=10.0)
    geoms = {
        "BOUNDARY": C.ChannelGeometry("BOUNDARY", "v:0", tuple(ids),
                                      tuple(_e(ids[0], ids[1])
                                            for _ in range(20))),
        "COLOUR": C.ChannelGeometry("COLOUR", "v:0", tuple(ids),
                                    tuple(_e(ids[k], ids[k + 1])
                                          for k in range(5))),
        "SURFACE": C.ChannelGeometry("SURFACE", "v:0", tuple(ids), ()),
        "STRUCTURE": C.ChannelGeometry("STRUCTURE", "v:0", tuple(ids), ()),
    }
    out = QW.query_self_weights(pm, geoms)
    assert out.edge_weights["COLOUR"] > out.edge_weights["BOUNDARY"]
    assert out.edge_weights["BOUNDARY"] > out.edge_weights["SURFACE"]


# --------------------------------------- typed structure smoke (2C-STR)
def _typed_image(path):
    from PIL import Image
    h = w = 160
    yy, xx = np.mgrid[0:h, 0:w]
    rng = np.random.default_rng(11)
    img = np.full((h, w, 3), 225, dtype=np.float64)
    disk = (xx - 80) ** 2 + (yy - 80) ** 2 <= 55 ** 2
    img[disk] = (90.0, 130.0, 170.0)
    img[disk] += rng.normal(0.0, 6.0, (int(disk.sum()), 3))
    for cx, cy, rr, col in ((55, 60, 7, (200, 70, 60)),
                            (110, 95, 5, (60, 180, 90)),
                            (80, 45, 4, (240, 200, 80))):
        m = (xx - cx) ** 2 + (yy - cy) ** 2 <= rr ** 2
        img[m] = col
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)


def test_typed_structure_is_continuity_only(tmp_path):
    #: [Part 3/4] placemap's v2 typed_structure/fg_mask params are
    #: gone and continuity's typed_structure opt-in is deleted too:
    #: typed STRUCTURE selection is the sole path on v1.
    path = str(tmp_path / "typed.png")
    _typed_image(path)
    with pytest.raises(TypeError):
        PM.build_place_map(path, view_id="t:x", object_id="obj",
                           typed_structure=True)
    pm = PM.build_place_map(path, view_id="t:v1", object_id="obj")
    with pytest.raises(TypeError):
        CT.build_channel_geometries(pm, path, typed_structure=True)
    geoms = CT.build_channel_geometries(pm, path)
    assert set(geoms) == set(CHANNELS)
    for ch in CHANNELS:
        assert geoms[ch].view_id == pm.view_id


# ------------------------------------------- 1B.1 leak-freedom pins
def test_vs_channel_similarity_ignores_metadata_slots():
    from matching.m70 import variable_similarity as VS
    p = VS.default_params("v1")
    rng = np.random.default_rng(5)
    for ch in ("BOUNDARY", "COLOUR"):
        d = C.READOUT_DIMS_V1[ch]
        a = rng.normal(size=d)
        b = rng.normal(size=d)
        meta = [i for i in range(d)
                if i not in C.feature_dims(ch)]
        assert meta, ch
        b2 = b.copy()
        b2[meta] = b2[meta] + 37.0          # huge metadata perturbation
        s1 = VS.channel_similarity(a, b, p, ch)
        s2 = VS.channel_similarity(a, b2, p, ch)
        assert s1 == pytest.approx(s2, abs=1e-15)
        # feature-width inputs accepted and identical
        fd = list(C.feature_dims(ch))
        s3 = VS.channel_similarity(a[fd], b[fd], p, ch)
        assert s3 == pytest.approx(s1, abs=1e-15)


def test_place_channel_scores_and_place_feature_ignore_metadata():
    def reads(pre):
        return [C.PlaceReadouts(
            place_id="p%d" % k,
            boundary=tuple(pre + 0.01 * d for d in range(58)),
            colour=tuple(pre + 0.02 * d for d in range(61)),
            surface=tuple(pre + 0.03 * d for d in range(33)),
            structure=tuple(pre + 0.04 * d for d in range(29)))
            for k in range(2)]

    def pm_of(rs):
        pls = [SimpleNamespace(place_id=r.place_id) for r in rs]
        return SimpleNamespace(places=pls, readouts=rs)

    ra, rb = reads(0.0), reads(0.5)
    sa = CT.place_channel_scores(pm_of(ra), 0, pm_of(rb), 1)
    # perturb ONLY metadata slots of rb[1]
    from dataclasses import replace as _rep
    col = list(rb[1].colour)
    for i in (51, 52, 53, 56):
        col[i] += 25.0
    bnd = list(rb[1].boundary)
    bnd[16] += 9.0
    rb2 = [rb[0], _rep(rb[1], colour=tuple(col), boundary=tuple(bnd))]
    sb = CT.place_channel_scores(pm_of(ra), 0, pm_of(rb2), 1)
    assert sa == pytest.approx(sb)
    # _place_feature (refinement cost) likewise
    za = {ch: np.array([getattr(ra[0], ch.lower())]) for ch in CHANNELS}
    zb1 = {ch: np.array([getattr(rb[1], ch.lower())]) for ch in CHANNELS}
    zb2 = {ch: np.array([getattr(rb2[1], ch.lower())]) for ch in CHANNELS}
    assert _place_feature(0, 0, za, zb1) == pytest.approx(
        _place_feature(0, 0, za, zb2))
