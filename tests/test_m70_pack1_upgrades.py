"""[M70 Pack 1 / Milestone 1] Unit tests for the targeted upgrades.

Covers, in the order the Pack-1 spec lists them:
  * ``Place.observable_z`` (backward-compatible default + sentinel docs);
  * dorsal ``orbit_depth`` sigma_z = hypot(sigma_px, err) / s (divide by s,
    NOT s**2), 45-degree planar foreshortening adds no false error, real
    rigidity drift widens sigma_z, alignment_scale is informational only;
  * correspondence affine exports (``a_matrix`` / ``translation`` /
    ``a_center``) from ``match_pair``;
  * the A5 pure-geometry ``conf`` fix -- bit-identical when node readouts
    change AND the coupled edge weights are recomputed on the same geometry;
  * ``_relational_term`` full (no linspace subsample) / trimmed / median /
    identity-vs-R ``use_warp`` toggle + explicit opt-in cap;
  * ``use_struct_floor`` toggle;
  * foveated ``build_foveated_place_map(region=...)`` (opt-in, default off);
  * ``query_weighting`` reliability modes (uniform / same-scheme reliabilities
    / experimental veto_below_chance).

(Wired at ``matching.m70.dorsal`` / ``matching.m70.query_weighting`` since
Milestone 2.)
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import warnings
from types import SimpleNamespace as NS

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import parameters as P                                             # noqa: E402
from matching.m70 import CHANNELS, contracts as C                  # noqa: E402
from matching.m70 import correspondence as COR                     # noqa: E402

from matching.m70 import dorsal, query_weighting                  # noqa: E402


@pytest.fixture(autouse=True)
def _m70_on():
    old = bool(getattr(P, "MATCH_M70_ENABLED", False))
    P.MATCH_M70_ENABLED = True
    yield
    P.MATCH_M70_ENABLED = old


# ---------------------------------------------------------------- helpers
def _readouts(pid: str, rng):
    d = C.READOUT_DIMS
    vals = {ch: tuple(float(x) for x in rng.normal(size=d[ch]))
            for ch in CHANNELS}
    return C.PlaceReadouts(place_id=pid, boundary=vals["BOUNDARY"],
                           colour=vals["COLOUR"], surface=vals["SURFACE"],
                           structure=vals["STRUCTURE"])


def _place(pid: str, x: float, y: float, view_id="o/1:0", object_id="o/1"):
    return C.Place(place_id=pid, view_id=view_id, object_id=object_id,
                   landmark="sample", anchor=(x, y), centroid=(50.0, 50.0),
                   extent=100.0, frame_angle=0.0,
                   r_norm=math.hypot(x - 50.0, y - 50.0) / 100.0,
                   theta=math.atan2(y - 50.0, x - 50.0) % (2 * math.pi),
                   curvature_norm=0.0, n_rings=3, n_sectors=8)


def _reid(r, pid):
    return C.PlaceReadouts(place_id=pid, boundary=r.boundary,
                           colour=r.colour, surface=r.surface,
                           structure=r.structure)


def _map(view_id="o/1:0", object_id="o/1", n=6, seed=0, offset=(0.0, 0.0),
         reads=None):
    rng = np.random.default_rng(seed)
    places, rs = [], []
    for k in range(n):
        x = 50.0 + offset[0] + 20.0 * math.cos(2 * math.pi * k / n)
        y = 50.0 + offset[1] + 20.0 * math.sin(2 * math.pi * k / n)
        pid = "%s:p%03d" % (view_id, k)
        places.append(_place(pid, x, y, view_id, object_id))
        rs.append(_reid(reads[k], pid) if reads is not None
                  else _readouts(pid, rng))
    return C.PlaceMap(view_id=view_id, object_id=object_id,
                      centroid=(50.0 + offset[0], 50.0 + offset[1]),
                      extent=100.0, support_radius=12.5,
                      places=tuple(places), readouts=tuple(rs))


# ------------------------------------------------- observable_z contract
def test_place_observable_z_default_and_backward_roundtrip():
    """observable_z defaults to False so every pre-Pack-1 dict / JSON loads;
    the z = 0.0 sentinel hazard is documented on the field."""
    p = _place("o/1:0:p000", 50.0, 50.0)
    assert p.observable_z is False
    d = p.to_dict()
    assert d["observable_z"] is False
    # old artifact: schema v3 dict WITHOUT the key
    old = dict(d)
    del old["observable_z"]
    assert old["schema"] == "m70-place-v3"          # schema deliberately NOT bumped
    back = C.Place.from_dict(old)
    assert back.observable_z is False
    assert back.z == 0.0 and back.sigma_z == 0.0
    # new artifact round-trip keeps True
    q = C.Place.from_dict(dict(d, observable_z=True, z=1.0, sigma_z=0.2))
    assert q.observable_z is True
    assert C.Place.from_dict(json.loads(json.dumps(d))) == p
    # json round-trip of a True flag
    assert C.Place.from_dict(
        json.loads(json.dumps(q.to_dict()))).observable_z is True
    # frozen dataclass still refuses mutation
    with pytest.raises(Exception):
        p.observable_z = True


def test_lift_sets_observable_z_only_when_measured():
    """dorsal._lift sets True for measurements and clears stale depth when
    the next observation becomes unobservable."""
    m = _map(n=2)
    p0 = m.places[0]
    prior_p = C.Place(place_id=p0.place_id, view_id=p0.view_id,
                      object_id=p0.object_id, landmark=p0.landmark,
                      anchor=p0.anchor, centroid=p0.centroid,
                      extent=p0.extent, frame_angle=p0.frame_angle,
                      r_norm=p0.r_norm, theta=p0.theta,
                      curvature_norm=p0.curvature_norm,
                      n_rings=p0.n_rings, n_sectors=p0.n_sectors,
                      z=7.0, sigma_z=0.4, observable_z=True)
    m_prior = C.PlaceMap(view_id=m.view_id, object_id=m.object_id,
                         centroid=m.centroid, extent=m.extent,
                         support_radius=m.support_radius,
                         places=(prior_p, m.places[1]),
                         readouts=m.readouts)
    # An observable -> unobservable transition must clear stale depth.
    lifted, _ = dorsal._lift(m_prior, (
        dorsal.Depth(prior_p.place_id, reason="weak_disparity"),
        dorsal.Depth(m.places[1].place_id, reason="unmatched")))
    assert lifted.places[0].z == 0.0 and lifted.places[0].sigma_z == 0.0
    assert lifted.places[0].observable_z is False
    # measured: z/sigma_z replaced AND observable_z flips True
    lifted2, _ = dorsal._lift(m_prior, (
        dorsal.Depth(prior_p.place_id, z=2.0, sigma_z=0.3, observable=True),
        dorsal.Depth(m.places[1].place_id, reason="unmatched")))
    assert lifted2.places[0].z == 2.0 and lifted2.places[0].sigma_z == 0.3
    assert lifted2.places[0].observable_z is True
    assert lifted2.places[1].observable_z is False


# ------------------------------------------- orbit_depth sigma_z (Pack 1)
def _orbit_pair(drift=0.0, scale=(1.0, 1.0), n=4, sigma_px=0.5):
    """Synthetic 000-000 -> 045-000 pair with a TRUE planar depth z0.

    The ETH-80 view key is elevation-azimuth, so "045-000" is a 45-degree
    ELEVATION step: R = Rx(45), (u, v) = R[:2, 2] = (0, -sin45), s = sin45.
    The B-frame anchors are the rigid projection of the plane at depth z0
    (the cos45 foreshortening the rotation itself applies -- zero false
    epipolar error) plus an optional ``drift`` along the direction
    PERPENDICULAR to the parallax (u, v): that drift enters err = |drift|
    exactly while leaving z unbiased.
    """
    z0 = 12.0
    rng = np.random.default_rng(11)
    view_a, view_b = "000-000", "045-000"
    R = dorsal._view(view_b) @ dorsal._view(view_a).T
    u0, v0 = R[:2, 2]
    s0 = math.hypot(u0, v0)
    perp = np.array([v0, -u0]) / s0            # (u, v) . perp == 0
    ca = np.array([50.0, 50.0])
    cb = np.array([50.0, 50.0])
    xa = rng.uniform(-25.0, 25.0, size=(n, 2))
    # true rigid projection of the plane at depth z0, plus perpendicular drift
    q = xa @ R[:2, :2].T + R[:2, 2] * z0 + perp * float(drift)
    m_a = _map(view_id="a:0", n=n, seed=3)
    places_b = tuple(
        C.Place(place_id=p.place_id, view_id="b:0", object_id="o/1",
                landmark="sample",
                anchor=(float(cb[0] + q[k, 0]), float(cb[1] + q[k, 1])),
                centroid=(float(cb[0]), float(cb[1])), extent=100.0,
                frame_angle=0.0, r_norm=0.2, theta=0.1,
                curvature_norm=0.0, n_rings=3, n_sectors=8)
        for k, p in enumerate(m_a.places))
    m_b = C.PlaceMap(view_id="b:0", object_id="o/1",
                     centroid=(float(cb[0]), float(cb[1])), extent=100.0,
                     support_radius=12.5, places=places_b,
                     readouts=m_a.readouts)
    # re-anchor A places to the synthetic offsets (map helper uses a circle)
    places_a = tuple(
        C.Place(place_id=p.place_id, view_id="a:0", object_id="o/1",
                landmark="sample",
                anchor=(float(ca[0] + xa[k, 0]), float(ca[1] + xa[k, 1])),
                centroid=(float(ca[0]), float(ca[1])), extent=100.0,
                frame_angle=0.0, r_norm=0.2, theta=0.1,
                curvature_norm=0.0, n_rings=3, n_sectors=8)
        for k, p in enumerate(m_a.places))
    m_a2 = C.PlaceMap(view_id="a:0", object_id="o/1",
                      centroid=(float(ca[0]), float(ca[1])), extent=100.0,
                      support_radius=12.5, places=places_a,
                      readouts=m_a.readouts)
    pairs = tuple((p.place_id, p.place_id) for p in m_a2.places)
    align = NS(pairs=pairs, scale_x=scale[0], scale_y=scale[1])
    return m_a2, m_b, align, view_a, view_b, z0, R, sigma_px


def test_orbit_depth_sigma_z_uses_hypot_over_s_not_s_squared():
    """sigma_z = hypot(sigma_px, err) / s -- divide by s, NOT s**2."""
    m_a, m_b, align, va, vb, z0, R, sigma_px = _orbit_pair()
    lifted, depths, meta = dorsal.orbit_depth(
        m_a, m_b, align, va, vb, sigma_px=sigma_px, max_rigidity_px=1000.)
    u, v = R[:2, 2]
    s = math.hypot(u, v)
    assert s > 0.0
    for d in depths:
        assert d.observable and d.reason == "ok"
        assert d.z == pytest.approx(z0, abs=1e-6)
        # clean plane: err == 0 -> sigma_z == sigma_px / s (NOT / s**2)
        assert d.sigma_z == pytest.approx(sigma_px / s, rel=1e-9)
        assert d.sigma_z != pytest.approx(sigma_px / (s * s), rel=1e-3)
    # observable_z lifted through the contract
    for p in lifted.places:
        assert p.observable_z is True and p.z == pytest.approx(z0, abs=1e-6)
    assert meta["sigma_px"] == sigma_px
    assert "scale_warning" not in meta


def test_orbit_depth_planar_foreshortening_adds_no_false_error():
    """45-degree planar foreshortening (the cos45 x-compression the rotation
    applies) leaves err == 0: no false high_rigidity rejection, no extra
    sigma_z beyond sigma_px / s."""
    m_a, m_b, align, va, vb, z0, R, sigma_px = _orbit_pair(drift=0.0)
    _, depths, _ = dorsal.orbit_depth(
        m_a, m_b, align, va, vb, sigma_px=sigma_px, max_rigidity_px=0.5)
    u, v = R[:2, 2]
    s = math.hypot(u, v)
    for d in depths:
        assert d.observable, (d.reason, d.rigidity_err)
        assert d.rigidity_err == pytest.approx(0.0, abs=1e-9)
        assert d.sigma_z == pytest.approx(sigma_px / s, rel=1e-9)


def test_orbit_depth_rigidity_drift_widens_sigma_z():
    """Real scale/rigidity drift (perpendicular anchor error) widens
    sigma_z through hypot(sigma_px, err) / s while z stays unbiased."""
    m_a, m_b, align, va, vb, z0, R, sigma_px = _orbit_pair(drift=0.0)
    _, clean, _ = dorsal.orbit_depth(
        m_a, m_b, align, va, vb, sigma_px=sigma_px, max_rigidity_px=1000.)
    m_a2, m_b2, align2, va, vb, z0, R, sigma_px = _orbit_pair(drift=2.5)
    _, drifted, _ = dorsal.orbit_depth(
        m_a2, m_b2, align2, va, vb, sigma_px=sigma_px, max_rigidity_px=1000.)
    u, v = R[:2, 2]
    s = math.hypot(u, v)
    for dc, dd in zip(clean, drifted):
        assert dd.observable
        # drift is perpendicular to (u, v): it enters err exactly, z never
        assert dd.z == pytest.approx(dc.z, abs=1e-9)
        assert dd.z == pytest.approx(z0, abs=1e-6)
        assert dd.rigidity_err == pytest.approx(2.5, abs=1e-9)
        assert dd.sigma_z == pytest.approx(
            math.hypot(sigma_px, dd.rigidity_err) / s, rel=1e-9)
        assert dd.sigma_z > dc.sigma_z
    # beyond the rigidity bound the pin is rejected, not silently widened
    _, rejected, _ = dorsal.orbit_depth(
        m_a2, m_b2, align2, va, vb, sigma_px=sigma_px, max_rigidity_px=1.0)
    assert any(d.reason == "high_rigidity_residual" for d in rejected)


def test_orbit_depth_alignment_scale_is_informational_only():
    """The isotropic |sqrt(sx*sy) - 1| > 0.25 warning is gone: anisotropic
    foreshortening (1.2 x 0.8) and even severe / non-finite alignment scales
    never warn and never change z -- meta['alignment_scale'] is reported
    as information only."""
    for scale in ((1.0, 1.0), (1.2, 0.8), (2.0, 2.0),
                  (float("inf"), 1.0)):
        m_a, m_b, align, va, vb, z0, R, _ = _orbit_pair(scale=scale)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _, depths, meta = dorsal.orbit_depth(
                m_a, m_b, align, va, vb, sigma_px=0.5, max_rigidity_px=1000.)
        assert not [w for w in caught
                    if issubclass(w.category, RuntimeWarning)], scale
        assert meta["alignment_scale"] == scale
        assert "scale_warning" not in meta
        if all(math.isfinite(v) for v in scale):
            assert all(d.z == pytest.approx(12.0, abs=1e-6)
                       for d in depths)


# ------------------------------------- match_pair affine exports (Pack 1)
def test_match_pair_exports_raw_affine_and_uniqueness_margin():
    rng = np.random.default_rng(7)
    reads = [_readouts("r%d" % k, rng) for k in range(6)]
    pa = _map("a:v", "a/o", n=6, reads=reads)
    pb = _map("b:v", "b/o", n=6, reads=reads, offset=(6.0, -4.0))
    res = COR.match_pair(pa, pb, assign_mode="local")
    # additive keys: everything pre-Pack-1 is still there
    for key in ("alignment", "seconds", "n_matched", "scores", "families",
                "global_scale", "vote_conflict", "channel_votes"):
        assert key in res
    A = res["a_matrix"]
    t = res["translation"]
    ca = res["a_center"]
    assert isinstance(A, np.ndarray) and A.shape == (2, 2)
    assert np.isfinite(A).all() and np.linalg.det(A) > 0.0
    assert len(t) == 2 and len(ca) == 2
    assert all(math.isfinite(float(v)) for v in (*t, *ca))
    # a_center is the median of map A's anchors -- exactly what _warp uses
    anchors = np.asarray([p.anchor for p in pa.places], dtype=np.float64)
    assert ca == pytest.approx(tuple(np.median(anchors, axis=0)), abs=1e-12)
    # the raw affine really is the refinement transform: the same warp the
    # scorer used reproduces the reported translation at a_center itself
    assert COR._warp(np.asarray(ca, dtype=float).reshape(1, 2),
                     A, np.asarray(t, dtype=float), np.asarray(ca, dtype=float)
                     )[0] == pytest.approx(np.asarray(t, dtype=float), abs=1e-9)
    # uniqueness margin helper (local vs union_best analysis)
    assert math.isfinite(res["uniqueness_margin_mean"])
    assert res["uniqueness_margin_min"] <= res["uniqueness_margin_mean"]
    res_u = COR.match_pair(pa, pb, assign_mode="union_best")
    assert math.isfinite(res_u["uniqueness_margin_mean"])


# ------------------------------------- A5 pure-geometry conf (Pack 1)
_KIND = {"BOUNDARY": "contour_collinear", "COLOUR": "colour_smooth",
         "SURFACE": "texture_consistent", "STRUCTURE": "radial_layout"}


def _conf_world(seed=5):
    """Synthetic pair + geometries whose EDGE WEIGHTS are pure functions of
    the node readouts (so recomputing them after a readout change really
    moves every coupled weight)."""
    rng = np.random.default_rng(seed)
    n = 6
    ids = tuple("p%03d" % k for k in range(n))
    pm_a = NS(places=[NS(anchor=(float(k) * 12.0, float(k % 3) * 9.0))
                      for k in range(n)],
              place_ids=ids, extent=80.0)
    pm_b = NS(places=[NS(anchor=(float(k) * 12.0 + 5.0,
                                 float(k % 3) * 9.0 + 4.0))
                      for k in range(n)],
              place_ids=tuple("q%03d" % k for k in range(n)), extent=80.0)
    dims = {ch: (8 if ch != "STRUCTURE" else 5) for ch in CHANNELS}
    za = {ch: rng.uniform(0.05, 0.9, size=(n, dims[ch])) for ch in CHANNELS}
    zb = {ch: za[ch] + rng.normal(scale=0.05, size=za[ch].shape)
          for ch in CHANNELS}

    def build_geoms(za_, zb_, *, perturb_extras=False, weight_delta=0.0):
        geoms = {}
        for ch in CHANNELS:
            edges_a, edges_b = [], []
            for i in range(n - 1):
                j = i + 1
                # coupled weight: EXACTLY a node-readout agreement
                w_a = float(np.mean(np.exp(
                    -((za_[ch][i] - zb_[ch][j]) ** 2)
                    / C.READOUT_TEMPERATURE[ch])))
                w_b = float(np.mean(np.exp(
                    -((zb_[ch][i] - za_[ch][j]) ** 2)
                    / C.READOUT_TEMPERATURE[ch])))
                #: per-edge gap so geometry-only weights VARY across edges
                #: (otherwise every weighted mean is weighting-invariant
                #: and the coupled/geometry_only sanity check is vacuous)
                gap = 0.2 + 0.1 * i
                if perturb_extras:
                    # readout-derived extras the OLD conf leaked through
                    extra_a = (("d_opponent_a", 40.0 + i),
                               ("delta_e", 12.0 + i), ("gap_n", gap))
                    extra_b = (("d_opponent_a", -40.0 - i),
                               ("delta_e", 30.0 + i), ("gap_n", gap))
                else:
                    # alternating sign agreement -> per-edge best differs
                    agree = 1.0 if i % 2 == 0 else -1.0
                    extra_a = (("d_opponent_a", 1.0), ("gap_n", gap))
                    extra_b = (("d_opponent_a", agree), ("gap_n", gap))
                bear = 0.3 + 0.05 * i
                dist = 0.15 + 0.01 * i
                edges_a.append(C.GeometryEdge(
                    ids[i], ids[j], _KIND[ch],
                    min(1.0, max(0.0, w_a + weight_delta)), bear, dist,
                    extra_a))
                edges_b.append(C.GeometryEdge(
                    "q%03d" % i, "q%03d" % j, _KIND[ch],
                    min(1.0, max(0.0, w_b + weight_delta)), bear, dist,
                    extra_b))
            geoms["A_%s" % ch] = C.ChannelGeometry(
                ch, "va", ids, tuple(edges_a))
            geoms["B_%s" % ch] = C.ChannelGeometry(
                ch, "vb", tuple("q%03d" % k for k in range(n)),
                tuple(edges_b))
        return geoms

    pairs = [(i, i) for i in range(n)]
    return pm_a, pm_b, za, zb, pairs, build_geoms


def _score_with(za, zb, geoms_a, geoms_b, pairs, pm_a, pm_b, **kw):
    return COR._score(pairs, za, zb, pm_a, pm_b, geoms_a, geoms_b,
                      a_matrix=np.eye(2), **kw)


def test_conf_bit_identical_under_recomputed_readout_weights():
    """STRICT A5 gate: modify node readouts AND recompute every coupled
    edge weight from those modified readouts on the SAME geometry (plus
    perturb the readout-derived extras) -> ``conf`` is bit-identical
    (0.0 diff), while the coupled topology score really does move."""
    pm_a, pm_b, za, zb, pairs, build = _conf_world()
    g = build(za, zb)

    def bundle(g_, side):
        return {ch: g_["%s_%s" % (side, ch)] for ch in CHANNELS}
    s1 = _score_with(za, zb, bundle(g, "A"), bundle(g, "B"),
                     pairs, pm_a, pm_b)
    # (a) readouts changed ...
    rng = np.random.default_rng(99)
    za2 = {ch: za[ch] + rng.normal(scale=0.6, size=za[ch].shape)
           for ch in CHANNELS}
    zb2 = {ch: zb[ch] + rng.normal(scale=0.6, size=zb[ch].shape)
           for ch in CHANNELS}
    # (b) ... AND every coupled edge weight recomputed from them,
    #     AND the readout-derived extras perturbed
    g2 = build(za2, zb2, perturb_extras=True, weight_delta=0.35)
    s2 = _score_with(za2, zb2, bundle(g2, "A"), bundle(g2, "B"),
                     pairs, pm_a, pm_b)
    # the coupled signals really changed (the test is sensitive) ...
    assert s2["topology"] != s1["topology"]
    assert s2["by_channel"] != s1["by_channel"]
    # ... but the pure-geometry conf is BIT-identical
    assert s1["conf"] == s2["conf"], (s1["conf"], s2["conf"])
    assert isinstance(s1["conf"], float)


def test_conf_independent_of_edge_weight_mode():
    """conf is computed regardless of edge_weight_mode: coupled and
    geometry_only report the exact same value."""
    pm_a, pm_b, za, zb, pairs, build = _conf_world()
    g = build(za, zb)

    def bundle(g_, side):
        return {ch: g_["%s_%s" % (side, ch)] for ch in CHANNELS}
    s_coupled = _score_with(za, zb, bundle(g, "A"), bundle(g, "B"),
                            pairs, pm_a, pm_b, edge_weight_mode="coupled")
    s_geom = _score_with(za, zb, bundle(g, "A"), bundle(g, "B"),
                         pairs, pm_a, pm_b, edge_weight_mode="geometry_only")
    assert s_coupled["conf"] == s_geom["conf"]
    # sanity: the coupled topology itself DOES differ across modes
    assert s_coupled["topology"] != s_geom["topology"]


def test_conf_neutral_without_edges():
    pm_a, pm_b, za, zb, pairs, _ = _conf_world()
    s = COR._score(pairs, za, zb, pm_a, pm_b, None, None)
    assert s["conf"] == 0.5                      # no typed edges -> neutral


# ------------------------------------- _relational_term (Pack 1)
def test_relational_term_default_uses_full_pair_set():
    """Default max_pairs=None: ALL C(m, 2) pair-of-pairs contribute -- the
    old linspace subsample over the distance-sorted list is gone.  The
    explicit int cap still reproduces the old opt-in behaviour exactly."""
    rng = np.random.default_rng(8)
    m = 100                                     # > the old default cap of 64
    pa = rng.normal(size=(m, 2)) * 40.0
    pb = rng.normal(size=(m, 2)) * 40.0
    A = np.array([[0.9, -0.2], [0.2, 0.9]])
    pairs = [(i, i) for i in range(m)]
    full = COR._relational_term(pairs, pa, pb, A)          # default = None
    # reference: every pair-of-pairs, no subsample
    R = A
    vals = []
    for u in range(m):
        for v in range(u + 1, m):
            va_ = (pa[v] - pa[u]) @ R.T
            vb_ = pb[v] - pb[u]
            na = math.hypot(float(va_[0]), float(va_[1]))
            nb = math.hypot(float(vb_[0]), float(vb_[1]))
            if na <= 1e-9 or nb <= 1e-9:
                continue
            ba = math.atan2(float(va_[1]), float(va_[0]))
            bb = math.atan2(float(vb_[1]), float(vb_[0]))
            vals.append(COR._bearing_agreement(ba, bb)
                        * COR._ratio_agreement(na, nb, 1.0))
    assert full == pytest.approx(float(np.mean(vals)), abs=1e-12)
    assert len(vals) == m * (m - 1) // 2 == 4950
    # explicit opt-in cap reproduces the linspace subsample bit-for-bit
    capped = COR._relational_term(pairs, pa, pb, A, max_pairs=64)
    idx = np.linspace(0, m - 1, 64).astype(int)
    sub = [pairs[int(k)] for k in idx]
    vals_sub = []
    for u in range(64):
        for v in range(u + 1, 64):
            iu, iv = sub[u][0], sub[v][0]
            va_ = (pa[iv] - pa[iu]) @ R.T
            vb_ = pb[iv] - pb[iu]
            na = math.hypot(float(va_[0]), float(va_[1]))
            nb = math.hypot(float(vb_[0]), float(vb_[1]))
            if na <= 1e-9 or nb <= 1e-9:
                continue
            ba = math.atan2(float(va_[1]), float(va_[0]))
            bb = math.atan2(float(vb_[1]), float(vb_[0]))
            vals_sub.append(COR._bearing_agreement(ba, bb)
                            * COR._ratio_agreement(na, nb, 1.0))
    assert capped == pytest.approx(float(np.mean(vals_sub)), abs=1e-12)
    # the cap really is an opt-in: default and capped differ here
    assert abs(full - capped) > 1e-6
    with pytest.raises(ValueError):
        COR._relational_term(pairs, pa, pb, A, max_pairs=1)


def test_relational_term_pools_mean_trimmed_median():
    """pool='mean' | 'trimmed' (10% each tail) | 'median': one corrupted
    match makes mean < trimmed <= median, all bounded in [0, 1]."""
    rng = np.random.default_rng(4)
    m = 6
    A = np.eye(2)
    pa = rng.normal(size=(m, 2)) * 30.0
    pb = pa @ A.T + np.array([3.0, -2.0])       # perfectly consistent
    pb[-1] = pb[-1] + np.array([25.0, 18.0])   # one drifted pin
    pairs = [(i, i) for i in range(m)]
    mean = COR._relational_term(pairs, pa, pb, A, pool="mean")
    trimmed = COR._relational_term(pairs, pa, pb, A, pool="trimmed")
    median = COR._relational_term(pairs, pa, pb, A, pool="median")
    for v in (mean, trimmed, median):
        assert 0.0 <= v <= 1.0
    assert mean < trimmed <= median, (mean, trimmed, median)
    # defaults: mean is the shipped behaviour
    assert COR._relational_term(pairs, pa, pb, A) == mean
    with pytest.raises(ValueError):
        COR._relational_term(pairs, pa, pb, A, pool="mode")


def test_relational_term_use_warp_toggle():
    """use_warp=True rotates A's inter-place vector by R (shipped);
    False compares in the identity frame -- a 90-degree pose then scores
    near-zero instead of near-one."""
    m = 5
    ang = math.pi / 2.0
    R = np.array([[math.cos(ang), -math.sin(ang)],
                  [math.sin(ang), math.cos(ang)]])
    rng = np.random.default_rng(2)
    pa = rng.normal(size=(m, 2)) * 30.0
    pb = pa @ R.T + np.array([5.0, 5.0])        # consistent WITH the warp
    pairs = [(i, i) for i in range(m)]
    warped = COR._relational_term(pairs, pa, pb, R, use_warp=True)
    identity = COR._relational_term(pairs, pa, pb, R, use_warp=False)
    assert warped > 0.99, warped
    assert identity < 0.3, identity
    # identity pose: both toggles agree exactly
    eye = np.eye(2)
    pb2 = pa @ eye.T
    assert COR._relational_term(pairs, pa, pb2, eye, use_warp=True) == \
        pytest.approx(
            COR._relational_term(pairs, pa, pb2, eye, use_warp=False),
            abs=1e-12)


def test_match_pair_rejects_bad_rel_knob_values():
    rng = np.random.default_rng(1)
    reads = [_readouts("r%d" % k, rng) for k in range(4)]
    pa = _map("a:v", "a/o", n=4, reads=reads)
    pb = _map("b:v", "b/o", n=4, reads=reads, offset=(4.0, 1.0))
    with pytest.raises(ValueError, match="rel_pool"):
        COR.match_pair(pa, pb, rel_pool="bogus")
    with pytest.raises(ValueError, match="rel_max_pairs"):
        COR.match_pair(pa, pb, rel_max_pairs=1)


# ------------------------------------- struct floor toggle (Pack 1)
def test_struct_floor_toggle():
    """use_struct_floor=True (default) keeps the audited damp; False
    ablates it -- the collapse is no longer multiplied down."""
    from matching.m70.contracts import READOUT_TEMPERATURE
    n = 4
    pm_a = NS(places=[object()] * n, place_ids=tuple("p%d" % k
                                                     for k in range(n)))
    pm_b = NS(places=[object()] * n, place_ids=tuple("q%d" % k
                                                     for k in range(n)))
    T = READOUT_TEMPERATURE["STRUCTURE"]
    delta = math.sqrt(4.0 * T)                  # s = exp(-4) < STRUCT_FLOOR
    za = {ch: np.full((n, 8), 0.9) for ch in CHANNELS}
    za["STRUCTURE"] = np.full((n, 5), 0.0)
    zb = {ch: za[ch].copy() for ch in CHANNELS}
    zb["STRUCTURE"] = za["STRUCTURE"] + delta
    pairs = [(0, 0)]
    sc_on = COR._score(pairs, za, zb, pm_a, pm_b, None, None)
    sc_off = COR._score(pairs, za, zb, pm_a, pm_b, None, None,
                        use_struct_floor=False)
    s = float(np.exp(-4.0))
    assert s < 0.5
    undamped = np.mean([0.25, 0.25, 0.25, s * 0.25])
    factor = 0.4 + 0.6 * s / 0.5
    assert sc_on["combined"] == pytest.approx(undamped * factor, abs=1e-9)
    assert sc_off["combined"] == pytest.approx(undamped, abs=1e-9)
    assert sc_off["combined"] > sc_on["combined"]
    # default path unchanged (no kwarg == True)
    sc_default = COR._score(pairs, za, zb, pm_a, pm_b, None, None)
    assert sc_default["combined"] == sc_on["combined"]
    # above the floor both agree
    delta2 = math.sqrt(0.25 * T)
    za2 = {ch: za[ch].copy() for ch in CHANNELS}
    zb2 = {ch: za2[ch].copy() for ch in CHANNELS}
    zb2["STRUCTURE"] = za2["STRUCTURE"] + delta2
    on2 = COR._score(pairs, za2, zb2, pm_a, pm_b, None, None)
    off2 = COR._score(pairs, za2, zb2, pm_a, pm_b, None, None,
                      use_struct_floor=False)
    assert on2["combined"] == pytest.approx(off2["combined"], abs=1e-12)


# ------------------------------------- foveated build (Pack 1)
_CORPUS = str(ROOT / "data" / "ETH-80-master")
_HAS_CORPUS = (ROOT / "data" / "ETH-80-master" / "1" / "3").is_dir()


@pytest.mark.skipif(not _HAS_CORPUS, reason="ETH-80 corpus not fetched")
def test_build_foveated_place_map_validates_region():
    import m58_labels as LB
    path = LB.image_path(_CORPUS, "apple/3", view="000-000")
    with pytest.raises(ValueError, match="region"):
        PM_fov(path, view_id="x", object_id="apple/3", region=None)
    with pytest.raises(ValueError, match="region"):
        PM_fov(path, view_id="x", object_id="apple/3", region=(10.0, 10.0))
    with pytest.raises(ValueError, match="region"):
        PM_fov(path, view_id="x", object_id="apple/3",
               region=(10.0, 10.0, 0.0))
    with pytest.raises(ValueError, match="region"):
        PM_fov(path, view_id="x", object_id="apple/3",
               region=(float("nan"), 10.0, 50.0))


def PM_fov(path, **kw):
    from matching.m70 import placemap as PM
    return PM.build_foveated_place_map(path, **kw)


@pytest.mark.skipif(not _HAS_CORPUS, reason="ETH-80 corpus not fetched")
def test_build_foveated_place_map_restricts_build_to_roi():
    """True where-first foveation: Places are BUILT inside the salience
    circle (not filtered afterwards) -- every anchor lies in the ROI disk
    and the count is <= the full-frame build."""
    import time
    import m58_labels as LB
    from matching.m70 import placemap as PM
    path = LB.image_path(_CORPUS, "apple/3", view="000-000")
    t0 = time.perf_counter()
    full = PM.build_place_map(path, view_id="apple/3:000-000",
                              object_id="apple/3")
    t_full = time.perf_counter() - t0
    # ROI: disk of radius extent/2 around the full map's centroid -- the
    # natural salience circle for this view (extent is the object diameter)
    cx, cy = full.centroid
    region = (float(cx), float(cy), float(full.extent))
    t0 = time.perf_counter()
    fov = PM.build_foveated_place_map(path, view_id="apple/3:000-000:fov",
                                      object_id="apple/3", region=region)
    t_fov = time.perf_counter() - t0
    # every foveated anchor is inside the ROI disk (radius extent / 2)
    for p in fov.places:
        d = math.hypot(p.anchor[0] - cx, p.anchor[1] - cy)
        assert d <= 0.5 * full.extent + 1e-9, (p.place_id, d)
    assert len(fov.places) <= len(full.places)
    assert 0 < len(fov.places)
    # readouts stay contract-shaped
    assert len(fov.readouts) == len(fov.places)
    assert all(len(getattr(r, ch.lower())) == C.READOUT_DIMS[ch]
               for r in fov.readouts for ch in CHANNELS)
    # diagnostics for the M3 report (not a hard gate: CI timing is noisy)
    print("\nfoveated build: full=%d places %.3fs | region=%d places %.3fs"
          % (len(full.places), t_full, len(fov.places), t_fov))


# ------------------------------------- query_weighting modes (Pack 1)
def _cohort(n=14, seed=0):
    rng = np.random.default_rng(seed)
    rows = {}
    for k in range(n):
        obj = "o/%d" % k
        base = rng.normal(scale=1.0, size=len(CHANNELS))
        rows[obj] = {ch: float(base[i] + rng.normal(scale=0.3))
                     for i, ch in enumerate(CHANNELS)}
    return rows


def test_query_weights_uniform_reliability_isolates_spread():
    rows = _cohort()
    uniform = query_weighting.query_weights(rows, "uniform")
    assert uniform.reason == "ok" and not uniform.abstained
    assert set(uniform.weights) == set(CHANNELS)
    # mode spelling gives the identical answer
    same = query_weighting.query_weights(
        rows, {ch: 1.0 for ch in CHANNELS}, reliability_mode="uniform")
    assert dict(same.weights) == dict(uniform.weights)
    # skewed reliabilities MUST differ from uniform (the modes are distinct)
    skewed = query_weighting.query_weights(
        rows, {"BOUNDARY": 1.0, "COLOUR": 1.0, "SURFACE": 1.0,
               "STRUCTURE": 0.1})
    assert dict(skewed.weights) != dict(uniform.weights)
    # with uniform reliabilities the weight order follows pure spread
    spread = np.asarray([uniform.spread[ch] for ch in CHANNELS])
    weights = np.asarray([uniform.weights[ch] for ch in CHANNELS])
    assert np.corrcoef(spread, weights)[0, 1] > 0.9


def test_query_weights_same_scheme_reliabilities_accepted():
    """Option (b): reliabilities derived from SAME-SCHEME 2-fold OOF AUCs
    (via reliability_from_auc) feed straight in -- no LOO-21 anywhere."""
    from matching.m70 import variable_similarity as VS
    # the audited same-scheme fit32 2-fold OOF AUCs (M70 dilution audit)
    oof = {"BOUNDARY": 0.5402, "COLOUR": 0.6026, "SURFACE": 0.5768,
           "STRUCTURE": 0.5037}
    rel = VS.reliability_from_auc(oof)
    assert set(rel) == set(CHANNELS)
    assert rel["COLOUR"] > rel["STRUCTURE"] > 0.0
    rows = _cohort(seed=3)
    qw = query_weighting.query_weights(rows, rel)
    assert qw.reason == "ok" and not qw.abstained
    # STRUCTURE at 0.5037 is just above chance -> NOT vetoed in standard mode
    assert qw.weights["STRUCTURE"] >= 0.25


def test_query_weights_veto_below_chance_is_experimental():
    rows = _cohort(seed=4)
    rel = {"BOUNDARY": 0.7, "COLOUR": 1.0, "SURFACE": 0.8,
           "STRUCTURE": 0.45}                  # STRUCTURE at/below chance
    standard = query_weighting.query_weights(rows, rel)
    vetoed = query_weighting.query_weights(rows, rel,
                                           reliability_mode="veto_below_chance")
    assert standard.reason == "ok" and vetoed.reason == "ok"
    # the below-chance channel is clamped to the weight floor
    assert vetoed.weights["STRUCTURE"] == pytest.approx(0.25)
    assert vetoed.weights["STRUCTURE"] < standard.weights["STRUCTURE"]
    # Active channels are renormalized to the remaining capped budget.
    assert sum(vetoed.weights.values()) == pytest.approx(len(CHANNELS))
    ratios = [vetoed.weights[ch] / standard.weights[ch]
              for ch in ("BOUNDARY", "COLOUR", "SURFACE")]
    assert max(ratios) - min(ratios) < 1e-9
    # experimental arms must NOT be the default
    import inspect
    sig = inspect.signature(query_weighting.query_weights)
    assert sig.parameters["reliability_mode"].default == "standard"
    assert "veto_below_chance" in query_weighting.RELIABILITY_MODES
    # every channel at/below chance -> explicit abstain, not silent uniform
    all_bad = {ch: 0.4 for ch in CHANNELS}
    abstained = query_weighting.query_weights(
        rows, all_bad, reliability_mode="veto_below_chance")
    assert abstained.abstained
    assert abstained.reason == "all_channels_below_chance"
    with pytest.raises(ValueError):
        query_weighting.query_weights(rows, rel,
                                      reliability_mode="nope")
    with pytest.raises(ValueError):
        query_weighting.query_weights(rows, "nope")


def test_match_pair_conf_geometry_is_readout_independent_on_fixed_correspondence():
    """End-to-end fixed selected-pair contract: readouts and recomputed
    readout-coupled edge weights may change, while geometry-only conf is
    exactly invariant when match_pair selects the same pairs."""
    rng = np.random.default_rng(181)
    n = 6
    reads_a = [_readouts("a%d" % i, rng) for i in range(n)]
    reads_b = [_readouts("b%d" % i, rng) for i in range(n)]
    # Start with closely corresponding readouts to stabilize geom-first
    # matching, then perturb the complete readout vectors in a second run.
    reads_b = [_reid(reads_a[i], "b%d" % i) for i in range(n)]
    pa = _map("geometry-A", "obj", n=n, reads=reads_a)
    pb = _map("geometry-B", "obj", n=n, reads=reads_b, offset=(5., -3.))

    def geometries(ma, mb, noise=0.0):
        result_a, result_b = {}, {}
        for ch in CHANNELS:
            def edges(left, right, shift):
                out = []
                for i in range(n - 1):
                    j = i + 1
                    ra, rb = left.readouts[i].channel(ch), right.readouts[j].channel(ch)
                    agr = float(np.mean(np.exp(-((np.asarray(ra) - rb) ** 2)
                                               / C.READOUT_TEMPERATURE[ch])))
                    out.append(C.GeometryEdge(
                        left.place_ids[i], left.place_ids[j], _KIND[ch],
                        min(1., max(.01, agr + shift)), .2 + .04 * i,
                        .1 + .02 * i))
                return tuple(out)
            result_a[ch] = C.ChannelGeometry(ch, ma.view_id, ma.place_ids,
                                             edges(ma, mb, noise))
            result_b[ch] = C.ChannelGeometry(ch, mb.view_id, mb.place_ids,
                                             edges(mb, ma, noise))
        return result_a, result_b

    ga, gb = geometries(pa, pb)
    first = COR.match_pair(pa, pb, geoms_a=ga, geoms_b=gb,
                           selection="geom_first", assign_mode="local")
    # Same geometry and exact same fixed shared correspondences; alter the
    # values that feed node similarities and the edge salience weights.
    changed_a = [C.PlaceReadouts(
        r.place_id,
        tuple(v * 1.07 + .013 for v in r.boundary),
        tuple(v * .93 - .011 for v in r.colour),
        tuple(v * 1.04 + .009 for v in r.surface),
        tuple(v * .96 - .007 for v in r.structure)) for r in pa.readouts]
    changed_b = [C.PlaceReadouts(
        r.place_id,
        tuple(v * .97 - .008 for v in r.boundary),
        tuple(v * 1.05 + .012 for v in r.colour),
        tuple(v * .92 - .006 for v in r.surface),
        tuple(v * 1.03 + .005 for v in r.structure)) for r in pb.readouts]
    pa2 = C.PlaceMap(pa.view_id, pa.object_id, pa.centroid, pa.extent,
                     pa.support_radius, pa.places, tuple(changed_a))
    pb2 = C.PlaceMap(pb.view_id, pb.object_id, pb.centroid, pb.extent,
                     pb.support_radius, pb.places, tuple(changed_b))
    ga2, gb2 = geometries(pa2, pb2)
    second = COR.match_pair(pa2, pb2, geoms_a=ga2, geoms_b=gb2,
                            selection="geom_first", assign_mode="local")
    assert first["alignment"].pairs == second["alignment"].pairs
    assert first["scores"]["conf"] == second["scores"]["conf"]
    assert any(ga[ch].edges[0].weight != ga2[ch].edges[0].weight
               for ch in CHANNELS)
