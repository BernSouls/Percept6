"""Build Z8a Phase-1 regression tests (unwired independent specialists).

Covers, per link:
  pre-step  screened-Poisson Dirichlet double-count fix in
            ``_sp_assemble`` (border couplings folded once).
  L1        static ``bg_eff`` tracks enter the ordinal scope as
            labelled background (fg_weight 0.0); ego similarity
            short-circuit only on near-perfect fits; verified-EgoObs
            parallel-flow unlock in motion_parallax_order; pure yaw
            and tilted-plane negatives.
  L2a       resolved multi-cue DAG (not motion_parallax alone)
            feeds rasterize_depth_order -> _fuse_gain only; binary
            mask bit-identical with/without dord; per-cue edge
            counts recorded.
  L3        luminance validity decoupled from colour validity:
            clipped white keeps BOUNDARY/STRUCTURE, blinds COLOUR.
  L12       verify visibility witness -> condition_confidence
            STRUCTURE scaling for the verified object only;
            failed pose / stale state cache nothing.
  L14       foreground-only looming witness caps the Z4 gate
            aperture growth (1.20 base); ego subtracted once;
            _staged_scale never touched.

All expectations are measured on the fixed code (probe values are
recorded inline where a bound was recalibrated).
"""
from __future__ import annotations

import math
import types

import numpy as np
import pytest
from scipy.sparse.linalg import spsolve

import mechanisms.contracts.contracts as C
import mechanisms.motion_ego_rigidity.dorsal as D
import mechanisms.fixed_features.frontend as frontend
import mechanisms.channels_placemap.placemap as PM
from mechanisms.channels_placemap.placemap_v2_precompute import _view_precompute
import mechanisms.motion_ego_rigidity.ego as EGO
import mechanisms.figure.figure as FIG
from mechanisms.motion_ego_rigidity.ego import EgoObs, EgoRegime, classify_ego_regime
from mechanisms.figure.figure import _fuse_gain
from mechanisms.enclosure.enclosure import _SP_K_LAM, _diffuse_enclosure, _sp_assemble

W0, H0 = 640, 480


# ---------------------------------------------------------------- helpers
def _pm(pts, pids, view="vw", extent=200.0, support=30.0, seed=0):
    """Synthetic PlaceMap with zero/random readouts at given anchors."""
    places = tuple(
        C.Place(pid, view, "o/1", "sample", (float(x), float(y)),
                (W0 / 2, H0 / 2), float(extent), 0.0, 0.0, 0.0, 0.0, 3, 8)
        for pid, (x, y) in zip(pids, pts))
    dims = C.readout_dims_for("v1")  # [Part 3] was "v2"
    rng = np.random.default_rng(seed)
    rds = tuple(
        C.PlaceReadouts(pid, *[
            tuple(float(v) for v in rng.normal(size=dims[ch]))
            for ch in C.CHANNELS])
        for pid in pids)
    return C.PlaceMap(view, "o/1", (W0 / 2, H0 / 2), float(extent),
                      float(support), places, rds)


def _cloud_pm(pts, pids, **kw):
    return _pm(pts, pids, **kw)


def _two_plane(seed=7, noise=0.08, near_flow=12.0, far_flow=4.0, n=30):
    rng = np.random.default_rng(seed)
    near = np.c_[rng.uniform(30, W0 - 30, n), rng.uniform(30, H0 - 30, n)]
    far = np.c_[rng.uniform(30, W0 - 30, n), rng.uniform(30, H0 - 30, n)]
    prev = np.vstack([near, far])
    cur = prev.copy()
    cur[:n] += [near_flow, 0.0]
    cur[n:] += [far_flow, 0.0]
    cur = cur + rng.normal(0, noise, cur.shape)
    return prev, cur, n


# ---------------------------------------------------------------- pre-step
def test_sp_assemble_dirichlet_single_count():
    for n in (7, 16, 33):
        cond = np.ones((n, n))
        lam = _SP_K_LAM / float(n) ** 2
        A, rhs = _sp_assemble(cond, lam)
        v = spsolve(A, rhs).reshape(n, n)
        assert float(v.min()) >= 0.0
        assert float(v.max()) == pytest.approx(1.0, abs=1e-9)
        # interior strictly below the Dirichlet value (no overshoot)
        assert float(v[1:-1, 1:-1].max()) < 1.0
    # [Build Z8b Bug 0.1] exact 4-wall symmetry on 7x7 (lam=36/49):
    # the Z8a build shipped with sel2 identically False, dropping
    # every top/left Dirichlet fold (centre read 0.1312, min at the
    # cold top/left borders).  Fixed operator: min == centre ==
    # 0.2624, max == 1.0 (borders), full flip symmetry.
    n = 7
    A, rhs = _sp_assemble(np.ones((n, n)), _SP_K_LAM / float(n) ** 2)
    v = spsolve(A, rhs).reshape(n, n)
    assert float(v.min()) == pytest.approx(0.2624, abs=1e-3)
    assert float(v.max()) == pytest.approx(1.0, abs=1e-9)
    assert float(v[3, 3]) == pytest.approx(0.2624, abs=1e-3)
    assert float(v[1, 1]) == pytest.approx(float(v[5, 5]))
    assert np.allclose(v, v[::-1])
    assert np.allclose(v, v[:, ::-1])


def test_diffuse_enclosure_bounds_empty_and_ringed():
    h, w = 96, 128
    enc0 = _diffuse_enclosure((h, w), np.zeros((h, w)))
    assert float(enc0.max()) == 0.0
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((xx - 64) ** 2 + (yy - 48) ** 2)
    edge = np.zeros((h, w))
    edge[np.abs(r - 15) <= 1.5] = 1.0
    enc = _diffuse_enclosure((h, w), edge)
    assert float(enc.min()) >= 0.0 and float(enc.max()) <= 1.0
    assert float(enc[r <= 7].mean()) > 0.70
    assert float(enc[r <= 7].mean()) > float(enc[r >= 35].mean()) + 0.3


# --------------------------------------------------------------------- L1
def test_l1_two_plane_pan_abstains_without_gyro_witness():
    # [Build Z8a.1 #1] the Z8a "verified-parallel" unlock (ego
    # parallax_observable + ||R-I||_F < 0.02) is CLOSED: on a pure
    # lateral pan the flow is parallel and yaw-vs-translation is
    # indistinguishable from the ego fit alone (measured sign
    # inversion risk on the centred-subject adversarial case).  The
    # ego regime classification is unchanged, but the cue abstains
    # with zero edges unless an independent gyro witness is given;
    # WITH the witness the edges unlock with correct near/far signs.
    prev, cur, n = _two_plane()
    obs = classify_ego_regime(prev, cur, np.ones(len(prev), bool),
                              (W0, H0), noise_px=0.35)
    assert obs.regime is EgoRegime.TRANSLATION_PARALLAX
    assert obs.parallax_observable
    s, R, t = obs.transform_2d
    assert float(np.linalg.norm(np.asarray(R) - np.eye(2))) < 0.02

    pids = [f"p{i}" for i in range(len(prev))]
    pm = _cloud_pm(prev, pids)
    field = D.tracked(pm, {pids[i]: tuple(cur[i] - prev[i])
                           for i in range(len(prev))})
    res = D.motion_parallax_order(
        pm, field, D.dominant(pm, field), obs,
        fg_weights={p: 0.0 for p in pids})
    assert not res.observable
    assert res.abstain_reason == "yaw_translation_ambiguity"
    assert res.ordinal_edges == ()
    # independent gyro witness reopens the parallel branch honestly
    res_g = D.motion_parallax_order(
        pm, field, D.dominant(pm, field), obs,
        fg_weights={p: 0.0 for p in pids}, gyro_omega=(0.0, 0.0))
    assert res_g.observable
    assert len(res_g.ordinal_edges) >= 40
    ok = tot = 0
    for e in res_g.ordinal_edges:
        i, j = int(e.near_id[1:]), int(e.far_id[1:])
        tot += 1
        ok += int(i < n and j >= n)   # near plane must be the near side
    assert tot and ok / tot > 0.9


def test_l1_pan_sweep_observable_rate():
    """Across pan/noise variants the verified unlock fires on a
    healthy fraction (>=35% required; reference run was 12/12)."""
    hits = 0
    trials = 12
    for k in range(trials):
        prev, cur, _n = _two_plane(seed=100 + k,
                                   noise=0.05 + 0.02 * (k % 4),
                                   near_flow=10.0 + (k % 3),
                                   far_flow=3.0 + (k % 2))
        obs = classify_ego_regime(prev, cur, np.ones(len(prev), bool),
                                  (W0, H0), noise_px=0.35)
        hits += int(obs.regime is EgoRegime.TRANSLATION_PARALLAX
                    and obs.parallax_observable)
    assert hits / trials >= 0.35


def test_l1_pure_yaw_abstains():
    rng = np.random.default_rng(3)
    prev = np.c_[rng.uniform(30, W0 - 30, 40), rng.uniform(30, H0 - 30, 40)]
    th = 0.02
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    cen = np.array([W0 / 2, H0 / 2])
    cur = (prev - cen) @ R.T + cen + np.array([2.0, 0.0])
    cur = cur + rng.normal(0, 0.08, cur.shape)
    obs = classify_ego_regime(prev, cur, np.ones(len(prev), bool),
                              (W0, H0), noise_px=0.35)
    assert obs.regime is not EgoRegime.TRANSLATION_PARALLAX
    assert not obs.parallax_observable
    pids = [f"q{i}" for i in range(len(prev))]
    pm = _pm(prev, pids)
    field = D.tracked(pm, {pids[i]: tuple(cur[i] - prev[i])
                           for i in range(len(prev))})
    res = D.motion_parallax_order(pm, field, D.dominant(pm, field), obs,
                                  fg_weights={p: 0.0 for p in pids})
    assert not res.observable and len(res.ordinal_edges) == 0
    # bare label (no verified EgoObs): parallel flow stays ambiguous
    res2 = D.motion_parallax_order(pm, field, D.dominant(pm, field),
                                   EgoRegime.TRANSLATION_PARALLAX)
    assert not res2.observable
    assert res2.abstain_reason == "yaw_translation_ambiguity"


def test_l1_tilted_plane_preserves_planar_fallback():
    rng = np.random.default_rng(4)
    prev = np.c_[rng.uniform(30, W0 - 30, 40), rng.uniform(30, H0 - 30, 40)]
    Hm = np.array([[1.005, 0.01, 3.0], [0.005, 1.0, -2.0],
                   [3e-05, -1.5e-05, 1.0]])
    q = np.c_[prev, np.ones(len(prev))] @ Hm.T
    cur = q[:, :2] / q[:, 2:3] + rng.normal(0, 0.08, prev.shape)
    obs = classify_ego_regime(prev, cur, np.ones(len(prev), bool),
                              (W0, H0), noise_px=0.35)
    # similarity fit is mediocre (frac<0.9) so H/F runs, H absorbs
    # the plane, F cannot prove parallax -> fallback PLANAR_2D kept
    # [Build Z9.5 F6] the regime LABEL survives (observable) but a
    # frac=0.475 similarity is no longer stamped drift_valid --
    # the runner must not adopt it as THE ego transform.
    assert obs.regime is EgoRegime.PLANAR_2D
    assert obs.observable and not obs.drift_valid


# --------------------------------------------------------------- runner rig
def _bare_runner(pm):
    from mechanisms.orchestrator.runner import Stage1Runner
    r = object.__new__(Stage1Runner)
    r._pm = pm
    r._cur_view_id = pm.view_id
    r._track_age = {}
    r._lk_by_track2d = {}
    r._pred2d = {}
    r._head_pid_by_tid = {}
    r._head_z_by_tid = {}
    r._last_place_to_tid = {}
    r._z5_ref_pm = id(pm)
    r._cf_weights = {}
    r._geoms = {}
    r.last_top_down_belief = None
    r.enable_top_down_feedback = False
    r.enable_cf_smoothing = False
    r.enable_ego_gate = True
    r.last_ego_obs = None
    r.enable_local_ordinal = False
    r.allow_ordinal_depth_edges = True
    r.enable_motion_gated_places = False
    r.ablate_cues = frozenset()
    r._prev_looming_extent = None
    r._last_looming = None
    r.last_cue_edge_counts = {}
    r._positions2d = {}
    r.tracks = types.SimpleNamespace(track_of=lambda pid: None)
    return r


def _ordinal_scene():
    """fg blob (claimed by fg tids) + bg two-plane static witness."""
    rng = np.random.default_rng(9)
    fg_pts = np.c_[rng.uniform(280, 360, 8), rng.uniform(200, 280, 8)]
    near_bg = np.c_[rng.uniform(30, 250, 18), rng.uniform(30, 450, 18)]
    far_bg = np.c_[rng.uniform(390, 610, 18), rng.uniform(30, 450, 18)]
    bg_pts = np.vstack([near_bg, far_bg])
    fg_pids = [f"F{i}" for i in range(8)]
    bg_pids = [f"B{i}" for i in range(len(bg_pts))]
    pts = np.vstack([fg_pts, bg_pts])
    pm = _pm(pts, fg_pids + bg_pids, extent=320.0, support=30.0)
    fg_tids = [f"t{i}" for i in range(8)]
    prev_pos = {fg_tids[i]: tuple(fg_pts[i]) for i in range(8)}
    cur_pos = {fg_tids[i]: tuple(fg_pts[i] + [6.0, 0.0]) for i in range(8)}
    # bg rows: CONVERGENT depth-dependent radial flow about the
    # frame centre (near scale 1.03, far 1.01).  [Build Z8a.1 #1]
    # the old pure-lateral pan is parallel flow and now abstains
    # honestly without a gyro witness; radial flow takes the
    # FOE branch, which needs no rotation witness.  Scales keep
    # displacements <= ~11px so cur_xy anchor matching (max 12px,
    # #3) binds every row to its own place.
    _ctr = np.array([320.0, 240.0])
    bg_prev = bg_pts.copy()
    bg_cur = bg_pts.copy()
    bg_cur[:18] = _ctr + 1.03 * (bg_pts[:18] - _ctr)
    bg_cur[18:] = _ctr + 1.01 * (bg_pts[18:] - _ctr)
    bg_tracks = (bg_prev, bg_cur, np.ones(len(bg_pts), bool))
    return pm, fg_pts, fg_pids, bg_pids, fg_tids, prev_pos, cur_pos, bg_tracks


def test_l1_runner_bg_tracks_feed_parallax_static_set_only():
    (pm, _fg_pts, fg_pids, bg_pids, fg_tids,
     prev_pos, cur_pos, bg_tracks) = _ordinal_scene()
    r = _bare_runner(pm)
    r._pred2d = {fg_tids[i]: prev_pos[fg_tids[i]] for i in range(8)}
    r._positions2d = dict(cur_pos)
    r.last_ego_obs = EgoObs(
        EgoRegime.TRANSLATION_PARALLAX, True,
        (1.0, np.eye(2), np.array([8.0, 0.0])),
        drift_valid=False, parallax_observable=True, confidence=0.9)
    r._update_ordinal_cues(prev_pos, cur_pos, bg_tracks=bg_tracks)
    # parallax observed, edges ONLY among bg places (fg excluded:
    # [Build Z8a.1 #2] common_fate now also runs under
    # TRANSLATION_PARALLAX on the planar fallback, but bg places
    # keep weight exactly 0.0 via the labelled-background branch)
    par = [c for c in r.last_cue_results if c.source_cue == "motion_parallax"]
    assert par and par[0].observable
    bgset = set(bg_pids)
    ends = {e.near_id for e in par[0].ordinal_edges} | \
           {e.far_id for e in par[0].ordinal_edges}
    assert ends and ends <= bgset
    assert not (ends & set(fg_pids))
    # near plane reads as the near side
    near_ids = {bg_pids[i] for i in range(18)}
    ok = tot = 0
    for e in par[0].ordinal_edges:
        tot += 1
        ok += int(e.near_id in near_ids and e.far_id not in near_ids)
    assert tot and ok / tot > 0.9
    # bg tracks never entered the tracked-position state
    assert r._positions2d == dict(cur_pos)
    # provenance recorded
    assert r.last_cue_edge_counts.get("motion_parallax", 0) > 0
    # L14 witness computed (abstains: pure translation, no expansion)
    assert r._last_looming is not None
    assert r._prev_looming_extent == float(pm.extent)


# --------------------------------------------------------------------- L2a
def test_l2a_resolved_dag_rasterizes_without_parallax():
    pts = np.array([[80.0, 60.0], [200.0, 60.0], [140.0, 130.0],
                    [60.0, 160.0], [220.0, 160.0]])
    pids = [f"p{i}" for i in range(len(pts))]
    pm = _pm(pts, pids)
    occ = D.CueResult("occlusion", True, 0.8, "ok", ordinal_edges=(
        D.OrdinalEdge("p0", "p1", "occlusion", 0.9, 0.5),
        D.OrdinalEdge("p2", "p3", "occlusion", 0.8, 0.4),
        D.OrdinalEdge("p2", "p4", "occlusion", 0.8, 0.4)))
    par = D.CueResult("motion_parallax", False, 0.0,
                      "yaw_translation_ambiguity")
    pairs, conf = D.resolve_depth_order_edges((occ, par))
    assert pairs  # resolved DAG non-empty although parallax abstains
    edges = tuple(D.OrdinalEdge(n_, f_, "resolved_dag",
                                conf[(n_, f_)], conf[(n_, f_)])
                  for n_, f_ in pairs)
    cue = D.CueResult("resolved_dag", True, 1.0, "ok", ordinal_edges=edges)
    dord = FIG.rasterize_depth_order(cue, pm.places, (192, 256),
                                     support_radius=30.0)
    assert dord is not None
    def at(pid):
        p = next(q for q in pm.places if q.place_id == pid)
        return float(dord[int(round(p.anchor[1])), int(round(p.anchor[0]))])
    assert at("p0") > at("p1")          # monotonic along the order
    assert at("p2") > at("p3") and at("p2") > at("p4")


def test_l2a_fuse_gain_gate_and_figure_mask_identity():
    # _fuse_gain: dord acts only where growth > 0.05 (near != figure)
    enc = np.full((8, 8), 0.5)
    gro = np.zeros((8, 8)); gro[2:6, 2:6] = 0.9
    dord = np.linspace(-1.0, 1.0, 64).reshape(8, 8)
    w = (("consistency", 1.0), ("enclosure", 1.0), ("parallax", 0.7))
    p0 = _fuse_gain(enc, gro, None, w)
    p1 = _fuse_gain(enc, gro, dord, w)
    assert np.array_equal(p0[gro <= 0.05], p1[gro <= 0.05])
    assert not np.array_equal(p0[gro > 0.05], p1[gro > 0.05])
    # build_figure: binary mask bit-identical with/without dord
    from mechanisms.consensus.consensus import compute_boundary_layers
    from mechanisms.figure.figure import build_figure, seeds_from_points
    h, wdt = 96, 128
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:h, 0:wdt]
    m = (xx - 64) ** 2 + (yy - 48) ** 2 <= 18 ** 2
    img = np.full((h, wdt, 3), 150, np.uint8)
    img[m] = (200, 60, 60)
    img = np.clip(img.astype(float)
                  + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    layers = compute_boundary_layers(img, flow=np.zeros((h, wdt, 2)))
    seeds = seeds_from_points([(64, 48)], (h, wdt), radius=3)
    grad = np.clip((xx - 64) / 40.0, -1, 1)
    fa = build_figure(img, layers, seeds, depth_order=None)
    fb = build_figure(img, layers, seeds, depth_order=grad)
    assert np.array_equal(fa.mask, fb.mask)
    assert fa.mask.sum() > 100
    assert not np.array_equal(fa.prob, fb.prob)


# --------------------------------------------------------------------- L3
def _fake_view(img):
    h, w = img.shape[:2]
    anchors, sigs, nodes = {}, {}, []
    u = 0
    for y in range(8, h - 4, 8):
        for x in range(8, w - 4, 8):
            anchors[u] = (float(x), float(y))
            cls = "Corner" if (x + y) % 2 == 0 else "Blob"
            sigs[u] = (cls, types.SimpleNamespace(class_=cls.upper()))
            nodes.append(types.SimpleNamespace(
                x=float(x), y=float(y), activity=0.5, theta=0.2, coh=0.7,
                scale_index=0, chroma=(0.0, 0.0)))
            u += 1
    field = types.SimpleNamespace(nodes=tuple(nodes), maps={})
    graph = types.SimpleNamespace(
        subgraph=types.SimpleNamespace(anchor_of_node=anchors),
        sigs=sigs, node_positions={})
    return frontend.ViewInput(frontend.ViewFields(img, field), graph)


def test_l3_clipped_white_paw_keeps_luminance_channels():
    h, w = 192, 256
    rng = np.random.default_rng(11)
    img = np.full((h, w, 3), 128, dtype=np.uint8)
    img = np.clip(img.astype(float)
                  + rng.normal(0, 6, (h, w, 1)), 0, 255).astype(np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    blob = (xx - 128) ** 2 + (yy - 96) ** 2 <= 30 ** 2
    img[blob] = (255, 255, 255)     # clipped white paw (colour-invalid)
    pm = PM.build_place_map("unused", view_id="s:0", object_id="o/1",
                            view_input=_fake_view(img))
    reads = {r.place_id: r for r in pm.readouts}
    #: [Part 3] v1 form: no COLOUR abstention flag exists; the paw
    #: centre still yields finite v1 readouts, and the silhouette
    #: survives in BOUNDARY / STRUCTURE (the validity split itself
    #: is asserted via _view_precompute below, unchanged).
    centre_ok = False
    rim_b = 0.0
    struct_ok = False
    for p in pm.places:
        d = float(np.hypot(p.anchor[0] - 128, p.anchor[1] - 96))
        r = reads[p.place_id]
        if d <= 10 and all(np.isfinite(r.colour)):
            centre_ok = True
        if 20 <= d <= 42:
            rim_b = max(rim_b, float(np.linalg.norm(r.boundary)))
            struct_ok = struct_ok or float(np.linalg.norm(r.structure)) > 0.05
    assert centre_ok
    assert rim_b > 0.05           # silhouette survives in BOUNDARY
    assert struct_ok                # ... and in STRUCTURE
    # validity split at the paw centre: luminance valid, colour not
    from mechanisms.fixed_features.filters import linear_grey
    pc = _view_precompute(linear_grey(img), img, 8.0)
    assert bool(pc["valid"][96, 128]) is True
    assert bool(pc["valid_col"][96, 128]) is False


# -------------------------------------------------------------------- L12
def _l12_cloud_corr(kind):
    rng = np.random.default_rng(3)
    n = 20
    pts = np.c_[rng.uniform(-60, 60, n), rng.uniform(-45, 45, n),
                rng.uniform(-15, 15, n)]
    cloud = {f"p{i}": tuple(pts[i]) for i in range(n)}
    if kind == "full":
        corr = {f"p{i}": (float(pts[i, 0]), float(pts[i, 1]))
                for i in range(n)}
    elif kind == "half":
        corr = {f"p{i}": (float(pts[i, 0]), float(pts[i, 1]))
                for i in range(10)}
    else:  # scrambled impostor
        corr = {f"p{i}": (float(pts[(i * 7) % n, 0] + 30),
                          float(pts[(i * 7) % n, 1] - 20))
                for i in range(n)}
    return cloud, corr


def _l12_runner():
    import mechanisms.orchestrator.runner as R
    r = object.__new__(R.Stage1Runner)
    r._staged_scale = None
    r._staged_accept = None
    r.accept_median_px = 2.0
    r.min_correspondences = 4
    r._staged_object_id = "obj1"
    r._last_verify_result = ("obj1", "STALE")
    return r, R


def test_l12_verify_caches_visibility_witness_post_twin():
    r, _R = _l12_runner()
    cloud, corr = _l12_cloud_corr("half")
    res = r._verify_staged(cloud, corr)
    assert res.accepted
    assert r._last_verify_result is not None
    oid, cached = r._last_verify_result
    assert oid == "obj1" and cached is res
    frac = cached.n_visible_matched / cached.n_visible
    assert frac == pytest.approx(0.5, abs=0.05)
    # failed pose: stale witness cleared, nothing cached
    cloud, corr = _l12_cloud_corr("bad")
    res2 = r._verify_staged(cloud, corr)
    assert not res2.accepted
    assert r._last_verify_result is None


def test_l12_score_softens_only_verified_object(monkeypatch):
    # [Build Z8a.1 #4] the visibility fraction is GEOMETRIC
    # (predicted-visible pins / total cloud pins = n_visible /
    # n_cloud), not the old match rate.  Fixture: 10 near pins and
    # 10 far pins sharing projected xy -- with a visibility radius
    # the far pins are occluded, so n_visible=10 of n_cloud=20
    # (fraction 0.5) while the match rate among visible pins is 1.0.
    r, R = _l12_runner()
    rng = np.random.default_rng(3)
    xy = np.c_[rng.uniform(-60, 60, 10) + 60, rng.uniform(-45, 45, 10) + 45]
    cloud = {}
    corr = {}
    for i in range(10):
        cloud[f"n{i}"] = (float(xy[i, 0] - 60), float(xy[i, 1] - 45), -10.0)
        cloud[f"f{i}"] = (float(xy[i, 0] - 60), float(xy[i, 1] - 45), 10.0)
        corr[f"n{i}"] = (float(xy[i, 0]), float(xy[i, 1]))
    res = r._verify_staged(cloud, corr, visibility_radius_px=5.0)
    assert res.accepted
    assert r._last_verify_result is not None
    _oid, _cached = r._last_verify_result
    frac = _cached.n_visible / _cached.n_cloud
    assert frac == pytest.approx(0.5, abs=1e-9)
    assert _cached.n_visible_matched == _cached.n_visible  # NOT a match rate

    pts = np.c_[np.linspace(20, 600, 24), np.linspace(20, 440, 24)]
    pm = _pm(pts, [f"s{i}" for i in range(24)], seed=5)
    r._pm = pm
    r._geoms = {}
    r.profile = types.SimpleNamespace(
        channels={}, combo_weights={},
        channel_llr=lambda ch, v: float(v))
    def fake_pass1(view, pm_=None):
        return {"scores": {
            "by_channel": {"STRUCTURE": 2.0, "COLOUR": 0.5,
                           "BOUNDARY": 1.0, "SURFACE": 1.0},
            "fuse_channels": ("STRUCTURE", "COLOUR", "BOUNDARY",
                              "SURFACE")}}
    r._pass1 = fake_pass1
    objs = []
    for oid in ("obj1", "obj2"):
        objs.append(types.SimpleNamespace(
            object_id=oid, views=[types.SimpleNamespace()],
            channel_weights=None))
    r.stored = objs
    seen = {}
    def recording_sum(by_channel, fuse_channels, curves, combo,
                      weights, conf):
        seen.setdefault("confs", []).append(dict(conf))
        return 0.0
    monkeypatch.setattr(R, "_unified_channel_sum", recording_sum)
    out = r._score("part", {}, pm)
    assert set(out) == {"obj1", "obj2"}
    confs = seen["confs"]
    assert len(confs) == 2
    c1, c2 = confs[0], confs[1]     # obj1 verified, obj2 impostor
    assert c2["STRUCTURE"] > 0
    assert c1["STRUCTURE"] == pytest.approx(frac * c2["STRUCTURE"], rel=0.1)
    assert c1["COLOUR"] == pytest.approx(c2["COLOUR"], rel=1e-9)
    # cache cleared -> no softening anywhere
    r._last_verify_result = None
    seen["confs"] = []
    r._score("part", {}, pm)
    c1b, c2b = seen["confs"]
    assert c1b["STRUCTURE"] == pytest.approx(c2b["STRUCTURE"], rel=1e-9)


def test_l12_reinit_clears_witnesses():
    r, _R = _l12_runner()
    r.evidence = types.SimpleNamespace(archive_segment=lambda: None)
    r.tracks = types.SimpleNamespace(reset=lambda: None)
    r._deform = None
    r._par_px = 0.0
    r._par_R_anchor = {}
    r._pass1_cache = {}
    r._parts, r._track_part, r._split_children = {}, {}, {}
    r._keyframes, r.child_keyframes, r._depths_view_id = {}, {}, None
    r._head_z_by_tid = r._head_pid_by_tid = {}
    r._head_place_by_tid, r._drift_by_tid = {}, {}
    r._persist2d, r._ref2d = {}, {}
    r._ordinal_pairs = ()
    r.last_rigidity_2d = r.last_graph_2d = None
    r.last_ordinal_conf, r.last_cue_results = {}, ()
    r.last_dorsal_scene = r.last_common_fate = None
    r._ref2d_age, r._cf_weights, r._track_age, r._pred2d = {}, {}, {}, {}
    r._lk_by_track2d, r._ref2d_low, r._ref2d_seen, r._ref2d_set = {}, {}, {}, {}
    r._rig2d_frame = 0
    r._z4_last_region, r._z4_region_extent = None, 0.0
    from collections import deque
    r._video_window = deque()
    r.stage3_scores = {}
    r.reinit_reasons = []
    r._last_bg_tracks = (1, 2, 3)
    r._prev_looming_extent, r._last_looming = 10.0, "x"
    r.last_cue_edge_counts = {"a": 1}
    r._reinit("test")
    assert r._last_verify_result is None
    assert r._last_bg_tracks is None
    assert r._prev_looming_extent is None and r._last_looming is None


# -------------------------------------------------------------------- L14
def _gate_runner(looming):
    from mechanisms.orchestrator.runner import Stage1Runner
    r = object.__new__(Stage1Runner)
    r._pm = types.SimpleNamespace(extent=100.0, support_radius=10.0)
    r._z4_max_extent = 100.0
    r._z4_region_extent = 100.0
    r._z4_last_region = None
    r._z4_gate_calls = 0
    # dense disc of belief points (the gate's robust-keep links at
    # max(6, 0.75*support)=7.5px, so spacing must be <= 7px)
    _disc = tuple((128.0 + dx, 96.0 + dy)
                  for dx in range(-110, 111, 7) for dy in range(-110, 111, 7)
                  if dx * dx + dy * dy <= 110 ** 2)
    r.last_top_down_belief = types.SimpleNamespace(
        active=True, expected_fg_points=_disc)
    r._image = None
    r._staged_scale = 777.0          # sentinel: must never be touched
    r._last_looming = looming
    r._get_attn = lambda: types.SimpleNamespace(
        has_anchor=False,
        cfg=types.SimpleNamespace(coast_horizon_calls=90))
    r._attn_verify_pm = lambda pm: types.SimpleNamespace(
        action="accept", median_score=None, combined_score=None)
    r._attn_obj = lambda *a, **k: {}
    return r


def test_l14_gate_cap_reads_tminus1_looming():
    abstain = D.CueResult("looming", False, 0.0, "rate_below_noise")
    approach = D.CueResult("looming", True, 0.9, "ok",
                           values={"rate": 0.4})
    for looming, expect in ((abstain, 120.0), (approach, 1.20 * math.exp(0.4) * 100.0),
                            (None, 135.0)):
        r = _gate_runner(looming)
        region, _fgm, _g = r._z4_motion_gate(None)
        assert region is not None
        assert region[2] == pytest.approx(expect, rel=0.01)
        assert r._staged_scale == 777.0
    # clip bound: rate above 0.5 clamps the exponent
    hot = D.CueResult("looming", True, 0.9, "ok", values={"rate": 2.0})
    r = _gate_runner(hot)
    region, _fgm, _g = r._z4_motion_gate(None)
    assert region[2] == pytest.approx(1.20 * math.exp(0.5) * 100.0, rel=0.01)


def test_l14_looming_subtracts_ego_exactly_once():
    pts = np.c_[np.linspace(30, 226, 12), np.full(12, 96.0)]
    pm = _pm(pts, [f"f{i}" for i in range(12)])
    samples = [types.SimpleNamespace(vx=3.0, vy=0.0, confidence=0.9)
               for _ in range(12)]
    scene = types.SimpleNamespace(
        global_motion=types.SimpleNamespace(confidence=0.9, expansion=0.30,
                                            ttc=3.33),
        residual=types.SimpleNamespace(samples=samples),
        geometry=types.SimpleNamespace(edges=()))
    ego = EgoObs(EgoRegime.PLANAR_2D, True,
                 (1.10, np.eye(2), np.zeros(2)), drift_valid=True)
    raw = D.looming_scale_cue(pm, scene, prev_extent=None, ego_regime=None)
    sub = D.looming_scale_cue(pm, scene, prev_extent=None, ego_regime=ego)
    assert raw.observable and sub.observable
    assert raw.values["rate"] == pytest.approx(0.30, abs=1e-9)
    assert sub.values["rate"] == pytest.approx(0.20, abs=1e-9)


def test_l14_fg_only_looming_not_drowned_by_background():
    rng = np.random.default_rng(5)
    cen = np.array([320.0, 240.0])
    fg_pts = cen + rng.uniform(-60, 60, (10, 2))
    bg_pts = np.c_[rng.uniform(20, 620, 30), rng.uniform(20, 460, 30)]
    fg_pids = [f"F{i}" for i in range(10)]
    bg_pids = [f"B{i}" for i in range(30)]
    pm = _pm(np.vstack([fg_pts, bg_pts]), fg_pids + bg_pids,
             extent=320.0, support=30.0)
    fg_tids = [f"t{i}" for i in range(10)]
    prev_pos = {fg_tids[i]: tuple(fg_pts[i]) for i in range(10)}
    cur_pos = {fg_tids[i]: tuple(cen + (fg_pts[i] - cen) * 1.4)
               for i in range(10)}
    bg_cur = bg_pts + np.array([5.0, 0.0])     # translating background
    bg_tracks = (bg_pts, bg_cur, np.ones(30, bool))
    r = _bare_runner(pm)
    r._pred2d = {fg_tids[i]: prev_pos[fg_tids[i]] for i in range(10)}
    r.last_ego_obs = EgoObs(EgoRegime.UNOBSERVABLE, False,
                            abstain_reason="test")
    r._update_ordinal_cues(prev_pos, cur_pos, bg_tracks=bg_tracks)
    assert r._last_looming is not None
    assert r._last_looming.observable
    assert r._last_looming.values["rate"] > 0.15
    assert r._prev_looming_extent == float(pm.extent)
