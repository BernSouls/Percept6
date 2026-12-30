"""Build H tests: warm constancy clip, query-weighting non-dilution,
pose-known upstream filtering (oracle), JunctionLens grid equivalence.

Fast and synthetic (no ETH-80):
* ``_rgb_to_lab(border_illuminant)`` applies NO post-gain saturation clip
  (view-dependent gains made the clip asymmetric between views).
* ``match_pair(query_weighting=True)`` does not let a zero-dispersion
  (unreliable) query channel dilute the fused score.
* ``match_pair(pose_known_views=...)`` restricts candidates upstream via
  ``bundle3d.filter_candidates`` (all returned pairs are epipolar-feasible),
  fails loudly on invalid angles, returns no ``pose_known`` key when off,
  and orbit depth still abstains (never observable z=0.0) on degenerate
  view pairs.
* ``JunctionLens`` 3-tau grid candidate generation is identical to the
  brute-force all-pairs scan, including frame-border anchors.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mechanisms.contracts.contracts as C
import mechanisms.similarity_scoring.correspondence as COR
import mechanisms.channels_placemap.placemap as PM
from mechanisms.channels_placemap.placemap_v2_precompute import _border_illuminant_gains, colour_fields


# ------------------------------------------------------------------ helpers
def _v1_readout(pid: str, vals) -> C.PlaceReadouts:
    return C.PlaceReadouts(
        place_id=pid, boundary=tuple(vals["BOUNDARY"]),
        colour=tuple(vals["COLOUR"]), surface=tuple(vals["SURFACE"]),
        structure=tuple(vals["STRUCTURE"]))


def _placemap(view: str, anchors, vals_list, *, support: float = 26.0,
              centroid=(50.0, 50.0), extent: float = 100.0) -> C.PlaceMap:
    places, reads = [], []
    for k, ((x, y), vals) in enumerate(zip(anchors, vals_list)):
        pid = "%s:p%03d" % (view, k)
        places.append(C.Place(
            place_id=pid, view_id=view, object_id="o/" + view.split(":")[0],
            landmark="sample", anchor=(float(x), float(y)),
            centroid=centroid, extent=extent, frame_angle=0.0,
            r_norm=math.hypot(x - centroid[0], y - centroid[1]) / extent,
            theta=math.atan2(y - centroid[1], x - centroid[0]) % (2 * math.pi),
            curvature_norm=0.0, n_rings=3, n_sectors=8))
        reads.append(_v1_readout(pid, vals))
    return C.PlaceMap(view_id=view, object_id="o/" + view.split(":")[0],
                      centroid=centroid, extent=extent,
                      support_radius=support,
                      places=tuple(places), readouts=tuple(reads))


#: [Part 3] v1 widths (58/60/33/29); the v2 helpers (17/8/10/24 with
#: conf/abstain COLOUR tail) died with the v2 descriptor.
def _vals(b=0.1, c=10.0, s=0.2, st=0.05):
    return dict(BOUNDARY=(b,) * 58, COLOUR=(c,) * 61,
                SURFACE=(s,) * 33, STRUCTURE=(st,) * 7)


# --------------------------------------------------------- §1 clip removal
def test_border_illuminant_applies_no_post_gain_clip():
    """Bright pixels past linear 1.0 after gains stay unclipped (Build H):
    Lab equals the manual unclipped computation, not the saturated one."""
    from mechanisms.fixed_features.filters import M_srgb_to_xyz, srgb_to_linear
    img = np.zeros((32, 32, 3), dtype=np.float64)
    img[:] = (30.0, 40.0, 120.0)          # dark blue backdrop -> big R gain
    img[12:20, 12:20] = (255.0, 200.0, 180.0)
    L, A, B = colour_fields(img, "border_illuminant")
    lin = srgb_to_linear(img / 255.0)
    gains = _border_illuminant_gains(lin)
    assert gains[0] > 2.0                  # gain really amplifies R > 1
    xyz = (lin * gains) @ M_srgb_to_xyz.T  # NO clip
    wp = np.array([0.95047, 1.0, 1.08883])
    t = xyz / wp
    delta = 6.0 / 29.0
    f = np.where(t > delta ** 3, np.cbrt(np.clip(t, 1e-12, None)),
                 t / (3 * delta ** 2) + 4.0 / 29.0)
    Lexp = 116.0 * f[..., 1] - 16.0
    assert float(Lexp[16, 16]) == pytest.approx(float(L[16, 16]), abs=1e-6)
    # and it must differ from the old saturated-clip result (R clipped at 1)
    xyz_c = np.clip(lin * gains, 0.0, 1.0) @ M_srgb_to_xyz.T
    tc = xyz_c / wp
    fc = np.where(tc > delta ** 3, np.cbrt(np.clip(tc, 1e-12, None)),
                  tc / (3 * delta ** 2) + 4.0 / 29.0)
    assert float(L[16, 16]) != pytest.approx(float(116.0 * fc[16, 16, 1] - 16.0),
                                             abs=1e-3)


# ------------------------------------------------- §2 query-weighted fusion
def test_query_weighting_prevents_corrupted_channel_dilution():
    """Query COLOUR is constant (zero dispersion -> unreliable); candidate
    COLOUR is scrambled.  Plain fusion dilutes to ~0.75; query weighting
    must keep the fused score close to the three agreeing channels."""
    anchors = [(30.0 + 15.0 * (k % 6), 35.0 + 15.0 * (k // 6)) for k in range(12)]
    q_vals, c_vals = [], []
    for k in range(12):
        spread = 0.05 * k
        #: [Part 3] per-k ramps added (v1 widths): the bare
        #: ((k + d) % m) patterns alias places 5 apart, destabilising
        #: the pair set the dilution margin is measured on.
        q_vals.append(dict(
            BOUNDARY=tuple(0.05 + 0.05 * k + 0.02 * ((k + d) % 5)
                            for d in range(58)),
            COLOUR=(8.0,) * 61,                                # constant [1D.5a]
            SURFACE=tuple(0.05 + 0.04 * k + 0.03 * ((k + 2 * d) % 4)
                          for d in range(33)),
            STRUCTURE=tuple(0.02 + 0.03 * k + 0.01 * ((k + d) % 6)
                            for d in range(29))))
        c = dict(q_vals[-1])
        #: [Part 3] scramble_amplitude raised (6 -> 14) for the v1
        #: widths: with 57 COLOUR dims the plain-fusion penalty needs
        #: the wider gap for the dilution margin to read clearly.
        c["COLOUR"] = tuple(8.0 + 14.0 * ((k + 3) % 5) for _ in range(61))
        c_vals.append(c)
    pm_q = _placemap("q:0", anchors, q_vals)
    pm_c = _placemap("c:0", anchors, c_vals)
    plain = COR.match_pair(pm_q, pm_c)
    weighted = COR.match_pair(pm_q, pm_c, query_weighting=True)
    p_comb = float(plain["scores"]["combined"])
    w_comb = float(weighted["scores"]["combined"])
    assert weighted["query_weights"] is not None
    #: [Part 2C] margins retuned for the feature-sliced distances,
    #: SNR/coherence reliabilities and tighter bearing tolerance
    #: (all three shift plain and weighted scores up together; the
    #: mechanism -- constant query COLOUR rel==0 -> lowest weight --
    #: is unchanged and verified in test_m70_part2c).
    assert w_comb > p_comb + 0.02, (p_comb, w_comb)
    assert w_comb >= 0.84, w_comb


# ---------------------------------------------- §3 pose-known upstream mask
def _orbit_pair():
    """A grid with a depth ramp; B = same places under a 90-deg azimuth
    turn (bundle3d camera model), identical readouts per mate."""
    import mechanisms.geometry_3d.bundle3d as B3D
    anchors_a, vals_a, anchors_b = [], [], []
    R = B3D._camera("000-090") @ B3D._camera("000-000").T
    k = 0
    for gy in range(5):
        for gx in range(5):
            x, y = 34.0 + 15.0 * gx, 34.0 + 15.0 * gy
            z = 0.35 * (x - 64.0) + 0.1 * (y - 64.0)
            pb = R[:2] @ np.array([x - 64.0, y - 64.0, z]) + np.array([64.0, 64.0])
            anchors_a.append((x, y))
            anchors_b.append((float(pb[0]), float(pb[1])))
            #: [Part 3] per-k unique ramp added: the v2-width patterns
            #: ((k+d) % m) alias grid neighbours at v1 widths/temps,
            #: producing systematic off-by-one mates.  Mates still
            #: share IDENTICAL readouts (the tested invariant).
            vals_a.append(dict(
                BOUNDARY=tuple(0.05 + 0.05 * k + 0.005 * ((k + d) % 7)
                                 for d in range(58)),
                COLOUR=tuple(6.0 + 2.0 * k + 0.4 * ((k + 2 * d) % 5)
                               for d in range(61)),
                SURFACE=tuple(0.05 + 0.04 * k + 0.02 * ((k + d) % 4)
                                for d in range(33)),
                STRUCTURE=tuple(0.02 + 0.03 * k + 0.008 * ((k + 3 * d) % 6)
                                  for d in range(29))))
            k += 1
    pm_a = _placemap("a:000-000", anchors_a, vals_a, centroid=(64.0, 64.0))
    pm_b = _placemap("b:000-090", anchors_b, vals_a, centroid=(64.0, 64.0))
    return pm_a, pm_b


def test_pose_known_restricts_candidates_upstream():
    import mechanisms.geometry_3d.bundle3d as B3D
    pm_a, pm_b = _orbit_pair()
    allowed = B3D.filter_candidates(pm_a, pm_b, "000-000", "000-090",
                                    width_extent_frac=0.05)
    res = COR.match_pair(pm_a, pm_b, pose_known_views=("000-000", "000-090"))
    assert "pose_known" in res
    assert res["pose_known"]["n_allowed_pairs"] < res["pose_known"]["n_total_pairs"]
    pairs = dict(res["alignment"].pairs)
    assert pairs, "pose-known match returned no pairs"
    for qa, qb in pairs.items():
        assert qb in allowed.get(qa, ()), (qa, qb)
    # mate accuracy: pair (a:p_i -> b:p_i) is the constructed truth
    correct = sum(1 for qa, qb in pairs.items()
                  if qa.split(":")[-1] == qb.split(":")[-1])
    assert correct / len(pairs) >= 0.8, (correct, len(pairs))


def test_pose_known_invalid_views_fail_loudly_and_off_by_default():
    pm_a, pm_b = _orbit_pair()
    with pytest.raises(ValueError):
        COR.match_pair(pm_a, pm_b, pose_known_views=("bogus", "000-090"))
    with pytest.raises(ValueError):
        COR.match_pair(pm_a, pm_b, pose_known_views=("000-000",))
    with pytest.raises(ValueError):
        import mechanisms.geometry_3d.bundle3d as B3D
        B3D.filter_candidates(pm_a, pm_b, "nope", "000-090")
    res = COR.match_pair(pm_a, pm_b)
    assert "pose_known" not in res


def test_pose_known_orbit_still_abstains_on_degenerate_views():
    """Never fabricate observable depth: degenerate orbit pair abstains
    even when pose-known filtering is on."""
    pm_a, pm_b = _orbit_pair()
    res = COR.match_pair(pm_a, pm_b, pose_known_views=("000-000", "000-090"),
                         orbit_views=("000-000", "000-000"))
    od = res.get("orbit_depth")
    assert od is not None
    assert od["observable_frac"] == 0.0
    assert od["n_observable"] == 0


# ------------------------------------------- §5 JunctionLens grid equivalence
def _fake_det(cls, q, alpha):
    return SimpleNamespace(
        sigma=SimpleNamespace(class_=cls, quantized=tuple(q)), alpha=alpha)


def test_junction_grid_matches_bruteforce_including_borders():
    import mechanisms.contracts._text as P
    from mechanisms.fixed_features.v2 import JunctionLens, serialize_value
    from mechanisms.contracts.slots import orientation_theta_radians

    scale = 4.0
    tau = float(P.ORIENTATION_ANGLE_RELATION_KAPPA) * scale
    reach = 3.0 * tau
    # (alpha, q-bin) -- includes frame corners/edges, cell boundaries,
    # a negative coord, an exact-reach pair, an over-reach pair, a dup anchor
    specs = [
        ((0.0, 0.0), 0), ((reach, 0.0), 6),            # exact-reach bend pair
        ((0.0, 128.0), 0), ((5.0, 128.0), 10),          # top-edge junction pair
        ((128.0, 128.0), 3), ((120.0, 120.0), 9),       # corner bend pair
        ((-1.0, 64.0), 0), ((10.0, 64.0), 7),           # negative-coord pair
        ((64.0, 64.0), 0), ((64.0 + reach + 0.5, 64.0), 6),  # over-reach: excluded
        ((40.0, 90.0), 2), ((44.0, 90.0), 8),           # mid-image bend
        ((90.0, 20.0), 5), ((90.0, 20.0), 11),          # duplicate anchor (first wins)
    ]
    dets, anchor_positions, det_to_nid = [], {}, {}
    for idx, (alpha, q) in enumerate(specs):
        dets.append(_fake_det("ORIENTATION", (float(q),), alpha))
        anchor_positions[alpha] = alpha
        det_to_nid[idx] = 1000 + idx
    # a non-spine det sharing an anchor must be ignored by the rep filter
    dets.append(_fake_det("TEXTURE", (1.0,), (0.0, 0.0)))
    det_to_nid[len(dets) - 1] = 9999
    # a spine det with no quantized bins: rep slot taken, nid None -> skipped
    dets.append(_fake_det("ORIENTATION", (), (77.0, 77.0)))
    anchor_positions[(77.0, 77.0)] = (77.0, 77.0)
    det_to_nid[len(dets) - 1] = 8888

    lens = JunctionLens()
    captured = {}

    def _capture_gate(name, candidates, cg, t, first_step):
        captured[name] = list(candidates)
        return [(c[0], c[1]) for c in candidates]

    lens._pattern_channel_gate = _capture_gate
    out = lens._local_pattern_edges(None, dets, det_to_nid,
                                    anchor_positions, scale, 0)
    grid_cands = set()
    for cands in captured.values():
        for a_id, b_id, signal, _pair in cands:
            grid_cands.add((a_id, b_id, round(float(signal), 9)))

    # brute-force replica: identical filters/predicates, all-pairs scan
    spine = lens._spine_classes()
    rep, rep_idx = {}, {}
    for i, d in enumerate(dets):
        if d.sigma.class_ not in spine or d.alpha not in anchor_positions:
            continue
        if d.alpha not in rep:
            rep[d.alpha] = d
            rep_idx[d.alpha] = i
    anchors = sorted(rep.keys(), key=serialize_value)[:4096]
    sigma_theta = float(P.ORIENTATION_ANGLE_RELATION_SIGMA_THETA)
    brute_cands = set()
    for ii in range(len(anchors)):
        da = rep[anchors[ii]]
        if len(da.sigma.quantized) < 1:
            continue
        nid_a = det_to_nid.get(rep_idx[anchors[ii]])
        if nid_a is None:
            continue
        ta = orientation_theta_radians(da.sigma)
        pa = anchor_positions[anchors[ii]]
        for jj in range(ii + 1, len(anchors)):
            db = rep[anchors[jj]]
            if len(db.sigma.quantized) < 1:
                continue
            nid_b = det_to_nid.get(rep_idx[anchors[jj]])
            if nid_b is None or nid_b == nid_a:
                continue
            tb = orientation_theta_radians(db.sigma)
            d_theta = abs(ta - tb)
            d_theta = min(d_theta, math.pi - d_theta)
            in_bend = math.pi / 6.0 <= d_theta < math.pi / 3.0
            in_junc = math.pi / 3.0 <= d_theta <= math.pi / 2.0
            if not (in_bend or in_junc):
                continue
            pb = anchor_positions[anchors[jj]]
            dist = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
            if dist > reach:
                continue
            centre = math.pi / 4.0 if in_bend else 5.0 * math.pi / 12.0
            signal = (math.exp(-((d_theta - centre) / sigma_theta) ** 2)
                      * math.exp(-dist / (tau + P.EPSILON)))
            if signal <= 0.0:
                continue
            a_id, b_id = ((nid_a, nid_b) if nid_a < nid_b else (nid_b, nid_a))
            brute_cands.add((a_id, b_id, round(float(signal), 9)))
    assert grid_cands == brute_cands
    assert brute_cands, "expected at least the constructed border pairs"
    # returned edge set is the symmetric closure of the gated candidates
    for a_id, b_id in out:
        assert (b_id, a_id) in out
