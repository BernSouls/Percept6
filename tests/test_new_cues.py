"""Build Z: standalone unit tests for the appended cue code
(ego regimes / track masking, dorsal ordinal cues, form cues,
pose-less 2D rigidity, 2D part graph).

Adaptations vs. the original draft (recorded in z-results.json):
- Place landmark must be a LANDMARK_FAMILIES member ("sample");
  the draft passed the integer index, which contracts reject.
- test_form_cues_segregated gains a non-zero frame_angle case
  proving the surface[4:6] local-frame rotation is undone.
"""
from types import SimpleNamespace as NS

import numpy as np
from scipy.spatial.transform import Rotation

from p6ext.ego import (EgoRegime, classify_ego_regime, filter_tracks_by_mask,
                       split_tracks_bg_fg)
from p6ext.rigidity import Persist, rigidity_2d_test
from p6ext.partgraph import build_2d, match
from matching.m70.contracts import (ChannelGeometry, GeometryEdge, Place, PlaceMap,
                                    PlaceReadouts)
from matching.m70.dorsal import (CueResult, Flow, GlobalMotion, MotionField, OrdinalEdge,
                                 common_fate_fg_weights, looming_scale_cue,
                                 motion_parallax_order, occlusion_order_cue,
                                 resolve_depth_order_edges)
from matching.m70.continuity import extract_form_cues

WH = (128, 128)


def _camera(Z_of_px, t=(0, 0, 0), rotvec=(0, 0, 0), n=80, seed=0):
    p = np.random.default_rng(seed).uniform(5, 123, (n, 2))
    Z = Z_of_px(p)
    X = np.c_[(p - 64) / 100 * Z[:, None], Z]
    Y = X @ Rotation.from_rotvec(rotvec).as_matrix().T + t
    return p, 100 * Y[:, :2] / Y[:, 2:] + 64


def _pm(anchors, flags=None, surface=None, colour=None, extent=50.0,
        frame_angles=None):
    flags, ids = flags or {}, [f"p{i}" for i in range(len(anchors))]
    places = tuple(Place(i, "v", "o", "sample", tuple(map(float, a)), (64.0, 64.0), extent,
                         float((frame_angles or {}).get(i, 0.0)), 0.5, 0.0, 0.0, 3, 8,
                         edge_flags=tuple(flags.get(i, {}).items()))
                   for i, a in zip(ids, anchors))
    ro = tuple(PlaceReadouts(i, (0.0,) * 17, tuple((colour or {}).get(i, (0.0,) * 8)),
                             tuple((surface or {}).get(i, (0.0,) * 10)), (0.0,) * 24)
               for i in ids)
    return PlaceMap("v", "o", (64.0, 64.0), extent, extent, places, ro)


def _edge(a, b, kind):
    return GeometryEdge(a, b, kind, 1.0, 0.0, 1.0)


def test_ego_regimes():
    mixed = lambda p: 1 / np.random.default_rng(1).uniform(1 / 8, 1 / 2.5, len(p))
    flat = lambda p: np.full(len(p), 4.0)
    tilted = lambda p: 4 / (1 - 0.004 * (p[:, 0] - 64))
    bg = np.ones(80, bool)

    assert classify_ego_regime(*_camera(flat), bg, WH).regime is EgoRegime.STATIC
    planar = classify_ego_regime(*_camera(flat, t=(0.3, 0, 0)), bg, WH)
    assert planar.regime is EgoRegime.PLANAR_2D and planar.drift_valid
    par = classify_ego_regime(*_camera(mixed, t=(0.8, 0, 0)), bg, WH)
    assert par.regime is EgoRegime.TRANSLATION_PARALLAX and not par.drift_valid
    for scene in (_camera(tilted, t=(0.8, 0, 0)), _camera(mixed, rotvec=(0, 0.25, 0))):
        out = classify_ego_regime(*scene, bg, WH)
        assert out.regime is not EgoRegime.TRANSLATION_PARALLAX
    p = np.random.default_rng(2).uniform(5, 123, (80, 2))
    noise = p + np.random.default_rng(3).normal(0, 15, p.shape)
    out = classify_ego_regime(p, noise, bg, WH)
    assert out.regime is EgoRegime.UNOBSERVABLE and out.confidence == 0


def test_track_mask_and_split():
    mask = np.zeros((128, 128), bool)
    mask[40:60, 40:60] = True
    xy = np.array([[50, 50], [61, 50], [100, 100], [110, 20]], float)
    bg = np.array([False, True, False, True])
    out = filter_tracks_by_mask(xy, xy, bg, "abcd", mask)
    assert out.tracked_ids == ("a", "d")
    moved = filter_tracks_by_mask(xy, xy, bg, "abcd", mask, reassign_outside_to_bg=True)
    assert moved.tracked_ids == ("a", "c", "d") and moved.bg_mask[1]

    p = np.random.default_rng(0).uniform(5, 123, (60, 2))
    q = p.copy()
    q[:15] += 6
    got, why = split_tracks_bg_fg(p, q, WH)
    assert why == "ok" and not got[:15].any() and got[15:].all()


def test_parallax_order_and_yaw_ambiguity():
    anchors = np.random.default_rng(0).uniform(10, 118, (30, 2))
    pm = _pm(anchors)
    inv = np.where(np.arange(30) % 2, 0.08, 0.02)
    gm = GlobalMotion((64.0, 64.0))

    def flow(V):
        # [Build Z adaptation] PlaceMap sorts places by place_id, so
        # rows must be routed by anchor index, not pm.places order.
        return MotionField(tuple(
            Flow(p.place_id, float(V[int(p.place_id[1:])][0]),
                 float(V[int(p.place_id[1:])][1]), confidence=1.0)
            for p in pm.places))

    ego = EgoRegime.TRANSLATION_PARALLAX
    out = motion_parallax_order(pm, flow((anchors - 64) * inv[:, None]), gm, ego)
    assert out.observable and out.ordinal_edges
    for e in out.ordinal_edges:
        assert int(e.near_id[1:]) % 2 == 1 and int(e.far_id[1:]) % 2 == 0
    lateral = flow(np.c_[100 * inv, np.zeros(30)])
    out = motion_parallax_order(pm, lateral, gm, ego)
    assert not out.observable and out.abstain_reason == "yaw_translation_ambiguity"
    assert motion_parallax_order(pm, lateral, gm, ego, gyro_omega=(0, 0, 0)).observable


def test_looming():
    pm = _pm(np.random.default_rng(0).uniform(10, 118, (20, 2)))
    scene = NS(global_motion=GlobalMotion((64.0, 64.0), expansion=0.05, confidence=1.0),
               residual=MotionField(()), geometry=NS(edges=()))
    out = looming_scale_cue(pm, scene, prev_extent=45.0)
    assert out.observable and out.values["direction"] == "approach"
    bad = looming_scale_cue(pm, scene, prev_extent=60.0)
    assert bad.abstain_reason == "expansion_extent_disagree" and bad.confidence == 0


def test_occlusion_and_accretion():
    pm = _pm([(10, 10), (30, 10), (20, 10.5)],
             flags={"p0": {"termination": 0.8}, "p2": {"t_junction": 0.9}})
    geom = ChannelGeometry("BOUNDARY", "v", ("p0", "p1", "p2"),
                           (_edge("p0", "p1", "amodal_link"),))
    out = occlusion_order_cue(pm, geom)
    assert {(e.near_id, e.far_id) for e in out.ordinal_edges} == {("p2", "p0"), ("p2", "p1")}

    scene = NS(geometry=NS(edges=(_edge("p0", "p1", "motion_opposition"),)))
    out = occlusion_order_cue(_pm([(10, 10), (30, 10)]), scene=scene,
                              track_ages={1: 1, 2: 30}, place_to_track={"p0": 1, "p1": 2})
    assert [(e.near_id, e.far_id) for e in out.ordinal_edges] == [("p1", "p0")]


def test_common_fate_pause_holds():
    anchors = np.random.default_rng(0).uniform(10, 118, (20, 2))
    pm = _pm(anchors)
    # [Build Z adaptation] link by anchor index (PlaceMap sorts
    # places lexicographically; enumerate(pm.places) would scramble).
    link = {f"p{i}": i for i in range(len(anchors))}
    prev = {i: a for i, a in enumerate(anchors)}
    cur = {i: a + ([3, 0] if i < 8 else [0, 0]) for i, a in enumerate(anchors)}
    res, scene, socket = common_fate_fg_weights(pm, prev, cur, link)
    assert res.observable and scene is not None and socket is not None
    assert res.place_weights["p0"] == 1.0 and res.place_weights["p15"] == 0.0
    held, scene, _ = common_fate_fg_weights(pm, cur, cur, link,
                                            prev_fg_weights=res.place_weights)
    assert held.abstain_reason == "static_object_hold" and scene is None
    assert held.place_weights == res.place_weights


def test_rigidity_2d():
    rng = np.random.default_rng(0)
    x = np.r_[np.linspace(-50, -3, 15), np.linspace(3, 50, 15)]
    ref = np.c_[x, rng.uniform(-20, 20, 30)] + 64
    noise = rng.normal(0, 0.4, ref.shape)
    rigid = (ref - 64) @ np.array([[0.6, 0.1], [0.0, 1.0]]) + 70 + noise
    out = rigidity_2d_test("a", ref, rigid, range(30), Persist(3))
    assert out.verdict == "rigid" and not out.split_ready

    bent = ref + noise
    c, s = np.cos(0.7), np.sin(0.7)
    bent[15:] = (ref[15:] - 64) @ np.array([[c, s], [-s, c]]) + 64 + noise[15:]
    persist = Persist(3)
    runs = [rigidity_2d_test("b", ref, bent, range(30), persist) for _ in range(3)]
    assert [r.split_ready for r in runs] == [False, False, True]
    assert {runs[-1].labels[i] for i in range(15)} != {runs[-1].labels[i] for i in range(15, 30)}
    few = rigidity_2d_test("c", ref[:5], bent[:5], range(5), Persist(3))
    assert few.verdict == "unknown" and few.confidence == 0


def test_fusion_conflict_and_ablation():
    def cue(name, a, b):
        return CueResult(name, True, 1.0, ordinal_edges=(OrdinalEdge(a, b, name, 0.8),))

    cues = [cue("x", "a", "b"), cue("y", "b", "a")]
    assert resolve_depth_order_edges(cues)[0] == ()
    assert resolve_depth_order_edges(cues, ablate_cues={"y"})[0] == (("a", "b"),)
    cycle = [cue("x", "a", "b"), cue("y", "b", "c"), cue("z", "c", "a")]
    assert resolve_depth_order_edges(cycle)[0] == ()


def test_form_cues_segregated():
    surf = {"p0": (0.9, 0, 0.1, 0, 1, 0, 0.8, 0, 0, 0),
            "p1": (0.1, 0, 0.9, 0, 1, 0, 0.8, 0, 0, 0)}
    geoms = [ChannelGeometry("SURFACE", "v", ("p0", "p1"),
                             (_edge("p0", "p1", "texture_consistent"),))]
    a = extract_form_cues(_pm([(10, 10), (30, 10)], surface=surf), geoms,
                          surface_convention=(0, 2, True))
    b = extract_form_cues(_pm([(10, 10), (30, 10)], surface=surf,
                              colour={"p0": (1.0,) * 8}), geoms,
                          surface_convention=(0, 2, True))
    assert a[0]["SURFACE"] == b[0]["SURFACE"] and a[2] == b[2]
    assert a[2][0][:2] == ("p1", "p0")           # p0 is finer, hence farther
    assert not a[0]["STRUCTURE"]["observable"] and a[0]["STRUCTURE"]["confidence"] == 0
    assert extract_form_cues(_pm([(10, 10), (30, 10)], surface=surf), geoms)[2] == ()

    # [Build Z] frame_angle: surface[4:6] are stored rotated into the
    # place-local frame by 2*frame_angle.  Image-frame tilt axis 0
    # (tensor angle 0) with frame_angle=pi/2 is stored as (-1, 0);
    # recovery must add frame_angle back or the axis reads as pi/2
    # (perpendicular to the p0->p1 step) and the edge is rejected.
    surf_rot = {"p0": (0.9, 0, 0.1, 0, -1, 0, 0.8, 0, 0, 0),
                "p1": (0.1, 0, 0.9, 0, -1, 0, 0.8, 0, 0, 0)}
    fa = {"p0": np.pi / 2, "p1": np.pi / 2}
    c = extract_form_cues(_pm([(10, 10), (30, 10)], surface=surf_rot,
                              frame_angles=fa), geoms,
                          surface_convention=(0, 2, True))
    assert c[2] and c[2][0][:2] == ("p1", "p0")


def test_build_2d():
    t = np.linspace(-1, 1, 20)
    clouds = [np.c_[t * 10, 0.1 * np.sin(9 * t)],
              np.c_[0.1 * np.sin(9 * t), t * 6] + [20, 0]]
    g = build_2d(clouds)
    assert np.isnan(g.nodes[:, 1]).all() and np.isnan(g.edges[..., 2]).all()
    assert len(match(g, g, 0.2)[1]) == 2
