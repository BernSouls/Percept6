"""Stage B (M4/M5/M7) targeted tests.

M4: _enc_deep_conn anchored on kept-point centres (union with
    the seed mask) -- a wall-clipped stamp no longer severs a
    genuinely connected deep pocket.  Pre-growth anchoring is
    the documented design (dynamic extension would self-certify).
M5: deep-interior threshold >= 0.85 at every consumer (deep
    mask, waiver fallback, wall-gate exemption, completion cap).
M7: opt-in connected border exemption behind
    border_enc_connected: an isolated enc>=0.65 clutter pocket
    with no deep core is NOT exempt; a torso pocket reaching a
    deep core is.  Flag off = legacy raw threshold.
"""
import dataclasses

import cv2
import numpy as np

from consensus.consensus import compute_boundary_layers
import figure.figure as FF

H, W = 96, 128


def _lab2rgb(L, A, B):
    lab8 = np.stack([np.clip(L * 2.55, 0, 255), np.clip(A + 128, 0, 255),
                     np.clip(B + 128, 0, 255)], axis=2).astype(np.uint8)
    return cv2.cvtColor(lab8, cv2.COLOR_Lab2RGB)


def _notch_scene(enc_notch=0.95, enc_bridge=0.95):
    """Stage4 notch scene + enc>=thr bridge row y=48 from the seed
    centre (40,48) to the notch island (x>=52)."""
    yy, xx = np.mgrid[0:H, 0:W]
    disc = (xx - 40) ** 2 + (yy - 48) ** 2 <= 20 ** 2
    notch = disc & (xx >= 52) & (yy >= 42) & (yy <= 54)
    subj = disc & ~notch
    rng = np.random.default_rng(3)
    L = np.where(subj, 55.0, 85.0) + rng.normal(0, 0.5, (H, W))
    L[subj] += rng.normal(0, 14.0, int(subj.sum()))
    A = np.where(subj, 12.0, -4.0) + rng.normal(0, 0.5, (H, W))
    B = np.where(subj, 18.0, -6.0) + rng.normal(0, 0.5, (H, W))
    L[notch] = 55.0; A[notch] = 12.0; B[notch] = 18.0
    img = _lab2rgb(L, A, B)
    layers = compute_boundary_layers(img)
    c = layers.cause.copy(); s = layers.strength.copy()
    c[notch] = 5; s[notch] = 3.0
    layers = dataclasses.replace(layers, cause=c, strength=s)
    enc = np.full((H, W), 0.5, np.float32)
    enc[notch] = enc_notch
    enc[48, 41:52] = enc_bridge          # corridor stamp-edge -> notch
    # (centre (40,48) itself stays enc=0.5: connectivity must come
    # through stamp pixels, which the M4 clip wall removes.)
    seeds = FF.seeds_from_points([(40.0, 48.0)], (H, W), radius=3)
    return img, layers, enc, seeds, notch


def _run(img, layers, enc, seeds, notch, seed_info=None, **kw):
    return FF.build_figure(
        img, layers, seeds, enclosure=enc, seed_info=seed_info,
        cfg=FF.FigureConfig(close_radius=2, texture_coh_hi=1.1, **kw))


# ------------------------------------------------------------------- M4
def test_m4_1px_centre_does_not_bridge_wall():
    img, layers, enc, seeds, notch = _notch_scene()
    # wall over the stamp pixels right of centre (bridge entrance):
    # clipped stamp keeps only px with x<=40 (centre preserved).
    wall = np.zeros((H, W), bool); wall[:, 41:44] = True
    clipped = FF.clip_seed_stamp(seeds, [(40.0, 48.0)], wall)
    assert clipped[48, 40] and not clipped[48, 42]   # clip really bit
    si = {"seed_points": [[40.0, 48.0]]}
    reg_m4 = _run(img, layers, enc, clipped, notch, seed_info=si)
    reg_legacy_seeds = _run(img, layers, enc, clipped, notch,
                            seed_info=None)
    n_m4 = int((reg_m4.mask & notch).sum())
    n_leg = int((reg_legacy_seeds.mask & notch).sum())
    # [Stage2/M4 fix] the 1-px centre (enc=0.5, NOT deep) must NOT
    # bridge the pocket: radius=2 discs reached enc>=0.85 bridge
    # px at x=42 and anchored the whole pocket.  Now the anchored
    # run gates like the no-seed_info legacy run.
    assert n_m4 < 0.35 * int(notch.sum())
    assert n_leg < 0.35 * int(notch.sum())


def test_m4_centre_inside_pocket_still_anchors():
    img, layers, enc, seeds, notch = _notch_scene()
    wall = np.zeros((H, W), bool); wall[:, 41:44] = True
    clipped = FF.clip_seed_stamp(seeds, [(40.0, 48.0)], wall)
    # centre genuinely INSIDE the deep bridge corridor (enc=0.9):
    # 1-px centre anchors the pocket -> exemption -> admitted,
    # even though the clipped stamp itself never reaches it.
    si = {"seed_points": [[46.0, 48.0]]}
    reg = _run(img, layers, enc, clipped, notch, seed_info=si)
    assert int((reg.mask & notch).sum()) > 0.8 * int(notch.sum())


def test_m4_unclipped_connected_control():
    img, layers, enc, seeds, notch = _notch_scene()
    reg = _run(img, layers, enc, seeds, notch,
               seed_info={"seed_points": [[40.0, 48.0]]})
    assert int((reg.mask & notch).sum()) > 0.8 * int(notch.sum())


# ------------------------------------------------------------------- M5
def test_m5_deep_threshold_is_gte_085_everywhere():
    src = open("figure/figure.py").read()
    assert "_enc_vals > 0.85" not in src
    assert "enclosure > 0.85" not in src
    # Behavioural: notch at exactly 0.85, bridge core at 0.95.
    # Pre-M5 the deep mask (>0.85) excluded the notch island, so
    # the connected exemption never reached it and the wall gate
    # fired; post-M5 the island is deep and bridge-connected.
    img, layers, enc, seeds, notch = _notch_scene(
        enc_notch=0.85, enc_bridge=0.95)
    reg = _run(img, layers, enc, seeds, notch,
               seed_info={"seed_points": [[40.0, 48.0]]})
    assert int((reg.mask & notch).sum()) > 0.8 * int(notch.sum())


# ------------------------------------------------------------------- M7
def test_m7_connected_interior_points_helper():
    enc = np.full((40, 60), 0.2, np.float32)
    enc[5:15, 5:15] = 0.92            # deep core blob
    enc[5:15, 15:25] = 0.70           # >=0.65 band reaching the core
    enc[25:35, 40:50] = 0.70          # isolated clutter pocket, no core
    pts = np.array([[10.0, 10.0],     # in core
                    [20.0, 10.0],     # band connected to core
                    [45.0, 30.0],     # isolated clutter (cat3 floor-like)
                    [30.0, 35.0]])    # outside any band
    conn = FF.connected_interior_points(enc, pts, 0.65)
    assert list(conn) == [True, True, False, False]


def test_m7_clutter_candidate_not_border_exempt_when_connected():
    mode = np.array([50.0, 10.0, 10.0])
    off = np.array([150.0, -40.0, -40.0])
    pts, labs, encs, conns = [], [], [], []
    torso = [(30.0, 30.0), (35.0, 30.0), (30.0, 35.0), (35.0, 35.0)]
    clutter = [(60.0, 30.0), (65.0, 30.0), (60.0, 35.0), (65.0, 35.0)]
    others = [(30.0, 60.0), (35.0, 60.0), (30.0, 65.0), (35.0, 65.0)]
    for p in torso:    # enc>=0.65 AND connected to a deep core
        pts.append(p); labs.append(mode); encs.append(0.9); conns.append(True)
    for p in clutter:  # enc>=0.65 but isolated pocket (no core)
        pts.append(p); labs.append(mode); encs.append(0.7); conns.append(False)
    for p in others:
        pts.append(p); labs.append(off); encs.append(0.5); conns.append(False)
    pts = np.array(pts, float); labs = np.array(labs, float)
    encs = np.array(encs, float); conns = np.array(conns, bool)
    pc = np.ones(len(pts))
    modes = [(mode, 0.5)]

    def run(connected_flag, conn_arg):
        cfg = FF.SeedFilterConfig(link_radius=40.0,
                                  border_enc_exempt=0.65,
                                  border_enc_connected=connected_flag)
        kept, info = FF.filter_seed_points(
            pts, pc, labs, shape=(96, 128), point_enc=encs,
            point_enc_conn=conn_arg, border_modes=modes, cfg=cfg)
        return {(float(x), float(y)) for x, y in kept}, info

    kept_leg, _ = run(False, None)          # legacy: raw threshold
    assert torso[0] in kept_leg and clutter[0] in kept_leg
    kept_on, info = run(True, conns)        # M7 on
    assert torso[0] in kept_on              # connected torso exempt
    assert clutter[0] not in kept_on        # isolated clutter vetoed
    assert others[0] in kept_on
    assert info.get("border_app") == "applied"
    kept_noarg, _ = run(True, None)         # flag on, no evidence ->
    assert clutter[0] in kept_noarg         # legacy raw fallback
