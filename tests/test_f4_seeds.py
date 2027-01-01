"""[F4] Seed-boundary / temporal-lock fixtures.

* S3 belief presence: an empty warped belief must count as
  belief-absent (coldstart flood gate applies), not as a gating
  belief.
* S6 seed-stamp clip: radius-2 stamp px spilling onto a hard
  wall (par_hard / strong typed wall) are clipped; the kept
  centre points themselves are always preserved.
* S7 par waiver connectivity: the enc>0.85 parallax waiver only
  fires for enclosure pockets seed-connected to the verified
  seeds (cat1 t15 torso shape preserved -- see h3b tests).
* S2 persist trim: seed-connected lab-gate components only.
* Border witness exemption: high-enclosure candidates are not
  appearance-vetoed by a dominant border mode (cat3 torso seeds
  audit: 90/111 candidates rejected at t15, kept=21).
"""
import numpy as np
import pytest

import figure.figure as FF
from figure.figure import (FigureConfig, SeedFilterConfig,
                           filter_seed_points, lab_gate_trim,
                           clip_seed_stamp, seeds_from_points)


# ------------------------------------------------------------------ S3
def test_f4_s3_belief_presence_predicate():
    from figure.figure import belief_present
    warped = np.zeros((10, 10), bool)
    nonempty = warped.copy(); nonempty[5, 5] = True
    assert belief_present(True, nonempty) is True
    assert belief_present(True, warped) is False   # empty -> absent (S3)
    assert belief_present(True, None) is False
    assert belief_present(False, nonempty) is False
    assert belief_present(False, None) is False


# ------------------------------------------------------------------ S6
def test_f4_s6_clip_seed_stamp():
    seeds = seeds_from_points([(20.0, 20.0)], (48, 48), radius=2)
    wall = np.zeros((48, 48), bool)
    wall[:, 21] = True                       # spill column inside disc
    out = clip_seed_stamp(seeds, [(20.0, 20.0)], wall)
    assert out[20, 20]                       # centre preserved
    assert not out[18:23, 21].any()          # wall column clipped
    assert out[20, 18] and out[20, 22]       # off-wall spill kept
    # centre on the wall itself is still preserved (verified point)
    wall2 = wall.copy(); wall2[20, 20] = True
    out2 = clip_seed_stamp(seeds, [(20.0, 20.0)], wall2)
    assert out2[20, 20]
    assert int(out2.sum()) == int(out.sum())
    # no wall -> identity
    assert (clip_seed_stamp(seeds, [(20.0, 20.0)], None) == seeds).all()


# ------------------------------------------------------------------ S2
def test_f4_s2_lab_gate_trim_seed_connected():
    h = w = 48
    lab = np.full((h, w, 3), 150.0)          # far colour everywhere
    lab[10:20, 10:20] = (50.0, 0.0, 0.0)      # lobe A: proto colour
    lab[10:20, 25:35] = (52.0, 2.0, 0.0)      # lobe B: proto colour
    mask = np.zeros((h, w), bool)
    mask[10:20, 10:35] = True                # A + bridge + B in mask
    seeds = np.zeros((h, w), bool)
    seeds[15, 15] = True
    trim = lab_gate_trim(mask, lab, np.array([50.0, 0.0, 0.0]), 34.0,
                         seeds)
    assert trim is not None
    assert trim[15, 15] and trim[12, 18]     # seed lobe kept
    assert not trim[15, 30]                  # disconnected lobe trimmed
    assert not trim[15, 22]                  # bridge (far colour) trimmed
    # absent prototype -> None (caller falls back to full mask)
    assert lab_gate_trim(mask, lab, None, 34.0, seeds) is None
    assert lab_gate_trim(mask, None, np.array([50.0, 0.0, 0.0]), 34.0,
                         seeds) is None


# ------------------------------------------------------------------ S7
def test_f4_s7_par_waiver_seed_connected_only():
    import cv2
    from consensus.consensus import compute_boundary_layers

    def lab2rgb(L, A, B):
        lab8 = np.stack([np.clip(L * 2.55, 0, 255),
                         np.clip(A + 128, 0, 255),
                         np.clip(B + 128, 0, 255)], axis=2).astype(np.uint8)
        return cv2.cvtColor(lab8, cv2.COLOR_Lab2RGB)

    H, W = 96, 128
    yy, xx = np.mgrid[0:H, 0:W]
    rng = np.random.default_rng(3)
    left = (xx - 30) ** 2 + (yy - 48) ** 2 <= 18 ** 2
    right = (xx - 98) ** 2 + (yy - 48) ** 2 <= 18 ** 2
    bridge = (xx >= 44) & (xx <= 80) & (yy >= 38) & (yy <= 58)
    subj = left | right | bridge
    L = np.where(subj, 60.0, 85.0) + rng.normal(0, 0.7, (H, W))
    A = np.where(subj, 12.0, -4.0) + rng.normal(0, 0.7, (H, W))
    B = np.where(subj, 18.0, -6.0) + rng.normal(0, 0.7, (H, W))
    img = lab2rgb(L, A, B)
    layers = compute_boundary_layers(img)
    enc = np.full((H, W), 0.2, np.float32)
    enc[left | right] = 0.95
    enc[bridge] = 0.5
    par = np.zeros((H, W))
    par[:, 82:87] = 0.6                      # ridge inside right pocket
    seeds = seeds_from_points([(30.0, 48.0)], (H, W), radius=3)
    empty = np.zeros((H, W), bool)

    def run(connected):
        return FF.build_figure(
            img, layers, seeds, parallax=par,
            cfg=FigureConfig(parallax_hard=0.25,
                             par_waive_connected=connected),
            enclosure=enc, parallax_eroded_mask=empty)

    legacy = run(False)
    new = run(True)
    assert legacy.mask[48, 32] and new.mask[48, 32]      # seeded pocket
    assert legacy.mask[48, 60] and new.mask[48, 60]      # bridge crosses
    assert legacy.mask[48, 100], "precondition: raw enc waiver admits"
    assert not new.mask[48, 100], "unconnected pocket must not waive par"


# ------------------------------------------------------------- border
def test_f4_border_witness_enc_exemption():
    mode = np.array([50.0, 10.0, 10.0])
    off = np.array([150.0, -40.0, -40.0])
    pts, labs, encs = [], [], []
    torso = [(30.0, 30.0), (35.0, 30.0), (30.0, 35.0), (35.0, 35.0)]
    chain = [(60.0, 30.0), (65.0, 30.0), (60.0, 35.0), (65.0, 35.0)]
    others = [(30.0, 60.0), (35.0, 60.0), (30.0, 65.0), (35.0, 65.0)]
    for p in torso:
        pts.append(p); labs.append(mode); encs.append(0.9)
    for p in chain:
        pts.append(p); labs.append(mode); encs.append(0.5)
    for p in others:
        pts.append(p); labs.append(off); encs.append(0.5)
    pts = np.array(pts, float)
    labs = np.array(labs, float)
    encs = np.array(encs, float)
    pc = np.ones(len(pts))
    modes = [(mode, 0.5)]

    def run(exempt):
        cfg = SeedFilterConfig(link_radius=40.0,
                               border_enc_exempt=exempt)
        kept, info = filter_seed_points(
            pts, pc, labs, shape=(96, 128), point_enc=encs,
            border_modes=modes, cfg=cfg)
        return {(float(x), float(y)) for x, y in kept}, info

    kept_leg, _ = run(2.0)                   # legacy: never exempt
    assert torso[0] not in kept_leg          # torso vetoed by border Lab
    kept_new, info = run(0.65)
    assert torso[0] in kept_new              # enc>=0.65 exempt
    assert chain[0] not in kept_new          # low-enc chain still vetoed
    assert others[0] in kept_new
    assert info.get("border_app") == "applied"
