"""[F3] Growth-upgrade fixtures (figure/figure.py growth loop).

Each test runs the same synthetic scene under the legacy toggle
(precondition, passes pre- and post-fix) and the new toggle
(post-condition, fails pre-fix):

* S4 proto_eroded: the running colour prototype must come from
  the eroded interior reference (once it exists), not the full
  admitted region incl. the frontier rind -- a thin subject whose
  rind outnumbers its core must not drag the prototype onto the
  neighbouring band and walk into the next material.
* S5a depth_nb_4conn: disputed chain depth must propagate over
  4-connected adjacency (the frontier kernel), not 8-connected.
* S5b depth_reset_grounded: a both-claims-pass admission resets
  chain depth to 0 only when 4-adjacent to the grounded core
  (depth-0 pixels); a both-pass pocket surrounded by disputed
  pixels must not re-root a leaked chain (admission unchanged,
  only the depth label).
* S1 dispute_border_cap: the enc==0.5 border-abstain witness is
  depth-capped at 2px (cfg default); enc>=0.65 keeps
  dispute_max_depth; both-pass limbs never needed the witness.
* F3.4 dispute_wall_gate: disputed-only admissions are blocked
  on strong un-shadowed (MULTI|TEXTURE_ONLY) walls
  (strength_raw >= strength_norm, shadow < 0.5); both-pass
  admissions stay wall-free; shadowed/weak walls still pass.
"""
from types import SimpleNamespace

import numpy as np

import figure.figure as FF
from consensus.consensus import (CAUSE_COLOUR_ONLY, CAUSE_MULTI,
                                 CAUSE_TEXTURE_ONLY)

ENC65 = 0.9


def _layers(shape, cause=None, strength=None, shadow=None):
    z = np.zeros(shape, np.int8)
    zf = np.zeros(shape, np.float32)
    return SimpleNamespace(
        cause=z if cause is None else cause,
        strength=zf if strength is None else strength,
        texture=np.zeros(shape, np.float32),
        luminance=np.zeros(shape, np.float32),
        colour=None, motion=None, available={},
        shadow=zf if shadow is None else shadow,
        cause_raw=cause, strength_raw=strength,
        luminance_pre=None, colour_pre=None, motion_valid=None,
        periodic_mask=None)


def _cfg(**kw):
    cfg = FF.FigureConfig()
    for k, v in kw.items():  # frozen dataclass: bypass for the toggle
        object.__setattr__(cfg, k, v)
    return cfg


def _build(img, seeds, layers, enclosure, **cfgkw):
    return FF.build_figure(img, layers, seeds, enclosure=enclosure,
                           cfg=_cfg(**cfgkw))


def _disc(shape, cy, cx, r):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return np.hypot(yy - cy, xx - cx) <= r


def _noisy(rng, base, shape):
    # Checkerboard texture: same mean colour as the flat core
    # (colour claim passes) but a bilateral-lstd reading ~9-10
    # against a clean flat reference ~0 (texture claim fails).
    # Gaussian pixel noise was NOT usable: with a small seed core
    # the reference windows straddle the boundary and the noise
    # lstd reads as the reference itself (both-pass everywhere).
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    cell = ((yy // 2) + (xx // 2)) % 2
    return np.where(cell == 0, base - 44, base + 44).astype(np.uint8)


# ---------------------------------------------------------------- S4
def test_f3_s4_proto_from_eroded_core():
    rng = np.random.default_rng(5)
    h, w = 120, 160
    img = np.full((h, w), 210, np.uint8)          # C3 exterior
    img[:, 66:94] = 166                            # C2 bands
    img[:, 77:83] = 122                            # C1 bands (w=2 ea. side)
    seeds = np.zeros((h, w), bool)
    seeds[:, 79:81] = True
    img[seeds] = 80                                # C0 line (grey80)
    img[:, 79:81] = 80
    c1 = np.zeros((h, w), bool); c1[:, 77:79] = True; c1[:, 81:83] = True
    c2 = np.zeros((h, w), bool); c2[:, 70:77] = True; c2[:, 83:90] = True
    layers = _layers((h, w))
    enc = np.zeros((h, w), np.float32)
    # texture_gate widened: band-edge bilateral-lstd spikes would
    # otherwise fail the texture claim before colour is tested --
    # S4 isolates the prototype source, not the texture gate.
    legacy = _build(img, seeds, layers, enc, proto_eroded=False,
                    texture_gate=30.0)
    new = _build(img, seeds, layers, enc, proto_eroded=True,
                 texture_gate=30.0)
    assert legacy.mask[c1].mean() >= 0.9 and new.mask[c1].mean() >= 0.9
    assert legacy.mask[c2].sum() >= 100, "precondition: rind-dragged proto walks"
    assert new.mask[c2].sum() <= 2, "eroded proto must hold the C0/C1 seam"


# ---------------------------------------------------------------- S5a
def test_f3_s5a_depth_4conn_diagonal_chain():
    rng = np.random.default_rng(9)
    h = w = 64
    img = _noisy(rng, 128, (h, w))                 # colour-pass (same mean)
    seeds = _disc((h, w), 32, 32, 6)
    img[seeds] = 128                               # flat seed core
    layers = _layers((h, w))
    enc = np.full((h, w), ENC65, np.float32)
    legacy = _build(img, seeds, layers, enc, depth_nb_4conn=False)
    new = _build(img, seeds, layers, enc, depth_nb_4conn=True)
    assert legacy.mask[37, 37] and new.mask[37, 37]
    assert legacy.mask[40, 40], "precondition: 8-conn diagonal chain depth<=7"
    assert not new.mask[40, 40], "4-conn depth must starve the diagonal chain"


# ---------------------------------------------------------------- S5b
def _band_scene():
    # core disc r<=20 (seeds, flat; large enough that the ref
    # lstd median is clean) | thin checker halo r21-22 (disputed,
    # depth 1-2) | flat bridge+ring r23-37 (bridge px r23-26 are
    # texture-contaminated -> disputed depth 3-6; clean both-pass
    # from r27, >=4px clear of checker for the 9x9 window) |
    # checker exterior r>=38.
    rng = np.random.default_rng(13)
    h = w = 96
    img = _noisy(rng, 128, (h, w))
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(yy - 48, xx - 48)
    img[r <= 20] = 128
    img[(r >= 23) & (r <= 37)] = 128
    seeds = r <= 20
    enc = np.full((h, w), ENC65, np.float32)
    return img, seeds, _layers((h, w)), enc, r


def test_f3_s5b_grounded_reset_only():
    img, seeds, layers, enc, r = _band_scene()
    legacy = _build(img, seeds, layers, enc, depth_reset_grounded=False)
    new = _build(img, seeds, layers, enc, depth_reset_grounded=True)
    # clean both-pass zone (r30-32) admits identically in both
    # modes -- admission is unchanged, only depth labels differ
    assert legacy.mask[48, 78] and new.mask[48, 78]
    assert legacy.mask[48, 80] and new.mask[48, 80]
    # beyond the budget the modes diverge: legacy reset at the
    # both-pass ring re-roots the chain, grounded mode starves it
    assert legacy.mask[48, 81] and not new.mask[48, 81]
    far = (r >= 35) & (r <= 37)
    assert legacy.mask[far].sum() >= 20, "precondition: reset re-roots chain"
    assert new.mask[far].sum() <= 2, "ungrounded both-pass must not reset depth"


# ---------------------------------------------------------------- S1
def test_f3_s1_border_witness_depth_cap():
    rng = np.random.default_rng(17)
    h = w = 96
    img = _noisy(rng, 128, (h, w))
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(yy - 48, xx - 48)
    ang = np.degrees(np.arctan2(yy - 48, xx - 48))
    wedge = np.abs(ang) <= 20                      # both-pass limb (flat)
    img[(r <= 20) & wedge] = 128
    img[r <= 10] = 128
    seeds = r <= 10
    enc = np.where(r <= 12, ENC65, 0.5).astype(np.float32)
    layers = _layers((h, w))
    legacy = _build(img, seeds, layers, enc, dispute_border_cap=7.0)
    new = _build(img, seeds, layers, enc, dispute_border_cap=2.0)
    # both-pass wedge reaches r=19 in both modes (no witness needed)
    assert legacy.mask[48, 67] and new.mask[48, 67]
    # disputed ring at r=16-18 sits in the enc==0.5 band
    probe = (48, 48 - 17)
    assert legacy.mask[probe], "precondition: border band admits to depth 7"
    assert not new.mask[probe], "border witness must cap at depth 2"


# ---------------------------------------------------------------- wall
def test_f3_wall_gate_disputed_only():
    rng = np.random.default_rng(23)
    h = w = 96
    img = _noisy(rng, 128, (h, w))
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(yy - 48, xx - 48)
    ang = (np.degrees(np.arctan2(yy - 48, xx - 48)) + 360) % 360
    img[r <= 10] = 128
    flat = (ang >= 300) & (ang <= 350)
    img[(r > 10) & (r <= 20) & flat] = 128         # both-pass sector D
    seeds = r <= 10
    cause = np.zeros((h, w), np.int8)
    strength = np.zeros((h, w), np.float32)
    shadow = np.zeros((h, w), np.float32)
    sec_a = (ang >= 0) & (ang <= 80)               # strong MULTI wall
    sec_b = (ang >= 100) & (ang <= 180)            # shadowed wall
    sec_c = (ang >= 200) & (ang <= 280)            # weak colour wall
    sec_e = (ang >= 285) & (ang <= 295)            # strong wall, deep enc
    for sec in (sec_a, sec_b):
        cause[sec] = CAUSE_MULTI
        strength[sec] = 3.0
    shadow[sec_b] = 0.9
    cause[sec_c] = CAUSE_COLOUR_ONLY
    strength[sec_c] = 0.5
    cause[flat] = CAUSE_MULTI
    strength[flat] = 3.0
    cause[sec_e] = CAUSE_MULTI
    strength[sec_e] = 3.0
    layers = _layers((h, w), cause=cause, strength=strength, shadow=shadow)
    # contested witness band (0.65<=enc<0.85) in the gated sectors;
    # deep-interior enc=0.9 exempts sector E and the both-pass sector
    enc = np.full((h, w), ENC65, np.float32)
    enc[sec_a | sec_b | sec_c] = 0.7

    def probe(theta_deg, rr=15):
        t = np.radians(theta_deg)
        return (int(round(48 + rr * np.sin(t))), int(round(48 + rr * np.cos(t))))

    legacy = _build(img, seeds, layers, enc, dispute_wall_gate=False)
    new = _build(img, seeds, layers, enc, dispute_wall_gate=True)
    pa, pb, pc, pd = probe(40), probe(140), probe(240), probe(325)
    assert legacy.mask[pa], "precondition: disputed crosses strong wall"
    assert not new.mask[pa], "wall gate must block disputed-only crossing"
    assert new.mask[pb], "shadowed wall must not block (shadow<0.5 fails)"
    assert new.mask[pc], "weak wall below strength_norm must not block"
    assert new.mask[pd] and legacy.mask[pd], "both-pass stays wall-free"
    pe = probe(290)
    assert new.mask[pe], "deep-enclosure (enc>=0.85) px exempt from gate"
    # TEXTURE_ONLY cause is gated the same way
    cause2 = cause.copy()
    cause2[sec_a] = CAUSE_TEXTURE_ONLY
    layers2 = _layers((h, w), cause=cause2, strength=strength, shadow=shadow)
    new2 = _build(img, seeds, layers2, enc, dispute_wall_gate=True)
    assert not new2.mask[pa]
