"""Stage 4 (deep-exemption) targeted test.

The disputed wall gate's deep-interior exemption now reads the
SEED-CONNECTED deep-enclosure mask (S7/N1 canonical "inside"),
not raw enc>=0.85: an unconnected enclosed pocket (enc>0.85
island with no seed connection) no longer exempts strong typed
walls from gating disputed crossings into it.  Legacy cfg
(par_waive_connected=False) keeps the raw-enc exemption
bit-for-bit.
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


def _notch_scene():
    yy, xx = np.mgrid[0:H, 0:W]
    disc = (xx - 40) ** 2 + (yy - 48) ** 2 <= 20 ** 2
    notch = disc & (xx >= 52) & (yy >= 42) & (yy <= 54)
    subj = disc & ~notch
    rng = np.random.default_rng(3)
    L = np.where(subj, 55.0, 85.0) + rng.normal(0, 0.5, (H, W))
    L[subj] += rng.normal(0, 14.0, int(subj.sum()))  # strong texture
    A = np.where(subj, 12.0, -4.0) + rng.normal(0, 0.5, (H, W))
    B = np.where(subj, 18.0, -6.0) + rng.normal(0, 0.5, (H, W))
    # notch: subject-mean colour, SMOOTH -> colour-pass/texture-fail
    L[notch] = 55.0
    A[notch] = 12.0
    B[notch] = 18.0
    img = _lab2rgb(L, A, B)
    layers = compute_boundary_layers(img)
    # strong typed wall over the notch (cause 5 = MULTI, strength 3)
    c = layers.cause.copy(); s = layers.strength.copy()
    c[notch] = 5; s[notch] = 3.0
    layers = dataclasses.replace(layers, cause=c, strength=s)
    # unconnected deep-enclosure island over the notch only
    enc = np.full((H, W), 0.5, np.float32)
    enc[notch] = 0.95
    seeds = FF.seeds_from_points([(40.0, 48.0)], (H, W), radius=3)
    return img, layers, enc, seeds, notch


def test_deep_exemption_uses_seed_connected_mask():
    img, layers, enc, seeds, notch = _notch_scene()

    def run(**kw):
        return FF.build_figure(
            img, layers, seeds, enclosure=enc,
            cfg=FF.FigureConfig(close_radius=2, texture_coh_hi=1.1, **kw))

    reg_conn = run()
    reg_leg = run(par_waive_connected=False)
    assert not reg_conn.abstain_reason and not reg_leg.abstain_reason
    n_conn = int((reg_conn.mask & notch).sum())
    n_leg = int((reg_leg.mask & notch).sum())
    # Legacy (raw enc>=0.85 exemption): the whole notch is admitted
    # through the exempt wall.  Connected (post-fix): the gate
    # fires -- only completion residue remains.
    assert n_leg > 0.8 * int(notch.sum())
    assert n_conn < 0.35 * int(notch.sum())
    assert n_conn < n_leg
