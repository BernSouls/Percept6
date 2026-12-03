"""M57 / B3.3 -- IS THE TEXTURE BOUNDARY MEASURING TEXTURE?

A defining test, not a correlation study.  Two synthetic images with the SAME mean luminance and
the SAME mean colour, differing only in texture:

  step   : a horizontal pattern at one orientation/scale on the left, another orientation at
           another scale on the right -- a pure texture boundary (a "texture step").
  flat   : the same two patterns but with identical texture either side -- no texture boundary.

The lens must report a LARGE orientation/scale divergence for `step` and ~0 for `flat`.  The
historical (colour) comment measures both at ~0, because the patterns are isoluminant and share
one colour.  That is the defect the repair fixes, on a case where the right answer is known.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from perception.chain_flanks import planes_from_rgb, texture_flank_evidence


def _grating(h, w, theta, lam, phase=0.0, amp=0.25, base=0.5):
    y, x = np.mgrid[0:h, 0:w]
    return base + amp * np.cos(2 * np.pi * (x * math.cos(theta) + y * math.sin(theta)) / lam + phase)


def two_texture_image(h=160, w=160, same=False):
    lam = 8.0
    left = _grating(h, w, math.radians(20), lam)
    if same:
        right = _grating(h, w, math.radians(20), lam, phase=math.pi / 2)
    else:
        right = _grating(h, w, math.radians(110), lam * 2.0)
    img = left.copy()
    img[:, w // 2:] = right[:, w // 2:]
    rgb = np.repeat(img[..., None], 3, axis=-1)
    return rgb.astype(np.float32)


class _Det:
    def __init__(self, alpha):
        self.alpha = alpha


def _vertical_chain_anchors(h=160, w=160, x0=80, n=41):
    """A vertical contour at x = x0, with n anchors and a detection that owns them."""
    ys = np.linspace(20, h - 20, n)
    alpha = ("chain", 0)
    pos = {alpha: (float(x0), float(ys[0]), 0.0)}
    for i, y in enumerate(ys):
        pos[("m", i)] = (float(x0), float(y), 0.0)
    det = _Det(alpha)
    det.rho = (("member", i) for i in range(n))
    return det, pos, ys


def main():
    for label, same in (("flat (same texture both sides)", True),
                        ("step (texture change at the boundary)", False)):
        rgb = two_texture_image(same=same)
        ch = planes_from_rgb(rgb)
        det, pos, ys = _vertical_chain_anchors()
        import types
        # the chain reader wants a PEAK_CHAIN detection whose rho names its members, in order
        class _Sig:
            quantized = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        class Chain:
            def __init__(self, a):
                self.alpha = a
                self.sigma = _Sig()
                self.k = "PEAK_CHAIN"

        c = Chain(("chain", 0))
        import parameters as P
        base = int(P.PEAK_ANCHOR_BASE)
        pos2 = {base + i: pos[("m", i)] for i in range(len(ys))}
        c.rho = tuple(("member", base + i, 0, "+") for i in range(len(ys)))
        c.k = "PEAK_CHAIN"
        got = texture_flank_evidence(c, pos2, 8.0, ch, image_shape=rgb.shape[:2])
        if got is None:
            print(f"{label:42s} -> UNMEASURED")
            continue
        print(f"{label:42s} -> n={got['n_members']:2d} "
              f"mean dtheta={got['mean_dtheta']:.3f} rad "
              f"({math.degrees(got['mean_dtheta']):.1f} deg)  "
              f"mean |dlogsf|={got['mean_dlogsf']:.3f} oct  "
              f"bands={['%.3f' % v for v in got['sf_band']]}")


if __name__ == "__main__":
    main()
