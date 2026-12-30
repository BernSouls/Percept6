"""M57 / 3.3 -- THE END-STOP STRENGTH IS A MEASUREMENT ALL THE WAY TO THE EDGE IT WRITES.

The strength an end-stopped cell reports is `max(rel_s, rel_d)`: the continuous suppression the
extended end-zones exert over the centre of its receptive field.  Three places touch it, and the
chain has to hold at all three:

1. THE LENS emits it in `z` and in the graded population, not as a class.
2. THE SIGNATURE carries it: the bin (8 levels) is the LOOKUP KEY and the graded `strength` axis
   is the measurement, so two terminations 0.05 apart in suppression are different nodes.
3. THE EDGE read it (retired with the binder in Build G).  The binder's line-termination writer read `sigma.quantized[3] / 8.0`,
   i.e. it called the BIN INDEX a sharpness -- so it collapsed the measurement twice (once into
   8 bins, once into the ratio).  Measured on a synthetic square: the strengths span
   0.845..1.000 and land in bins 6 and 7, so the writer called all of them 0.75 or 0.875.

Every assertion below is FALSE on the old code:
  * the old writer's sharpness took exactly the two values {0.75, 0.875} for that object;
  * there is no reader of the graded axis at all.
"""
from __future__ import annotations

import numpy as np
import pytest

import mechanisms.contracts._text as P


def _image(size: int = 128, soft: float = 0.0) -> np.ndarray:
    img = np.zeros((size, size), dtype=np.float32)
    a = 24
    c = size // 2
    img[c - a:c + a, c - a:c + a] = 0.85
    if soft:
        from scipy.ndimage import gaussian_filter
        img = gaussian_filter(img, float(soft))
    return img


class _Observation:
    def __init__(self, img):
        from perception.contour_field import field_from_luminance
        f = field_from_luminance(np.asarray(img, dtype=np.float32))
        self._gabor_complex = f["complex"]
        self._gabor_thetas = [i * np.pi / int(f["complex"].shape[0])
                              for i in range(int(f["complex"].shape[0]))]
        self._gabor_sfs = list(f["sfs"])
        self._raw_image = np.repeat(np.asarray(img)[..., None], 3, axis=-1)


def _emit(img):
    from lenses.derived_base import EndStoppedLens
    lens = EndStoppedLens()
    pos: dict = {}
    out = lens.step(0, concept_graph=None, sig_provider=None, anchor_positions=pos,
                    anchor_velocities=None, current_detections={}, extraction_scale=0.0,
                    observation=_Observation(img))
    return out, pos


# ------------------------------------------------------------------ 1. the lens
def test_the_strength_the_lens_reports_is_continuous():
    dets, _pos = _emit(_image())
    assert dets, "no terminations"
    # (the lens has always emitted the CONTINUOUS suppression index in `z` and in its graded
    # population; what was broken was every reader downstream, which took the bin -- see the
    # edge tests below.  This assertion PINS the lens so a future simplification cannot
    # re-quantise it.)
    zs = sorted({round(float(d.z), 6) for d in dets})
    assert len(zs) >= 20, f"the strengths take only {len(zs)} distinct values: {zs[:8]}"
    # NOT the largest gap between neighbours (a sparse peak map has gaps); the point is that the
    # VALUES are not a handful of levels: the old 8-bin reading could only ever produce 8.
    assert len(zs) > 8, f"the strengths are quantised to at most 8 levels: {zs[:8]}"


def test_two_sharpnesses_give_different_endstopped_signatures():
    a, _ = _emit(_image())
    b, _ = _emit(_image(soft=2.0))
    assert a and b
    assert (sorted(round(float(d.z), 4) for d in a)
            != sorted(round(float(d.z), 4) for d in b))
    assert ({tuple(d.sigma.quantized) for d in a}
            != {tuple(d.sigma.quantized) for d in b})


# ------------------------------------------------------------------ 2. the signature
def test_the_graded_strength_axis_separates_two_terminations_in_the_same_bin():
    """Same BIN (the lookup key), different graded strength: two placements must differ."""
    from mechanisms.contracts.registries import population_from_values
    from mechanisms.contracts.types import TypedSignature
    common = dict(kind="CANONICAL", class_="ENDSTOPPED", relation="LINE_TERMINATION",
                  quantized=(4.0, 2.0, 1.0, 7.0))
    a = TypedSignature(population=population_from_values(
        "ENDSTOPPED", (0.60, 0.25, 1.0, 0.88)), **common)
    b = TypedSignature(population=population_from_values(
        "ENDSTOPPED", (0.60, 0.25, 1.0, 0.99)), **common)
    assert a.quantized == b.quantized, "the two must share their lookup key for this test"
    sim = a.similarity(b)
    assert sim < 0.9999, f"two strengths inside one bin are identical to the matcher ({sim})"

# ------------------------------------------------------------------ 3. the edge
# RETIRED (Build G): the binder's line-termination EDGE writer
# (`_terminal_strength`) was deleted with orchestration/binder.py.  The
# lens/signature chain above (sections 1-2) is the live measurement path
# the matcher reads via ENDSTOPPED signatures; the edge-reader assertions
# that lived here tested deleted code and are gone.
