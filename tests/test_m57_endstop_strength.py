"""M57 / 3.3 -- THE END-STOP STRENGTH IS A MEASUREMENT ALL THE WAY TO THE EDGE IT WRITES.

The strength an end-stopped cell reports is `max(rel_s, rel_d)`: the continuous suppression the
extended end-zones exert over the centre of its receptive field.  Three places touch it, and the
chain has to hold at all three:

1. THE LENS emits it in `z` and in the graded population, not as a class.
2. THE SIGNATURE carries it: the bin (8 levels) is the LOOKUP KEY and the graded `strength` axis
   is the measurement, so two terminations 0.05 apart in suppression are different nodes.
3. THE EDGE reads it.  The binder's line-termination writer read `sigma.quantized[3] / 8.0`,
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

import parameters as P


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
    from core.registries import population_from_values
    from core.types import TypedSignature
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
def test_the_edge_reader_takes_the_measurement_not_the_bin():
    """`_terminal_strength` returns the value the axis carries, not `bin / 8`."""
    from orchestration.binder import _terminal_strength
    from core.registries import population_from_values
    from core.types import TypedSignature
    for v in (0.62, 0.86, 0.99):
        sig = TypedSignature(
            kind="CANONICAL", class_="ENDSTOPPED", relation="LINE_TERMINATION",
            quantized=(4.0, 2.0, 1.0, 7.0),
            population=population_from_values("ENDSTOPPED", (0.6, 0.25, 1.0, v)))

        class _D:
            pass
        d = _D()
        d.sigma = sig
        got = _terminal_strength(d)
        assert got is not None, "the reader found no graded strength"
        # the axis has 8 neurons over [0, 1], so the reconstruction is exact to half a neuron
        # (1/14 of the span = 0.071); anything coarser means the BIN was read instead
        assert abs(got - v) <= 0.0715, (v, got)
        # and the OLD reading -- the bin over 8 -- is the same number for all three
        assert abs(got - 7.0 / 8.0) > 1e-3, (v, got)


def test_the_edge_fraction_spans_the_declared_range_and_follows_the_strength():
    """The writer's fraction is the axis' reading over the slot's DECLARED span, not bin/8.

    The `strength` axis has 8 neurons over [0, 1] (the unit table's span), so the writer can
    resolve 8 levels -- the SAME resolution the bin has, but on the right scale: the old reading
    was `bin / 8`, which tops out at 0.875 (bin 7) for a termination the lens measured at 1.0, and
    puts a 0.99 termination at the same place as a 0.93 one.  The new reading puts the top of the
    axis at 1.0 and is monotone in the measurement.  (A finer axis would resolve more: the
    resolution is the population's, and widening it re-mints every ENDSTOPPED node, which is
    outside this repair.)
    """
    from orchestration.binder import _terminal_strength
    from core.registries import population_from_values
    from core.types import TypedSignature

    def read(bin_index: float, v: float) -> float:
        sig = TypedSignature(
            kind="CANONICAL", class_="ENDSTOPPED", relation="LINE_TERMINATION",
            quantized=(4.0, 2.0, 1.0, bin_index),
            population=population_from_values("ENDSTOPPED", (0.6, 0.25, 1.0, v)))

        class _D:
            pass
        d = _D()
        d.sigma = sig
        return float(_terminal_strength(d))

    # top of the axis: the measurement reaches the writer's top, not 7/8
    assert abs(read(7.0, 1.0) - 1.0) < 1e-9
    assert abs(read(7.0, 1.0) - 7.0 / 8.0) > 0.1
    # monotone: a stronger termination never earns a smaller fraction
    vals = [read(float(b), v) for b, v in ((0.0, 0.0), (2.0, 0.29), (4.0, 0.57), (7.0, 1.0))]
    assert vals == sorted(vals), vals
    assert vals[0] < 0.01 and vals[-1] > 0.99, vals
