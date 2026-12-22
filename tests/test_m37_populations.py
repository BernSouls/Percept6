"""M37 / Part 2 (2b): the three continuous populations, their contract, and what they buy.

RED ON REVERT:

  * `test_each_layout_pairs_a_slot_with_an_axis_of_the_same_name` -- before M37, ORIENTATION and
    TEXTURE had NO layout at all, so `slot_axes` returned () and `population_from_values` returned
    () for them: the emitter could not attach a population even if it wanted to.
  * `test_the_log_slot_names_the_emitters_own_bin` -- the roughness slot must reproduce
    `lenses.base._q_log_unsigned` bin for bin, or the graded bump and the lookup key name different
    bins of the same measurement (that is what the new `log_floor` quantiser is for).
  * `test_the_orientation_axis_is_the_registered_cycle` -- theta is AXIAL: 24 bins, circular, span
    pi, which is the class' registered cycle (`CIRCULAR_CYCLE_LENGTHS["ORIENTATION"] == {0: 24}`).
  * `test_similar_orientation_nodes_score_above_the_bar` -- two nodes 0.05 rad apart score > 0.8;
    two nodes on different axes score < 0.5.  With no population the bins answer the same call.
  * `test_structural_similarity_reads_the_population` -- `_sig_sim` on two signatures whose BINS are
    identical but whose graded values differ must NOT return 1.0: the graded reading is what the
    tree compares, and the bins are only the lookup key.
  * `test_the_content_prune_can_rank_them` -- an ORIENTATION node carrying a population is ranked by
    the content kernel, so a far candidate is pruned from the top-k; a node with no payload cannot
    be ranked and is never pruned (the M43 behaviour that made every Color/Texture/Orientation node
    unrankable).
  * `test_the_population_ships_off` -- with `PLACEMENT_GRADED_POPULATIONS` at its default, the
    emitters attach nothing; with it on they do.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

import parameters as P                                                       # noqa: E402
from core import registries as R                                             # noqa: E402
from core.population import validate_population                              # noqa: E402
from core.types import TypedSignature                                        # noqa: E402
from core.types import TypedSignature as _TS                              # noqa: E402,F401


@pytest.fixture(autouse=True)
def _restore():
    saved = {k: v for k, v in vars(P).items() if k.startswith(("MATCH_", "PLACEMENT_", "KP_"))}
    yield
    for k, v in saved.items():
        setattr(P, k, v)


def _sig(cls, rel, quantized, values):
    return TypedSignature(kind="CANONICAL", class_=cls, relation=rel,
                          quantized=tuple(float(x) for x in quantized),
                          population=R.population_from_values(cls, values))


# --------------------------------------------------------------------------- the layouts
def test_each_layout_pairs_a_slot_with_an_axis_of_the_same_name():
    for cls in ("ORIENTATION", "TEXTURE", "COLOR_LEGACY"):
        pairs = R.slot_axes(cls)
        assert pairs, cls
        assert all(s.name == ax.name for s, ax in pairs), cls
        assert all(s.n_bins == ax.n_bins for s, ax in pairs), cls


def test_each_emitted_payload_satisfies_the_contract():
    for cls, vals in (("ORIENTATION", (0.7, 0.3, 5.0)),
                      ("TEXTURE", (0.42, 0.61)),
                      ("COLOR_LEGACY", (52.0, -12.0, 24.0))):
        pop = R.population_from_values(cls, vals)
        validate_population(pop, R.get_population_axes(cls))
        for axis_v in pop:
            assert abs(sum(axis_v) - 1.0) < 1e-9            # L1-normalised tuning bumps


def test_the_orientation_axis_is_the_registered_cycle():
    ax = R.get_population_axes("ORIENTATION")[0]
    assert ax.name == "theta" and ax.circular and ax.n_bins == 24
    assert R.CIRCULAR_CYCLE_LENGTHS["ORIENTATION"][0] == ax.n_bins
    spec = R.POPULATION_SLOTS["ORIENTATION"][0]
    assert spec.lo == 0.0 and abs(spec.hi - math.pi) < 1e-12
    # THE BUMP WRAPS.  pi - 0.01 and 0.01 are ONE orientation, 0.15 bins apart across the seam:
    # their overlap is ~1, and the same bump against pi/2 (12 bins away) is ~0.
    a = R.population_from_values("ORIENTATION", (math.pi - 0.01, 0.2, 3.0))[0]
    b = R.population_from_values("ORIENTATION", (0.01, 0.2, 3.0))[0]
    far = R.population_from_values("ORIENTATION", (0.5 * math.pi, 0.2, 3.0))[0]
    seam = sum(x * y for x, y in zip(a, b))
    across = sum(x * y for x, y in zip(a, far))
    # The discrete kernel is SHARP (an L1-normalised sigma=1 bump peaks near 0.4, so even a
    # 0.15-bin shift costs most of the dot): what the wrap must show is that the seam pair is two
    # orders of magnitude closer than a pair across the axis, not that the number is near 1.
    assert seam > 0.2, seam
    assert across < 0.001, across
    assert seam > 200.0 * across      # ~0.86 for a quarter-bin gap


def test_the_log_slot_names_the_emitters_own_bin():
    from lenses.base import _q_log_unsigned
    spec = R.POPULATION_SLOTS["TEXTURE"][0]
    assert spec.quantiser == "log_floor"
    bad = [(v, R.quantise(spec, v), _q_log_unsigned(v, max_bins=spec.n_bins))
           for v in (i / 200.0 for i in range(201))
           if R.quantise(spec, v) != _q_log_unsigned(v, max_bins=spec.n_bins)]
    assert not bad, bad[:4]


# ------------------------------------------------------------------------ what they buy
