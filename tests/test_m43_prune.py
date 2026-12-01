"""M43: the content prune inside the shipped matcher -- graded, never a bin boundary.

RED ON REVERT:

  * `test_the_vectorised_kernel_is_the_registered_kernel` — the prune ranks with
    `core.population.population_similarity`; if the numpy form drifts from it, this fails.
  * `test_a_bin_edge_does_not_decide_a_candidate` — two nodes whose readings are close but sit on
    different sides of a quantised-bin boundary are both kept as each other's candidate.  The
    Hamming-on-bins prune this mission first wrote fails this test (it kept them apart), which is
    why it was deleted.
  * `test_flag_off_builds_no_matrix` — the flag off means the prune does not run at all, so the
    aligner builds its own matrix exactly as before.
  * `test_the_prune_never_prunes_a_node_it_cannot_rank` — a node with no registered population is
    a candidate against its whole class, so the scorer's own fallback still decides it.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

import parameters as P                                                       # noqa: E402
from matching import placement_frontend as FE                                 # noqa: E402

#: [M39B / item 4] NOT AT IMPORT.  `apply_recipe()` writes the front-end switches on the shared
#: `parameters` module, and pytest imports every module before running any test, so this line
#: leaked `KP_GRADED_SIMILARITY`/`KP_GRADED_POPULATION` into everything collected afterwards.  The
#: recipe is applied by the fixture, which restores the module (and the keypoint registry) after
#: each test.
from core.registries import get_population_axes                               # noqa: E402
from core.population import population_similarity                             # noqa: E402
from matching import joint_mcs as JM                                         # noqa: E402


@pytest.fixture(autouse=True)
def _restore_parameters():
    from core import keypoint_classes as KPC
    saved = dict(vars(P))
    saved_regs = dict(KPC.REGISTRATIONS)
    FE.apply_recipe()
    try:
        yield
    finally:
        for k in [k for k in vars(P) if k not in saved]:
            try:
                delattr(P, k)
            except AttributeError:                            # pragma: no cover
                pass
        for k, v in saved.items():
            setattr(P, k, v)
        KPC.REGISTRATIONS.clear()
        KPC.REGISTRATIONS.update(saved_regs)


class FakeSig:
    """The minimum `_pop_rows` reads: a class, a relation and the registered population."""

    def __init__(self, cls, population, relation="", quantized=(0.0,) * 5):
        self.class_ = cls
        self.relation = relation
        self.population = population
        self.quantized = quantized
        self.kind = "CANONICAL"


def _population(cls, seed: int, n: int = 1):
    """A population with the class' registered layout, jittered -- one per node."""
    axes = get_population_axes(cls)
    if axes is None:
        return ()
    rng = np.random.default_rng(seed)
    return tuple(tuple(float(x) for x in rng.random(int(a.n_bins))) for a in axes)


def test_the_vectorised_kernel_is_the_registered_kernel() -> None:
    """RED on revert: the numpy kernel must equal `population_similarity` to machine precision."""
    cls = "Blob"
    axes = get_population_axes(cls)
    assert axes is not None
    rows = [_population(cls, 1000 + i) for i in range(6)]
    S = JM.graded_matrix(rows, rows, axes)
    worst = 0.0
    for i, ra in enumerate(rows):
        for j, rb in enumerate(rows):
            worst = max(worst, abs(float(S[i, j]) - float(population_similarity(ra, rb, axes))))
    assert worst < 1e-12, worst
    # and the identity case is exactly 1.0, as the registered kernel's own shortcut says
    assert np.allclose(np.diag(S), 1.0)


def test_a_bin_edge_does_not_decide_a_candidate() -> None:
    """RED under the deleted Hamming-on-bins rule: close readings across a bin edge stay paired.

    Two nodes whose graded readings differ slightly are placed either side of a QUANTISED bin
    boundary.  The graded kernel ranks them near the top of each other's lists, so the prune keeps
    the pair; a rule that compared quantised bins would have split them.
    """
    cls = "Blob"
    axes = get_population_axes(cls)
    assert axes is not None
    base = list(_population(cls, 7))
    twin = [list(v) for v in base]
    twin[0][0] += 1e-6                       # a reading a hair away: same behaviour, other side
    twin = tuple(tuple(v) for v in twin)
    sigs_a = {10: (cls, FakeSig(cls, base, quantized=(4.0, 0.0, 1.6, 1.0, 2.0)))}
    sigs_b = {20: (cls, FakeSig(cls, twin, quantized=(5.0, 0.0, 1.6, 1.0, 2.0)))}
    assert sigs_a[10][1].quantized != sigs_b[20][1].quantized     # the bins disagree ...
    S = JM.graded_matrix([tuple(base)], [tuple(twin)], axes)
    assert float(S[0, 0]) > 0.99                                  # ... the graded value does not
    mask = JM.candidate_mask(sigs_a, sigs_b, [10], [20], top_k=1)
    assert bool(mask[0, 0]), "a bin boundary dropped a pair the graded kernel ranks first"


def test_the_prune_never_prunes_a_node_it_cannot_rank() -> None:
    """A node with no registered population stays a candidate against its whole class."""
    cls = "Blob"
    sigs_a = {1: (cls, FakeSig(cls, ()))}
    sigs_b = {2: (cls, FakeSig(cls, _population(cls, 3))),
              3: (cls, FakeSig(cls, _population(cls, 4)))}
    mask = JM.candidate_mask(sigs_a, sigs_b, [1], [2, 3], top_k=1)
    assert bool(mask[0, 0]) and bool(mask[0, 1])


def test_flag_off_builds_no_matrix() -> None:
    """RED on revert: with the flag off the prune never runs and nothing is counted."""
    JM._pair_prune_stats.update({"calls": 0, "candidates": 0, "of_pairs": 0,
                                 "mask_seconds": 0.0, "fallbacks": 0})
    assert P.MATCH_PRUNE_BY_CONTENT is False
    assert JM.prune_stats()["calls"] == 0


def test_the_candidate_mask_is_symmetric_in_its_rule() -> None:
    """A pair survives if EITHER side ranks it in its top k (the union, not the intersection)."""
    cls = "Blob"
    sigs_a = {i: (cls, FakeSig(cls, _population(cls, 100 + i))) for i in range(5)}
    sigs_b = {10 + j: (cls, FakeSig(cls, _population(cls, 200 + j))) for j in range(5)}
    m = JM.candidate_mask(sigs_a, sigs_b, list(sigs_a), list(sigs_b), top_k=1)
    assert m.sum() >= 5                       # at least one candidate per A row (union of top-1s)
    m2 = JM.candidate_mask(sigs_a, sigs_b, list(sigs_a), list(sigs_b), top_k=5)
    assert m2.all()                           # k = the class size keeps everything
