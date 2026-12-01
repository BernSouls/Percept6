"""M43 / 1c: the coarse place-then-dense gate, in graded similarity, with no coordinate threshold.

RED ON REVERT:

  * `test_a_dense_pair_needs_comparable_owners` -- a dense site may only be a candidate of a site
    whose OWNING PLACE is itself a place-level content candidate.  Reverting the gate to "rank every
    dense node against its whole class" makes the second assertion fail (the mask keeps a site whose
    owner is nowhere near the query's owner).
  * `test_a_dense_node_without_an_owner_is_never_pruned` -- an unrankable node is never pruned; this
    is the same rule the content prune has, applied to the join's refusals (`place = -1`).
  * `test_the_gate_is_a_ranking_not_a_distance` -- two sites 1e-6 apart in content stay together, and
    the gate never looks at x/y: it is read off the same `graded_matrix` the mission already scores
    with.  A coordinate threshold would fail the first part.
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

#: [M39B / item 4] `apply_recipe()` IS NOT CALLED AT IMPORT ANY MORE.  It sets the front-end
#: switches on the SHARED `parameters` module and registers the keypoint classes, and pytest
#: imports every test module before it runs any test -- so this one line leaked
#: `KP_GRADED_SIMILARITY=True` and `KP_GRADED_POPULATION=True` into every module collected after
#: it, and `tests/test_m16_graded_keypoints.py` failed in a full run and passed alone (its
#: "the defect" arm was reading the fix).  The recipe is applied in the fixture below, and every
#: parameter and the registry are restored when the test finishes.
from matching import joint_mcs as JM                                         # noqa: E402
from matching.placement_join import DENSE_ID_BASE as D                       # noqa: E402


@pytest.fixture(autouse=True)
def _restore_parameters():
    """Apply the recipe for THIS test only, and put the whole module back afterwards."""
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
    """The pair shape `_pop_rows` reads: `(class, signature)` where the signature carries the
    population, the class and the relation -- the same tuple the matcher stores."""

    def __init__(self, cls, population, relation=""):
        self.class_ = cls
        self.relation = relation
        self.population = population
        self.quantized = (0.0,) * 5
        self.kind = "CANONICAL"

    def __getitem__(self, i):
        return (self.class_, self)[i]


def _population(cls, seed: int):
    """A population with the class' registered layout, jittered -- one per node."""
    from core.registries import get_population_axes
    axes = get_population_axes(cls)
    if axes is None:
        return ()
    rng = np.random.default_rng(seed)
    return tuple(tuple(float(x) for x in rng.random(int(a.n_bins))) for a in axes)


def _world():
    """Three places a side, two dense sites per place; the sites of place 1 are near place 1."""
    places_a = [1, 2, 3]
    places_b = [11, 12, 13]
    sigs_a = {}
    sigs_b = {}
    for i, u in enumerate(places_a):
        sigs_a[u] = FakeSig("Blob", _population("Blob", 1 + i), "CONTEXT")
    for i, v in enumerate(places_b):
        sigs_b[v] = FakeSig("Blob", _population("Blob", 1 + i), "CONTEXT")
    owners_a, owners_b = {}, {}
    for i, (p, q) in enumerate(zip(places_a, places_b)):
        for j in range(2):
            ua = D + 10 * i + j
            vb = D + 10 * i + j
            sigs_a[ua] = FakeSig("DENSE_FIELD", _population("DENSE_FIELD", 40 * i + j))
            sigs_b[vb] = FakeSig("DENSE_FIELD", _population("DENSE_FIELD", 40 * i + j))
            owners_a[ua] = p
            owners_b[vb] = q
    nodes_a = places_a + [D + 10 * i + j for i in range(3) for j in range(2)]
    nodes_b = places_b + [D + 10 * i + j for i in range(3) for j in range(2)]
    return nodes_a, nodes_b, sigs_a, sigs_b, owners_a, owners_b


def _dense_block(mask, nodes_a, nodes_b):
    ra = [i for i, u in enumerate(nodes_a) if u >= D]
    cb = [j for j, v in enumerate(nodes_b) if v >= D]
    return mask[np.ix_(ra, cb)], ra, cb


def test_a_dense_pair_needs_comparable_owners():
    na, nb, sa, sb, oa, ob = _world()
    ungated = JM.candidate_mask(sa, sb, na, nb, 2, owners_a=oa, owners_b=ob, dense_top_m=0)
    gated = JM.candidate_mask(sa, sb, na, nb, 2, owners_a=oa, owners_b=ob, dense_top_m=1)
    block_u, ra, cb = _dense_block(ungated, na, nb)
    block_g, _ra, _cb = _dense_block(gated, na, nb)
    assert block_u.sum() > block_g.sum(), "the gate must remove something"
    # site (place i, j) may only meet a site owned by the place that is the top-1 of place i
    for a, i in enumerate(ra):
        u = na[i]
        owner_place = oa[u]
        top1 = max(range(3), key=lambda k: (k == int(owner_place) - 1, -k))
        for b, j in enumerate(cb):
            v = nb[j]
            want = ob[v] == 11 + top1
            assert bool(block_g[a, b]) == (want and bool(block_u[a, b])), (u, v)


def test_a_dense_node_without_an_owner_is_never_pruned():
    na, nb, sa, sb, oa, ob = _world()
    lost = na[-1]
    oa2 = dict(oa)
    del oa2[lost]                      # the join refused this site: no owning place
    gated = JM.candidate_mask(sa, sb, na, nb, 2, owners_a=oa2, owners_b=ob, dense_top_m=1)
    row = gated[na.index(lost)]
    assert row.sum() == 2, "an unowned site keeps its own content top-k"


def test_the_gate_is_a_ranking_not_a_distance():
    na, nb, sa, sb, oa, ob = _world()
    # two sites whose content differs by 1e-6: both must be candidates of each other
    p = _population("DENSE_FIELD", 7)
    q = tuple(tuple(x + 1e-6 for x in slot) for slot in p)
    sa2 = dict(sa)
    sa2[D + 0] = FakeSig("DENSE_FIELD", p)
    sa2[D + 1] = FakeSig("DENSE_FIELD", q)
    sb2 = dict(sb)
    sb2[D + 0] = FakeSig("DENSE_FIELD", q)
    sb2[D + 1] = FakeSig("DENSE_FIELD", p)
    mask = JM.candidate_mask(sa2, sb2, na, nb, 8, owners_a=oa, owners_b=ob, dense_top_m=24)
    assert mask[na.index(D + 0), nb.index(D + 1)]
    assert mask[na.index(D + 1), nb.index(D + 0)]
