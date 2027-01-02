"""Stage E adjudication pins.

E1 (vocab rank_cost): MDL/NLL intended -- ranking must NOT
collapse to pure proximity (d_mahal).  Wide atom wins proximity
for an offset point; tight atom must still win rank_cost (NLL).

E2 (metric kernel_distance/logdet contract, defer-document):
- kernel_distance bounded in [0, 1) incl. huge dz2.
- _sigma/g stays in [0.5, 2.0] when component spreads respect
  the fit clips (weights sum to 1) => logdet in [-log2, log2].
Behaviour of both modules is unchanged by Stage E (comments +
these pins only).
"""
from types import SimpleNamespace

import numpy as np

import learned_atoms.fit_artifacts as FA
import learned_atoms.metric as ME
import learned_atoms.v3_basis as V3
import learned_atoms.vocab as VO


def _atom(atom_id, member, view=1.0):
    d = V3.FORM_DIMS["SURFACE"]
    return VO.Atom(atom_id=atom_id, form="SURFACE", level="coarse",
                   parent_id=atom_id, center=(0.0,) * d,
                   member_spread=(member,) * d,
                   view_spread=(view,) * d)


def test_e1_rank_cost_orders_by_gaussian_nll_not_proximity():
    tight = _atom(0, 0.5)
    wide = _atom(1, 2.0)
    d = V3.FORM_DIMS["SURFACE"]
    x = np.full(d, 0.8)
    # proximity alone picks WIDE: dz^2 tight 2.56 vs wide 0.16
    asg = VO._assign_vec(x, tuple(range(d)), (tight, wide),
                         np.ones(d), "SURFACE", "coarse",
                         tau=1.0, gate=10.0, rank_cap=100.0, topk=2)
    assert not asg.gated
    costs = dict(asg.rank_cost)
    d_mah = dict(asg.d_mahal)
    assert d_mah[1] < d_mah[0]          # wide closer by proximity
    assert costs[0] < costs[1]          # tight wins the NLL ranking
    assert asg.u[0][0] == 0             # top softmax weight: tight
    # independent NLL recomputation (0.5*sum dz^2 + sum log M)
    def nll(M):
        dz2 = ((x - 0.0) / M) ** 2
        return 0.5 * float(dz2.sum()) + d * float(np.log(M))
    assert (nll(0.5) < nll(2.0)) == (costs[0] < costs[1])


def test_e2_kernel_distance_bounded():
    assert FA.kernel_distance([0.0, 0.0], 1.0) == 0.0
    v = FA.kernel_distance([1e12] * 4, 1.0)
    # float64 saturation: 1-exp(-1e12) rounds to exactly 1.0
    assert 0.999 < v <= 1.0
    rng = np.random.default_rng(3)
    for _ in range(50):
        dz2 = rng.uniform(0, 50, size=17) ** 2
        r = FA.kernel_distance(dz2, 2.0)
        assert 0.0 <= r <= 1.0


class _FakeVocab:
    def __init__(self, view_by_id):
        self._v = view_by_id

    def get(self, form, level, aid):
        return SimpleNamespace(view_spread=self._v[aid])


def test_e2_sigma_band_and_logdet_band():
    d = 6
    g = np.linspace(0.5, 3.0, d)
    V = tuple(range(d))
    lo = tuple(0.5 * g)   # fit-clip extremes
    hi = tuple(2.0 * g)
    vocab = _FakeVocab({0: lo, 1: hi})
    cases = [
        # (a_f, a_c, q_fine, q_coarse)
        (1.0, 0.0, {0: 1.0}, {}),
        (1.0, 0.0, {1: 1.0}, {}),
        (0.0, 1.0, {}, {0: 1.0}),
        (0.5, 0.5, {0: 0.5, 1: 0.5}, {1: 1.0}),
        (0.9, 0.0, {}, {}),            # override with no overlap
    ]
    for a_f, a_c, qf, qc in cases:
        sigma = ME._sigma(V, g, a_f + a_c, a_f, a_c, vocab,
                          "SURFACE", qf, qc)
        ratio = sigma / g
        assert np.all(ratio >= 0.5 - 1e-12), (a_f, a_c, ratio)
        assert np.all(ratio <= 2.0 + 1e-12), (a_f, a_c, ratio)
        ld = float(np.mean(np.log(ratio)))
        assert -np.log(2.0) - 1e-9 <= ld <= np.log(2.0) + 1e-9
