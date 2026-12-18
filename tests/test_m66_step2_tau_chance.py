"""[M70 / Phase 0] Stage-6 Step 2 core math: tau-mapped chance correction.

`_node_grid`'s feature-evidence transform pushes every cell through
`similarity(cell_deviance(raw), tau_ij)`, but the chance baseline was still the
RAW-scale per-class null -- so an at-chance cell did not correct to 0.0 once a
tau != 1 was learned.  These tests pin the fix:

  * `corrected_grid` / `unclipped_corrected_grid` accept `tau_grid` (and a
    per-cell `chance_grid`) and push chance through the EXACT same scalar map,
    so an at-chance cell earns EXACTLY 0.0 for every tau in [0.5, 3.0],
    symmetrically A->B == B->A;
  * with both kwargs None (the Stage-5 path) the output is byte-identical to
    the shipped formula -- the `alloff` golden 0/96 and the 8-row DEV
    reproduction in this suite re-verify the same property end to end.
"""
from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import parameters as P                                                       # noqa: E402
from matching import objective as OBJ                                        # noqa: E402
from matching.feature_evidence import cell_deviance, similarity              # noqa: E402

TAUS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)
CHANCES = (0.0, 0.21, 0.37, 0.9)


def _transform(raw: float, tau: float) -> float:
    """What `_node_grid` does to a raw cell -- the same two scalar functions."""
    return similarity(cell_deviance(raw), tau)


def test_tau_grid_none_matches_the_shipped_formula_byte_for_byte():
    rng = np.random.default_rng(0)
    grid = rng.random((7, 5))
    ka = ["Texture", "Blob", "Texture", "Texture", "Blob", "Texture", "Blob"]
    kb = ["Texture", "Texture", "Blob", "Texture", "Blob"]
    nulls = {"Texture": 0.37, "Blob": 0.21}

    want = np.zeros(grid.shape)
    for k, rows, cols in (("Texture", [0, 2, 3, 5], [0, 1, 3]),
                          ("Blob", [1, 4, 6], [2, 4])):
        ch = nulls[k]
        blk = grid[np.ix_(rows, cols)]
        vals = np.clip((blk - ch) / (1.0 - ch), 0.0, 1.0)
        vals[vals <= 1e-12] = 0.0
        want[np.ix_(rows, cols)] = vals
    got = OBJ.corrected_grid(grid, ka, kb, nulls)
    assert np.array_equal(got, want), "corrected_grid drifted from the shipped formula"

    want_u = np.full(grid.shape, np.nan)
    for k, rows, cols in (("Texture", [0, 2, 3, 5], [0, 1, 3]),
                          ("Blob", [1, 4, 6], [2, 4])):
        ch = nulls[k]
        want_u[np.ix_(rows, cols)] = (grid[np.ix_(rows, cols)] - ch) / (1.0 - ch)
    got_u = OBJ.unclipped_corrected_grid(grid, ka, kb, nulls)
    np.testing.assert_array_equal(got_u, want_u)


@pytest.mark.parametrize("tau", TAUS)
@pytest.mark.parametrize("ch", CHANCES)
def test_at_chance_earns_exact_zero_for_every_tau(tau, ch):
    """A cell whose raw similarity equals its class null corrects to EXACTLY 0.0."""
    #: `_node_grid` transforms only positive cells; a zero chance stays zero.
    cell = 0.0 if ch <= 0.0 else _transform(ch, tau)
    grid = np.array([[cell]])
    tau_grid = np.array([[tau]])
    cc = OBJ.corrected_grid(grid, ["Texture"], ["Texture"], {"Texture": ch},
                            tau_grid=tau_grid)
    assert cc[0, 0] == 0.0, (tau, ch, cc[0, 0])
    ug = OBJ.unclipped_corrected_grid(grid, ["Texture"], ["Texture"], {"Texture": ch},
                                      tau_grid=tau_grid)
    assert ug[0, 0] == 0.0, (tau, ch, ug[0, 0])


@pytest.mark.parametrize("fn", (OBJ.corrected_grid, OBJ.unclipped_corrected_grid))
def test_at_chance_is_symmetric_a_to_b_equals_b_to_a(fn):
    """The tau map is commutative, so chance correction must transpose exactly."""
    rng = np.random.default_rng(1)
    raw = rng.random((3, 4))
    tau = rng.choice([0.5, 1.0, 1.5, 3.0], size=(3, 4))
    ka = ["Texture", "Blob", "Texture"]
    kb = ["Texture", "Texture", "Blob", "Texture"]
    nulls = {"Texture": 0.37, "Blob": 0.21}

    def _fwd(g, t, kinds_a, kinds_b):
        out = np.zeros_like(g)
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                if kinds_a[i] == kinds_b[j] and g[i, j] > 0.0:
                    out[i, j] = _transform(float(g[i, j]), float(t[i, j]))
        return out

    fwd = _fwd(raw, tau, ka, kb)
    rev = _fwd(raw.T, tau.T, kb, ka)
    cc_ab = fn(fwd, ka, kb, nulls, tau_grid=tau)
    cc_ba = fn(rev, kb, ka, nulls, tau_grid=tau.T)
    np.testing.assert_array_equal(cc_ab, cc_ba.T)


def test_chance_grid_overrides_the_class_scalar_and_is_tau_mapped():
    """A per-cell raw chance wins over the class null and is tau-mapped with it."""
    ch = 0.37
    tau = 2.0
    cell_at = _transform(ch, tau)
    cell_above = _transform(0.6, tau)
    grid = np.array([[cell_at, cell_above]])
    chance = np.array([[ch, ch]])          # both cells at/below the same raw chance
    cc = OBJ.corrected_grid(grid, ["Texture"], ["Texture", "Texture"],
                            {"Texture": 0.99},            # class scalar must be ignored
                            tau_grid=np.full((1, 2), tau), chance_grid=chance)
    assert cc[0, 0] == 0.0                # at-chance, exact
    assert cc[0, 1] > 0.0                 # above chance still earns credit
    ug = OBJ.unclipped_corrected_grid(grid, ["Texture"], ["Texture", "Texture"],
                                      {"Texture": 0.99},
                                      tau_grid=np.full((1, 2), tau), chance_grid=chance)
    assert ug[0, 0] == 0.0
    assert ug[0, 1] > 0.0


def test_unclipped_below_null_stays_negative_with_tau():
    """The 5d contract survives the tau map: below-chance is negative, not clipped."""
    ch, tau = 0.37, 0.5
    cell = _transform(0.1, tau)            # raw 0.1 < chance 0.37
    ug = OBJ.unclipped_corrected_grid(np.array([[cell]]), ["Texture"], ["Texture"],
                                      {"Texture": ch}, tau_grid=np.array([[tau]]))
    assert ug[0, 0] < 0.0


def _node_grid_case(fe: bool, tmp_path):
    from core.types import TypedSignature
    from matching.feature_evidence import pattern_key
    import matching.channel_graphs as CG

    a_sig = TypedSignature("CANONICAL", class_="DENSE_FIELD_CHROMA", quantized=(1.0, 1.0))
    b_sig = TypedSignature("CANONICAL", class_="DENSE_FIELD_CHROMA", quantized=(1.0, 2.0))
    profile = {"schema": "m66-feature-evidence-v1", "learned_on": "fit32",
               "fit_object_ids": ["apple/3"],
               "fit_manifest": {"query_objects": ["apple/3"], "cand_objects": ["apple/3"],
                                "res16_used_for_fit": False, "conf16_used_for_fit": False,
                                "dev_impostor_overlap": [], "loo": False},
               "similarity": {"broad": {"COLOUR": {"DENSE_FIELD_CHROMA": {"tau": 1.5}}},
                              #: strict min of the two pattern taus -> 1.5 wins over 2.0
                              "patterns": {"COLOUR": {pattern_key(a_sig): {"tau": 1.5},
                                                      pattern_key(b_sig): {"tau": 2.0}}}},
               "weights": {}}
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    a = SimpleNamespace(nodes=[0], edges=[])
    b = SimpleNamespace(nodes=[1], edges=[])
    sa = {0: ("DENSE_FIELD_CHROMA", a_sig)}
    sb = {1: ("DENSE_FIELD_CHROMA", b_sig)}
    old = (P.MATCH_S6_FEATURE_EVIDENCE, P.MATCH_S6_FEATURE_PROFILE)
    try:
        P.MATCH_S6_FEATURE_EVIDENCE = fe
        P.MATCH_S6_FEATURE_PROFILE = str(path) if fe else ""
        return CG._node_grid(a, b, [0], [1], sa, sb, "COLOUR", return_tau=True)
    finally:
        P.MATCH_S6_FEATURE_EVIDENCE, P.MATCH_S6_FEATURE_PROFILE = old


def test_node_grid_return_tau_is_none_when_feature_evidence_is_off(tmp_path):
    grid, tau = _node_grid_case(fe=False, tmp_path=tmp_path)
    assert tau is None
    assert 0.0 < float(grid[0, 0]) < 1.0


def test_node_grid_returns_the_per_cell_tau_matrix_when_fe_is_on(tmp_path):
    grid, tau = _node_grid_case(fe=True, tmp_path=tmp_path)
    assert tau is not None and tau.shape == grid.shape
    #: the pair's pattern taus are 1.5 (a) and 2.0 (b) -> strict min wins: 1.5
    assert float(tau[0, 0]) == pytest.approx(1.5)
    #: and the cell itself was tau-transformed by that same tau
    raw = float(grid[0, 0]) ** (float(tau[0, 0]) ** 2)   # invert cell^(1/tau^2)
    assert float(grid[0, 0]) == pytest.approx(_transform(raw, float(tau[0, 0])),
                                              rel=1e-12)
