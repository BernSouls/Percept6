"""Fast, data-free checks for M56's null construction."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np


def test_node_chance_is_computed_per_lens_class() -> None:
    from matching.objective import class_chance_levels

    grid = np.asarray([[0.0, 0.2, 0.9, 0.1],
                       [0.4, 0.6, 0.2, 0.8],
                       [0.9, 0.1, 0.3, 0.5],
                       [0.2, 0.8, 0.7, 0.7]], dtype=np.float64)
    classes = ["Blob", "Blob", "Color", "Color"]
    got = class_chance_levels(grid, classes, classes)
    assert set(got) == {"Blob", "Color"}
    assert np.isclose(got["Blob"], 0.3, rtol=0.0, atol=1e-15)
    assert np.isclose(got["Color"], 0.55, rtol=0.0, atol=1e-15)


def test_unmatched_candidate_edge_count_is_not_a_linear_final_score_term() -> None:
    from matching.objective import edge_coverages, geometric_mean

    def final_score(candidate_mass: int) -> float:
        edge_terms = edge_coverages(credit=20.0, mass_a=100, mass_b=candidate_mass)
        return geometric_mean((0.8, *edge_terms, 0.9))

    before_capacity = final_score(40)
    at_capacity = final_score(100)
    heavily_padded = final_score(100_000)
    assert before_capacity > at_capacity
    assert np.isclose(heavily_padded, at_capacity, rtol=0.0, atol=1e-15)


def test_edge_chance_null_is_seeded_deterministic_order_and_side_symmetric(monkeypatch) -> None:
    from matching import joint_mcs
    from matching.objective import edge_chance_levels

    et = "EDGE_TEST"
    ea = tuple((i, i + 1, et) for i in range(37))
    eb = tuple((100 + i, 101 + i, et) for i in range(41))
    a = SimpleNamespace(edges=ea, edge_params={})
    b = SimpleNamespace(edges=eb, edge_params={})

    # Deterministic, side-symmetric stand-in for typed relation similarity. It varies by sampled
    # edge indices, making the fixed seed observable rather than merely testing a constant mean.
    monkeypatch.setattr(
        joint_mcs, "edge_pair_credit",
        lambda _a, _b, x, y, u, v, _et: float(x + y + u + v) / 1000.0,
    )
    x = edge_chance_levels(a, b, sample=7, seed=20261202)
    repeat = edge_chance_levels(a, b, sample=7, seed=20261202)
    order_reversed = edge_chance_levels(
        SimpleNamespace(edges=tuple(reversed(ea)), edge_params={}),
        SimpleNamespace(edges=tuple(reversed(eb)), edge_params={}),
        sample=7, seed=20261202,
    )
    swapped = edge_chance_levels(b, a, sample=7, seed=20261202)
    other_seed = edge_chance_levels(a, b, sample=7, seed=20261203)
    assert x == repeat == order_reversed == swapped
    assert x != other_seed
