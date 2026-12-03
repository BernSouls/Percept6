"""Fast, data-free checks for M56's calibrated node null and objective arithmetic."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np


def test_node_null_is_external_and_computed_per_shared_lens_class() -> None:
    from matching.objective import corrected_grid, node_null_levels

    profile = {
        "schema": "m56-unrelated-aligner-best-v1",
        "null_by_lens_class": {"Blob": 0.6, "Color": 0.25},
        "samples_by_lens_class": {"Blob": 12, "Color": 8},
    }
    kinds = ["Blob", "Blob", "Color", "Color"]
    nulls = node_null_levels(kinds, kinds, profile=profile)
    assert nulls == {"Blob": 0.6, "Color": 0.25}
    raw = np.asarray([[0.6, 0.9, 0.9, 0.9],
                      [0.8, 0.6, 0.9, 0.9],
                      [0.9, 0.9, 0.25, 0.75],
                      [0.9, 0.9, 0.5, 0.25]], dtype=np.float64)
    cc = corrected_grid(raw, kinds, kinds, nulls)
    assert np.allclose(cc[:2, :2], [[0.0, 0.75], [0.5, 0.0]])
    assert np.allclose(cc[2:, 2:], [[0.0, 2.0 / 3.0], [1.0 / 3.0, 0.0]])
    assert np.all(cc[:2, 2:] == 0.0) and np.all(cc[2:, :2] == 0.0)


def test_explicitly_uncalibrated_class_gets_zero_credit_but_unknown_class_fails(tmp_path) -> None:
    import json
    from matching.objective import (
        corrected_grid, load_node_null_profile, node_null_levels,
    )

    profile = {
        "schema": "m56-unrelated-aligner-best-v1",
        "null_by_lens_class": {"Blob": 0.6},
        "uncalibrated_lens_classes": ["Onset"],
        "samples_by_lens_class": {"Blob": 12, "Onset": 0},
    }
    path = tmp_path / "node_null.json"
    path.write_text(json.dumps(profile), encoding="utf-8")
    loaded = load_node_null_profile(path)
    kinds = ["Blob", "Onset"]
    nulls = node_null_levels(kinds, kinds, profile=loaded)
    assert nulls == {"Blob": 0.6, "Onset": 1.0}

    # Even a raw perfect score cannot earn credit for a class with no empirical null sample.
    raw = np.asarray([[0.6, 1.0], [1.0, 1.0]], dtype=np.float64)
    cc = corrected_grid(raw, kinds, kinds, nulls)
    assert np.array_equal(cc, np.zeros((2, 2), dtype=np.float64))

    try:
        node_null_levels(["Unknown"], ["Unknown"], profile=loaded)
    except KeyError as exc:
        assert "Unknown" in str(exc)
    else:  # pragma: no cover - unaccounted classes must fail loudly
        raise AssertionError("an unaccounted class must not silently receive a null")


def test_node_null_refuses_to_fall_back_to_candidate_pair_mean() -> None:
    from matching.objective import corrected_grid

    grid = np.asarray([[0.2, 0.9], [0.9, 0.2]], dtype=np.float64)
    try:
        corrected_grid(grid, ["Texture", "Texture"], ["Texture", "Texture"], {})
    except KeyError as exc:
        assert "Texture" in str(exc)
    else:  # pragma: no cover - the explicit profile is a required scorer input
        raise AssertionError("an uncalibrated class must not silently use pairwise random mean")


def test_directional_aligner_searches_corrected_grid_and_keeps_null_pairs_unmatched(monkeypatch) -> None:
    import parameters as P
    from matching import joint_mcs as JM
    from matching import objective as OBJ
    from matching.alignment import global_consistency_alignment as real_alignment

    names = ("MATCH_OBJECTIVE", "MATCH_PRUNE_BY_CONTENT", "MATCH_ALIGN_MEMO",
             "MATCH_ALIGN_SHARE_SIM", "MATCH_ALIGN_SPARSE", "MATCH_UNMATCHED_COST",
             "PLACEMENT_SCORE_EVIDENCE", "PLACEMENT_MATCHER_STRICT")
    old = {name: getattr(P, name, None) for name in names}
    P.MATCH_OBJECTIVE = "chance_corrected"
    P.MATCH_PRUNE_BY_CONTENT = False
    P.MATCH_ALIGN_MEMO = False
    P.MATCH_ALIGN_SHARE_SIM = True
    P.MATCH_ALIGN_SPARSE = False
    P.MATCH_UNMATCHED_COST = 0.0
    P.PLACEMENT_SCORE_EVIDENCE = False
    P.PLACEMENT_MATCHER_STRICT = False

    raw = np.asarray([[0.6, 0.9], [0.8, 0.6]], dtype=np.float64)
    monkeypatch.setattr(JM, "_pair_sim_grid", lambda *_args: (raw.copy(), False))
    profile = {"schema": OBJ.NODE_NULL_SCHEMA,
               "null_by_lens_class": {"Blob": 0.6},
               "samples_by_lens_class": {"Blob": 16}}
    monkeypatch.setattr(OBJ, "load_node_null_profile", lambda: profile)
    monkeypatch.setattr(OBJ, "pair_chance_levels", lambda *_a, **_k: ({"Blob": 0.6}, {}))
    monkeypatch.setattr("memory.cores._sig_similarity", lambda _a, _b: 0.6)
    seen = {}

    def alignment_spy(**kwargs):
        seen["sim"] = np.asarray(kwargs["sim"], dtype=np.float64).copy()
        return real_alignment(**kwargs)

    monkeypatch.setattr(JM, "global_consistency_alignment", alignment_spy)
    monkeypatch.setattr(JM, "_alignment_memo", lambda _a, _b, _k, build: build())
    a = SimpleNamespace(nodes=frozenset((1, 2)), edges=(), edge_params={})
    b = SimpleNamespace(nodes=frozenset((10, 20)), edges=(), edge_params={})
    sig_a = {1: ("Blob", object()), 2: ("Blob", object())}
    sig_b = {10: ("Blob", object()), 20: ("Blob", object())}
    try:
        result = JM._directional_joint_mcs(a, b, sig_a, sig_b,
                                           placement_images=None, dense_wiring=None)
    finally:
        for name, value in old.items():
            if value is None:
                try:
                    delattr(P, name)
                except AttributeError:
                    pass
            else:
                setattr(P, name, value)

    expected = np.asarray([[0.0, 0.75], [0.5, 0.0]], dtype=np.float64)
    assert np.allclose(seen["sim"], expected, rtol=0.0, atol=1e-15)
    assert np.array_equal(seen["sim"] == 0.0, expected == 0.0)
    assert result.mapping == {1: 20, 2: 10}
    assert all(expected[i, j] > 0.0 for i, j in ((0, 1), (1, 0)))
    assert result.scorer_record["node"]["n_dropped_at_chance"] == 0


def test_zero_term_lowers_arithmetic_mean_without_collapsing_it() -> None:
    from matching.objective import measured_mean

    got = measured_mean([0.8, 0.0, 0.7, None])
    assert np.isclose(got, 0.5, rtol=0.0, atol=1e-15)
    assert got > 0.0
    assert measured_mean([0.8, None, 0.7]) == 0.75


def test_single_edge_term_charges_the_larger_side_mass_and_saturates() -> None:
    from matching.objective import edge_coverage

    assert edge_coverage(credit=20.0, mass_a=100, mass_b=40) == 0.2
    assert edge_coverage(credit=20.0, mass_a=100, mass_b=100_000) == 0.0002
    assert edge_coverage(credit=20.0, mass_a=100, mass_b=100) == 0.2
    assert edge_coverage(credit=0.0, mass_a=100, mass_b=40) == 0.0
    assert edge_coverage(credit=2.0, mass_a=0, mass_b=0) is None


def test_edge_chance_null_is_seeded_deterministic_order_and_side_symmetric(monkeypatch) -> None:
    from matching import joint_mcs
    from matching.objective import edge_chance_levels

    et = "EDGE_TEST"
    ea = tuple((i, i + 1, et) for i in range(37))
    eb = tuple((100 + i, 101 + i, et) for i in range(41))
    a = SimpleNamespace(edges=ea, edge_params={})
    b = SimpleNamespace(edges=eb, edge_params={})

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
