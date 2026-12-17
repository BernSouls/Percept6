"""[M66 audit fix 1] pin the aligned-only tau sampler of work/tools/m66_s6_fit.py.

The original implementation dumped the full Cartesian same-class product -- including
`grid == 0.0` cells whose deviance is the 26.28 clamp -- into `select_tau`'s lists,
drowning true viewpoint variation.  These tests pin the replacement:
kept same-class `grid > 0` cells only, plus a per-row best same-class `grid > 0` cell
for rows the matcher left unmatched, and NEVER a `grid == 0` cell.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "m66_s6_fit_under_test", str(ROOT / "work" / "tools" / "m66_s6_fit.py"))
fit_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fit_mod)


def _synth():
    """3x3 grid: kept same-class hit, kept wrong-class miss, all-zero last row."""
    ka = ["A", "A", "B"]
    kb = ["A", "B", "A"]
    na, nb = [10, 11, 12], [20, 21, 22]
    ia = {n: i for i, n in enumerate(na)}
    ib = {n: j for j, n in enumerate(nb)}
    grid = np.array([[0.8, 0.0, 0.0],
                     [0.0, 0.7, 0.5],
                     [0.0, 0.0, 0.9]], dtype=float)
    jj_by_cls: dict = {}
    for j, k in enumerate(kb):
        jj_by_cls.setdefault(k, []).append(j)
    kept = {10: 20, 11: 21, 12: 22}          # (11->21) is class A vs B: wrong class
    return grid, ka, kb, kept, ia, ib, jj_by_cls


def test_sampler_keeps_only_aligned_positive_cells():
    grid, ka, kb, kept, ia, ib, jj = _synth()
    out = fit_mod._aligned_tau_cells(grid, ka, kb, kept, ia, ib, jj)
    cells = [(k, c) for k, v in out.items() for c in v]
    # kept same-class cell (i=0, j=0); row-best fills unmatched row 1 (j=2)
    assert ("A", (0, 0)) in cells
    assert ("A", (1, 2)) in cells
    # every returned cell is same-class and strictly positive
    for cls, (i, j) in cells:
        assert ka[i] == kb[j] == cls
        assert grid[i, j] > 0.0


def test_sampler_never_returns_zero_grid_cells():
    grid, ka, kb, kept, ia, ib, jj = _synth()
    out = fit_mod._aligned_tau_cells(grid, ka, kb, kept, ia, ib, jj)
    for cells in out.values():
        for i, j in cells:
            assert float(grid[i, j]) > 0.0, "grid==0 cell leaked into tau samples"


def test_sampler_row_best_fills_unmatched_rows_only():
    grid, ka, kb, kept, ia, ib, jj = _synth()
    out = fit_mod._aligned_tau_cells(grid, ka, kb, kept, ia, ib, jj)
    # row 0 is kept-matched -> exactly its kept cell, no extra row-best duplicate
    assert [(i, j) for i, j in out["A"] if i == 0] == [(0, 0)]
    # row 2 (class B) has no kept same-class cell and its row-best grid is 0 -> absent
    assert all(i != 2 for cells in out.values() for i, _ in cells)
    assert "B" not in out


def test_sampler_is_deterministic():
    a = fit_mod._aligned_tau_cells(*_synth())
    b = fit_mod._aligned_tau_cells(*_synth())
    assert a == b
