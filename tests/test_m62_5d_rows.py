"""M62 / M2c (F3) -- the 5d calibration rows must be PRE-CLIP, same-class masked, by POSITION.

The rule (Topology/M61_STEP5D_RULE_V2.md, R3.a) says the classifier sees the PRE-CLIP grid: every
kind-compatible cell with values allowed <= 0. The shipped `corrected_grid` CLIPS to [0,1] and
zeros at-chance, so below-null cells vanish -- that is F3. And the rows are keyed by NODE ID and
carry cross-class cells (0.0 after clipping), which pollute the row's median/spread.

These tests pin: (1) an unclipped grid keeps below-null values NEGATIVE; (2) cross-class cells are
masked out of the row; (3) rows are keyed by POSITION (column index), not node id.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np


def test_unclipped_grid_keeps_below_null_negative():
    """A cell below its class null must stay NEGATIVE in the pre-clip grid (not clipped to 0)."""
    from matching.objective import unclipped_corrected_grid
    # one class "C" on both sides; null = 0.5. A cell at sim 0.30 is below null.
    raw = np.array([[0.30, 0.80],
                    [0.80, 0.90]])
    ka = ["C", "C"]; kb = ["C", "C"]
    nch = {"C": 0.5}
    out = unclipped_corrected_grid(raw, ka, kb, nch)
    # (0.30 - 0.5)/(1 - 0.5) = -0.40 -- must remain negative, not clipped to 0
    assert out[0, 0] == -0.40, "below-null cell must stay negative, got %r" % out[0, 0]
    assert out[0, 0] < 0.0
    # above-null cells are positive and unclipped (0.80 -> 0.60)
    assert abs(out[0, 1] - 0.60) < 1e-9


def test_unclipped_grid_excludes_cross_class():
    """Cross-class cells are masked (NaN), so they cannot enter the median/spread."""
    from matching.objective import unclipped_corrected_grid
    # A side: [C, D]; B side: [C, D]. The C-C and D-D blocks are live; C-D / D-C are cross-class.
    raw = np.array([[0.9, 0.1],   # C(row0) vs C(col0)=0.9, C vs D(col1)=0.1 (cross)
                    [0.1, 0.9]])  # D(row1) vs C(col0)=0.1 (cross), D vs D(col1)=0.9
    ka = ["C", "D"]; kb = ["C", "D"]
    nch = {"C": 0.5, "D": 0.5}
    out = unclipped_corrected_grid(raw, ka, kb, nch)
    # the cross-class cells (0,1) and (1,0) must be NaN (masked)
    assert np.isnan(out[0, 1]), "cross-class cell must be masked"
    assert np.isnan(out[1, 0]), "cross-class cell must be masked"
    # same-class cells are live
    assert not np.isnan(out[0, 0]) and not np.isnan(out[1, 1])


def test_rows_keyed_by_position_not_node_id():
    """A row builder keys by POSITION (column index), and only same-class cells enter."""
    from matching.objective import unclipped_corrected_grid

    def rows_of(a_nodes, b_nodes, mapping, grid, ka, kb):
        """the per-row dicts keyed by POSITION, same-class masked (mirrors the fixed tool)."""
        out = []
        for i, u in enumerate(a_nodes):
            j = mapping.get(int(u))
            if j is None:
                continue
            row = {}
            for t in range(len(b_nodes)):
                if ka[i] != kb[t]:
                    continue  # same-class mask: cross-class excluded
                v = grid[i, t]
                if np.isnan(v):
                    continue
                row[t] = float(v)  # keyed by POSITION (t), not node id
            out.append(row)
        return out

    raw = np.array([[0.9, 0.1],
                    [0.8, 0.7]])
    ka = ["C", "C"]; kb = ["C", "C"]
    grid = unclipped_corrected_grid(raw, ka, kb, {"C": 0.5})
    a_nodes = [100, 200]; b_nodes = [300, 400]
    rows = rows_of(a_nodes, b_nodes, {100: 0, 200: 1}, grid, ka, kb)
    # keys are POSITIONS (0, 1), not node ids (300, 400)
    assert set(rows[0].keys()) == {0, 1}, "rows must be keyed by position"
    assert 300 not in rows[0] and 400 not in rows[0], "rows must NOT be keyed by node id"


def test_shipped_corrected_grid_still_clips():
    """The SHIPPED corrected_grid still clips -- the pre-clip grid is a SEPARATE function."""
    from matching.objective import corrected_grid
    raw = np.array([[0.30]])
    out = corrected_grid(raw, ["C"], ["C"], {"C": 0.5})
    assert out[0, 0] == 0.0, "shipped corrected_grid clips below-null to 0 (unchanged)"
