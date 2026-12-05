"""M60 PART 2c -- do Onset and Orientation actually earn credit, or only occupy a row?

PART 2a flagged both as `scored-but-uncalibrated`. That is a misleading label: an
uncalibrated class receives the sentinel null 1.0 (`matching/objective.py`,
`node_null_levels`), and `corrected_grid` SKIPS any class whose null is >= 1-eps.
So its block is never corrected and stays at its initialised zero -- it occupies
rows in the grid and contributes nothing to the score.

This measures that directly, with no ambiguity, for every class:
    credit_before  = sum of the raw grid over the class's blocks
    credit_after   = sum of the corrected grid over the class's blocks
A calibrated class with real similarity keeps a positive share. An uncalibrated
class must show credit_after == 0 no matter how large credit_before is.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from matching.objective import (  # noqa: E402
    class_blocks,
    corrected_grid,
    load_node_null_profile,
    node_null_levels,
)


def main() -> int:
    profile = load_node_null_profile()
    values = profile["null_by_lens_class"]
    uncal = list(profile.get("uncalibrated_lens_classes", ()))

    # A synthetic pair: one node of every class on each side, similarity 0.95 --
    # a near-perfect match. If a class earns nothing at 0.95 it earns nothing ever.
    kinds = sorted(set(values) | set(uncal))
    kinds_a = list(kinds)
    kinds_b = list(kinds)
    grid = np.full((len(kinds_a), len(kinds_b)), 0.95, dtype=np.float64)
    nulls = node_null_levels(kinds_a, kinds_b, profile)
    corrected = corrected_grid(grid, kinds_a, kinds_b, nulls)

    blocks = class_blocks(kinds_a, kinds_b)
    rows = []
    for k in kinds:
        ia, ib = blocks[k]
        before = float(grid[np.ix_(ia, ib)].sum())
        after = float(corrected[np.ix_(ia, ib)].sum())
        rows.append({
            "class": str(k),
            "null": float(nulls[k]),
            "uncalibrated": str(k) in uncal,
            "credit_before": round(before, 6),
            "credit_after": round(after, 6),
            "earns_credit": after > 0.0,
        })

    uncal_rows = [r for r in rows if r["uncalibrated"]]
    cal_rows = [r for r in rows if not r["uncalibrated"]]
    out = {
        "what": "M60 PART 2c: which classes earn credit at similarity 0.95",
        "uncalibrated_classes": uncal,
        "uncalibrated_earn_zero": all(not r["earns_credit"] for r in uncal_rows),
        "calibrated_all_earn_positive": all(r["earns_credit"] for r in cal_rows),
        "n_classes": len(rows),
        "rows": rows,
        "conclusion": (
            "An uncalibrated class is not 'scored but uncalibrated': it earns exactly zero "
            "credit at any similarity, because corrected_grid skips null >= 1-eps and its "
            "block stays at the initialised zero. The two PART 2a classes are therefore "
            "EMITTED-BUT-UNSCORED, not scored."),
    }
    (ROOT / "Topology" / "m60_part2c_credit.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    print("\nper class:")
    for r in rows:
        print("  %-22s null=%.4f uncal=%d before=%.2f after=%.2f earns=%s"
              % (r["class"], r["null"], r["uncalibrated"], r["credit_before"],
                 r["credit_after"], r["earns_credit"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
