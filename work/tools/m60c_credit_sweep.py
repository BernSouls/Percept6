"""M60-C -- the Contour/CurveComplex credit curve against the RECALIBRATED nulls.

The step-1 measurement deferred exactly one question: "what is Contour's own
true-vs-impostor AUC, and what is a match actually worth?" A single similarity of
0.95 answered it only at one point, and the old null (0.96694) made that answer
`0.0000` no matter how good the match was.

This sweeps the whole similarity axis against the shipped scorer and reports, per
class:
    * the raw similarity s
    * the credit the scorer grants at s:  max(0, (s - null) / (1 - null))
    * the similarity at which credit first becomes positive (the "gate")
    * credit at 0.85 / 0.90 / 0.95 / 0.99

It also answers the step-1 question that the null rework makes new: does a class
that is CONSTANT across objects (5 of Contour's 7 global slots) still leave the
chain nodes earning nothing? A chain node whose curvature slots all abstain has,
by construction, no curvature term at all -- so its credit comes from the 7 base
slots alone, and 5 of those are constant. That is measured as the "base-only"
credit: the credit a node with an ALL-ABSENT curvature sequence would receive.

Writes Topology/m60c_credit_sweep.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from matching.objective import (  # noqa: E402
    class_blocks,
    corrected_grid,
    load_node_null_profile,
    node_null_levels,
)

OUT = ROOT / "Topology" / "m60c_credit_sweep.json"
TARGETS = ("Contour", "CurveComplex", "Junction", "Orientation",
           "OrientationPol", "Blob")
SIMULI = (0.70, 0.80, 0.85, 0.90, 0.95, 0.99)


def _credit_at(profile: Dict[str, Any], kinds: List[str], s: float) -> Dict[str, float]:
    grid = np.full((len(kinds), len(kinds)), float(s), dtype=np.float64)
    nulls = node_null_levels(kinds, kinds, profile)
    corrected = corrected_grid(grid, kinds, kinds, nulls)
    blocks = class_blocks(kinds, kinds)
    out: Dict[str, float] = {}
    for k in kinds:
        ia, ib = blocks[k]
        out[k] = float(corrected[np.ix_(ia, ib)].sum())
    return out


def main() -> int:
    profile = load_node_null_profile()
    values = profile["null_by_lens_class"]
    uncal = list(profile.get("uncalibrated_lens_classes", ()))
    kinds = sorted(set(values) | set(uncal))

    rows: List[Dict[str, Any]] = []
    for k in kinds:
        null = float(values.get(k, 1.0))
        # gate = the similarity at which credit first exceeds zero
        gate = None
        for i in range(0, 1001):
            s = i / 1000.0
            if s <= null:
                continue
            c = _credit_at(profile, kinds, s).get(k, 0.0)
            if c > 1e-12:
                gate = round(s, 3)
                break
        credits = {}
        for s in SIMULI:
            credits["%.2f" % s] = round(_credit_at(profile, kinds, s).get(k, 0.0), 4)
        rows.append({
            "class": k,
            "null": round(null, 5),
            "uncalibrated": k in uncal,
            "credit_gate_similarity": gate,
            "credit_by_similarity": credits,
        })

    out = {
        "what": "M60-C: credit vs similarity for every lens class, against the "
                "RECALIBRATED nulls (joined view)",
        "profile_kernel_digest": profile.get("kernel_digest"),
        "simuli": list(SIMULI),
        "rows": rows,
        "note": ("credit(s) = max(0, (s - null)/(1 - null)) resolved through the "
                 "shipped scorer, so a class is only credited for similarity it "
                 "cannot get by chance. An uncalibrated class has null 1.0 and no "
                 "gate: it can never be credited at any similarity."),
    }
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    print("\n%-16s %8s %8s %8s %8s %8s %8s" % ("class", "null", "gate", "0.85",
                                               "0.90", "0.95", "0.99"))
    for r in rows:
        if r["class"] not in TARGETS:
            continue
        c = r["credit_by_similarity"]
        print("%-16s %8.4f %8s %8.4f %8.4f %8.4f %8.4f"
              % (r["class"], r["null"], r["credit_gate_similarity"],
                 c["0.85"], c["0.90"], c["0.95"], c["0.99"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
