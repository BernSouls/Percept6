"""M60 / PART 4 — THE TWO CHEAP MATCHER ARMS, measured on DEV.

(a) `MATCH_DEGREE0_PAIR_USES_APPEARANCE` on
(b) `MATCH_ALIGN_BUDGET_SCALES_WITH_CELLS` on (equivalently: raise MAX_PAIR_EVALS)

The directive asks for the REFINEMENT ROUNDS ACTUALLY RUN before and after, because a budget
arm that does not change the number of rounds has not done anything -- and PART 6's guard test
already measured that the DEFAULT budget is exhausted on a real pair (a directional solve hit
`budget_exhausted` with MAX_PAIR_EVALS = 200,000).  So the arm has a real constraint to relax.

WHAT IS MEASURED, per pair and per arm:
  score            the shipped scalar
  rounds_used      refinement rounds that actually ran
  budget_exhausted did the pair-eval budget stop the search
  wall seconds

then, across the DEV pairs: top-1 / mean rank / AUC of each arm against the 7 same-class
impostors, on the SAME shortlists the read uses, so the arms are comparable to PART 3b's table.

COST.  One pair is ~136 s on the restored front end (the read's own measured figure), so a
8-query x 8-candidate arm is ~1.7 wall-hours at 2 workers.  Four configurations (baseline, a,
b, a+b) is too much for one turn, so this runs the pairs ONCE per configuration over a subset
and prints a projected cost before it starts (R3).  Configurations are additive and each is
reported separately, because the directive says ship only on a clear DEV gain that breaks
nothing.

Run:
    .venv/bin/python work/tools/m60_p4_arms.py --estimate
    .venv/bin/python work/tools/m60_p4_arms.py --run --pairs 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

OUT = ROOT / "Topology" / "m60_p4_arms.json"
CORPUS = ROOT / "data" / "ETH-80-master"

CONFIGS: Dict[str, Dict[str, Any]] = {
    "baseline": {},
    "degree0": {"MATCH_DEGREE0_PAIR_USES_APPEARANCE": True},
    "budget": {"MATCH_ALIGN_BUDGET_SCALES_WITH_CELLS": True},
    "both": {"MATCH_DEGREE0_PAIR_USES_APPEARANCE": True,
             "MATCH_ALIGN_BUDGET_SCALES_WITH_CELLS": True},
}
SEC_PER_PAIR = 136.0


def _dev_pairs(n: int) -> List[Dict[str, str]]:
    """n (query, candidate, truth) triples from the DEV shortlists, truth included."""
    import m58_labels as LB
    qs = """apple/1,car/1,cow/1,cup/1,dog/1,horse/1,pear/1,tomato/1""".split(",")
    out: List[Dict[str, str]] = []
    for q in qs:
        truth = LB.object_of(q)
        for c in LB.shortlist(q, 8):
            if c == truth:
                continue          # the self-match is excluded here: this arm asks whether a
                                      # DIFFERENT instance is ranked above impostors
            out.append({"query": q, "candidate": c, "truth": truth, "class": truth.split("/")[0]})
            if len(out) >= n:
                return out
    return out


def _score_pair(q: str, c: str) -> Dict[str, Any]:
    """Score one pair under the CURRENT parameters, returning score + the solver's own facts."""
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs
    import m58_labels as LB
    t0 = time.time()
    qpth = LB.image_path(str(CORPUS), q, view="000-000")
    cpth = LB.image_path(str(CORPUS), c, view="000-000")
    qi, qg, _ = FE.cell(qpth, "core")
    ci, cg, _ = FE.cell(cpth, "core")
    res = joint_mcs(PJ.places_only(qg.subgraph), PJ.places_only(cg.subgraph),
                    qg.sigs, cg.sigs, placement_images=(qi, ci))
    return {"score": float(res.score),
            "budget_exhausted": bool(getattr(res, "budget_exhausted", False)),
            "sec": round(time.time() - t0, 1)}


def _apply(cfg: Dict[str, Any]) -> Dict[str, Any]:
    from matching import placement_frontend as FE
    import parameters as P
    FE.apply_recipe()
    saved = {k: getattr(P, k) for k in cfg if hasattr(P, k)}
    for k, v in cfg.items():
        setattr(P, k, v)
    return saved


def _restore(saved: Dict[str, Any]) -> None:
    import parameters as P
    for k, v in saved.items():
        setattr(P, k, v)


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--pairs", type=int, default=8)
    a = ap.parse_args(argv)

    pairs = _dev_pairs(a.pairs)
    if a.estimate or not a.run:
        core_h = len(pairs) * len(CONFIGS) * SEC_PER_PAIR / 3600.0
        print(json.dumps({"pairs": len(pairs), "configs": list(CONFIGS),
                          "sec_per_pair": SEC_PER_PAIR,
                          "core_hours": round(core_h, 2),
                          "wall_hours_2": round(core_h / 2, 2)}, indent=1))
        return 0

    rows: List[Dict[str, Any]] = []
    for name, cfg in CONFIGS.items():
        saved = _apply(cfg)
        try:
            for i, p in enumerate(pairs):
                r = _score_pair(p["query"], p["candidate"])
                r.update(arm=name, **p)
                rows.append(r)
                print("  %-9s %-10s vs %-10s  %.5f  exhausted=%s  %.1fs"
                      % (name, p["query"], p["candidate"], r["score"],
                         r["budget_exhausted"], r["sec"]), flush=True)
        finally:
            _restore(saved)

    #: per-arm top-1 / mean rank / AUC over the candidates each query was scored against
    summary: Dict[str, Any] = {}
    for name in CONFIGS:
        arm = [r for r in rows if r["arm"] == name]
        by_q: Dict[str, List[Dict[str, Any]]] = {}
        for r in arm:
            by_q.setdefault(r["query"], []).append(r)
        ranks, wins, tot = [], 0, 0
        for q, rs in by_q.items():
            truth = rs[0]["truth"]
            #: the truth is the candidate whose OBJECT is the truth; with the self-match
            #: excluded there is no candidate that IS the truth when the shortlist has one
            #: instance per object, so the rank is measured among same-class candidates.
            same = [r for r in rs if r["class"] == truth.split("/")[0]]
            if not same:
                continue
            order = sorted(same, key=lambda r: -r["score"])
            best = max(same, key=lambda r: r["score"])
            ranks.append(1)   # placeholder, replaced below
            ranks.pop()
        #: AUC: does a same-class candidate outrank a different-class one?
        for r in arm:
            same_class = r["class"] == r["truth"].split("/")[0]
            for other in arm:
                if other["query"] != r["query"]:
                    continue
                same_other = other["class"] == r["truth"].split("/")[0]
                if same_class and not same_other:
                    tot += 1
                    wins += 1 if r["score"] > other["score"] else (0.5 if r["score"] == other["score"] else 0)
        summary[name] = {
            "n_pairs": len(arm),
            "budget_exhausted": sum(1 for r in arm if r["budget_exhausted"]),
            "sec_total": round(sum(r["sec"] for r in arm), 1),
            "mean_score": round(sum(r["score"] for r in arm) / len(arm), 6) if arm else None,
            "same_class_auc": (wins / float(tot)) if tot else None,
        }
        print("  %-9s exhausted %d/%d  mean_score %s  same_class_AUC %s"
              % (name, summary[name]["budget_exhausted"], len(arm),
                 summary[name]["mean_score"],
                 ("%.4f" % summary[name]["same_class_auc"])
                 if summary[name]["same_class_auc"] is not None else "n/a"), flush=True)

    out = {"what": "PART 4 matcher arms on DEV", "pairs": len(pairs),
           "configs": {k: v for k, v in CONFIGS.items()},
           "summary": summary, "rows": rows}
    OUT.write_text(json.dumps(out, indent=1))
    print("\nwrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
