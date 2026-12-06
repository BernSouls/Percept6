"""The BOUNDED budget experiment (PART 8's blocking question).

PART 4 rejected `MATCH_ALIGN_BUDGET_SCALES_WITH_CELLS` because its derived budget
(positive_cells * factor) is UNBOUNDED -- a pair stopped finishing. The bounded question is
different and cheap:

    raise MATCH_ALIGN_MAX_PAIR_EVALS to a SPECIFIC finite value (4x, 16x the configured
    200,000) and ask two things:
      1. does `budget_exhausted` go away?
      2. does the score move?

If (1) is yes and (2) is yes, the aligner's score is a floor and PART 5/8's layers have room.
If (1) is no, the pair-eval count is not what binds and the budget is not the lever.

Runs on ONE pair (the pinned same-object pair) per budget, so the cost is bounded and stated.
"""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import parameters as P
from matching import placement_frontend as FE, placement_join as PJ
from matching.joint_mcs import joint_mcs

Q = str(ROOT/"data"/"ETH-80-master"/"1"/"1"/"apple1-035-045.png")
R = str(ROOT/"data"/"ETH-80-master"/"1"/"1"/"apple1-022-000.png")
BUDGETS = [200_000, 800_000, 3_200_000]

out = {"pair": [Q.split("ETH-80-master/")[1], R.split("ETH-80-master/")[1]], "rows": []}
FE.apply_recipe()
qi, qg, _ = FE.cell(Q, "core")
ri, rg, _ = FE.cell(R, "core")
print("graphs built: q %d nodes, r %d nodes" % (len(qg.subgraph.nodes), len(rg.subgraph.nodes)))
for b in BUDGETS:
    base = int(P.MATCH_ALIGN_MAX_PAIR_EVALS)
    P.MATCH_ALIGN_MAX_PAIR_EVALS = int(b)
    t0 = time.time()
    res = joint_mcs(PJ.places_only(qg.subgraph), PJ.places_only(rg.subgraph),
                    qg.sigs, rg.sigs, placement_images=(qi, ri))
    sec = round(time.time()-t0, 1)
    P.MATCH_ALIGN_MAX_PAIR_EVALS = base
    row = {"budget": int(b), "score": float(res.score),
           "budget_exhausted": bool(res.budget_exhausted),
           "mapped_pairs": len(res.mapping), "sec": sec}
    out["rows"].append(row)
    print("  budget %9d  score %.10f  exhausted=%s  mapped=%d  %.1fs"
          % (b, res.score, res.budget_exhausted, len(res.mapping), sec), flush=True)
out["configured"] = int(P.MATCH_ALIGN_MAX_PAIR_EVALS)
(ROOT/"Topology"/"m60_budget_probe.json").write_text(json.dumps(out, indent=1))
print("wrote Topology/m60_budget_probe.json")
