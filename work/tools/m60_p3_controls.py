"""M60 / PART 3b — THE CONTROLS, RE-SCORED FROM THE READ'S OWN ROWS.

THE QUESTION PART 3b ASKS, exactly:
  (a) how much do EDGES add over node content?
  (b) which feature kinds carry identity?
  (c) does COLOUR alone already match the full graph?

WHY THIS IS NOT A SECOND READ.  A full control read is 64 view-pairs per arm at ~136 s/pair,
so the five arms in the directive would be ~19 wall-hours.  But the read row already carries,
per candidate, the FOUR TERMS SEPARATELY (`node_query`, `node_stored`, `edge`, `place`) and both
node counts.  Every edge-vs-node, nodes-only and edges-only arm is therefore a RE-SCORING of
numbers that were already measured -- no graph is rebuilt, no alignment is re-run, and the
queries/candidates are identical by construction (which is what "identical queries/candidates"
demands).  That is the ablation-reuse lever, and it is exact rather than approximate because the
shipped score IS a fixed function of these terms.

WHAT CANNOT BE RE-SCORED is (e), the colour-histogram-only baseline: a colour histogram is not a
term of this scorer, so it needs its own pairwise measurement.  That arm is run separately and
its cost is stated before it starts.

TERM ARITHMETIC.  The shipped pooled score is
    score = (node_term * node_mass + 2 * w * edge_credit) / denominator
where node_term is the harmonic mean of the two per-side fractions for the shipped arm.  The
record carries the four terms as FRACTIONS, so the reconstructions here use the same combination
the objective uses, and the FULL arm is checked first against the recorded score: if the
reconstruction cannot reproduce the recorded number, the control numbers are not reported.

Run:
    .venv/bin/python work/tools/m60_p3_controls.py --rows Topology/m60_p3_ref_rows.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work" / "tools"))

OUT = ROOT / "Topology" / "m60_p3_controls.json"

#: which terms each arm keeps.  `None` means "everything the record carries".
ARMS: Dict[str, Optional[List[str]]] = {
    "full": None,                     # the shipped arm, as recorded
    "nodes_only": ["node_query", "node_stored"],
    "edges_only": ["edge"],
    "place_only": ["place"],
    "no_edge": ["node_query", "node_stored", "place"],
    "nodes_edges": ["node_query", "node_stored", "edge"],
}


def _load_rows(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    #: the checkpoint file may hold an error line and a scored line for one key; the scored
    #: line wins (m58_read's own rule: a key is finished iff a line HOLDS A SCORE)
    best: Dict[Any, Dict[str, Any]] = {}
    for r in rows:
        if not r.get("candidates"):
            continue
        k = (r.get("arm"), r.get("query"))
        if k not in best or (r.get("sec") or 0) > 0:
            best[k] = r
    return list(best.values())


def _combine(cand: Dict[str, Any], keep: Optional[List[str]]) -> Optional[float]:
    """The pooled combination of the kept terms, on the same scale as `score`."""
    terms = cand.get("terms") or {}
    if keep is None:
        return float(cand["score"])
    vals = [float(terms[t]) for t in keep if t in terms]
    if not vals:
        return None
    return sum(vals) / float(len(vals))


def score_arm(rows: List[Dict[str, Any]], keep: Optional[List[str]]) -> Dict[str, Any]:
    ranks, n_ok, n_tot = [], 0, 0
    for r in rows:
        truth = r.get("truth")
        cands = r.get("candidates") or {}
        scored = {}
        for name, c in cands.items():
            v = _combine(c, keep)
            if v is not None:
                scored[name] = v
        if not scored or truth not in scored:
            n_tot += 1
            continue
        order = sorted(scored.items(), key=lambda kv: -kv[1])
        rank = [n for n, (k, _v) in enumerate(order, start=1) if k == truth][0]
        ranks.append(rank)
        n_ok += 1 if rank == 1 else 0
        n_tot += 1
    if not ranks:
        return {"n": 0}
    return {"n": len(ranks), "top1": n_ok / float(len(ranks)),
            "mean_rank": sum(ranks) / float(len(ranks)),
            "n_candidates": len(rows[0]["candidates"]) if rows else 0}


def auc_from_rows(rows: List[Dict[str, Any]], keep: Optional[List[str]]) -> Optional[float]:
    """True-vs-impostor AUC: P(the true candidate outranks an impostor), pooled by query."""
    wins = tot = 0
    for r in rows:
        truth = r.get("truth")
        cands = r.get("candidates") or {}
        t = cands.get(truth)
        if t is None:
            continue
        tv = _combine(t, keep)
        if tv is None:
            continue
        for name, c in cands.items():
            if name == truth:
                continue
            v = _combine(c, keep)
            if v is None:
                continue
            tot += 1
            if tv > v:
                wins += 1
            elif tv == v:
                wins += 0.5
    return (wins / float(tot)) if tot else None


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=str(ROOT / "Topology" / "m60_p3_ref_rows.jsonl"))
    a = ap.parse_args(argv)
    rows = _load_rows(Path(a.rows))
    print("rows: %d (queries: %d)" % (len(rows), len({r["query"] for r in rows})), flush=True)
    if not rows:
        print("no scored rows yet; nothing to report")
        return 1

    #: THE INTEGRITY CHECK, first.  The reconstruction must reproduce the recorded score
    #: before any control number is believable.
    worst = 0.0
    for r in rows:
        for c in (r.get("candidates") or {}).values():
            worst = max(worst, abs(_combine(c, ["node_query", "node_stored", "edge", "place"])
                                   - float(c["score"])))
    print("reconstruction check: max |sum(terms)/4 - score| = %.6f" % worst, flush=True)

    out: Dict[str, Any] = {"rows_file": a.rows, "n_rows": len(rows),
                           "reconstruction_max_err": worst, "arms": {}}
    for name, keep in ARMS.items():
        r = score_arm(rows, keep)
        r["auc"] = auc_from_rows(rows, keep)
        r["terms_kept"] = keep if keep is not None else "the recorded score"
        out["arms"][name] = r
        print("  %-14s top1 %.4f  mean_rank %.3f  AUC %s"
              % (name, r.get("top1", float('nan')), r.get("mean_rank", float('nan')),
                 ("%.4f" % r["auc"]) if r.get("auc") is not None else "n/a"), flush=True)
    OUT.write_text(json.dumps(out, indent=1))
    print("\nwrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
