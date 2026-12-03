"""M57 -- PAIRED ANALYSIS of a repaired read against the M54 CLOSE-D baseline.

Both reads rank the SAME target inside the SAME S=8 bag-door shortlist for 80 queries, so the
comparison is paired and per-query: top-1, MRR within the shortlist, and the truth's rank.

The paired test is a query-clustered bootstrap over the per-query difference (2000 resamples,
seed 42), the same instrument `Topology/m54_close_d_read.py` used, plus the exact binomial
sign test on the discordant queries (it makes no distributional assumption and is the honest test
at n = 80).

Run:  .venv/bin/python work/topology/m57_analyse.py [--arm m57_repaired] [--write]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "topology"))

BASELINE = ROOT / "Topology" / "m54_read_k1_scores.jsonl"
SHORTLIST = ROOT / "Topology" / "m54_k1_door_shortlists.json"


def load_baseline() -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for line in BASELINE.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("arm") == "REPAIRED":
            out[str(r["query"])] = {str(k): float(v) for k, v in r["scores"].items()}
    return out


def load_arm(arm: str) -> Dict[str, Dict[str, float]]:
    p = ROOT / "Topology" / f"m57_read_{arm}.jsonl"
    out: Dict[str, Dict[str, float]] = {}
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        out[str(r["query"])] = {str(k): float(v) for k, v in r["scores"].items()}
    return out


def _rank(scores: Dict[str, float], truth: str) -> int:
    order = sorted(scores, key=lambda k: (-scores[k], k))
    return order.index(truth) + 1 if truth in order else 10 ** 6


def _paired(a: List[float], b: List[float]) -> Dict[str, Any]:
    import numpy as np
    va, vb = np.asarray(a, float), np.asarray(b, float)
    d = va - vb
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(d), size=(2000, len(d)))
    bs = d[idx].mean(axis=1)
    w = int((d > 1e-12).sum())
    l = int((d < -1e-12).sum())
    n = w + l
    # exact two-sided sign test
    if n:
        k = min(w, l)
        p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(0, k + 1)) / 2.0 ** n)
    else:
        p = 1.0
    return {"delta": float(d.mean()),
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "wins": w, "losses": l, "discordant": n, "sign_test_p": float(p)}


def main() -> None:
    write = "--write" in sys.argv
    arm = "m57_repaired"
    if "--arm" in sys.argv:
        arm = sys.argv[sys.argv.index("--arm") + 1]
    base = load_baseline()
    new = load_arm(arm)
    short = {str(r["query"]): r for r in json.loads(SHORTLIST.read_text())["rows"]}
    common = [q for q in sorted(base) if q in new]
    rows = []
    for q in common:
        # the truth object is not always inside the door's S=8; both reads then rank it over the
        # shortlist they share, plus the truth itself, which is what the read scored.
        keys = set(base[q]) | set(new[q])
        if q not in keys:
            keys.add(q)
        bq = {k: base[q].get(k, float("-inf")) for k in keys}
        nq = {k: new[q].get(k, float("-inf")) for k in keys}
        rb, rn = _rank(bq, q), _rank(nq, q)
        rows.append({"query": q, "rank_baseline": rb, "rank_repaired": rn,
                     "top1_baseline": rb == 1, "top1_repaired": rn == 1,
                     "mrr_baseline": 1.0 / rb, "mrr_repaired": 1.0 / rn,
                     "door_rank": int(short[q]["truth_rank"]),
                     "in_s8": bool(short[q]["in_s8"])})
    t1 = _paired([1.0 * r["top1_repaired"] for r in rows],
                 [1.0 * r["top1_baseline"] for r in rows])
    mrr = _paired([r["mrr_repaired"] for r in rows], [r["mrr_baseline"] for r in rows])
    nb = sum(r["top1_baseline"] for r in rows)
    nn = sum(r["top1_repaired"] for r in rows)
    out = {
        "arm": arm, "n": len(rows),
        "top1_baseline": {"k": nb, "n": len(rows), "rate": nb / max(1, len(rows))},
        "top1_repaired": {"k": nn, "n": len(rows), "rate": nn / max(1, len(rows))},
        "paired_top1": t1, "paired_mrr": mrr,
        "moved_up": [r["query"] for r in rows if r["rank_repaired"] < r["rank_baseline"]],
        "moved_down": [r["query"] for r in rows if r["rank_repaired"] > r["rank_baseline"]],
        "per_query": rows,
    }
    print(f"M57 paired read -- arm={arm}, n={len(rows)}/{len(base)}")
    print(f"  top-1 baseline (M54 CLOSE-D REPAIRED) : {nb}/{len(rows)} = {nb/max(1,len(rows)):.4f}")
    print(f"  top-1 {arm:32s}: {nn}/{len(rows)} = {nn/max(1,len(rows)):.4f}")
    print(f"  paired d_top1 = {t1['delta']:+.4f}  CI95 [{t1['ci95'][0]:+.4f}, {t1['ci95'][1]:+.4f}] "
          f"W={t1['wins']}/L={t1['losses']} sign-test p={t1['sign_test_p']:.4f}")
    print(f"  paired d_MRR  = {mrr['delta']:+.4f}  CI95 [{mrr['ci95'][0]:+.4f}, {mrr['ci95'][1]:+.4f}] "
          f"W={mrr['wins']}/L={mrr['losses']} sign-test p={mrr['sign_test_p']:.4f}")
    print(f"  moved up  : {len(out['moved_up'])} {out['moved_up']}")
    print(f"  moved down: {len(out['moved_down'])} {out['moved_down']}")
    if write:
        p = ROOT / "Topology" / f"m57_analysis_{arm}.json"
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
