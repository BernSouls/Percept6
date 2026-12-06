"""M61 / STEP 5b -- analyse the DEV read: per-charge ranking, AUC, and the score/count coupling.

Answers, for each arm:
  * top-1 and AUC over the 8 queries (chance 1/8 = 0.125, gallery 8),
  * the correlation between the pair score and the MAPPED-PAIR COUNT -- the owner's question:
    is the charge a QUANTITY effect that changes the RANKING, or only a shift in scale?
"""
from __future__ import annotations

import json, math, statistics, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("off", "delete", "keep_zero", "exclude")


def pearson(xs, ys):
    if len(xs) < 3:
        return float("nan")
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0.0 or sy == 0.0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for t in range(i, j + 1):
                r[order[t]] = avg
            i = j + 1
        return r
    return pearson(rank(xs), rank(ys))


def auc(pos, neg):
    """P(a random positive scores above a random negative)."""
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else (0.5 if p == n else 0.0)
    return wins / (len(pos) * len(neg))


def main(path="Topology/m61_step5b_dev.json"):
    d = json.loads((ROOT / path).read_text())
    rows = d["rows"]
    queries = sorted({r["query"] for r in rows})
    print("%d pairs, %d queries, gallery %d, chance %.4f\n"
          % (len(rows), len(queries), d["candidates_per_query"], 1.0 / d["candidates_per_query"]))

    report = {"pairs": len(rows), "queries": len(queries), "arms": {}}
    for arm in ARMS:
        def val(r, _a=arm):
            v = (r.get("charge") or {}).get("variants") or {}
            return v.get(_a, r["score_off"])
        # rank of truth within each query
        hits, ranks = 0, []
        pos, neg = [], []
        for q in queries:
            mine = [r for r in rows if r["query"] == q]
            order = sorted(mine, key=lambda r: (-val(r), r["cand"]))
            for k, r in enumerate(order, 1):
                if r["is_truth"]:
                    ranks.append(k)
                    hits += 1 if k == 1 else 0
                (pos if r["is_truth"] else neg).append(val(r))
        top1 = hits / float(len(queries))
        a = auc(pos, neg)
        # the coupling the owner asked about
        mapped = [((r.get("charge") or {}).get("n_mapped") or 0) for r in rows]
        scores = [val(r) for r in rows]
        r_p = pearson(scores, mapped)
        r_s = spearman(scores, mapped)
        shares = [((r.get("charge") or {}).get("measured_share")) for r in rows]
        shares = [s for s in shares if s is not None]
        report["arms"][arm] = {"top1": top1, "auc": a, "truth_ranks": ranks,
                               "r_score_vs_mapped": r_p, "rho_score_vs_mapped": r_s,
                               "share_mean": (statistics.fmean(shares) if shares else None)}
        print("%-10s top-1 %.4f  AUC %.4f  r(score,mapped) %+.3f  rho %+.3f  share %s"
              % (arm, top1, a, r_p, r_s,
                 ("%.3f" % statistics.fmean(shares)) if shares else "-"))
        print("           truth ranks %s" % (ranks,))
    # does the charge change the ORDER of candidates within a query?
    print("\nRANKING CHANGE (does the charge reorder the gallery?)")
    flips = {a: 0 for a in ARMS}
    for q in queries:
        mine = [r for r in rows if r["query"] == q]
        base = [r["cand"] for r in sorted(mine, key=lambda r: -(
            ((r.get("charge") or {}).get("variants") or {}).get("off", r["score_off"])))]
        for a in ARMS:
            other = [r["cand"] for r in sorted(mine, key=lambda r: -(
                ((r.get("charge") or {}).get("variants") or {}).get(a, r["score_off"])))]
            if other != base:
                flips[a] += 1
                # did the ORDER of truth vs its best impostor change?
    for a in ARMS:
        print("  %-10s queries whose candidate order differs from off: %d/%d"
              % (a, flips[a], len(queries)))
    report["order_flips_vs_off"] = flips
    # truth-rank table, the thing a ranking change would show up in
    print("\nTRUTH RANK per query (1 = first)")
    hdr = "  %-10s" % "query" + "".join("%9s" % a[:8] for a in ARMS)
    print(hdr)
    for q in queries:
        mine = [r for r in rows if r["query"] == q]
        cells = []
        for a in ARMS:
            order = sorted(mine, key=lambda r: (-(
                ((r.get("charge") or {}).get("variants") or {}).get(a, r["score_off"])), r["cand"]))
            cells.append(str(next((k for k, r in enumerate(order, 1) if r["is_truth"]), "?")))
        print("  %-10s" % q + "".join("%9s" % c for c in cells))
    (ROOT / "Topology" / "m61_step5b_analysis.json").write_text(json.dumps(report, indent=1))
    print("\nwrote Topology/m61_step5b_analysis.json")


if __name__ == "__main__":
    main(*sys.argv[1:])
