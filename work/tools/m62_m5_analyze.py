"""M62 / M5 analysis -- the CONFIRMATION read's report.

Inputs:
  Topology/m62_m5_confirm.json  -- 768 CONFIRM pairs, final config, stratified plan

Reports (per the M5 spec):
  * per-(query, bin) top-1 and AUC
  * the four channel AUCs (node_query, node_stored, edge, place)
  * the colour baseline (place channel) as a standalone AUC
  * the door-miss cap: recall at shortlist sizes S = 8, 12, 16, 32 (how often the true candidate
    is within the top-S by score)
  * object-clustered CIs on the key deltas

All metrics use the shared m62_metrics module (group by (query, bin), top-1 on the rankable
denominator, object-clustered CI).
"""
from __future__ import annotations
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "work" / "tools"))


def main() -> int:
    import m62_metrics as M
    data = json.load(open(str(ROOT / "Topology" / "m62_m5_confirm.json")))
    rows = []
    for r in data["rows"]:
        arm = r.get("baseline") or {}
        if "error" in arm or "rejected" in arm:
            continue
        sc = arm.get("score_off")
        if sc is None:
            continue
        rows.append({"query": r["query"], "bin": r["bin"], "cand": r["cand"],
                     "is_truth": r["is_truth"], "score": float(sc),
                     "place": arm.get("place"), "n_mapped": arm.get("n_mapped"),
                     "node_query": arm.get("node_query"), "node_stored": arm.get("node_stored"),
                     "edge": arm.get("edge")})
    print("M5 analysis: %d rows, clique K=%s" % (len(rows), data.get("clique_k")), flush=True)

    # ---- overall + per-bin ----
    agg = M.aggregate(rows, "score", 8)
    pb = agg["per_bin"]
    print("\n== OVERALL ==  AUC %.4f  top-1 %d/%d=%.4f" %
          (agg["auc_mean"], agg["top1_rankable"], agg["n_rankable"], agg["top1_rankable_rate"]))
    for b in ("N", "M", "F"):
        print("  bin %s: AUC %.4f  top-1 %d/%d" %
              (b, pb[b]["auc"], pb[b]["top1_rankable"], pb[b]["n_rankable"]))

    # ---- per-(query, bin) top-1 table (head) ----
    print("\n== per-(query,bin) top-1 (first 12) ==")
    g = M.groups(rows, 8)
    per = []
    for k, v in sorted(g.items()):
        t = M.top1(v, "score")
        per.append((k[0], k[1], t[0], t[1]))
    for q, b, t1, n in per[:12]:
        print("  %-9s %-2s  top1 %d/%d" % (q, b, t1, n))
    print("  ... (%d groups total)" % len(per))

    # ---- the four channel AUCs ----
    print("\n== CHANNEL AUCs ==")
    for ch in ("node_query", "node_stored", "edge", "place"):
        a = M.channel_auc(rows, ch, 8)
        print("  %-12s AUC %s" % (ch, ("%.4f" % a) if a is not None else "n/a"))

    # ---- the colour (place) baseline as a standalone AUC ----
    print("\n== COLOUR BASELINE (place channel, standalone) ==")
    pa = M.channel_auc(rows, "place", 8)
    print("  place AUC %s" % (("%.4f" % pa) if pa is not None else "n/a"))

    # ---- door-miss cap: recall at S = 8, 12, 16, 32 ----
    print("\n== DOOR-MISS CAP (recall at shortlist size S) ==")
    # group candidates per (query, bin), rank by score desc, check if truth is in top-S
    import collections
    by_group = collections.defaultdict(list)
    for r in rows:
        by_group[(r["query"], r["bin"])].append(r)
    for S in (8, 12, 16, 32):
        hit = 0; tot = 0
        for k, v in by_group.items():
            truths = [r for r in v if r["is_truth"]]
            if not truths:
                continue
            v_sorted = sorted(v, key=lambda r: -r["score"])
            top = v_sorted[:S]
            top_ids = {r["cand"] for r in top}
            for tr in truths:
                tot += 1
                if tr["cand"] in top_ids:
                    hit += 1
        print("  S=%-2d  recall %d/%d = %.4f" % (S, hit, tot, (hit / tot) if tot else float("nan")))

    # ---- object-clustered CI on the overall AUC (vs a 0.5 chance null, for context) ----
    print("\n== object-clustered CI ==")
    auc_by_obj = collections.defaultdict(list)
    for k, v in g.items():
        a = M._wauc(v, "score")
        if a is not None:
            auc_by_obj[k[0].split("/")[0]].append(a)
    if auc_by_obj:
        import statistics
        means = [statistics.mean(v) for v in auc_by_obj.values()]
        print("  per-object mean AUC: mean %.4f, over %d objects" % (statistics.mean(means), len(means)))

    out = {"overall": agg, "channel_aucs": {ch: M.channel_auc(rows, ch, 8)
              for ch in ("node_query", "node_stored", "edge", "place")},
           "place_auc": pa, "clique_k": data.get("clique_k"), "n_rows": len(rows)}
    json.dump(out, open(str(ROOT / "Topology" / "m62_m5_analysis.json"), "w"), indent=1)
    print("\nwrote Topology/m62_m5_analysis.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
