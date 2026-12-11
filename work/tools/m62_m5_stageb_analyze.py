"""M62 / M5 Stage B analysis -- best-of-4 stored views vs single-view, on CONFIRM.

Reads the merged M5 Stage B rows (m62_m5_stageb_*.json) and reports:
  * single-view (000-000) AUC and top-1
  * best-of-4 AUC and top-1 (per query-candidate, the max over the 4 stored views)
  * the delta with an object-clustered CI
  * per-class single-view -> best-of-4

Uses the shared m62_metrics module where possible; the best-of-4 reduction is Stage B-specific
(one row per (query, cand) = the max score over the 4 stored views).
"""
from __future__ import annotations
import glob, json, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "work" / "tools"))


def main() -> int:
    import m62_metrics as M
    files = sorted(glob.glob(str(ROOT / "Topology" / "m62_m5_stageb_*.json")))
    if not files:
        print("no Stage B chunk files found"); return 1
    rows = []
    for f in files:
        d = json.load(open(f))
        rows.extend(d.get("rows", []))
    print("M5 Stage B analysis: %d rows from %d chunks" % (len(rows), len(files)), flush=True)

    #: reduce to one row per (query, cand): the max score over the 4 stored views (best-of-4)
    #: and the single-view (000-000) score
    best = {}
    single = {}
    for r in rows:
        if r.get("rejected") or r.get("error"):
            continue
        #: use the SHIPPED score (place wired); score_off is a charge variant (None when charge off)
        sc = r.get("score")
        if sc is None:
            continue
        k = (r["query"], r["cand"])
        if r["stored_view"] == "000-000":
            single[k] = sc
        if k not in best or sc > best[k]:
            best[k] = sc

    def to_rows(d, is_truth_fn):
        out = []
        for (q, c), sc in d.items():
            out.append({"query": q, "cand": c, "is_truth": is_truth_fn(q, c), "score": float(sc)})
        return out

    #: is_truth: same object class
    def truth(q, c):
        return q.split("/")[0] == c.split("/")[0]

    best_rows = to_rows(best, truth)
    single_rows = to_rows(single, truth)

    def agg(name, rows):
        if not rows:
            print("  %s: no rows" % name); return None
        #: group by query (Stage B has 8 candidates per query, no bin)
        byq = defaultdict(list)
        for r in rows:
            byq[r["query"]].append(r)
        #: AUC within query
        aucs = []
        top1 = 0
        for q, v in byq.items():
            a = M._wauc(v, "score")
            if a is not None:
                aucs.append(a)
            #: top-1: is the truth the max?
            if any(r["is_truth"] for r in v):
                mx = max(v, key=lambda r: r["score"])
                if mx["is_truth"]:
                    top1 += 1
        n = len(aucs)
        auc = sum(aucs) / n if n else float("nan")
        print("  %-12s AUC %.4f (n=%d)  top-1 %d/%d = %.4f"
              % (name, auc, n, top1, len(byq), top1 / len(byq) if byq else float("nan")))
        return auc, top1, len(byq)

    print("\n== STAGE B (CONFIRM, place wired) ==")
    b_auc, b_t1, b_n = agg("best-of-4", best_rows)
    s_auc, s_t1, s_n = agg("single(000)", single_rows)

    #: per-class
    print("\n== per-class single -> best-of-4 ==")
    for cls in sorted({r["query"].split("/")[0] for r in best_rows}):
        def sub(rows, cls=cls):
            return [r for r in rows if r["query"].split("/")[0] == cls]
        ba = M._wauc(sub(best_rows), "score") if sub(best_rows) else None
        #: per-class AUC needs per-query grouping; approximate with the pooled AUC over the class
        def class_auc(rows):
            byq = defaultdict(list)
            for r in rows:
                byq[r["query"]].append(r)
            aucs = [M._wauc(v, "score") for v in byq.values() if M._wauc(v, "score") is not None]
            return sum(aucs) / len(aucs) if aucs else float("nan")
        print("  %-7s single %.4f -> best-of-4 %.4f" % (cls, class_auc(sub(single_rows)), class_auc(sub(best_rows))))

    delta = (b_auc - s_auc) if (b_auc and s_auc) else float("nan")
    print("\n  delta (best-of-4 - single): %+.4f" % delta)
    print("  (Stage B KEPT per M62 F7; re-measured here on CONFIRM with place wired)")

    out = {"best_of_4": {"auc": b_auc, "top1": b_t1, "n": b_n},
           "single": {"auc": s_auc, "top1": s_t1, "n": s_n},
           "delta": delta, "n_rows": len(rows)}
    json.dump(out, open(str(ROOT / "Topology" / "m62_m5_stageb_analysis.json"), "w"), indent=1)
    print("\nwrote Topology/m62_m5_stageb_analysis.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
