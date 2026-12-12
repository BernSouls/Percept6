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
    files = sorted(f for f in glob.glob(str(ROOT / "Topology" / "m62_m5_stageb_*.json"))
                    if not f.endswith("_analysis.json"))  # [D2] exclude the analysis output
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

    #: [D2] TWO truth definitions: instance identity (q == c) and class identity.
    def truth_inst(q, c):
        return q == c

    def truth_class(q, c):
        return q.split("/")[0] == c.split("/")[0]

    def agg(name, rows):
        if not rows:
            print("  %-22s no rows" % name); return None
        byq = defaultdict(list)
        for r in rows:
            byq[r["query"]].append(r)
        aucs = []
        top1_rk = 0
        n_rankable = 0
        top1_all = 0
        n_all = 0
        for q, v in byq.items():
            a = M._wauc(v, "score")
            if a is not None:
                aucs.append(a)
            if any(r["is_truth"] for r in v):
                n_rankable += 1
                top1_rk += 1 if M.top1(v, "score")[0] else 0
            n_all += 1
            top1_all += 1 if M.top1(v, "score")[2] else 0
        n = len(aucs)
        auc = sum(aucs) / n if n else float("nan")
        print("  %-22s AUC %.4f (n=%d)  top-1 rankable %d/%d=%.4f  all %d/%d=%.4f"
              % (name, auc, n, top1_rk, n_rankable,
                 top1_rk / n_rankable if n_rankable else float("nan"),
                 top1_all, n_all, top1_all / n_all if n_all else float("nan")))
        return auc, top1_rk, n_rankable

    def obj_ci(auc_map):
        """Object-clustered CI on the per-object mean AUC (Stage B: one query per object).

        [M63-B B2 FIX] cluster by the FULL object id (q="apple/1"), NOT the class
        (q.split("/")[0] -> "apple")."""
        import random as _rnd
        byobj = defaultdict(list)
        for (q, _c), a in auc_map.items():
            if a is not None:
                byobj[q].append(a)
        if not byobj:
            return None
        obs = sum(sum(v) / len(v) for v in byobj.values()) / len(byobj)
        _rnd.seed(1234)
        vals = []
        for _ in range(20000):
            s = _rnd.choices(list(byobj.values()), k=len(byobj))
            vals.append(sum(sum(v) / len(v) for v in s) / len(s))
        vals.sort()
        return obs, vals[500], vals[19500]

    print("\n== STAGE B (CONFIRM, place wired) ==")
    out = {"n_rows": len(rows)}
    for arm_name, arm_dict in (("best-of-4", best), ("single(000)", single)):
        print("\n-- %s --" % arm_name)
        arm_out = {}
        for lvl_name, fn in (("instance", truth_inst), ("class", truth_class)):
            arm_rows = to_rows(arm_dict, fn)
            res = agg("%s / %s" % (arm_name, lvl_name), arm_rows)
            #: object-clustered CI on the per-object mean AUC
            byq = defaultdict(list)
            for r in arm_rows:
                byq[r["query"]].append(r)
            auc_map = {}
            for q, v in byq.items():
                a = M._wauc(v, "score")
                if a is not None:
                    for r in v:
                        auc_map[(q, r["cand"])] = a
            ci = obj_ci(auc_map)
            if ci:
                print("     object-clustered CI [%.4f, %.4f] (obs %.4f)" % (ci[1], ci[2], ci[0]))
            if res:
                arm_out[lvl_name] = {"auc": res[0], "top1_rankable": res[1], "n_rankable": res[2],
                                     "ci": list(ci) if ci else None}
        out[arm_name] = arm_out

    #: deltas (instance-level is the strict identity; class-level is the M62-reported one)
    for lvl in ("instance", "class"):
        b = out["best-of-4"].get(lvl, {}).get("auc")
        s = out["single(000)"].get(lvl, {}).get("auc")
        if b is not None and s is not None:
            out["delta_%s" % lvl] = b - s
            print("\n  delta (best-of-4 - single), %s: %+.4f" % (lvl, b - s))
    print("\n  (Stage B KEPT per M62 F7; re-measured here on CONFIRM with place wired)")

    json.dump(out, open(str(ROOT / "Topology" / "m62_m5_stageb_analysis.json"), "w"), indent=1)
    print("\nwrote Topology/m62_m5_stageb_analysis.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
