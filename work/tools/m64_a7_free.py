"""M64-A / A7 -- FREE ANALYSES FROM EXISTING ROWS (no reads).

(a) Stage B instance-level with object-clustered CI for best-of-k, all subsets of the four
    stored views ({000}, {000,045}, ... {all four}).
(b) accuracy vs view gap in degrees using the gap recorded for every Stage A / DEV / CONFIRM /
    Stage B pair (top-1 and AUC per gap bin).

Uses existing artifacts only: m62_m5_stageb_a.json, m63_staged_dev.json, m63_stagee_confirm.json,
m61_r2_views.json, m61_r2_views_confirm.json.
"""
from __future__ import annotations
import itertools
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

STORED = ("000-000", "045-000", "066-117", "066-243")


def _obj_ci(auc_by_obj_list):
    """Object-clustered CI on the mean of per-object AUCs."""
    import random
    if not auc_by_obj_list:
        return None
    byobj = defaultdict(list)
    for obj, a in auc_by_obj_list:
        byobj[obj].append(a)
    obj_means = {o: statistics.mean(v) for o, v in byobj.items()}
    rng = random.Random(1234)
    olist = list(obj_means); vals = []
    for _ in range(20000):
        s = rng.choices(olist, k=len(olist))
        vals.append(statistics.mean(obj_means[o] for o in s))
    vals.sort()
    return {"mean": statistics.mean(obj_means.values()),
            "lo": vals[int(0.025 * len(vals))], "hi": vals[int(0.975 * len(vals))],
            "n_objects": len(obj_means)}


def _a7a_stageb():
    """(a) Stage B best-of-k for all subsets of the four stored views."""
    import m62_metrics as M
    data = json.load(open(str(ROOT / "Topology" / "m62_m5_stageb_a.json")))
    rows = data["rows"]
    # group by (query, cand): collect scores per stored view
    by_qc = defaultdict(dict)
    for r in rows:
        if r.get("rejected") or r.get("error"):
            continue
        sc = r.get("score")
        if sc is None:
            continue
        by_qc[(r["query"], r["cand"])][r["stored_view"]] = float(sc)

    def truth_inst(q, c):
        return q == c

    print("\n== A7(a) Stage B best-of-k (instance-level, all subsets of 4 stored views) ==", flush=True)
    out = {}
    # all non-empty subsets of the 4 stored views
    for r in range(1, len(STORED) + 1):
        for subset in itertools.combinations(STORED, r):
            # best-of-k: max score over the subset's views, per (query, cand)
            best = {}
            for (q, c), views in by_qc.items():
                vals = [views[v] for v in subset if v in views]
                if vals:
                    best[(q, c)] = max(vals)
            # build rows for AUC
            qrows = []
            for (q, c), sc in best.items():
                qrows.append({"query": q, "cand": c, "is_truth": truth_inst(q, c), "score": sc})
            byq = defaultdict(list)
            for r_ in qrows:
                byq[r_["query"]].append(r_)
            aucs = []
            top1_rk = 0; n_rk = 0; top1_all = 0; n_all = 0
            auc_by_obj = []
            for q, v in byq.items():
                a = M._wauc(v, "score")
                if a is not None:
                    aucs.append(a); auc_by_obj.append((q, a))
                h, _, h_all, _ = M.top1(v, "score")
                if any(r_["is_truth"] for r_ in v):
                    n_rk += 1; top1_rk += 1 if h else 0
                n_all += 1; top1_all += 1 if h_all else 0
            name = "best-of-%d(%s)" % (r, "+".join(v.replace("-", "") for v in subset))
            ci = _obj_ci(auc_by_obj)
            auc = sum(aucs) / len(aucs) if aucs else float("nan")
            print("  %-28s AUC %.4f  top-1 rankable %d/%d=%.4f  all %d/%d=%.4f  CI [%.4f, %.4f] n=%d"
                  % (name, auc, top1_rk, n_rk, top1_rk / n_rk if n_rk else float("nan"),
                     top1_all, n_all, top1_all / n_all if n_all else float("nan"),
                     ci["lo"] if ci else float("nan"), ci["hi"] if ci else float("nan"),
                     ci["n_objects"] if ci else 0), flush=True)
            out[name] = {"auc": auc, "top1_rankable": top1_rk, "n_rankable": n_rk,
                         "top1_all": top1_all, "n_all": n_all, "ci": ci}
    return out


def _gap_bin(gap):
    if gap < 20: return "0-20"
    if gap < 35: return "20-35"
    if gap < 50: return "35-50"
    return "50+"


def _a7b_gap():
    """(b) accuracy vs view gap in degrees (top-1 and AUC per gap bin)."""
    import m62_metrics as M
    # gather (query, cand, is_truth, score, gap) from all pools
    all_rows = []  # (pool, query, cand, is_truth, score, gap)

    # DEV: gap from the view plan
    vp = {(r["query"], r["bin"]): r["gap"] for r in json.load(open(str(ROOT / "Topology" / "m61_r2_views.json")))["rows"]}
    dev = json.load(open(str(ROOT / "Topology" / "m63_staged_dev.json")))
    for r in dev["rows"]:
        arm = r.get("baseline") or {}
        sc = arm.get("score_off") if arm.get("score_off") is not None else arm.get("score")
        if sc is None: continue
        gap = vp.get((r["query"], r["bin"]))
        if gap is not None:
            all_rows.append(("DEV", r["query"], r["cand"], r["is_truth"], float(sc), gap))

    # CONFIRM: gap from the confirm view plan
    vcp = {(r["query"], r["bin"]): r["gap"] for r in json.load(open(str(ROOT / "Topology" / "m61_r2_views_confirm.json")))["rows"]}
    conf = json.load(open(str(ROOT / "Topology" / "m63_stagee_confirm.json")))
    for r in conf["rows"]:
        arm = r.get("baseline") or {}
        sc = arm.get("score_off") if arm.get("score_off") is not None else arm.get("score")
        if sc is None: continue
        gap = vcp.get((r["query"], r["bin"]))
        if gap is not None:
            all_rows.append(("CONFIRM", r["query"], r["cand"], r["is_truth"], float(sc), gap))

    # Stage B: nearest_gap is already the gap
    sb = json.load(open(str(ROOT / "Topology" / "m62_m5_stageb_a.json")))
    for r in sb["rows"]:
        if r.get("rejected") or r.get("error"): continue
        sc = r.get("score")
        if sc is None: continue
        gap = r.get("nearest_gap")
        if gap is not None:
            all_rows.append(("StageB", r["query"], r["cand"], r["is_truth"], float(sc), gap))

    print("\n== A7(b) accuracy vs view gap (top-1 and AUC per gap bin) ==", flush=True)
    print("  total rows with gap: %d" % len(all_rows), flush=True)
    out = {}
    for pool in ("DEV", "CONFIRM", "StageB", "ALL"):
        prows = all_rows if pool == "ALL" else [r for r in all_rows if r[0] == pool]
        by_bin = defaultdict(list)
        for _, q, c, it, sc, gap in prows:
            by_bin[_gap_bin(gap)].append({"query": q, "cand": c, "is_truth": it, "score": sc})
        print("\n  -- %s --" % pool, flush=True)
        pool_out = {}
        for bname in ("0-20", "20-35", "35-50", "50+"):
            rows_b = by_bin.get(bname, [])
            if not rows_b:
                continue
            byq = defaultdict(list)
            for r_ in rows_b:
                byq[r_["query"]].append(r_)
            aucs = []
            top1_rk = 0; n_rk = 0
            for q, v in byq.items():
                a = M._wauc(v, "score")
                if a is not None: aucs.append(a)
                h, _, _, _ = M.top1(v, "score")
                if any(r_["is_truth"] for r_ in v):
                    n_rk += 1; top1_rk += 1 if h else 0
            auc = sum(aucs) / len(aucs) if aucs else float("nan")
            ci = _obj_ci([(q, a) for q, v in byq.items() for a in [M._wauc(v, "score")] if a is not None])
            print("    gap %-6s n=%3d  AUC %.4f  top-1 rankable %d/%d=%.4f  CI [%.4f, %.4f]"
                  % (bname, len(rows_b), auc, top1_rk, n_rk,
                     top1_rk / n_rk if n_rk else float("nan"),
                     ci["lo"] if ci else float("nan"), ci["hi"] if ci else float("nan")), flush=True)
            pool_out[bname] = {"n": len(rows_b), "auc": auc, "top1_rankable": top1_rk,
                               "n_rankable": n_rk, "ci": ci}
        out[pool] = pool_out
    return out


def main() -> int:
    out = {}
    out["a7a_stageb_best_of_k"] = _a7a_stageb()
    out["a7b_gap"] = _a7b_gap()
    json.dump(out, open(str(ROOT / "Topology" / "m64_a7_free.json"), "w"), indent=1)
    print("\nwrote Topology/m64_a7_free.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
