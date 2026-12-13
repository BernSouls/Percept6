"""M64-A / A4 -- CHARGE VARIANTS from the existing 384 DEV + 768 CONFIRM rows.

Reports off / delete / keep_zero / exclude per-(query,bin): top-1 and within-query AUC
with object-clustered CIs. States whether the fixed keep_zero differs from off.
The M61 "tie" conclusion stays void until this is reported.

No reads: uses Topology/m63_staged_dev.json (DEV) and Topology/m63_stagee_confirm.json
(CONFIRM), both already on disk.
"""
from __future__ import annotations
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))


def _load_rows(path, arm_key="baseline"):
    """Load rows with their charge variants."""
    data = json.load(open(str(ROOT / "Topology" / path)))
    rows = []
    for r in data.get("rows", []):
        arm = r.get(arm_key) or {}
        if "error" in arm or "rejected" in arm:
            continue
        rec = {"query": r["query"], "bin": r["bin"], "cand": r["cand"],
               "is_truth": r["is_truth"]}
        for v in ("off", "delete", "keep_zero", "exclude"):
            sc = arm.get("score_" + v)
            if sc is not None:
                rec[v] = float(sc)
        if "off" in rec:
            rows.append(rec)
    return rows


def _top1_and_auc(rows_by_qb, key):
    """top-1 (rankable + all) and within-query AUC for one charge key."""
    import m62_metrics as M
    top1_rk = 0; n_rk = 0; top1_all = 0; n_all = 0
    aucs = []
    for (q, b), pairs in rows_by_qb.items():
        ps = [{"query": q, "bin": b, "cand": r["cand"], "is_truth": r["is_truth"], "score": r[key]}
              for r in pairs if key in r]
        if not ps:
            continue
        a = M._wauc(ps, "score")
        if a is not None:
            aucs.append(a)
        h, _, h_all, _ = M.top1(ps, "score")
        if any(r["is_truth"] for r in ps):
            n_rk += 1; top1_rk += 1 if h else 0
        n_all += 1; top1_all += 1 if h_all else 0
    auc = sum(aucs) / len(aucs) if aucs else float("nan")
    return {"auc": auc, "top1_rankable": top1_rk, "n_rankable": n_rk,
            "top1_all": top1_all, "n_all": n_all, "n_qb": len(aucs)}


def _obj_ci_on_delta(rows, key_a, key_b):
    """Object-clustered CI on mean(b - a) of per-(query,bin) AUC deltas."""
    import m62_metrics as M
    import random
    by_qb = defaultdict(list)
    for r in rows:
        if key_a in r and key_b in r:
            by_qb[(r["query"], r["bin"])].append(r)
    a_qb = {}; b_qb = {}
    for k, ps in by_qb.items():
        ps_a = [{"score": r[key_a], "is_truth": r["is_truth"]} for r in ps]
        ps_b = [{"score": r[key_b], "is_truth": r["is_truth"]} for r in ps]
        a = M._wauc(ps_a, "score"); b = M._wauc(ps_b, "score")
        if a is not None and b is not None:
            a_qb[k] = a; b_qb[k] = b
    if not a_qb:
        return None
    byobj = defaultdict(list)
    for k in a_qb:
        byobj[k[0]].append(k)
    obs = sum(sum(b_qb[k] - a_qb[k] for k in o) / len(o) for o in byobj.values()) / len(byobj)
    rng = random.Random(1234)
    olist = list(byobj); vals = []
    for _ in range(20000):
        s = rng.choices(olist, k=len(olist))
        vals.append(sum(sum(b_qb[k] - a_qb[k] for k in byobj[o]) / len(byobj[o]) for o in s) / len(s))
    vals.sort()
    return {"obs": obs, "lo": vals[int(0.025 * len(vals))], "hi": vals[int(0.975 * len(vals))],
            "n_qb": len(a_qb), "n_objects": len(byobj)}


def main() -> int:
    out = {}
    for pool_name, path in (("DEV", "m63_staged_dev.json"), ("CONFIRM", "m63_stagee_confirm.json")):
        rows = _load_rows(path)
        by_qb = defaultdict(list)
        for r in rows:
            by_qb[(r["query"], r["bin"])].append(r)
        print("\n== A4 %s (%d rows, %d query-bins) ==" % (pool_name, len(rows), len(by_qb)), flush=True)
        pool_out = {}
        for v in ("off", "delete", "keep_zero", "exclude"):
            s = _top1_and_auc(by_qb, v)
            pool_out[v] = s
            print("  %-10s AUC %.4f  top-1 rankable %d/%d=%.4f  all %d/%d=%.4f"
                  % (v, s["auc"], s["top1_rankable"], s["n_rankable"],
                     s["top1_rankable"] / s["n_rankable"] if s["n_rankable"] else float("nan"),
                     s["top1_all"], s["n_all"],
                     s["top1_all"] / s["n_all"] if s["n_all"] else float("nan")), flush=True)
        # paired deltas vs off (object-clustered CI)
        for v in ("delete", "keep_zero", "exclude"):
            ci = _obj_ci_on_delta(rows, "off", v)
            if ci:
                pool_out["delta_off_to_" + v] = ci
                print("  delta off->%s: %+.4f CI [%+.4f, %+.4f] n_obj=%d"
                      % (v, ci["obs"], ci["lo"], ci["hi"], ci["n_objects"]), flush=True)
        # keep_zero vs off specifically
        kz_ci = pool_out.get("delta_off_to_keep_zero", {})
        if kz_ci:
            diff = abs(kz_ci["obs"]) > 1e-9 or kz_ci["lo"] > 0 or kz_ci["hi"] < 0
            print("  keep_zero DIFFERS from off: %s" % ("YES" if diff else "NO (tie)"), flush=True)
            pool_out["keep_zero_differs_from_off"] = diff
        out[pool_name] = pool_out

    json.dump(out, open(str(ROOT / "Topology" / "m64_a4_charge.json"), "w"), indent=1)
    print("\nwrote Topology/m64_a4_charge.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
