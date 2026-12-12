"""M62 / M4 analysis -- read the M4 DEV re-measure rows and apply the pre-registered rules.

Inputs:
  Topology/m62_m4_dev.json   -- 384 pairs, baseline + clique K=6 arms, place wired
  Topology/m61_step6_stagea.json -- the EXISTING Stage A rows (paired: same views/candidates)

Rules (pre-registered, M62):
  1. BASELINE: the place-channel effect on AUC / top-1, object-clustered CI, vs the OLD Stage A
     baseline (place=None). The place channel is now wired, so the baseline score should differ.
  2. CLIQUE K=6 (distance-ranked): SHIPS iff AUC delta's object-clustered CI lower > -0.03 AND
     runtime >= 1.3x faster than baseline. A tie (CI straddles, or not fast enough) = RETIRE.
  3. The charge variants (delete / keep_zero / exclude) are re-confirmed still worse than off.

All metrics use the shared m62_metrics module (group by (query, bin), top-1 on the rankable
denominator, object-clustered CI).
"""
from __future__ import annotations
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "work" / "tools"))


def _load(p):
    return json.load(open(str(ROOT / "Topology" / p)))


def _rows_for(data, arm_key, score_key):
    """Flatten the M4 rows into the (query, bin, candidate, score) form m62_metrics expects."""
    out = []
    for r in data["rows"]:
        arm = r.get(arm_key) or {}
        if "error" in arm or "rejected" in arm:
            continue
        sc = arm.get(score_key)
        if sc is None:
            continue
        out.append({"query": r["query"], "bin": r["bin"], "cand": r["cand"],
                    "is_truth": r["is_truth"], "score": float(sc),
                    "place": arm.get("place"), "n_mapped": arm.get("n_mapped")})
    return out


def main() -> int:
    import m62_metrics as M
    m4 = _load("m62_m4_dev.json")
    stg = _load("m61_step6_stagea.json")

    # ---- the M4 rows: baseline (score_off) and clique K=6 (score_off) ----
    base_rows = _rows_for(m4, "baseline", "score_off")
    clq_rows = _rows_for(m4, "clique_k6", "score_off")
    # ---- the OLD Stage A rows (place=None) for the paired baseline comparison ----
    # Stage A rows are keyed (query, cand, bin); pick the matching ones
    stg_by = {(r["query"], r["cand"], r["bin"]): r for r in stg["rows"]}
    old_rows = []
    for r in m4["rows"]:
        s = stg_by.get((r["query"], r["cand"], r["bin"]))
        if s is None:
            continue
        old_rows.append({"query": r["query"], "bin": r["bin"], "cand": r["cand"],
                         "is_truth": r["is_truth"], "score": float(s["score_off"]),
                         "place": s.get("place")})

    print("M4 analysis: %d baseline rows, %d clique rows, %d paired old-Stage-A rows"
          % (len(base_rows), len(clq_rows), len(old_rows)), flush=True)

    def report(name, rows):
        agg = M.aggregate(rows, "score", 8)
        pb = agg["per_bin"]
        print("\n== %s ==  AUC %.4f  top-1 %d/%d=%.4f" %
              (name, agg["auc_mean"], agg["top1_rankable"], agg["n_rankable"],
               agg["top1_rankable_rate"]))
        for b in ("N", "M", "F"):
            print("   bin %s: AUC %.4f  top-1 %d/%d" %
                  (b, pb[b]["auc"], pb[b]["top1_rankable"], pb[b]["n_rankable"]))
        return agg

    base_agg = report("BASELINE (place wired, clique OFF)", base_rows)
    clq_agg = report("CLIQUE K=6 (place wired, distance-ranked)", clq_rows)
    old_agg = report("OLD Stage A (place=None, clique OFF)", old_rows)

    # ---- rule 1: place-channel effect (baseline vs old Stage A) ----
    import random as _rnd
    def auc_dict(rows):
        g = M.groups(rows, 8)
        return {k: M._wauc(v, "score") for k, v in g.items() if M._wauc(v, "score") is not None}
    def paired_ci(a, b, seed=1234, n=20000):
        """Object-clustered CI on mean(b - a); a,b keyed by (query, bin) tuple.

        [M63-B B2 FIX] cluster by the FULL object id (k[0]="apple/1"), NOT the class
        (k[0].split("/")[0] -> "apple"). 16 DEV / 32 CONFIRM objects, not 8 classes."""
        import collections as _c
        byobj = _c.defaultdict(list)
        for k in a:
            if k in b:
                byobj[k[0]].append((a[k], b[k]))
        if not byobj:
            return None, None, None
        obs = sum(sum(bb - aa for aa, bb in o) / len(o) for o in byobj.values()) / len(byobj)
        _rnd.seed(seed)
        vals = []
        for _ in range(n):
            s = _rnd.choices(list(byobj.values()), k=len(byobj))
            vals.append(sum(sum(bb - aa for aa, bb in o) / len(o) for o in s) / len(s))
        vals.sort()
        return obs, vals[int(0.025 * n)], vals[int(0.975 * n)]
    a_new = auc_dict(base_rows); a_old = auc_dict(old_rows)
    # [D1] paired_ci(a,b) = mean(b - a). Place effect = baseline - old = paired_ci(a_old, a_new).
    obs, lo, hi = paired_ci(a_old, a_new)
    print("\nRULE 1 -- place-channel effect (baseline vs old Stage A, paired):")
    print("  AUC delta %+.4f  object-clustered CI [%+.4f, %+.4f]" % (obs, lo, hi))

    # ---- rule 2: clique K=6 ship/retire ----
    a_clq = auc_dict(clq_rows)
    # [D1] clique effect = clique - baseline = paired_ci(a_new, a_clq).
    obs2, lo2, hi2 = paired_ci(a_new, a_clq)
    # runtime: mean per-pair time
    tb = [r["t_baseline_s"] for r in m4["rows"] if "t_baseline_s" in r]
    tc = [r["t_clique_s"] for r in m4["rows"] if "t_clique_s" in r]
    mean_b = sum(tb) / len(tb) if tb else float("nan")
    mean_c = sum(tc) / len(tc) if tc else float("nan")
    speedup = (mean_b / mean_c) if mean_c else float("nan")
    print("\nRULE 2 -- clique K=6 vs baseline:")
    print("  AUC delta %+.4f  CI [%+.4f, %+.4f]" % (obs2, lo2, hi2))
    print("  runtime: baseline %.1f s/pair, clique %.1f s/pair, speedup %.2fx"
          % (mean_b, mean_c, speedup))
    ship = (lo2 > -0.03) and (speedup >= 1.3)
    print("  SHIP iff CI lower > -0.03 AND speedup >= 1.3x -> %s" %
          ("SHIP" if ship else "RETIRE"))

    # ---- rule 3: charge variants still worse ----
    print("\nRULE 3 -- charge variants vs off (baseline arm):")
    for ch in ("delete", "keep_zero", "exclude"):
        ch_rows = []
        for r in m4["rows"]:
            arm = r.get("baseline") or {}
            sc = arm.get("score_" + ch)
            if sc is None:
                continue
            ch_rows.append({"query": r["query"], "bin": r["bin"], "cand": r["cand"],
                            "is_truth": r["is_truth"], "score": float(sc)})
        if not ch_rows:
            print("  %-10s (no rows)" % ch)
            continue
        ca = M.aggregate(ch_rows, "score", 8)
        co, clo, chi = paired_ci(auc_dict(ch_rows), a_new)
        # paired_ci(ch, baseline) = mean(baseline - charge); POSITIVE delta = charge is WORSE
        print("  %-10s AUC %.4f  delta(base-chg) %+.4f CI [%+.4f, %+.4f] -> %s" %
              (ch, ca["auc_mean"], co, clo, chi,
               "worse (retires)" if (clo > 0) else ("tie" if abs(co) < 1e-9 else "not worse")))

    out = {"baseline": base_agg, "clique_k6": clq_agg, "old_stagea": old_agg,
           "rule1_place_delta": {"obs": obs, "ci": [lo, hi]},
           "rule2_clique": {"auc_delta": obs2, "ci": [lo2, hi2],
                            "mean_baseline_s": mean_b, "mean_clique_s": mean_c,
                            "speedup": speedup, "ship": bool(ship)},
           "n_pairs": len(m4["rows"])}
    json.dump(out, open(str(ROOT / "Topology" / "m62_m4_analysis.json"), "w"), indent=1)
    print("\nwrote Topology/m62_m4_analysis.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
