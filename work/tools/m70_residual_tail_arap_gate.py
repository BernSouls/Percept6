"""M70 Pack-1 follow-up M3: post-affine residual TAIL by real view-gap
bucket + evidence-only conditional-ARAP gate (NO ARAP is built here).

Runs `m70_diagnostics.post_affine_residual_report` with the EXACT affine
path (a_matrix / translation / a_center from match_pair) on real same-object
matches from three pools:

    dev16    m65 (066-063) and m61 query views x the 4 STORED_VIEWS
    fit32    the committed v231 fit32 pool (same-object pairs only)
    small    real corpus neighbours 000-000 <-> 022-000 (gap 22 deg) --
             the natural <35 deg bucket (no fabricated pairs)

Buckets by the true rotation gap between view keys (R = Rx(elev) @ Ry(azim)):
    small < 35 deg | medium 35-50 deg | large > 50 deg
For every match: p50/p90/p95/max residual px, inlier fractions at 5/10/20 px,
reconstructed_without_shear flag, observable/reason.  Worst-tail matches
(max > 20 px) get full rows.  The verdict compares "few bad outliers"
(isolated tail: max>20 but p50<=10) against "true non-rigid/parallax
distortion" (broad: p90>20) and returns a crisp GO/NO-GO for conditional
ARAP vs outlier-robust correspondence.  Evidence only.

    python3 work/tools/m70_residual_tail_arap_gate.py [--max-fit32 120]

Output: work/cache/m70/residual_tail.json (compact; the final report
embeds its tables).  No CONFIRM; data/ untouched; no ARAP built.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import numpy as np                                                # noqa: E402

import parameters as P                                            # noqa: E402
P.MATCH_M70_ENABLED = True

import m70_dev_eval as DE                                         # noqa: E402
from matching.m70 import diagnostics as DIAG                                    # noqa: E402
import m70_llr_fit as FIT                                         # noqa: E402
from matching.m70 import correspondence as CP                     # noqa: E402
from m70_honest_benchmarks import view_gap_deg                    # noqa: E402

CACHE = ROOT / "work" / "cache" / "m70"
OUT_JSON = CACHE / "residual_tail.json"
POOL_META = ROOT / "Topology" / "m70_fit32_pool_meta.json"
SMALL_VIEWS = ("000-000", "022-000")          # gap 22 deg, real corpus
TAIL_PX = 20.0                                 # worst-tail threshold
BUCKETS = (("small", 0.0, 35.0), ("medium", 35.0, 50.0),
           ("large", 50.0, 360.0))


def _bucket(gap: float) -> str:
    for name, lo, hi in BUCKETS:
        if lo <= gap < hi:
            return name
    return "large"


def _residual_row(pool: str, obj: str, va: str, vb: str) -> Dict[str, Any]:
    qa, cb = "%s:%s" % (obj, va), "%s:%s" % (obj, vb)
    pa = DE.LB.image_path(DE.CORPUS, obj, view=va)
    pb = DE.LB.image_path(DE.CORPUS, obj, view=vb)
    pm_a = DE._load_map(pa, qa, obj)
    pm_b = DE._load_map(pb, cb, obj)
    _, ga = DE._load_geoms(pa, qa, obj)
    _, gb = DE._load_geoms(pb, cb, obj)
    res = CP.match_pair(pm_a, pm_b, geoms_a=ga, geoms_b=gb)
    rep = DIAG.post_affine_residual_report(
        pm_a, pm_b, res["alignment"],
        a_matrix=res.get("a_matrix"),
        translation=res.get("translation"),
        source_center=res.get("a_center"))
    gap = view_gap_deg(va, vb)
    row: Dict[str, Any] = {
        "pool": pool, "object": obj, "view_a": va, "view_b": vb,
        "gap_deg": round(gap, 2), "bucket": _bucket(gap),
        "observable": bool(rep.get("observable")),
        "reason": rep.get("reason"),
        "reconstructed_without_shear":
            rep.get("reconstructed_without_shear"),
        "n_pairs": rep.get("n_pairs"),
        "exact_affine": res.get("a_matrix") is not None,
    }
    if not rep.get("observable"):
        return row
    norms = np.asarray([r["norm_px"] for r in rep["pairs"]], dtype=float)
    row.update(
        p50=round(float(np.percentile(norms, 50)), 3),
        p90=round(float(np.percentile(norms, 90)), 3),
        p95=round(float(np.percentile(norms, 95)), 3),
        max=round(float(norms.max()), 3),
        inlier_5=round(float(np.mean(norms <= 5.0)), 4),
        inlier_10=round(float(np.mean(norms <= 10.0)), 4),
        inlier_20=round(float(np.mean(norms <= 20.0)), 4),
        thr_px=round(float((rep.get("px") or {}).get("threshold", 0)), 2),
        frac_gt_thr=round(float((rep.get("px") or {})
                                .get("frac_gt_threshold", 0)), 4),
    )
    return row


def _pair_plan(max_fit32: int
               ) -> Tuple[List[Tuple[str, str, str, str]],
                          List[Tuple[str, str]]]:
    """Returns (match plan, extra (obj, view) caches to warm).

    fit32 pool pairs use 10 different views -- warming all of them would
    cost ~80 min, so fit32 pairs are chosen under a view budget (greedy,
    bucket-balanced) and only their views get warmed inline.  dev16 and the
    small-gap corpus pairs are already warm / tiny.
    """
    plan: List[Tuple[str, str, str, str]] = []
    seen = set()

    def add(pool: str, obj: str, va: str, vb: str) -> None:
        if va == vb or (obj, va, vb) in seen:
            return
        seen.add((obj, va, vb))
        plan.append((pool, obj, va, vb))

    # 1) dev16: every m65/m61 query x 4 stored views (real buckets)
    dev = DE.dev16()
    for suite in ("m65_protocol_query", "m61_multiview_query"):
        for obj, v in DE.query_sets(dev)[suite]:
            for sv in DE.STORED_VIEWS:
                add("dev16", obj, v, sv)
    # 2) fit32 same-object pool pairs under a warm view budget
    meta = FIT.load_pool_metadata(POOL_META)
    pool = FIT.build_test_matched_pool(meta, max_pairs=600)
    cand: Dict[str, List[Tuple[str, str, str]]] = {"medium": [],
                                                   "large": []}
    for oa, va, ob, vb in pool["pairs"]:
        if oa != ob:
            continue
        b = _bucket(view_gap_deg(va, vb))
        if b in cand:
            cand[b].append((oa, va, vb))
    needed: set = set()
    budget = 30                       # extra cold (obj, view) caches
    per = max(4, min(12, max_fit32 // 2))
    for bname in ("medium", "large"):
        rows = cand[bname]
        step = max(1, len(rows) // (per * 3)) if rows else 1
        taken = 0
        for r in rows[::step]:
            need = {(r[0], r[1]), (r[0], r[2])}
            if len(needed | need) > budget or taken >= per:
                continue
            add("fit32", *r)
            needed |= need
            taken += 1
    # 3) small bucket: real corpus neighbours 000-000 <-> 022-000
    for obj in list(dev)[:6]:
        add("small", obj, SMALL_VIEWS[0], SMALL_VIEWS[1])
        needed.add((obj, SMALL_VIEWS[1]))     # 000-000 is already warm
    return plan, sorted(needed)


def run(max_fit32: int = 120) -> Dict[str, Any]:
    plan, needed = _pair_plan(max_fit32)
    print("plan: %d matches (%s); %d extra caches to warm" % (
        len(plan),
        ", ".join("%s=%d" % (b, sum(1 for p in plan if _bucket(
            view_gap_deg(p[2], p[3])) == b)) for b, _l, _h in BUCKETS),
        len(needed)), flush=True)
    tw = time.time()
    for i, (obj, v) in enumerate(needed, 1):
        path = DE.LB.image_path(DE.CORPUS, obj, view=v)
        key = "%s:%s" % (obj, v)
        try:
            DE._load_map(path, key, obj)
            DE._load_geoms(path, key, obj)
            st = "ok"
        except Exception as exc:
            st = "FAIL %s: %s" % (type(exc).__name__, exc)
        print("  warm [%d/%d] %s:%s %s (%.0fs)"
              % (i, len(needed), obj, v, st, time.time() - tw), flush=True)
    rows: List[Dict[str, Any]] = []
    t0 = time.time()
    for i, (pool, obj, va, vb) in enumerate(plan, 1):
        try:
            row = _residual_row(pool, obj, va, vb)
        except Exception as exc:
            row = {"pool": pool, "object": obj, "view_a": va, "view_b": vb,
                   "gap_deg": round(view_gap_deg(va, vb), 2),
                   "bucket": _bucket(view_gap_deg(va, vb)),
                   "observable": False,
                   "reason": "error:%s: %s" % (type(exc).__name__, exc)}
        rows.append(row)
        if i % 25 == 0 or i == len(plan):
            print("  [%d/%d] %.0fs" % (i, len(plan), time.time() - t0),
                  flush=True)

    obs = [r for r in rows if r.get("observable")]
    buckets: Dict[str, Any] = {}
    for bname, _lo, _hi in BUCKETS:
        br = [r for r in obs if r["bucket"] == bname]
        all_br = [r for r in rows if r["bucket"] == bname]
        if not br:
            buckets[bname] = {"n": 0, "n_plan": len(all_br)}
            continue
        buckets[bname] = {
            "n_plan": len(all_br), "n_observable": len(br),
            "gap_range": [min(r["gap_deg"] for r in br),
                          max(r["gap_deg"] for r in br)],
            "p50_median": round(float(np.median(
                [r["p50"] for r in br])), 3),
            "p90_median": round(float(np.median(
                [r["p90"] for r in br])), 3),
            "p95_median": round(float(np.median(
                [r["p95"] for r in br])), 3),
            "max_max": round(float(np.max([r["max"] for r in br])), 3),
            "inlier20_mean": round(float(np.mean(
                [r["inlier_20"] for r in br])), 4),
            "inlier10_mean": round(float(np.mean(
                [r["inlier_10"] for r in br])), 4),
            "frac_match_max_gt20": round(float(np.mean(
                [r["max"] > TAIL_PX for r in br])), 4),
            "frac_match_p90_gt20": round(float(np.mean(
                [r["p90"] > TAIL_PX for r in br])), 4),
            "frac_match_p50_gt20": round(float(np.mean(
                [r["p50"] > TAIL_PX for r in br])), 4),
            "shear_flag_false": sum(
                1 for r in br if r.get("reconstructed_without_shear")
                is False),
            "exact_affine": sum(1 for r in br if r.get("exact_affine")),
        }

    # worst-tail detail (max > 20 px)
    tail = sorted([r for r in obs if r["max"] > TAIL_PX],
                  key=lambda r: -r["max"])
    # diagnosis split
    isolated = [r for r in obs if r["max"] > TAIL_PX and r["p50"] <= 10.0]
    broad = [r for r in obs if r["p90"] > TAIL_PX]
    n = len(obs) or 1
    diag = {
        "n_observable": len(obs),
        "tail_matches_max_gt20": len(tail),
        "tail_frac": round(len(tail) / n, 4),
        "isolated_tail_max_gt20_p50_le10": len(isolated),
        "isolated_frac": round(len(isolated) / n, 4),
        "broad_p90_gt20": len(broad),
        "broad_frac": round(len(broad) / n, 4),
        "rule": ("broad_frac >= 0.25 -> systematic non-rigid/parallax "
                 "distortion (GO conditional ARAP); else if isolated "
                 "dominates (isolated_frac >= tail_frac*0.6 and "
                 "broad_frac < 0.25) -> few bad outliers (NO-GO ARAP, "
                 "GO outlier-robust correspondence instead)"),
    }
    if diag["broad_frac"] >= 0.25:
        verdict = "GO"
        verdict_text = (
            "GO for conditional ARAP: %d/%d matches (broad_frac=%.3f) have "
            "p90 > %g px -- the distortion is NOT a few bad outliers; the "
            "post-affine tail is broad across view-gap buckets (bucket "
            "p90 medians: %s). Non-rigid/parallax structure remains after "
            "the exact affine, which a per-correspondence residual model "
            "(conditional ARAP) is meant to absorb."
            % (diag["broad_p90_gt20"], n, diag["broad_frac"], TAIL_PX,
               {b: v.get("p90_median") for b, v in buckets.items()}))
    elif (diag["isolated_frac"] >= 0.6 * diag["tail_frac"]
          and diag["broad_frac"] < 0.25):
        verdict = "NO-GO"
        verdict_text = (
            "NO-GO for conditional ARAP: the tail is ISOLATED -- %d/%d "
            "matches exceed %g px only in the max (isolated_frac=%.3f) "
            "while p90 > %g px on just %d (broad_frac=%.3f), and p50s "
            "stay low (bucket p50 medians: %s). A few bad correspondences "
            "rather than true non-rigid/parallax distortion: prefer "
            "outlier-robust correspondence (robust loss /trimmed "
            "alignment) instead of ARAP."
            % (diag["tail_matches_max_gt20"], n, TAIL_PX,
               diag["isolated_frac"], TAIL_PX, diag["broad_p90_gt20"],
               diag["broad_frac"],
               {b: v.get("p50_median") for b, v in buckets.items()}))
    else:
        verdict = "AMBIGUOUS"
        verdict_text = (
            "AMBIGUOUS: broad_frac=%.3f, isolated_frac=%.3f -- mixed "
            "evidence; more pairs needed before building ARAP "
            "(rule: %s)" % (diag["broad_frac"], diag["isolated_frac"],
                            diag["rule"]))

    out = {
        "protocol": ("post_affine_residual_report with exact a_matrix / "
                     "translation / a_center (match_pair defaults, same "
                     "as b5ba90c); buckets by true rotation gap; "
                     "p50/p90/p95/max + inlier@5/10/20 px from the "
                     "per-correspondence norms"),
        "n_matches": len(rows), "n_observable": len(obs),
        "buckets": buckets,
        "diagnosis": diag,
        "verdict": verdict,
        "verdict_text": verdict_text,
        "worst_tail": tail[:30],
        "rows": rows,
    }
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, OUT_JSON)
    print("verdict: %s" % verdict, flush=True)
    print(out["verdict_text"], flush=True)
    print("wrote %s (%d bytes)" % (OUT_JSON, OUT_JSON.stat().st_size),
          flush=True)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    max_fit32 = 120
    if "--max-fit32" in argv:
        max_fit32 = int(argv[argv.index("--max-fit32") + 1])
    run(max_fit32=max_fit32)
    return 0


if __name__ == "__main__":
    sys.exit(main())
