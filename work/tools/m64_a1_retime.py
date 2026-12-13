"""M64-A / A1 -- PROPER RE-TIMING of the clique K=6 speed arm.

The Stage D speed number (3.69x mean speedup) was inflated by ONE outlier pair
(horse/2 vs car/3 bin M, 34507 s = 644x median). This tool re-times properly:

  * ALIGNMENT-ONLY wall time: graphs are PRE-BUILT (not timed); only the joint_mcs
    alignment is timed.
  * ARMS ALTERNATED: for each pair, baseline and clique alignments are timed in
    alternating order to cancel systematic drift.
  * 3 pairs per DEV object (16 Stage-D objects x 3 = 48 pairs), spanning the bins.

PRE-REGISTERED DECISION (written before the read):
  Ship clique K=6 as a SPEED arm iff:
    (a) accuracy is non-inferior: existing AUC delta +0.0095, CI [-0.0095, +0.032],
        against a -0.03 margin (CI lower > -0.03); AND
    (b) the MEDIAN alignment-time ratio (baseline/clique) >= 1.3 with CI lower > 1.0.

Output: Topology/m64_a1_retime.json, written atomically every 8 pairs.
"""
from __future__ import annotations
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Topology"))
import guard
guard.activate()
sys.path.insert(0, str(ROOT / "work" / "tools"))

import m58_labels as LB
import parameters as P
from matching import placement_frontend as FE
from matching import placement_join as PJ
from matching import joint_mcs as J
from m62_harness import M62Harness, _FLAG_NAMES

CORPUS = ROOT / "data" / "ETH-80-master"
OUT = ROOT / "Topology" / "m64_a1_retime.json"
PAIR_WRITE = 8

#: the 16 DEV objects used in the Stage D read (2 per class x 8 classes); 3 pairs each = 48
DEV_OBJS = ['apple/1', 'apple/2', 'car/1', 'car/2', 'cow/1', 'cow/2', 'cup/1', 'cup/2',
            'dog/1', 'dog/2', 'horse/1', 'horse/2', 'pear/1', 'pear/2', 'tomato/1', 'tomato/2']


def _atomic_write(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def _free_mem_mb() -> float:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def _build_graphs(qpath, cpath, clique_k):
    """Pre-build the query and candidate graphs for one arm (clique_k). NOT timed."""
    # snapshot flags, set clique K, build graphs
    saved = {n: getattr(P, n, None) for n in _FLAG_NAMES}
    P.MATCH_CORRESPONDENCE = True
    P.MATCH_CORRESPONDENCE_CHARGE = "off"
    P.PLACEMENT_SCORE_EVIDENCE = True
    P.PLACEMENT_SCORE_WEIGHT = 0.0
    P.MATERIAL_CLIQUE_KNN_K = clique_k
    try:
        from matching.placement_bundle import shipped_weight
        fl = FE.matcher_flags(float(shipped_weight()))
        for k, v in fl.items():
            setattr(P, k, v)
    except Exception:
        pass
    FE.apply_recipe()
    FE.clear_cells()
    qimg, qg, _ = FE.cell(qpath, "m64a1")
    cimg, cg, _ = FE.cell(cpath, "m64a1")
    a, b = PJ.places_only(qg.subgraph), PJ.places_only(cg.subgraph)
    wiring = None
    if PJ.join_on():
        qj = getattr(PJ.places_only(qg.subgraph), "pre_join", None) or qg.subgraph
        cj = getattr(PJ.places_only(cg.subgraph), "pre_join", None) or cg.subgraph
        wiring = (qj, cj)
    return (qimg, qg, cimg, cg, a, b, wiring)


def _restore(saved):
    for n, v in saved.items():
        try:
            setattr(P, n, v)
        except Exception:
            pass


def _time_alignment(prebuilt):
    """Time ONLY the joint_mcs alignment on pre-built graphs."""
    qimg, qg, cimg, cg, a, b, wiring = prebuilt
    t0 = time.time()
    res = J.joint_mcs(a, b, qg.sigs, cg.sigs,
                      placement_images=(qimg, cimg), dense_wiring=wiring)
    dt = time.time() - t0
    return dt, float(res.score_shipped)


def main() -> int:
    #: choose 3 pairs per DEV object: the truth pair + 2 others, spanning bins
    pairs = []
    for obj in DEV_OBJS:
        # one pair per bin N/M/F using the shortlist
        for bi, binname in enumerate(("N", "M", "F")):
            cands = LB.shortlist(obj, 8)
            # pick the truth if present, else the first candidate
            truth = None
            for c in cands:
                if LB.object_of(c) == LB.object_of(obj):
                    truth = c
                    break
            cand = truth or cands[bi % len(cands)]
            qv = LB.QUERY_VIEW
            pairs.append({"query": obj, "cand": cand, "bin": binname,
                          "query_view": qv, "stored_label": "000-000",
                          "is_truth": LB.object_of(cand) == LB.object_of(obj)})
    print("M64-A A1 re-timing: %d pairs (3 per DEV object), alignment-only, arms alternated"
          % len(pairs), flush=True)
    print("  free memory before: %.0f MB" % _free_mem_mb(), flush=True)
    # project: alignment-only is fast (~1-5 s), 48 pairs x 2 arms x 2 orders ~ a few min
    print("  projected: alignment-only, ~few minutes", flush=True)

    rows = []
    done_keys = set()
    if OUT.exists():
        try:
            for r in json.load(open(OUT)).get("rows", []):
                if "error" not in r:
                    done_keys.add((r["query"], r["cand"], r["bin"]))
                    rows.append(r)
            if done_keys:
                print("  RESUME: %d pairs done" % len(done_keys), flush=True)
        except Exception as e:
            print("  (could not read previous: %s)" % e, flush=True)

    t0 = time.time()
    for i, p in enumerate(pairs, 1):
        key = (p["query"], p["cand"], p["bin"])
        if key in done_keys:
            continue
        qp = LB.image_path(CORPUS, p["query"], view=p["query_view"])
        cp = LB.image_path(CORPUS, p["cand"], view=p["stored_label"])
        try:
            # pre-build both arms' graphs (NOT timed)
            pre_base = _build_graphs(qp, cp, clique_k=0)
            pre_clq = _build_graphs(qp, cp, clique_k=6)
            # ALTERNATE order: even pairs baseline-first, odd pairs clique-first
            if i % 2 == 0:
                tb_base, sb = _time_alignment(pre_base)
                tb_clq, sc = _time_alignment(pre_clq)
            else:
                tb_clq, sc = _time_alignment(pre_clq)
                tb_base, sb = _time_alignment(pre_base)
            row = {k: p[k] for k in ("query", "cand", "bin", "query_view", "stored_label", "is_truth")}
            row["t_align_baseline_s"] = round(tb_base, 3)
            row["t_align_clique_s"] = round(tb_clq, 3)
            row["score_baseline"] = sb
            row["score_clique"] = sc
            row["ratio"] = round(tb_base / tb_clq, 4) if tb_clq > 0 else None
            rows.append(row)
        except Exception as e:
            row = {k: p[k] for k in ("query", "cand", "bin", "query_view", "stored_label", "is_truth")}
            row["error"] = "%s: %s" % (type(e).__name__, e)
            rows.append(row)
        if i % PAIR_WRITE == 0 or i == len(pairs):
            _atomic_write(OUT, {"rows": rows, "sec": round(time.time() - t0, 1),
                                "note": "M64-A A1 alignment-only re-timing, arms alternated"})
            print("  [%d/%d] %-9s %-3s base=%.2fs clq=%.2fs ratio=%.3f"
                  % (i, len(pairs), p["query"], p["bin"],
                     rows[-1].get("t_align_baseline_s", 0), rows[-1].get("t_align_clique_s", 0),
                     rows[-1].get("ratio", 0) or 0), flush=True)

    elapsed = time.time() - t0
    _atomic_write(OUT, {"rows": rows, "sec": round(elapsed, 1),
                        "note": "M64-A A1 alignment-only re-timing, arms alternated"})
    print("  complete: %d pairs in %.0f s" % (len(rows), elapsed), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
