#!/usr/bin/env python3
"""[audit 2B/2C probe] Chamfer recall across query-subset sizes and under a
FORCED stage-1 summary gate (the production default at >64 stored views).

Prints, over the fit32 2-view cohorts (32 query views, 64 stored
candidates, truth = the two views of the query object):

  * recall@3 for kq in {32, 45, 64, None}   -- stage-2 chamfer stability
  * recall@3 with STAGE1_CUTOFF forced to 32 (all 64 candidates gated to
    the best 32 by global_summary) + the score-alignment check from audit
    2B; the truth's gate rank is also printed.

Run AFTER the cache warm (work/tools/m70_warm.py).  Reads only the cache
and fit32 plans -- never DEV.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import m58_labels as LB  # noqa: E402

CORPUS = os.path.join(ROOT, "data", "ETH-80-master")

import parameters as P  # noqa: E402

P.MATCH_M70_ENABLED = True

from matching.m70 import correspondence as COR  # noqa: E402
from matching.m70 import retrieval as RT  # noqa: E402
from work.tools import m70_cache as C  # noqa: E402

#: fit32 split (manifest = the frozen FIT roster; never DEV)
FIT = json.load(open(os.path.join(ROOT, "Topology",
                                  "m66_s6_fit_manifest.json")))["fit_objects"]
OBJ_CAND = list(FIT)
CANDS = [(o, v) for v in ("000-000", "045-000") for o in OBJ_CAND]
QKEYS = [(o, "090-022") for o in OBJ_CAND]


def truth_rank(query, cand_pms, truth_idx, kq):
    """Return (top indices, gate score for the truth, full score array)."""
    top, scores = RT.coarse_gate(query, cand_pms, top_m=3, kq=kq)
    rank = int(np.where(top == truth_idx)[0][0]) + 1 if truth_idx in top \
        else None
    return top, rank, scores


def _view(obj: str, view: str):
    path = LB.image_path(CORPUS, obj, view=view)
    return C.load_map(path, "%s:%s" % (obj, view), obj)


def main() -> None:
    t0 = time.time()
    maps = {}
    for obj, view in CANDS:
        maps[(obj, view)] = _view(obj, view)
    for obj, view in QKEYS:
        maps[(obj, view)] = _view(obj, view)
    cand_pms = [maps[k] for k in CANDS]
    n_obj = len(OBJ_CAND)
    #: view-major candidate list (matches tests/test_m70_retrieval.py):
    #: object i lives at indices i and i + n_obj.
    truth = {i: [i, i + n_obj] for i in range(n_obj)}
    assert len(CANDS) == 2 * n_obj, (n_obj, len(CANDS))
    print(f"maps: {len(maps)} loaded, candidates {len(cand_pms)}, "
          f"fit {time.time() - t0:.1f}s")

    # ---- stage-2 stability over query subset sizes (audit 2C) -----------
    print("\n== chamfer recall@3 over kq (stage-2 only, no stage-1) ==")
    kq_results = {}
    for kq in (32, 45, 64, None):
        hits, ranks = 0, []
        for qi, (qkey, _) in enumerate(QKEYS):
            qi_key = (qkey, "090-022")
            best = None
            for ti in truth[qi]:
                _, rank, _ = truth_rank(maps[qi_key], cand_pms, ti, kq)
                if rank is not None and (best is None or rank < best):
                    best = rank
            if best is not None:
                hits += 1
                ranks.append(best)
        kq_results[kq] = hits
        print(f"  kq={kq!s:>4}: recall {hits}/32  "
              f"ranks={sorted(ranks)}")
    assert set(kq_results.values()) == {32}, kq_results

    # ---- forced stage-1 (audit 2B) -------------------------------------
    print("\n== forced stage-1 (STAGE1_CUTOFF=32 -> keep 32) ==")
    old_cutoff, old_keep = RT.STAGE1_CUTOFF, RT.STAGE1_KEEP
    RT.STAGE1_CUTOFF, RT.STAGE1_KEEP = 32, 32
    try:
        hits, gate_ranks, align_ok = 0, [], True
        for qi, (qkey, _) in enumerate(QKEYS):
            qi_key = (qkey, "090-022")
            query = maps[qi_key]
            csum = np.vstack([RT.global_summary(p) for p in cand_pms])
            top, scores = RT.coarse_gate(query, cand_pms, top_m=3, kq=None,
                                         cand_summaries=csum)
            # audit 2B: scores aligned to cand_pms (gated-out < survivors)
            keep = set(int(j) for j in top)
            # recompute once more WITHOUT summaries: same result?
            top2, scores2 = RT.coarse_gate(query, cand_pms, top_m=3, kq=None)
            if not np.array_equal(top, top2):
                align_ok = False
                print(f"   MISALIGN {qkey}: {top} vs {top2}")
            surv = np.array([s for j, s in enumerate(scores)
                             if j not in keep] or [np.nan])
            for j in keep:
                if scores[j] <= (np.nanmin(surv) if surv.size else -np.inf):
                    align_ok = False
                    print(f"   SCORE-ORDER {qkey} cand {j}")
            order = np.argsort(-np.asarray(scores))
            best = None
            for ti in truth[qi]:
                rank = int(np.where(top == ti)[0][0]) + 1 if ti in top \
                    else None
                gr = int(np.where(order == ti)[0][0]) + 1
                gate_ranks.append(gr)
                if rank is not None and (best is None or rank < best):
                    best = rank
            if best is not None:
                hits += 1
        print(f"  recall {hits}/32   truth stage-1 ranks: "
              f"{sorted(gate_ranks)}  "
              f"p50={int(np.median(gate_ranks))} max={max(gate_ranks)}")
        print(f"  score alignment: {'OK' if align_ok else 'BROKEN'}")
        assert align_ok, "audit 2B alignment broken"
        assert hits >= 30, f"stage-1 recall {hits}/32 < 30"
    finally:
        RT.STAGE1_CUTOFF, RT.STAGE1_KEEP = old_cutoff, old_keep
    print(f"\nDONE {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
