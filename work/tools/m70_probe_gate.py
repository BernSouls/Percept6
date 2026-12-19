#!/usr/bin/env python3
"""[audit 2B/2C probe] Chamfer recall across query-subset sizes and under a
FORCED stage-1 summary gate (the production default at >64 stored views).

Prints, over the fit32 2-view cohorts (32 query views, 64 stored
candidates, truth = the two views of the query object), with the V1
four-channel balanced features (FEATURE_CHANNELS = CHANNELS):

  * recall@3 AND recall@6 for kq in {32, 45, 64, None}  -- stage-2 stability
    (measured honest ladder: top-3 is a constant 31/32 at every subset
    size -- cup/9 is the single known borderline miss; top-6 reaches
    32/32 at kq45/64);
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

from matching.m70 import retrieval as RT  # noqa: E402
import m70_cache as C  # noqa: E402

#: fit32 split (manifest = the frozen FIT roster; never DEV)
FIT = json.load(open(os.path.join(ROOT, "Topology",
                                  "m66_s6_fit_manifest.json")))["fit_objects"]
OBJ_CAND = list(FIT)
CANDS = [(o, v) for v in ("000-000", "045-000") for o in OBJ_CAND]
QKEYS = [(o, "090-022") for o in OBJ_CAND]

#: [honest measured ladder, V1 features, 2026-12-18] top-3 recall at every
#: subset size (zero spread -- cup/9 the single borderline miss) and the
#: top-6 ladder.  tests/test_m70_retrieval.py pins the same numbers.
EXPECT_TOP3 = {32: 31, 45: 31, 64: 31, None: 31}
EXPECT_TOP6 = {32: 31, 45: 32, 64: 32, None: 31}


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
    # ONE coarse_gate call per (query, kq); both truth views' ranks are
    # read off that single top (the old per-view helper ran the whole gate
    # twice for an identical result).
    print("\n== chamfer recall over kq (stage-2 only, no stage-1) ==")
    top3, top6, miss3 = {}, {}, {}
    for kq in (32, 45, 64, None):
        h3 = h6 = 0
        misses = []
        for qi, (qkey, _) in enumerate(QKEYS):
            top, _scores = RT.coarse_gate(maps[(qkey, "090-022")],
                                          cand_pms, top_m=6, kq=kq)
            pos = {int(j): r + 1 for r, j in enumerate(top)}
            rank = min([pos.get(ti, 99) for ti in truth[qi]] or [99])
            if rank <= 6:
                h6 += 1
            if rank <= 3:
                h3 += 1
            else:
                misses.append(qkey)
        top3[kq], top6[kq], miss3[kq] = h3, h6, misses
        print(f"  kq={kq!s:>4}: top3 {h3}/32  top6 {h6}/32  "
              f"top3-misses={misses}")
    assert top3 == EXPECT_TOP3, (top3, EXPECT_TOP3)
    assert top6 == EXPECT_TOP6, (top6, EXPECT_TOP6)

    # ---- forced stage-1 (audit 2B) -------------------------------------
    print("\n== forced stage-1 (STAGE1_CUTOFF=32 -> keep 32) ==")
    old_cutoff, old_keep = RT.STAGE1_CUTOFF, RT.STAGE1_KEEP
    RT.STAGE1_CUTOFF, RT.STAGE1_KEEP = 32, 32
    try:
        hits, gate_ranks, align_ok = 0, [], True
        for qi, (qkey, _) in enumerate(QKEYS):
            query = maps[(qkey, "090-022")]
            csum = np.vstack([RT.global_summary(p) for p in cand_pms])
            top, scores = RT.coarse_gate(query, cand_pms, top_m=3, kq=None,
                                         cand_summaries=csum)
            # audit 2B: scores aligned to cand_pms (gated-out < survivors)
            keep = set(int(j) for j in top)
            if qi < 4:
                # precomputed summaries must not change the gate
                top2, _ = RT.coarse_gate(query, cand_pms, top_m=3, kq=None)
                if not np.array_equal(top, top2):
                    align_ok = False
                    print(f"   MISALIGN {qkey}: {top} vs {top2}")
            surv = [scores[j] for j in range(len(cand_pms)) if j not in keep]
            if surv:
                floor = min(surv)
                for j in keep:
                    if scores[j] <= floor:
                        align_ok = False
                        print(f"   SCORE-ORDER {qkey} cand {j}")
            order = np.argsort(-np.asarray(scores))
            pos = {int(j): r + 1 for r, j in enumerate(top)}
            gr = min(int(np.where(order == ti)[0][0]) + 1 for ti in truth[qi])
            gate_ranks.append(gr)
            if min([pos.get(ti, 99) for ti in truth[qi]] or [99]) <= 3:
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
