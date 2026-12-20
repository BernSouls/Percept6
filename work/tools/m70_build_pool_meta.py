"""Build the fit32 test-matched pool metadata for m70_llr_fit.py.

PURE fit32 builder: zero dev16, zero CONFIRM.  It loads fit32 objects only,
splits the 32 sorted objects into two disjoint halves (fold 0 / fold 1),
and builds queries across tilt families 000 / 035 / 045 / 066.  For each
query it runs ``RT.coarse_gate`` against the same-fold library (the 4
stored views, excluding the query view itself), and records the top gate
candidates with their scores.  The query view is absent from the query
object's own library, and no candidate has the identical view (va == vb).

Writes ``Topology/m70_fit32_pool_meta.json`` for:
  work/tools/m70_llr_fit.py --pair-mode test_matched \
      --pool-meta Topology/m70_fit32_pool_meta.json

Requires ETH-80 and the m70 map cache for the chosen query views.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import numpy as np                                                # noqa: E402

import parameters as P                                            # noqa: E402
P.MATCH_M70_ENABLED = True

import m58_labels as LB                                           # noqa: E402
import m70_cache as MC                                            # noqa: E402
import m70_llr_fit as FIT                                         # noqa: E402
from matching.m70 import retrieval as RT                          # noqa: E402

CORPUS = str(ROOT / "data" / "ETH-80-master")
OUT = ROOT / "Topology" / "m70_fit32_pool_meta.json"
STORED_VIEWS = ("000-000", "045-000", "066-117", "066-243")
#: Held-out query views across the four tilt families.  Tilt 000 has only
#: 000-000 on the ETH-80 grid, so it is held out of the query object's
#: library; the other tilts use non-stored grid views.
QUERY_VIEWS_BY_TILT = {
    "000": ("000-000",),
    "035": ("035-045", "035-135"),
    "045": ("045-090", "045-180"),
    "066": ("066-063", "066-153"),
}
TILTS = ("000", "035", "045", "066")


def _fold_split(fit_objs):
    objs = sorted(set(str(o) for o in fit_objs))
    if len(objs) != 32:
        raise SystemExit("fit32 must have 32 objects, got %d" % len(objs))
    half = len(objs) // 2
    folds = {o: (0 if i < half else 1) for i, o in enumerate(objs)}
    fold_objs = {0: [o for o in objs if folds[o] == 0],
                 1: [o for o in objs if folds[o] == 1]}
    assert set(fold_objs[0]).isdisjoint(fold_objs[1])
    return objs, folds, fold_objs


def _planned_queries(fit_objs, query_views_by_tilt=None):
    """One query per (object, tilt), rotating variant views per object."""
    qv_map = query_views_by_tilt or QUERY_VIEWS_BY_TILT
    out = []
    for idx, obj in enumerate(fit_objs):
        for tilt in TILTS:
            views = tuple(qv_map.get(tilt) or ())
            if not views:
                continue
            qv = views[idx % len(views)]
            out.append((obj, qv, tilt))
    return out


def _cap_queries(queries, folds, max_queries):
    """Stratified cap across (tilt, fold) so both folds stay represented."""
    if max_queries is None or len(queries) <= int(max_queries):
        return list(queries)
    buckets = {}
    for obj, qv, tilt in queries:
        buckets.setdefault((tilt, folds[obj]), []).append((obj, qv, tilt))
    keys = sorted(buckets)
    idx = {k: 0 for k in keys}
    keep = []
    while len(keep) < int(max_queries):
        grew = False
        for k in keys:
            if idx[k] < len(buckets[k]):
                keep.append(buckets[k][idx[k]])
                idx[k] += 1
                grew = True
                if len(keep) >= int(max_queries):
                    break
        if not grew:
            break
    return keep


def _check_no_forbidden(fit_objs, folds, queries, forbidden):
    fit_set = set(fit_objs)
    if fit_set & set(forbidden):
        raise SystemExit("fit32 overlaps dev16/CONFIRM: %s"
                         % sorted(fit_set & set(forbidden)))
    for obj, qv, tilt in queries:
        if obj not in fit_set or obj in forbidden:
            raise SystemExit("non-fit32/forbidden query object %r" % obj)
        if folds[obj] not in (0, 1):
            raise SystemExit("bad fold for %r" % obj)
    return True


def build_pool_meta(fit_objs, *, forbidden=None, query_views_by_tilt=None,
                    max_queries=None, candidate_limit=8,
                    negatives_per_query=8, pool_mode="point",
                    frame_mode="radial", load_map_fn=None,
                    coarse_gate_fn=None, log=print):
    """Return the metadata dict.  Pure function of fit32 + loaders."""
    fit_objs = sorted(set(str(o) for o in fit_objs))
    objs, folds, fold_objs = _fold_split(fit_objs)
    forbidden = set(str(x) for x in (forbidden or []))
    queries_planned = _cap_queries(
        _planned_queries(objs, query_views_by_tilt), folds, max_queries)
    _check_no_forbidden(objs, folds, queries_planned, forbidden)
    load_map_fn = load_map_fn or (lambda obj, view: MC.load_map(
        LB.image_path(CORPUS, obj, view=view),
        "%s:%s" % (obj, view), obj,
        pool_mode=pool_mode, frame_mode=frame_mode))
    coarse_gate_fn = coarse_gate_fn or RT.coarse_gate
    cache = {}

    def _map(obj, view):
        key = (obj, view)
        if key not in cache:
            cache[key] = load_map_fn(obj, view)
        return cache[key]

    queries = []
    for obj, qv, tilt in queries_planned:
        fold = folds[obj]
        same_fold = fold_objs[fold]
        #: query object's library excludes qv; query view absent for it.
        lib = [[lo, lv] for lo in same_fold for lv in STORED_VIEWS
               if not (lo == obj and lv == qv)]
        cand_specs = [(lo, lv) for lo in same_fold for lv in STORED_VIEWS
                      if lv != qv]
        qpm = _map(obj, qv)
        cand_pms = [_map(lo, lv) for lo, lv in cand_specs]
        top, scores = coarse_gate_fn(qpm, cand_pms,
                                     top_m=len(cand_pms))
        top = [int(j) for j in np.asarray(top).tolist()]
        scores = np.asarray(scores, dtype=np.float64)
        chosen = []
        seen = set()
        for j in top:
            if j < 0 or j >= len(cand_specs):
                continue
            co, cv = cand_specs[j]
            if co == obj or cv == qv or co in forbidden:
                continue
            if (co, cv) in seen:
                continue
            seen.add((co, cv))
            chosen.append([co, cv, float(scores[j])])
            if len(chosen) >= int(candidate_limit):
                break
        #: ensure the gate list also offers the best same-class sibling
        cls = FIT._class_of(obj)
        if not any(FIT._class_of(row[0]) == cls for row in chosen):
            for j in top:
                if j < 0 or j >= len(cand_specs):
                    continue
                co, cv = cand_specs[j]
                if (co == obj or cv == qv or co in forbidden
                        or (co, cv) in seen):
                    continue
                if FIT._class_of(co) == cls:
                    chosen.append([co, cv, float(scores[j])])
                    break
        if not chosen:
            log("  skip %s@%s: no gate candidates" % (obj, qv))
            continue
        queries.append({"object": obj, "view": qv, "tilt": tilt,
                        "library": lib, "gate_candidates": chosen})

    counts_tilt = {t: 0 for t in TILTS}
    counts_fold = {"0": 0, "1": 0}
    for q in queries:
        counts_tilt[q["tilt"]] = counts_tilt.get(q["tilt"], 0) + 1
        counts_fold[str(folds[q["object"]])] += 1
    return {
        "schema": "m70-fit32-pool-meta-v1",
        "source": "fit32 only; zero dev16 / zero CONFIRM",
        "fit_objects": objs,
        "folds": {o: int(folds[o]) for o in objs},
        "stored_views": list(STORED_VIEWS),
        "query_views_by_tilt": {t: list(v) for t, v in
                                (query_views_by_tilt or
                                 QUERY_VIEWS_BY_TILT).items()},
        "negatives_per_query": int(negatives_per_query),
        "pool_mode": pool_mode, "frame_mode": frame_mode,
        "zero_dev16": True, "zero_confirm": True,
        "forbidden_checked": len(forbidden),
        "counts": {"queries": len(queries), "by_tilt": counts_tilt,
                   "by_fold": counts_fold},
        "queries": queries,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--max-queries", type=int, default=None)
    ap.add_argument("--candidate-limit", type=int, default=8)
    ap.add_argument("--negatives-per-query", type=int, default=8)
    ap.add_argument("--pool-mode", default="point",
                    choices=("point", "area"))
    ap.add_argument("--frame-mode", default="radial",
                    choices=("radial", "polarity_gated"))
    args = ap.parse_args(argv)
    fit_objs = FIT.fit_objects()
    forbidden = FIT._forbidden_objects()
    t0 = time.time()
    meta = build_pool_meta(
        fit_objs, forbidden=forbidden, max_queries=args.max_queries,
        candidate_limit=args.candidate_limit,
        negatives_per_query=args.negatives_per_query,
        pool_mode=args.pool_mode, frame_mode=args.frame_mode)
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n",
                   encoding="utf-8")
    os.replace(tmp, out)
    c = meta["counts"]
    print("m70_build_pool_meta: %d queries, %.1fs" % (c["queries"],
                                                      time.time() - t0))
    print("  by_tilt=%s by_fold=%s" % (json.dumps(c["by_tilt"], sort_keys=True),
                                       json.dumps(c["by_fold"], sort_keys=True)))
    print("  fit32_only=True zero_dev16=True zero_confirm=True "
          "(forbidden checked: %d)" % meta["forbidden_checked"])
    print("wrote", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
