"""M61 / STEP 6 v2 -- STAGE B (DEV), entered because Stage A passed.

4 FIXED stored views (000-000, 045-000, 066-117, 066-243) on 16 DEV objects (2 per class).
For each query object ONE query view is chosen: the never-scored view whose angular gap to its
NEAREST of the four stored views is closest to the M target (37.5 deg).  For each of the 8
shortlist candidates the query is scored against ALL FOUR stored views, so best-of-4 and the
single-view (000-000) arm are both derived from the SAME recorded pairs (the 000-000 score is a
subset re-score and therefore free).

512 alignments total (16 x 8 x 4).  Chunked by object; writes incrementally.

Usage: m61_step6_stageb.py [--tag NAME] [--start N] [--end N]
"""
from __future__ import annotations
import argparse, json, os, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))
CORPUS = ROOT / "data" / "ETH-80-master"
STORED = ("000-000", "045-000", "066-117", "066-243")
M_TARGET = 37.5


def _free_mb() -> int:
    try:
        with open("/proc/meminfo") as fh:
            for ln in fh:
                if ln.startswith("MemAvailable"):
                    return int(ln.split()[1]) // 1024
    except OSError:
        pass
    return 0


def obj_views(obj: str):
    """Every view label present for an object, excluding the -map files."""
    cls, inst = obj.split("/")
    base = os.path.join(str(CORPUS), str({"apple":1,"car":2,"cow":3,"cup":4,
                                          "dog":5,"horse":6,"pear":7,"tomato":8}[cls]), inst)
    out = []
    for h in os.listdir(base):
        if h.endswith("-map.png") or not h.endswith(".png"):
            continue
        rest = h[:-4]
        #: filename is <prefix><inst>-<az>-<el>.png
        parts = rest.rsplit("-", 2)
        if len(parts) == 3:
            out.append("%s-%s" % (parts[1], parts[2]))
    return sorted(out)


def pick_query_view(obj: str):
    import m58_labels as LB
    vs = [v for v in obj_views(obj) if v not in STORED]
    best = None
    for v in vs:
        gaps = [LB.view_gap(v, s) for s in STORED]
        nearest = min(gaps)
        d = abs(nearest - M_TARGET)
        if best is None or d < best[0]:
            best = (d, v, nearest)
    return best[1], best[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="a")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=16)
    ap.add_argument("--split", default="dev")
    a = ap.parse_args()

    sys.path.insert(0, str(ROOT / "Topology"))
    import m58_labels as LB
    import guard
    guard.activate()
    sys.path.insert(0, str(ROOT / "work" / "tools"))
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching import joint_mcs as J

    if a.split == "dev":
        dev = list(LB.split_queries("dev"))
    else:
        _smap = json.load(open(ROOT / "Topology" / "m61_split.json"))["split"]
        dev = sorted(k for k, v in _smap.items() if v == a.split)
    #: 2 per class -> 16 objects
    bycls = defaultdict(list)
    for q in dev:
        bycls[LB.object_of(q).split("/")[0]].append(q)
    objs = []
    for c in sorted(bycls):
        objs.extend(bycls[c][:2])
    objs = objs[a.start:a.end]
    npairs = len(objs) * 8 * 4
    print("STEP 6 Stage B: %d objects x 8 cands x 4 views = %d alignments (rows %d..%d)"
          % (len(objs), npairs, a.start, a.end), flush=True)
    print("  stored views: %s" % (STORED,), flush=True)
    print("  free memory: %d MB" % _free_mb(), flush=True)

    out = ROOT / "Topology" / ("m61_step6_stageb_%s.json" % a.tag)
    rows, t0 = [], time.time()
    for on, obj in enumerate(objs, 1):
        qv, nearest_gap = pick_query_view(obj)
        qp = LB.image_path(CORPUS, obj, view=qv)
        qobj = LB.object_of(obj)
        for c in LB.shortlist(obj, 8):
            is_truth = LB.object_of(c) == qobj
            for sv in STORED:
                cp = LB.image_path(CORPUS, c, view=sv)
                rec = {"query": obj, "cand": c, "query_view": qv, "stored_view": sv,
                       "is_truth": is_truth, "nearest_gap": nearest_gap}
                if os.path.realpath(qp) == os.path.realpath(cp):
                    rec["rejected"] = "identical_image"
                    rows.append(rec)
                    continue
                saved = (P.MATCH_CORRESPONDENCE, P.MATCH_CORRESPONDENCE_CHARGE,
                         P.PLACEMENT_SCORE_EVIDENCE, P.PLACEMENT_SCORE_WEIGHT)
                P.MATCH_CORRESPONDENCE, P.MATCH_CORRESPONDENCE_CHARGE = True, "off"
                P.PLACEMENT_SCORE_EVIDENCE, P.PLACEMENT_SCORE_WEIGHT = True, 0.0
                try:
                    FE.apply_recipe(); FE.clear_cells()
                    qimg, qg, _ = FE.cell(qp, "m22pair")
                    cimg, cg, _ = FE.cell(cp, "m22pair")
                    ga, gb = PJ.places_only(qg.subgraph), PJ.places_only(cg.subgraph)
                    res = J.joint_mcs(ga, gb, qg.sigs, cg.sigs, placement_images=(qimg, cimg))
                    tr = (getattr(res, "scorer_record", None) or {}).get("terms") or {}
                    rec.update({"score": float(res.score_shipped),
                                "n_mapped": len(res.mapping),
                                "node_query": tr.get("node_query"),
                                "node_stored": tr.get("node_stored"),
                                "edge": tr.get("edge"), "place": tr.get("place")})
                except Exception as e:
                    rec["error"] = "%s: %s" % (type(e).__name__, e)
                finally:
                    (P.MATCH_CORRESPONDENCE, P.MATCH_CORRESPONDENCE_CHARGE,
                     P.PLACEMENT_SCORE_EVIDENCE, P.PLACEMENT_SCORE_WEIGHT) = saved
                    try:
                        FE.clear_cells()
                    except Exception:
                        pass
                rows.append(rec)
        out.write_text(json.dumps({"tag": a.tag, "rows": rows,
                                   "sec": round(time.time() - t0, 1)}, indent=1))
        print("  [%d/%d] %-9s qv %s nearest_gap %.1f  %.0f s"
              % (on, len(objs), obj, qv, nearest_gap, time.time() - t0), flush=True)
    print("wrote %s (%.0f s, %d alignments)" % (out, time.time() - t0, len(rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
