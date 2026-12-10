"""M62 / M5 second half -- STAGE B on 16 CONFIRM objects (best-of-4 stored views).

The M61 Stage B experiment, re-run on CONFIRM with the FIXED instrument (M62Harness, place
wired). 4 FIXED stored views (000-000, 045-000, 066-117, 066-243) on 16 CONFIRM objects (2 per
class). For each query object ONE query view is chosen (the never-scored view whose gap to its
nearest of the four stored views is closest to the M target 37.5 deg). For each of the 8
shortlist candidates the query is scored against ALL FOUR stored views through the M62Harness,
so best-of-4 and the single-view (000-000) arm come from the SAME recorded pairs.

512 alignments total (16 x 8 x 4). Chunked by object; writes incrementally.

Usage: m62_m5_stageb.py [--tag NAME] [--start N] [--end N]
"""
from __future__ import annotations
import argparse, json, os, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "work" / "tools"))
CORPUS = ROOT / "data" / "ETH-80-master"
STORED = ("000-000", "045-000", "066-117", "066-243")
M_TARGET = 37.5


def obj_views(obj: str):
    cls, inst = obj.split("/")
    base = os.path.join(str(CORPUS), str({"apple":1,"car":2,"cow":3,"cup":4,
                                          "dog":5,"horse":6,"pear":7,"tomato":8}[cls]), inst)
    out = []
    for h in os.listdir(base):
        if h.endswith("-map.png") or not h.endswith(".png"):
            continue
        rest = h[:-4]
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
    a = ap.parse_args()

    sys.path.insert(0, str(ROOT / "Topology"))
    import guard
    guard.activate()
    sys.path.insert(0, str(ROOT / "work" / "tools"))
    import m58_labels as LB
    from m62_harness import M62Harness, config_block

    _smap = json.load(open(ROOT / "Topology" / "m61_split.json"))["split"]
    conf = sorted(k for k, v in _smap.items() if v == "confirm")
    bycls = defaultdict(list)
    for q in conf:
        bycls[LB.object_of(q).split("/")[0]].append(q)
    objs = []
    for c in sorted(bycls):
        objs.extend(bycls[c][:2])
    objs = objs[a.start:a.end]
    npairs = len(objs) * 8 * 4
    print("M5 Stage B (CONFIRM): %d objects x 8 cands x 4 views = %d alignments (rows %d..%d)"
          % (len(objs), npairs, a.start, a.end), flush=True)
    print("  stored views: %s ; place wired (M62Harness)" % (STORED,), flush=True)

    out = ROOT / "Topology" / ("m62_m5_stageb_%s.json" % a.tag)
    rows, t0 = [], time.time()
    h = M62Harness(matcher="on", charge="off")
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
                r = h.score_pair(qp, cp)
                if "error" in r or "rejected" in r:
                    rec["error"] = r.get("error") or r.get("rejected")
                else:
                    rec.update({"score": float(r["score"]), "score_off": r.get("score_off"),
                                "n_mapped": r.get("n_mapped"),
                                "node_query": r.get("node_query"),
                                "node_stored": r.get("node_stored"),
                                "edge": r.get("edge"), "place": r.get("place")})
                rows.append(rec)
        out.write_text(json.dumps({"tag": a.tag, "rows": rows,
                                   "sec": round(time.time() - t0, 1),
                                   "config": config_block("on", "off", True, {})}, indent=1))
        print("  [%d/%d] %-9s qv %s nearest_gap %.1f  %.0f s"
              % (on, len(objs), obj, qv, nearest_gap, time.time() - t0), flush=True)
    print("wrote %s (%.0f s, %d alignments)" % (out, time.time() - t0, len(rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
