"""M63-B / STAGE E -- Stage B second look (best-of-4 + single-view) on the FIXED kernel.

Same experiment as M62 M5 Stage B (16 CONFIRM objects x 8 candidates x 4 stored views = 512
alignments), re-run on the CURRENT (fixed) kernel so best-of-4 vs single-view is a true second
look. Writes Topology/m63_stagee_stageb_<tag>.json (atomic per object, resumable by tag+object).

Chunked by object: --start / --end bound the object index range (16 CONFIRM objects, 2 per
class). One chunk per launch (8 objects = 4 h projected).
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


def _atomic_write(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="a")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=8)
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
    print("M63-B Stage E Stage B (fixed kernel): %d objects x 8 cands x 4 views = %d alignments (objs %d..%d)"
          % (len(objs), npairs, a.start, a.end), flush=True)
    print("  stored views: %s ; place wired (M62Harness, fixed kernel)" % (STORED,), flush=True)
    with open("/proc/meminfo") as _f:
        for line in _f:
            if line.startswith("MemAvailable:"):
                print("  free memory before: %.0f MB" % (float(line.split()[1]) / 1024.0), flush=True)
                break

    out = ROOT / "Topology" / ("m63_stagee_stageb_%s.json" % a.tag)
    rows = []
    done_objs = set()
    if out.exists():
        try:
            prev = json.load(open(out))
            done_objs = {r["query"] for r in prev.get("rows", [])}
            rows = list(prev.get("rows", []))
            if done_objs:
                print("  RESUME: %d objects (%d rows) already done, skipping" % (len(done_objs), len(rows)), flush=True)
        except Exception as e:
            print("  (could not read previous: %s; starting fresh)" % e, flush=True)

    t0 = time.time()
    h = M62Harness(matcher="on", charge="off")
    for on, obj in enumerate(objs, 1):
        if obj in done_objs:
            continue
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
        _atomic_write(out, {"tag": a.tag, "rows": rows,
                            "sec": round(time.time() - t0, 1),
                            "config": config_block("on", "off", True, {})})
        print("  [%d/%d] %-9s qv %s nearest_gap %.1f  %.0f s"
              % (on, len(objs), obj, qv, nearest_gap, time.time() - t0), flush=True)

    elapsed = time.time() - t0
    _atomic_write(out, {"tag": a.tag, "rows": rows, "sec": round(elapsed, 1),
                        "config": config_block("on", "off", True, {})})
    print("  chunk complete: %d objects, %d alignments in %.0f s" % (len(objs) - len([o for o in objs if o in done_objs]), len(rows), elapsed), flush=True)
    print("wrote %s (%.0f s, %d alignments)" % (out, elapsed, len(rows)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
