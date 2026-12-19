"""[M70 tooling] warm the provenance-verified map cache (audit 2A/2E).

Builds every PlaceMap the Sections 1+2 validation needs, through
``m70_cache.load_map`` so each entry is stamped with ``provenance()``:

* fit32: 32 objects x {090-022, 000-000, 045-000}  (Item-5 gate + stability
  + forced stage-1 tests);
* dev16: queries at the m65 protocol view 066-063 for all 16 objects plus
  each object's m61_r2_views_dev query view (multi-angle, audit 2E), and the
  realistic Item-7 stored library 4 STORED_VIEWS x 16 objects.

Run with MATCH_M70_ENABLED=1 so the stamped flag_digest matches the tests.
Splits the work across --workers processes (default 3); sequential per
worker.  Idempotent: provenance-verified hits load in milliseconds.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

os.environ.setdefault("MATCH_M70_ENABLED", "1")
import parameters as P                                            # noqa: E402
P.MATCH_M70_ENABLED = True

import m58_labels as LB                                           # noqa: E402
import m70_cache as MC                                            # noqa: E402

CORPUS = str(ROOT / "data" / "ETH-80-master")
STORED_VIEWS = ("000-000", "045-000", "066-117", "066-243")       # m65 Item-7
QUERY_VIEW = "066-063"                                            # m65 protocol


def dev16() -> list:
    """[M8] canonical dev16 list from the committed JSON manifest."""
    doc = json.loads((ROOT / "Topology" / "m70_dev16_manifest.json").read_text())
    assert doc.get("schema") == "m70-dev16-manifest-v1", doc.get("schema")
    objs = list(doc["dev_objects"])
    assert len(objs) == 16 and len(set(objs)) == 16, objs
    return objs

def jobs() -> list:
    out = []
    fit = json.load(open(ROOT / "Topology" / "m66_s6_fit_manifest.json"))
    for obj in fit["fit_objects"]:
        for view in ("090-022", "000-000", "045-000"):
            out.append((obj, view))
    dev = set(dev16())
    seen = set()
    for obj in sorted(dev):
        for view in (QUERY_VIEW,):
            out.append((obj, view))
            seen.add((obj, view))
    #: m61 multi-angle query views for dev16 objects
    m61 = json.load(open(ROOT / "Topology" / "m61_r2_views_dev.json"))
    for row in m61["rows"]:
        key = (row["query"], row["query_view"])
        if row["query"] in dev and key not in seen:
            out.append(key)
            seen.add(key)
    for obj in sorted(dev):
        for view in STORED_VIEWS:
            if (obj, view) not in seen:
                out.append((obj, view))
                seen.add((obj, view))
    return out


def build_one(job):                                                # pragma: no cover
    obj, view = job
    path = LB.image_path(CORPUS, obj, view=view)
    t0 = time.time()
    MC.load_map(path, "%s:%s" % (obj, view), obj)
    return "%s:%s %.1fs" % (obj, view, time.time() - t0)


def main() -> int:                                                 # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    js = jobs()
    print("warm: %d maps, %d workers" % (len(js), args.workers), flush=True)
    t0 = time.time()
    done = 0
    if args.workers <= 1:
        for j in js:
            print(" ", build_one(j), flush=True)
            done += 1
    else:
        with Pool(args.workers) as pool:
            for line in pool.imap_unordered(build_one, js):
                done += 1
                print(" [%d/%d] %s" % (done, len(js), line), flush=True)
    print("warm DONE: %d maps in %.0fs" % (done, time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
