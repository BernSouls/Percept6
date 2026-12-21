"""Pre-build ALL ChannelGeometry caches the M70 audit runs need (parallel).

Covers: fit32 x Item-6 views, res16 true-unseen x Item-6 views, dev16 x
4 STORED_VIEWS, dev16 @066-063, and the m61 dev16 multi-angle query views
-- so m70_llr_fit / m70_dev_diag / m70_dev_eval only pay for match_pair.
"""
from __future__ import annotations

import json
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import parameters as P                                            # noqa: E402
P.MATCH_M70_ENABLED = True

import m58_labels as LB                                           # noqa: E402
import m70_cache as MC                                            # noqa: E402

CORPUS = str(ROOT / "data" / "ETH-80-master")
ITEM6_VIEWS = ("090-022", "000-000", "045-000")
STORED_VIEWS = ("000-000", "045-000", "066-117", "066-243")


def dev16() -> list:
    """[M8] canonical dev16 list from the committed JSON manifest."""
    doc = json.loads((ROOT / "Topology" / "m70_dev16_manifest.json").read_text())
    assert doc.get("schema") == "m70-dev16-manifest-v1", doc.get("schema")
    objs = list(doc["dev_objects"])
    assert len(objs) == 16 and len(set(objs)) == 16, objs
    return objs

def _one(args):
    o, v = args
    t0 = time.time()
    try:
        MC.load_geoms(LB.image_path(CORPUS, o, view=v), "%s:%s" % (o, v), o)
        return "%s:%s ok %.0fs" % (o, v, time.time() - t0)
    except Exception as e:
        return "%s:%s FAIL %s: %s" % (o, v, type(e).__name__, e)


def main():
    fit = sorted(json.loads((ROOT / "Topology" / "m66_s6_fit_manifest.json")
                            .read_text())["fit_objects"])
    res16 = sorted(set(json.loads((ROOT / "Topology" / "m58_null_reserved.json")
                                  .read_text())["residual"]))
    unseen = sorted(set(res16) - set(fit))
    dev = dev16()
    m61 = json.loads((ROOT / "Topology" / "m61_r2_views_dev.json").read_text())
    m61_views, seen = [], set()
    for row in m61["rows"]:
        key = (row["query"], row["query_view"])
        if row["query"] in set(dev) and key not in seen:
            m61_views.append(key)
            seen.add(key)

    jobs = ([(o, v) for o in fit for v in ITEM6_VIEWS]
            + [(o, v) for o in unseen for v in ITEM6_VIEWS]
            + [(o, v) for o in dev for v in STORED_VIEWS]
            + [(o, "066-063") for o in dev]
            + list(m61_views))
    if "--devfit" in sys.argv:
        #: M70 true-qweight work only needs fit32 Item-6 + dev16 (skip res16).
        jobs = ([(o, v) for o in fit for v in ITEM6_VIEWS]
                + [(o, v) for o in dev for v in STORED_VIEWS]
                + [(o, "066-063") for o in dev]
                + list(m61_views))
    jobs = sorted(set(jobs))
    print("geoms: %d distinct (obj, view)" % len(jobs), flush=True)
    #: Pool(3) OOM-killed this 3939MB sandbox in the OOM death-loop era; 2 max.
    with Pool(2) as pool:
        for i, line in enumerate(pool.imap_unordered(_one, jobs), 1):
            print(" [%d/%d] %s" % (i, len(jobs), line), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
