"""Pre-build PlaceMaps for the res16 TRUE-UNSEEN objects (parallel).

The Item-6 res16 check scores fitted fit32 curves on cross pairs among
res16 residual objects EXCLUDING the 16 that overlap fit32; those maps
are not part of m70_warm's 188.  Builds them with N workers so
m70_llr_fit does not serially rebuild ~96 maps mid-run.
"""
from __future__ import annotations
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "work" / "tools"))
import parameters as P
P.MATCH_M70_ENABLED = True
import m58_labels as LB, m70_cache as MC
CORPUS = str(ROOT / "data" / "ETH-80-master")
VIEWS = ("090-022", "000-000", "045-000")

def _one(args):
    o, v = args
    t0 = time.time()
    try:
        MC.load_map(LB.image_path(CORPUS, o, view=v), "%s:%s" % (o, v), o)
        return "%s:%s ok %.0fs" % (o, v, time.time() - t0)
    except Exception as e:
        return "%s:%s FAIL %s: %s" % (o, v, type(e).__name__, e)

def main():
    res16 = sorted(set(json.loads(
        (ROOT / "Topology" / "m58_null_reserved.json").read_text())["residual"]))
    fit = set(json.loads(
        (ROOT / "Topology" / "m66_s6_fit_manifest.json").read_text())["fit_objects"])
    unseen = sorted(set(res16) - fit)
    assert len(res16) - len(unseen) == 16, (len(res16), len(unseen))
    jobs = [(o, v) for o in unseen for v in VIEWS]
    print("res16 unseen: %d objects, %d maps" % (len(unseen), len(jobs)), flush=True)
    with Pool(3) as pool:
        for i, line in enumerate(pool.imap_unordered(_one, jobs), 1):
            print(" [%d/%d] %s" % (i, len(jobs), line), flush=True)
    print("done", flush=True)

if __name__ == "__main__":
    main()
