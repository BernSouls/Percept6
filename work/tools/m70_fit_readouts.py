#!/usr/bin/env python3
"""[audit MUST-FIX 2] Re-fit contracts.READOUT_SCALES / READOUT_TEMPERATURE
on fit32 AFTER the signal fixes (axial chroma, extent-scaled BOUNDARY,
curvature cap).

Methodology (the documented one contracts.py carries, re-run on the fixed
readouts):

* SCALES -- per-dim population standard deviation over the fit32 readouts
  of ALL 32 FIT objects x all three fit views ({090-022, 000-000,
  045-000} = 96 views), first 100 Places per view (n = 9600, guaranteed
  >= PLACE_MIN), floor 0.05.  Label-free: no outcomes/chance/null.
* TEMPERATURES -- per channel, T_ch = mean over 400 seeded random
  cross-view place pairs per object (query 090-022 vs stored 000-000,
  seed 20261217) of mean((z_a - z_b)^2) with z = raw / the new SCALES, so
  a random pair scores e^-1 on average per channel.

Builds DIRECTLY (no m70_cache writes): contracts.py is part of
m70_code_digest, so every cached entry stamped before the scale patch is
stale anyway -- m70_warm.py re-stamps everything once contracts are final.

Writes /tmp/m70_fit32_sds.json + /tmp/m70_temperatures.json and prints
paste-ready Python literals.
"""
from __future__ import annotations

import json
import math
import os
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

import numpy as np                                                # noqa: E402

import m58_labels as LB                                           # noqa: E402

CORPUS = str(ROOT / "data" / "ETH-80-master")
SD_VIEWS = ("090-022", "000-000", "045-000")
TEMP_VIEWS = ("090-022", "000-000")     # query vs stored
N_PER_VIEW = 100                         # first-100 -> n = 96 * 100 = 9600
N_TEMP_PAIRS = 400
TEMP_SEED = 20261217
SD_FLOOR = 0.05
CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")


def _build(job):
    obj, view = job
    from matching.m70 import placemap as PM
    path = LB.image_path(CORPUS, obj, view=view)
    pm = PM.build_place_map(path, view_id="%s:%s" % (obj, view),
                            object_id=obj)
    return obj, view, pm


def main() -> None:
    fit = json.load(open(ROOT / "Topology" / "m66_s6_fit_manifest.json"))
    objs = fit["fit_objects"]
    assert len(objs) == 32, len(objs)
    jobs = [(o, v) for o in objs for v in SD_VIEWS]
    t0 = time.time()
    built = {}
    with Pool(3) as pool:
        for n, (obj, view, pm) in enumerate(pool.imap_unordered(_build, jobs),
                                            1):
            built[(obj, view)] = pm
            print(" [%d/%d] %s:%s  %.1fs" % (n, len(jobs), obj, view,
                                             time.time() - t0), flush=True)
    assert len(built) == len(jobs)

    #: dump raw readouts so a later stats bug never costs another build
    raw = {("%s:%s" % k): [[float(v) for ch in CHANNELS
                            for v in getattr(r, ch.lower())]
                           for r in pm.readouts[:N_PER_VIEW]]
           for k, pm in built.items()}
    json.dump(raw, open("/tmp/m70_fit32_readouts.json", "w"))
    print("readouts dumped: %d views" % len(raw), flush=True)

    # ---- scales ----------------------------------------------------------
    mats = []
    for key in sorted(built):
        r = built[key].readouts[:N_PER_VIEW]
        assert len(r) >= N_PER_VIEW, (key, len(r))
        mats.append(np.asarray([[v for ch in CHANNELS
                                 for v in getattr(x, ch.lower())]
                                for x in r], dtype=np.float64))
    allv = np.concatenate(mats, axis=0)           # (9600, 117) channel-major
    assert allv.shape[0] == 96 * N_PER_VIEW, allv.shape
    sds = {}
    off = 0
    dims = {"BOUNDARY": 28, "COLOUR": 54, "SURFACE": 30, "STRUCTURE": 5}
    for ch in CHANNELS:
        d = dims[ch]
        col = allv[:, off:off + d]
        off += d
        sds[ch] = [float(max(float(np.std(col[:, k])), SD_FLOOR))
                   for k in range(d)]
    json.dump(sds, open("/tmp/m70_fit32_sds.json", "w"), indent=1)

    # ---- temperatures (random same-object cross-view pairs) --------------
    rng = np.random.default_rng(TEMP_SEED)
    acc = {ch: [] for ch in CHANNELS}
    for o in objs:
        q = built[(o, TEMP_VIEWS[0])].readouts
        s = built[(o, TEMP_VIEWS[1])].readouts
        iq = rng.integers(0, len(q), size=N_TEMP_PAIRS)
        is_ = rng.integers(0, len(s), size=N_TEMP_PAIRS)
        for ch in CHANNELS:
            sd = np.asarray(sds[ch])
            zq = np.asarray([getattr(r, ch.lower()) for r in q],
                            dtype=np.float64)[iq] / sd
            zs = np.asarray([getattr(r, ch.lower()) for r in s],
                            dtype=np.float64)[is_] / sd
            acc[ch].extend(np.mean((zq - zs) ** 2, axis=1).tolist())
    temps = {ch: float(np.mean(acc[ch])) for ch in CHANNELS}
    json.dump(temps, open("/tmp/m70_temperatures.json", "w"), indent=1)

    # ---- paste-ready literals -------------------------------------------
    print("\n# ---- READOUT_SCALES (paste) ----")
    for ch in CHANNELS:
        vals = ", ".join("%.4f" % v for v in sds[ch])
        print('    "%s": (%s),' % (ch, vals))
    print("\n# ---- READOUT_TEMPERATURE (paste) ----")
    print("    " + ", ".join('"%s": %.4f' % (ch, temps[ch])
                             for ch in CHANNELS) + ",")
    print("\nn=%d  temps=%s  %.1fs" % (allv.shape[0],
                                       {k: round(v, 4) for k, v in temps.items()},
                                       time.time() - t0))


if __name__ == "__main__":
    main()
