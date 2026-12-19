#!/usr/bin/env python3
"""[audit MUST-FIX 2] Re-fit contracts.READOUT_SCALES / READOUT_TEMPERATURE
on fit32 AFTER the signal fixes (axial chroma, extent-scaled BOUNDARY,
curvature cap).

Methodology (the documented one contracts.py carries, re-run on the fixed
readouts):

* SCALES -- per-dim population standard deviation over the fit32 readouts
  of ALL 32 FIT objects x all three fit views ({090-022, 000-000,
  045-000} = 96 views), first 100 Places per view (n = 9600, guaranteed
  >= PLACE_MIN), generic floor 0.05.  [v2.1] bounded/sparse flag slots use
  EXPLICIT physical floors instead (contracts.READOUT_SCALE_FLOORS):
  BOUNDARY 24/25 corner/junction -> 0.25, BOUNDARY 26 signed ownership ->
  0.5, BOUNDARY 28/29 T-junction / 3D-vertex presence -> 0.25,
  BOUNDARY 30 termination presence -> 0.25, BOUNDARY 31..38 orientation
  energy bins -> 0.10, SURFACE 26 mean activity -> 0.25, SURFACE 30
  shading magnitude -> 0.25, SURFACE 31..32 shading direction cos/sin ->
  0.5, STRUCTURE 3 local landmark density -> 0.25.
  Label-free: no outcomes/chance/null.  [M11 / v2] ``--all-places`` uses
  ALL Places of each view instead of the first-100 salience subset --
  runtime matching uses up to 200 Places per view, so the all-Places
  refit closes the subset mismatch.  Default stays first-100 for backward
  comparability; Arena should refit with ``--all-places`` and paste the
  new literals.
* TEMPERATURES -- [v2.1] calibrated for the DEFAULT per-dim kernel
  mean_d exp(-dz_d^2 / T_ch): per channel, T_ch is solved by bisection so
  the mean over 400 seeded random cross-view place pairs per object
  (query 090-022 vs stored 000-000, seed 20261217) of mean_d
  exp(-dz_d^2 / T_ch) equals e^-1 (the random-pair agreement stays
  calibrated at e^-1).  z = raw / the new SCALES.  The legacy
  exp(-mean dz^2/T) would use T_legacy = mean random-pair dz^2; it is
  also written to /tmp/m70_temperatures_legacy.json for reference.

[v2 Arena] CLI flags: --pool-mode point|area, --frame-mode
radial|polarity_gated, --all-places (off by default).  Map building is
passed the same pool_mode/frame_mode as runtime tools so the refit is
apples-to-apples.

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
#: [v2.1] explicit physical floors for bounded/sparse slots (kept in sync
#: with contracts.READOUT_SCALE_FLOORS; m70_patch_contracts validates both).
SCALE_FLOORS = {
    "BOUNDARY": {24: 0.25, 25: 0.25, 26: 0.50, 28: 0.25, 29: 0.25,
                 30: 0.25, 31: 0.10, 32: 0.10, 33: 0.10, 34: 0.10,
                 35: 0.10, 36: 0.10, 37: 0.10, 38: 0.10},
    "COLOUR": {},
    "SURFACE": {26: 0.25, 30: 0.25, 31: 0.50, 32: 0.50},
    "STRUCTURE": {3: 0.25},
}
TEMP_TARGET = math.exp(-1.0)
CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")
POOL_MODES = ("point", "area")
FRAME_MODES = ("radial", "polarity_gated")


def _parse(argv):
    cfg = {"pool_mode": "point", "frame_mode": "radial", "all_places": False}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--pool-mode", "--frame-mode") and i + 1 < len(argv):
            key = a[2:].replace("-", "_")
            v = argv[i + 1]
            allowed = POOL_MODES if key == "pool_mode" else FRAME_MODES
            if v not in allowed:
                raise SystemExit("bad value for %s: %r" % (a, v))
            cfg[key] = v
            i += 2
            continue
        if a == "--all-places":
            cfg["all_places"] = True
        i += 1
    return cfg


def _build(job):
    obj, view, pool_mode, frame_mode = job
    from matching.m70 import placemap as PM
    path = LB.image_path(CORPUS, obj, view=view)
    pm = PM.build_place_map(path, view_id="%s:%s" % (obj, view),
                            object_id=obj, pool_mode=pool_mode,
                            frame_mode=frame_mode)
    return obj, view, pm


def main() -> None:
    cfg = _parse(sys.argv[1:])
    n_per_view = None if cfg["all_places"] else N_PER_VIEW
    print("readouts refit: pool_mode=%s frame_mode=%s places=%s"
          % (cfg["pool_mode"], cfg["frame_mode"],
             "ALL" if n_per_view is None else "first-%d" % n_per_view),
          flush=True)
    fit = json.load(open(ROOT / "Topology" / "m66_s6_fit_manifest.json"))
    objs = fit["fit_objects"]
    assert len(objs) == 32, len(objs)
    jobs = [(o, v, cfg["pool_mode"], cfg["frame_mode"])
            for o in objs for v in SD_VIEWS]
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
                           for r in (pm.readouts if n_per_view is None
                                     else pm.readouts[:n_per_view])]
           for k, pm in built.items()}
    json.dump(raw, open("/tmp/m70_fit32_readouts.json", "w"))
    print("readouts dumped: %d views" % len(raw), flush=True)

    # ---- scales ----------------------------------------------------------
    mats = []
    n_total = 0
    for key in sorted(built):
        r = (built[key].readouts if n_per_view is None
             else built[key].readouts[:n_per_view])
        if n_per_view is not None:
            assert len(r) >= n_per_view, (key, len(r))
        assert len(r) > 0, key
        n_total += len(r)
        mats.append(np.asarray([[v for ch in CHANNELS
                                 for v in getattr(x, ch.lower())]
                                for x in r], dtype=np.float64))
    allv = np.concatenate(mats, axis=0)           # (n_total, 122) channel-major
    #: v2.2: 39 + 57 + 33 + 5 = 134 (see contracts.READOUT_DIMS)
    if n_per_view is not None:
        assert allv.shape[0] == 96 * n_per_view, allv.shape
    sds = {}
    off = 0
    dims = {"BOUNDARY": 39, "COLOUR": 57, "SURFACE": 33, "STRUCTURE": 5}
    for ch in CHANNELS:
        d = dims[ch]
        col = allv[:, off:off + d]
        off += d
        floors = SCALE_FLOORS.get(ch, {})
        sds[ch] = [float(max(float(np.std(col[:, k])),
                             float(floors.get(k, SD_FLOOR))))
                   for k in range(d)]
    json.dump(sds, open("/tmp/m70_fit32_sds.json", "w"), indent=1)

    # ---- temperatures (random same-object cross-view pairs) --------------
    #: [v2.1] accumulate PER-DIMENSION squared z-differences; solve T so
    #: the mean per-dim kernel agreement mean_d exp(-dz_d^2/T) == e^-1.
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
            acc[ch].append((zq - zs) ** 2)
    temps = {}
    temps_legacy = {}
    for ch in CHANNELS:
        D = np.concatenate(acc[ch], axis=0)          # (N_pairs, dim)
        temps_legacy[ch] = float(D.mean())
        target = TEMP_TARGET

        def _mean_agr(T: float) -> float:
            return float(np.mean(np.exp(-D / max(T, 1e-12))))

        lo, hi = 1e-4, 1e4
        if _mean_agr(lo) > target:
            T_star = lo
        elif _mean_agr(hi) < target:
            T_star = hi
        else:
            for _ in range(80):                     # monotone in T
                mid = math.sqrt(lo * hi)
                if _mean_agr(mid) < target:
                    lo = mid
                else:
                    hi = mid
            T_star = math.sqrt(lo * hi)
        temps[ch] = float(T_star)
        print("  T[%s] per_dim=%.4f (mean agr=%.4f) legacy=%.4f"
              % (ch, temps[ch], _mean_agr(temps[ch]), temps_legacy[ch]),
              flush=True)
    json.dump(temps, open("/tmp/m70_temperatures.json", "w"), indent=1)
    json.dump(temps_legacy, open("/tmp/m70_temperatures_legacy.json", "w"),
              indent=1)

    # ---- paste-ready literals -------------------------------------------
    print("\n# ---- READOUT_SCALES (paste) ----")
    for ch in CHANNELS:
        vals = ", ".join("%.4f" % v for v in sds[ch])
        print('    "%s": (%s),' % (ch, vals))
    print("\n# ---- READOUT_TEMPERATURE (paste) ----")
    print("    " + ", ".join('"%s": %.4f' % (ch, temps[ch])
                             for ch in CHANNELS) + ",")
    meta = {
        "n_total": int(allv.shape[0]),
        "n_views": len(built),
        "obj_count": len(objs),
        "views": list(SD_VIEWS),
        "pool_mode": cfg["pool_mode"],
        "frame_mode": cfg["frame_mode"],
        "all_places": bool(cfg["all_places"]),
        "n_per_view": ("all" if n_per_view is None else int(n_per_view)),
        "channels": list(CHANNELS),
        "temp_seed": TEMP_SEED,
        "n_temp_pairs": N_TEMP_PAIRS,
        "sd_floor": SD_FLOOR,
        "scale_floors": {k: {str(s): f for s, f in v.items()}
                         for k, v in SCALE_FLOORS.items()},
        "kernel": "per_dim",
        "temperature_target": TEMP_TARGET,
        "temperature_method": "bisection so mean random-pair mean_d "
                               "exp(-dz_d^2/T) == e^-1",
    }
    json.dump(meta, open("/tmp/m70_fit_readouts_meta.json", "w"), indent=1)
    print("\nn=%d  temps=%s  %.1fs" % (allv.shape[0],
                                       {k: round(v, 4) for k, v in temps.items()},
                                       time.time() - t0))


if __name__ == "__main__":
    main()
