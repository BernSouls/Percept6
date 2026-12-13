"""M64-A A5/D18: Orientation/Contour value-distribution shift (D18 ON vs OFF).

D18 = CHROMATIC_OPPONENT_LINEARIZED + CHROMATIC_COMBINED_SIMPLE_RETAINED. It changes
the chromatic Gabor planes (rg/by linearized vs encoded) and whether the combined
`simple` is retained, which feeds the Orientation peak extraction and the Contour
tracer.  This read reports how the Orientation (angle, elongation) and Contour
(chain length, closure, extent) value distributions shift between OFF and ON on the
16 Stage-D DEV query graphs.

Method: build Observation2D.from_image directly for each query image twice (OFF
baseline, D18 ON) and compare the per-region Orientation values and per-contour
geometry summaries.  This is the exact object D18 mutates.
"""

import json
import os
import sys
import time

sys.path.insert(0, "/home/user/Percept6")
sys.path.insert(0, "/home/user/Percept6/Topology")

import guard  # noqa: E402

guard.activate()
sys.path.insert(0, "/home/user/Percept6/work/tools")

from m64_a1_retime import DEV_OBJS, CORPUS  # noqa: E402
import m58_labels as LB  # noqa: E402
import parameters as P  # noqa: E402
from matching.placement_frontend import load_image  # noqa: E402
from perception.observation_2d import Observation2D  # noqa: E402

QUERY_VIEW = LB.QUERY_VIEW
D18_FLAGS = ("CHROMATIC_OPPONENT_LINEARIZED", "CHROMATIC_COMBINED_SIMPLE_RETAINED")


def _set_flags(on: bool) -> dict:
    applied = {}
    for f in D18_FLAGS:
        old = getattr(P, f, False)
        setattr(P, f, on)
        applied[f] = old
    return applied


def _restore(applied: dict) -> None:
    for f, old in applied.items():
        setattr(P, f, old)


def _orientation_stats(obs) -> dict:
    angles, elongs = [], []
    for u in obs.get_entity_indices():
        o = obs.get_orientation(u)
        if o is not None:
            angles.append(o[0])
            elongs.append(o[1])
    return {"n_with_orientation": len(angles),
            "angle_mean": (sum(angles) / len(angles)) if angles else None,
            "angle_min": min(angles) if angles else None,
            "angle_max": max(angles) if angles else None,
            "elong_mean": (sum(elongs) / len(elongs)) if elongs else None,
            "elong_min": min(elongs) if elongs else None,
            "elong_max": max(elongs) if elongs else None}


def _contour_stats(obs) -> dict:
    contours = obs.get_contours()
    n = len(contours)
    lengths, closures, extents = [], [], []
    for c in contours:
        pts = c.get("points") or c.get("polyline") or []
        if pts:
            lengths.append(float(len(pts)))
        cl = c.get("closure")
        if cl is not None:
            closures.append(float(cl))
        ex = c.get("extent")
        if ex is not None:
            extents.append(float(ex))
    return {"n_contours": n,
            "len_mean": (sum(lengths) / len(lengths)) if lengths else None,
            "len_min": min(lengths) if lengths else None,
            "len_max": max(lengths) if lengths else None,
            "closure_mean": (sum(closures) / len(closures)) if closures else None,
            "extent_mean": (sum(extents) / len(extents)) if extents else None}


def main():
    out = {"config": {"d18_flags": list(D18_FLAGS), "n_objects": len(DEV_OBJS)},
           "per_object": {}, "pooled": {}}

    for obj in DEV_OBJS:
        qpath = LB.image_path(CORPUS, obj, view=QUERY_VIEW)
        img = load_image(qpath)
        rec = {}
        for arm, on in (("off", False), ("on", True)):
            applied = _set_flags(on)
            try:
                t0 = time.time()
                obs = Observation2D.from_image(img, rich=False)
                rec[arm] = {"orientation": _orientation_stats(obs),
                            "contour": _contour_stats(obs),
                            "sec": round(time.time() - t0, 1)}
            finally:
                _restore(applied)
        out["per_object"][obj] = rec
        o_off = rec["off"]["orientation"]
        o_on = rec["on"]["orientation"]
        print("  %-9s off: ori n=%d elong=%.4f ang=%.4f | on: ori n=%d elong=%.4f "
              "ang=%.4f | contours off=%d on=%d"
              % (obj, o_off["n_with_orientation"], o_off["elong_mean"] or -1,
                 o_off["angle_mean"] or -1, o_on["n_with_orientation"],
                 o_on["elong_mean"] or -1, o_on["angle_mean"] or -1,
                 rec["off"]["contour"]["n_contours"], rec["on"]["contour"]["n_contours"]),
              flush=True)

    out["pooled"]["total_orientation_off"] = sum(
        v["off"]["orientation"]["n_with_orientation"] for v in out["per_object"].values())
    out["pooled"]["total_orientation_on"] = sum(
        v["on"]["orientation"]["n_with_orientation"] for v in out["per_object"].values())
    out["pooled"]["total_contours_off"] = sum(
        v["off"]["contour"]["n_contours"] for v in out["per_object"].values())
    out["pooled"]["total_contours_on"] = sum(
        v["on"]["contour"]["n_contours"] for v in out["per_object"].values())

    path = "/home/user/Percept6/Topology/m64_a5_d18_shift.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print("\nPOOLED: orientation nodes off=%d on=%d | contours off=%d on=%d"
          % (out["pooled"]["total_orientation_off"], out["pooled"]["total_orientation_on"],
             out["pooled"]["total_contours_off"], out["pooled"]["total_contours_on"]))


if __name__ == "__main__":
    main()
