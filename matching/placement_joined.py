"""[MISSION 37 / BUILD 2 & 3] THE JOINED RECORD, BUILT BY THE SHIPPED SIDE.

WHY THIS FILE EXISTS.  Two behaviours a shipped path needs were reachable only from
``Topology/``:

  * the M32 enrichment (the graded shape columns `matching/placement_bag` reads, and the
    colour content the colour door reads) was assembled in ``Topology/m32_records.py``;
  * a record carrying the dense local-difference layer (M36) and the graded columns at the
    same time did not exist anywhere.

This module is that path, in ``matching/``, so a gallery, a door and a test all build the
same record the same way.  It invents nothing: the enrichment is the M32 recipe moved
verbatim (detections matched to places within 1.5 px, then
`placement_shape.features` and `placement_content.features`), and the dense rows are the
M36 layer read through `placement_join`.

    from matching import placement_joined as JN
    rec = JN.build(path)                        # content + graded shape + dense (flag on)
    JN.build_cells(objects, views, out_npz)     # resumable, with a progress file

The flags are the existing ones -- ``PLACEMENT_DENSE_FIELD`` / ``PLACEMENT_DENSE_JOIN`` --
and both default to False, so a build with them off is the record the shipped path builds.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

#: The record columns the enrichment reads and writes, by the record's own names.
SHAPE_FIELDS: Tuple[str, ...] = ("resp", "var_x", "var_y", "eigratio", "rel_angle",
                                 "sharp_x", "sharp_y", "curv_x", "curv_y")

#: How far a place may sit from a detection to inherit its graded columns (M32's rule).
MATCH_RADIUS_PX: float = 1.5


def enrich_shape(record: Dict[str, Any], image: Any,
                 detections: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
    """Attach the graded shape columns to every place, in place.  Keys are untouched.

    `detections` defaults to the keypoint layer's own detections for this image, which is
    what makes ``resp``/``var_*``/``sharp_*``/``curv_*`` the values the detector measured
    rather than zeros.  A place with no detection within `MATCH_RADIUS_PX` keeps zeros and
    is COUNTED, so a build can say how many places had no detection behind them.
    """
    from lenses import keypoints as KP
    from matching import placement_shape as PS
    det = list(detections) if detections is not None else list(KP.detect(image))
    xy = np.asarray([[float(d.x), float(d.y)] for d in det], dtype=np.float64).reshape(-1, 2)
    matched = 0
    for row in record["places"]:
        if xy.shape[0]:
            dd = np.hypot(xy[:, 0] - float(row["x"]), xy[:, 1] - float(row["y"]))
            j = int(np.argmin(dd))
            if float(dd[j]) <= MATCH_RADIUS_PX:
                for name in SHAPE_FIELDS:
                    v = getattr(det[j], name, None)
                    if v is not None:
                        row[name] = float(v)
                matched += 1
    f = PS.features(image, record["places"], det)
    for i, p in enumerate(record["places"]):
        for j, name in enumerate(SHAPE_FIELDS):
            p[name] = float(f[i, j])
    record["shape_kind"] = "graded"
    record["shape_matched"] = int(matched)
    record["shape_places"] = len(record["places"])
    return record


def build(path: str, content: Optional[str] = "colour_rings", tag: str = "core",
          image: Any = None) -> Dict[str, Any]:
    """One image -> the record with content, graded shape and (flag on) the dense layer."""
    from matching import placement_frontend as FE
    rec = FE.place_record(str(path), tag=tag, content=content)
    img = FE.load_image(str(path)) if image is None else image
    enrich_shape(rec, img)
    return rec


#: the record keys the cache keeps: everything `placement_records.export` reads, and nothing
#: that is a numpy block (`std_all`), which is rebuilt from the image and never exported.
CACHE_KEYS: Tuple[str, ...] = ("path", "places", "dropped", "n_payload", "n_all_nodes",
                              "dense", "dense_owner_dropped", "join", "shape_kind",
                              "shape_matched", "shape_places")


def _slim(rec: Dict[str, Any]) -> Dict[str, Any]:
    """The record reduced to what the file and the descriptor read (no numpy blocks)."""
    return {k: rec[k] for k in CACHE_KEYS if k in rec}


def _slug(key: str, view: str) -> str:
    return "%s_%s.npz" % (str(key).replace("/", "-"), str(view))


def build_cells(jobs: Sequence[Tuple[str, str, str]], out_npz: str, *,
                views_labels: Optional[Sequence[str]] = None,
                content: Optional[str] = "colour_rings",
                cache_dir: Optional[str] = None, progress: Optional[str] = None,
                log_every: int = 4) -> Dict[str, Any]:
    """Build every ``(object_key, view, path)`` record and write the compact file.  RESUMABLE.

    Each finished cell is dropped as its own small ``.npz`` under `cache_dir` (default
    ``.cache/placement_m37``), so a killed run resumes where it stopped and the progress file
    names the count.  The jobs come from the caller: this function never reads an object table
    of its own, so nothing here is reachable only from a harness.
    """
    from matching import placement_records as PR
    cache = cache_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                      ".cache", "placement_m37")
    os.makedirs(cache, exist_ok=True)
    prog_path = progress or (cache + "/progress.json")
    if content == "colour_rings":
        # the content must be the record's, not a default that happens to look like it
        from matching import placement_content as PC  # noqa: F401  (import-time contract)
    t0 = time.time()
    cells: List[Tuple[str, str, Dict[str, Any]]] = []
    done = 0
    for key, view, path in jobs:
        cpath = os.path.join(cache, _slug(key, view))
        rec: Optional[Dict[str, Any]] = None
        if os.path.exists(cpath):
            try:
                z = np.load(cpath, allow_pickle=True)
                if "rec" in z.files:
                    rec = json.loads(str(z["rec"]))
            except Exception:
                rec = None
        if rec is None:
            rec = build(path, content=content)
            np.savez_compressed(cpath, rec=np.asarray(json.dumps(_slim(rec))))
        cells.append((str(key), str(view), rec))
        done += 1
        if done % max(1, int(log_every)) == 0:
            with open(prog_path, "w") as fh:
                json.dump({"done": done, "target": len(jobs),
                           "seconds": round(time.time() - t0, 1),
                           "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}, fh)
    keys = sorted({str(k) for k, _v, _p in jobs})
    views = list(views_labels or sorted({str(v) for _k, v, _p in jobs}))
    arrays = PR.export(cells, keys, views)
    PR.save(out_npz, arrays)
    info = {"cells": len(cells), "objects": len(keys), "views": views,
            "file": out_npz, "bytes": os.path.getsize(out_npz),
            "seconds": round(time.time() - t0, 1),
            "n_dense_total": int(sum(len(r.get("dense") or ()) for _k, _v, r in cells)),
            "cells_with_dense": int(sum(1 for _k, _v, r in cells if r.get("dense"))),
            "places_total": int(sum(len(r["places"]) for _k, _v, r in cells))}
    with open(prog_path, "w") as fh:
        json.dump(info, fh, indent=1)
    return info
