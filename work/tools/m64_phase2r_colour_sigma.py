"""M64 Phase 2R.1 — compute the label-free CIELAB ring sigma over the 16 reserved
reference objects (NO DEV/CONFIRM leakage).

The colour kernel's sigma is the median pairwise `d2` distance over a pool of
place ring vectors.  The pool is every place of the 16 reserved reference
objects (the ONLY objects a null/sigma may draw from), read label-free: no
labels, no DEV/CONFIRM.  `PC.sigma` draws a seeded sample and takes the median,
so the value is deterministic.

Writes the value to stdout and to Topology/m64_phase2r_colour_sigma.json.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "work", "tools"))
sys.path.insert(0, os.path.join(ROOT, "Topology"))

import guard  # noqa: E402
guard.activate()
sys.path.insert(0, os.path.join(ROOT, "work", "tools"))

import numpy as np  # noqa: E402

from matching import placement_content as PC  # noqa: E402
from matching import placement_frontend as FE  # noqa: E402

CLASSES = ("apple", "car", "cow", "cup", "dog", "horse", "pear", "tomato")
CLASS_ID = {c: i + 1 for i, c in enumerate(CLASSES)}


def _stored(obj_id: str, view: str = "000-000") -> str:
    cls, rest = obj_id.split("/")
    inst = rest.split("-")[0]
    base = os.path.join(ROOT, "data", "ETH-80-master", str(CLASS_ID[cls]), inst)
    hits = [h for h in __import__("glob").glob(os.path.join(base, "*-%s.png" % view))
            if not h.endswith("-map.png")]
    if len(hits) != 1:
        raise RuntimeError("expected one %s view for %s, got %r" % (view, obj_id, hits))
    return hits[0]


def _places_of(img, side):
    """The (x, y, s) place dicts for every node of `side` that has a frame+scale."""
    sp = getattr(side, "spacing_by_node", None) or {}
    place_map = getattr(side, "place_of_node", None) or {}
    ids_all = list(getattr(side, "nodes", ()) or ())
    places = []
    for u in ids_all:
        v = place_map.get(int(u))
        s = sp.get(int(u)) if hasattr(sp, "get") else None
        if v is None or len(v) < 2 or s is None:
            continue
        if not np.isfinite(float(s)) or float(s) <= 0.0:
            continue
        places.append({"x": float(v[0]), "y": float(v[1]), "s": float(s), "theta": None})
    return places


def main():
    refs = json.load(open(os.path.join(ROOT, "matching", "objective_node_null_m58_joined.json")))["reference_objects"]
    FE.apply_recipe()
    pool = []
    n_places = 0
    for obj_id in refs:
        path = _stored(obj_id)
        img, g, side = FE.cell(path, "m64sigma")
        places = _places_of(img, side)
        if not places:
            continue
        feats = PC.features(img, places)
        pool.append(feats)
        n_places += len(feats)
        FE.clear_cells()
    pool = np.concatenate(pool, axis=0) if pool else np.zeros((0, 6))
    sigma = PC.sigma(pool)
    lam = PC.LAMBDA_L
    out = {
        "sigma": float(sigma),
        "lam_L": float(lam),
        "n_reference_objects": len(refs),
        "n_pool_places": int(n_places),
        "pool_source": "16 reserved reference_objects (ETH-80), label-free",
        "method": "PC.sigma: seeded median pairwise d2 over the pooled ring vectors",
        "flag_digest": json.load(open(os.path.join(ROOT, "matching", "objective_node_null_m58_joined.json")))["flag_digest"],
        "kernel_digest": json.load(open(os.path.join(ROOT, "matching", "objective_node_null_m58_joined.json")))["kernel_digest"],
    }
    print(json.dumps(out, indent=2))
    with open(os.path.join(ROOT, "Topology", "m64_phase2r_colour_sigma.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("WROTE Topology/m64_phase2r_colour_sigma.json")


if __name__ == "__main__":
    main()
