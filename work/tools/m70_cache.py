"""[M70 tooling] disk cache for Place maps + continuity geometries.

Building a map costs ~15-20 s (dense field + polar ladder + readouts) and a
geometry set ~5 s; the LLR fit and the pre-gate gate both need the same ~64
fit32 views repeatedly.  This cache keys on the source image's (path, mtime)
so a stale entry can never survive a dataset change.  Gitignored under
work/cache/ -- never tracked.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import sys
from pathlib import Path
from typing import Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CACHE_DIR = ROOT / "work" / "cache" / "m70"


def _key(path: str, tag: str) -> Path:
    #: realpath so relative ("data/...") and absolute invocations of the
    #: same file map to ONE cache entry (the data tree is a symlink).
    real = os.path.realpath(path)
    st = os.stat(real)
    h = hashlib.sha1(("%s|%d|%s" % (real, st.st_mtime_ns, tag)).encode())
    return CACHE_DIR / ("%s_%s.pkl" % (tag, h.hexdigest()[:16]))


def _legacy_keys(path: str, tag: str) -> list:
    """Pre-realpath key forms (raw string as given + repo-relative), so
    entries written before the realpath fix are still found and migrated."""
    out = []
    st = os.stat(path)
    for variant in (path, os.path.relpath(os.path.abspath(path), str(ROOT))):
        h = hashlib.sha1(("%s|%d|%s" % (variant, st.st_mtime_ns, tag)).encode())
        out.append(CACHE_DIR / ("%s_%s.pkl" % (tag, h.hexdigest()[:16])))
    return out


def _load_any(path: str, tag: str):
    key = _key(path, tag)
    cands = [key] + [k for k in _legacy_keys(path, tag) if k != key]
    for c in cands:
        if c.exists():
            with open(c, "rb") as fh:
                obj = pickle.load(fh)
            if c != key:                       # migrate to the new key
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                tmp = key.with_suffix(".tmp")
                with open(tmp, "wb") as fh:
                    pickle.dump(obj, fh, protocol=4)
                os.replace(tmp, key)
            return obj
    return None


def _save(path: str, tag: str, obj) -> Path:
    key = _key(path, tag)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = key.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh, protocol=4)
    os.replace(tmp, key)
    return key


def load_map(img_path: str, view_id: str, object_id: str):
    """PlaceMap for img_path, built once and pickled thereafter."""
    from matching.m70 import placemap as PM
    hit = _load_any(img_path, "map")
    if hit is not None:
        return hit
    pm = PM.build_place_map(img_path, view_id=view_id, object_id=object_id)
    _save(img_path, "map", pm)
    return pm


def load_geoms(img_path: str, view_id: str, object_id: str):
    """(PlaceMap, geometries) for img_path with both sides cached."""
    from matching.m70.continuity import build_channel_geometries
    pm = load_map(img_path, view_id, object_id)
    hit = _load_any(img_path, "geoms")
    if hit is not None:
        return pm, hit
    geoms = build_channel_geometries(pm, img_path)
    _save(img_path, "geoms", geoms)
    return pm, geoms
