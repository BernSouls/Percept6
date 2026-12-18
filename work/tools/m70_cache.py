"""[M70 tooling] disk cache for Place maps + continuity geometries.

Building a map costs ~15-20 s (dense field + polar ladder + readouts) and a
geometry set ~5 s; the LLR fit and the pre-gate gate both need the same ~64
fit32 views repeatedly.

[item-1 / audit 2A provenance] every entry is a verified envelope:
``{"__m70_cache_v1__": True, "provenance": digests.provenance(), "payload":
...}``.  On load all digests (flag / kernel / m70-code / frontend) are
checked with :func:`matching.m70.digests.verify`; ANY mismatch -- including
a legacy unstamped pickle -- is a MISS and the payload is rebuilt from
current code.  Cache HITS also fail closed behind ``MATCH_M70_ENABLED``
(Finding U): with the flag OFF nothing may be served, exactly like a cold
build.  The key itself is sha1(realpath + mtime_ns + tag), so dataset
changes also invalidate.  Gitignored under work/cache/ -- never tracked.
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

#: envelope marker for provenance-stamped entries (audit 2A).
ENVELOPE = "__m70_cache_v1__"


def _key(path: str, tag: str) -> Path:
    #: realpath so relative ("data/...") and absolute invocations of the
    #: same file map to ONE cache entry (the data tree is a symlink).
    real = os.path.realpath(path)
    st = os.stat(real)
    h = hashlib.sha1(("%s|%d|%s" % (real, st.st_mtime_ns, tag)).encode())
    return CACHE_DIR / ("%s_%s.pkl" % (tag, h.hexdigest()[:16]))


def _legacy_keys(path: str, tag: str) -> list:
    """Pre-realpath key forms (raw string as given + repo-relative); a hit
    here still must pass provenance before it is trusted."""
    out = []
    st = os.stat(path)
    for variant in (path, os.path.relpath(os.path.abspath(path), str(ROOT))):
        h = hashlib.sha1(("%s|%d|%s" % (variant, st.st_mtime_ns, tag)).encode())
        out.append(CACHE_DIR / ("%s_%s.pkl" % (tag, h.hexdigest()[:16])))
    return out


def _stamp(obj):
    from matching.m70.digests import provenance
    return {ENVELOPE: True, "provenance": provenance(), "payload": obj}


def _unwrap(raw):
    """(payload, True) when the envelope verifies; (None, False) otherwise
    (legacy unstamped pickle OR stale digests -- both are rebuilds)."""
    if not (isinstance(raw, dict) and raw.get(ENVELOPE)):
        return None, False
    from matching.m70.digests import verify
    try:
        verify(raw["provenance"])
    except ValueError:
        return None, False
    return raw.get("payload"), True


def _load_any(path: str, tag: str):
    """Verified payload or None.  Legacy unstamped and stale-envelope
    entries are both MISSES (rebuild), never served."""
    key = _key(path, tag)
    for c in [key] + [k for k in _legacy_keys(path, tag) if k != key]:
        if not c.exists():
            continue
        try:
            with open(c, "rb") as fh:
                raw = pickle.load(fh)
        except Exception:
            continue                       # corrupt -> rebuild
        payload, ok = _unwrap(raw)
        if ok:
            return payload
    return None


def _save(path: str, tag: str, obj) -> Path:
    key = _key(path, tag)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = key.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(_stamp(obj), fh, protocol=4)
    os.replace(tmp, key)
    return key


def load_map(img_path: str, view_id: str, object_id: str):
    """PlaceMap for img_path, built once and pickled thereafter (verified)."""
    from matching.m70 import _require_enabled, placemap as PM
    _require_enabled("m70_cache.load_map")           #: [Finding U] hits too
    hit = _load_any(img_path, "map")
    if hit is not None:
        return hit
    pm = PM.build_place_map(img_path, view_id=view_id, object_id=object_id)
    _save(img_path, "map", pm)
    return pm


def load_geoms(img_path: str, view_id: str, object_id: str):
    """(PlaceMap, geometries) for img_path with both sides cached (verified)."""
    from matching.m70 import _require_enabled
    from matching.m70.continuity import build_channel_geometries
    _require_enabled("m70_cache.load_geoms")         #: [Finding U] hits too
    pm = load_map(img_path, view_id, object_id)
    hit = _load_any(img_path, "geoms")
    if hit is not None:
        return pm, hit
    geoms = build_channel_geometries(pm, img_path)
    _save(img_path, "geoms", geoms)
    return pm, geoms
