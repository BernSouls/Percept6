"""[M70 tooling] disk cache for Place maps + continuity geometries.

Building a map costs ~15-20 s (dense field + polar ladder + readouts) and a
geometry set ~5 s; the LLR fit and the pre-gate gate both need the same ~64
fit32 views repeatedly.

[item-1 / audit 2A provenance] every entry is a verified envelope with a
``kind`` field (``"map"`` / ``"geoms"``): on load the KIND-SCOPED digests
(flag / kernel / per-kind code / frontend) are checked with
:func:`matching.m70.digests.verify`; ANY mismatch -- including a legacy
unstamped pickle or a stamp of a different kind -- is a MISS and the
payload is rebuilt from current code.  [bottleneck split] maps are keyed by
the placemap/contracts/digests closure ONLY, so editing retrieval.py or
correspondence.py no longer forces the ~70-minute map rebuild; geoms add
continuity.py.  Cache HITS also fail closed behind ``MATCH_M70_ENABLED``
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


def _key(path: str, tag: str, view_id: str, object_id: str) -> Path:
    #: realpath so relative ("data/...") and absolute invocations of the
    #: same file map to ONE cache entry (the data tree is a symlink).
    #: [P0-7] view_id + object_id join the key payload: two view_ids on one
    #: image path must never resolve to the same entry.
    real = os.path.realpath(path)
    st = os.stat(real)
    h = hashlib.sha1(("%s|%d|%s|%s|%s"
                      % (real, st.st_mtime_ns, tag, view_id, object_id)).encode())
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


_KINDS = ("map", "geoms", "code")


def _stamp(obj, kind: str, view_id: str, object_id: str):
    from matching.m70.digests import provenance
    return {ENVELOPE: True, "kind": kind,
            "view_id": view_id, "object_id": object_id,   #: [P0-7] identity
            "provenance": provenance(kind=kind), "payload": obj}


def _unwrap(raw, view_id: str, object_id: str):
    """(payload, True) when the envelope verifies; (None, False) otherwise
    (legacy unstamped pickle, unknown/missing kind, identity mismatch, OR
    stale digests -- all are rebuilds, never serves)."""
    if not (isinstance(raw, dict) and raw.get(ENVELOPE)):
        return None, False
    kind = raw.get("kind")
    if kind not in _KINDS:
        return None, False            #: legacy pre-kind stamp -> rebuild
    #: [P0-7] payload identity: the stored view/object must be the ones
    #: being requested -- a key collision or copied file rebuilds.
    if raw.get("view_id") != view_id or raw.get("object_id") != object_id:
        return None, False
    from matching.m70.digests import verify
    try:
        verify(raw["provenance"], kind=kind)
    except ValueError:
        return None, False
    return raw.get("payload"), True


def _load_any(path: str, tag: str, view_id: str, object_id: str):
    """Verified payload or None.  Legacy unstamped, identity-mismatched and
    stale-envelope entries are all MISSES (rebuild), never served."""
    key = _key(path, tag, view_id, object_id)
    for c in [key] + [k for k in _legacy_keys(path, tag) if k != key]:
        if not c.exists():
            continue
        try:
            with open(c, "rb") as fh:
                raw = pickle.load(fh)
        except Exception:
            continue                       # corrupt -> rebuild
        payload, ok = _unwrap(raw, view_id, object_id)
        if ok:
            return payload
    return None


def _save(path: str, tag: str, obj, kind: str,
          view_id: str, object_id: str) -> Path:
    key = _key(path, tag, view_id, object_id)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = key.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(_stamp(obj, kind, view_id, object_id), fh, protocol=4)
    os.replace(tmp, key)
    return key


def load_map(img_path: str, view_id: str, object_id: str):
    """PlaceMap for img_path, built once and pickled thereafter (verified)."""
    from matching.m70 import _require_enabled, placemap as PM
    _require_enabled("m70_cache.load_map")           #: [Finding U] hits too
    #: [recipe flag flip] PF.cell() applies the shipped recipe on first use
    #: (8 FE_*/PLACEMENT_*/KP_* attrs False -> True), which MOVES
    #: flag_digest.  Cook it before verify so every process checks the
    #: post-recipe digest the stamps carry -- without this, map #1 always
    #: misses and rebuilds.  Guarded above: OFF never reaches here.
    from matching import placement_frontend as PF
    PF._recipe_once()
    hit = _load_any(img_path, "map", view_id, object_id)
    if hit is not None:
        return hit
    pm = PM.build_place_map(img_path, view_id=view_id, object_id=object_id)
    _save(img_path, "map", pm, kind="map", view_id=view_id, object_id=object_id)
    return pm


def load_geoms(img_path: str, view_id: str, object_id: str):
    """(PlaceMap, geometries) for img_path with both sides cached (verified)."""
    from matching.m70 import _require_enabled
    from matching.m70.continuity import build_channel_geometries
    _require_enabled("m70_cache.load_geoms")         #: [Finding U] hits too
    from matching import placement_frontend as PF
    PF._recipe_once()              #: [recipe flag flip] same as load_map
    pm = load_map(img_path, view_id, object_id)
    hit = _load_any(img_path, "geoms", view_id, object_id)
    if hit is not None:
        return pm, hit
    geoms = build_channel_geometries(pm, img_path)
    _save(img_path, "geoms", geoms, kind="geoms",
          view_id=view_id, object_id=object_id)
    return pm, geoms
