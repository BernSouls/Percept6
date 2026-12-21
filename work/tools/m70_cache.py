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


def _key(path: str, tag: str, view_id: str, object_id: str,
         extra: str = "") -> Path:
    #: realpath so relative ("data/...") and absolute invocations of the
    #: same file map to ONE cache entry (the data tree is a symlink).
    #: [P0-7] view_id + object_id join the key payload: two view_ids on one
    #: image path must never resolve to the same entry.
    #: [v2] ``extra`` folds build knobs (region / pool_mode / frame_mode)
    #: into the key so a fovea or area-pooled map never collides with the
    #: full-view point-pooled map.
    real = os.path.realpath(path)
    st = os.stat(real)
    h = hashlib.sha1(("%s|%d|%s|%s|%s|%s"
                      % (real, st.st_mtime_ns, tag, view_id, object_id,
                         extra)).encode())
    return CACHE_DIR / ("%s_%s.pkl" % (tag, h.hexdigest()[:16]))


def _legacy_keys(path: str, tag: str) -> list:
    """Pre-realpath key forms (raw string as given + repo-relative); a hit
    here still must pass provenance before it is trusted."""
    out = []
    st = os.stat(path)
    variants = [path]
    try:
        variants.append(os.path.relpath(os.path.abspath(path), str(ROOT)))
    except ValueError:
        pass                      #: [v2] other drive on Windows: no relpath
    for variant in variants:
        h = hashlib.sha1(("%s|%d|%s" % (variant, st.st_mtime_ns, tag)).encode())
        out.append(CACHE_DIR / ("%s_%s.pkl" % (tag, h.hexdigest()[:16])))
    return out


_KINDS = ("map", "geoms", "code")


def _stamp(obj, kind: str, view_id: str, object_id: str, extra: str = ""):
    from matching.m70.digests import provenance
    return {ENVELOPE: True, "kind": kind,
            "view_id": view_id, "object_id": object_id,   #: [P0-7] identity
            "extra": extra,                               #: [v2] build knobs
            "provenance": provenance(kind=kind), "payload": obj}


def _unwrap(raw, view_id: str, object_id: str, extra: str = ""):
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
    if raw.get("extra", "") != extra:
        return None, False
    from matching.m70.digests import verify
    try:
        verify(raw["provenance"], kind=kind)
    except ValueError:
        return None, False
    return raw.get("payload"), True


def _load_any(path: str, tag: str, view_id: str, object_id: str,
              extra: str = ""):
    """Verified payload or None.  Legacy unstamped, identity-mismatched and
    stale-envelope entries are all MISSES (rebuild), never served."""
    key = _key(path, tag, view_id, object_id, extra)
    legacy = [k for k in _legacy_keys(path, tag) if k != key] if not extra else []
    for c in [key] + legacy:
        if not c.exists():
            continue
        try:
            with open(c, "rb") as fh:
                raw = pickle.load(fh)
        except Exception:
            continue                       # corrupt -> rebuild
        payload, ok = _unwrap(raw, view_id, object_id, extra)
        if ok:
            return payload
    return None


def _save(path: str, tag: str, obj, kind: str,
          view_id: str, object_id: str, extra: str = "") -> Path:
    key = _key(path, tag, view_id, object_id, extra)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = key.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(_stamp(obj, kind, view_id, object_id, extra), fh, protocol=4)
    os.replace(tmp, key)
    return key


BUILD_DEFAULTS = {
    "boundary_orient_mode": "hist8",
    "boundary_flag_mode": "kernel",
    "colour_constancy": "none",
    "surface_lum_only": False,
    "separate_border_own": False,
    "frame_source": "anchors",
    "structure_mode": "image_polar",
    "edge_graph_mode": "all_pairs",
}


def _build_tag(region=None, pool_mode: str = "point",
               frame_mode: str = "radial", emit_mode: str = "hard",
               **kwargs) -> str:
    """Stable cache-key suffix for build knobs (empty for shipped defaults).

    [v2 Batch3] ``emit_mode`` joins the tag only when non-default, so the
    shipped ``"hard"`` cache keys are byte-for-byte unchanged.
    """
    if emit_mode not in ("hard", "top2"):
        raise ValueError("unknown emit_mode %r" % (emit_mode,))
    region_s = ("" if region is None
                else "%.6g,%.6g,%.6g" % tuple(float(x) for x in region))
    has_custom_kw = any(k in kwargs and kwargs[k] != BUILD_DEFAULTS.get(k)
                        for k in kwargs)
    if (not region_s and pool_mode == "point" and frame_mode == "radial"
            and emit_mode == "hard" and not has_custom_kw):
        return ""
    if not has_custom_kw:
        tag = "region=%s;pool=%s;frame=%s" % (region_s, pool_mode, frame_mode)
        if emit_mode != "hard":
            tag += ";emit=%s" % (emit_mode,)
        return tag
    tag = "region=%s;pool=%s;frame=%s" % (region_s, pool_mode, frame_mode)
    if emit_mode != "hard":
        tag += ";emit=%s" % (emit_mode,)
    for k in sorted(kwargs):
        if k in BUILD_DEFAULTS and kwargs[k] == BUILD_DEFAULTS[k]:
            continue
        tag += ";%s=%s" % (k, kwargs[k])
    return tag


def load_map(img_path: str, view_id: str, object_id: str, *,
             region=None, pool_mode: str = "point",
             frame_mode: str = "radial", **kwargs):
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
    extra = _build_tag(region, pool_mode, frame_mode, **kwargs)
    hit = _load_any(img_path, "map", view_id, object_id, extra)
    if hit is not None:
        return hit
    pm = PM.build_place_map(img_path, view_id=view_id, object_id=object_id,
                            region=region, pool_mode=pool_mode,
                            frame_mode=frame_mode, **kwargs)
    _save(img_path, "map", pm, kind="map", view_id=view_id, object_id=object_id,
          extra=extra)
    return pm


def load_geoms(img_path: str, view_id: str, object_id: str, *,
               region=None, pool_mode: str = "point",
               frame_mode: str = "radial", emit_mode: str = "hard",
               edge_graph_mode: str = "all_pairs", **kwargs):
    """(PlaceMap, geometries) for img_path with both sides cached (verified)."""
    from matching.m70 import _require_enabled
    from matching.m70.continuity import build_channel_geometries
    _require_enabled("m70_cache.load_geoms")         #: [Finding U] hits too
    from matching import placement_frontend as PF
    PF._recipe_once()              #: [recipe flag flip] same as load_map
    extra = _build_tag(region, pool_mode, frame_mode, emit_mode,
                       edge_graph_mode=edge_graph_mode, **kwargs)
    pm = load_map(img_path, view_id, object_id, region=region,
                  pool_mode=pool_mode, frame_mode=frame_mode, **kwargs)
    hit = _load_any(img_path, "geoms", view_id, object_id, extra)
    if hit is not None:
        return pm, hit
    geoms = build_channel_geometries(pm, img_path, emit_mode=emit_mode,
                                     edge_graph_mode=edge_graph_mode)
    _save(img_path, "geoms", geoms, kind="geoms",
          view_id=view_id, object_id=object_id, extra=extra)
    return pm, geoms
