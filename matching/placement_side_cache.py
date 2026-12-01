"""[M45 / 2-3] The placement SIDE on disk: build every payload once, ahead of the read.

WHY.  A pair costs ~25 s cold and ~3 s warm, and the difference is not the alignment -- clearing
`placement_matcher._SIDE_CACHE` puts the 25 s back (`Topology/m45_pins.py --profile`).  A `Side` is
the per-image payload the credited scorer reads: it is a PURE function of the graph, the pixels and
the switches, and `build_side_cached` memoises it in the PROCESS only, so every worker of a read pays
the build for every image it touches, and pays it again after a restart.  This module puts it on
disk under the key that already identifies the graph (`placement_cache.key_for`: pixels + front-end
switch digest + front-end source digest) plus the frozen bundle, so a read that follows a prebuild
builds nothing.

WHAT THE KEY COVERS.

    the graph's own cache key   `placement_cache.key_for(image)` -- pixels, switch values, source tree
    the frozen bundle           `placement_matcher._switch_digest()`
    object_of / intra_only      the two arguments that change the payload

Nothing else can: `build_side` reads the graph and the pixels it is handed and those switches.  A
change to `build_side`'s source moves `frontend_source_digest` (it is in the front-end import
closure) -- and if it ever stopped doing so, `SIDE_CACHE_VERSION` below is the manual lever.

DETERMINISM.  The entry is the pickled `Side`, restored exactly; a fresh process returns the same
object or rebuilds it from the same inputs -- either way the payload is the one `build_side` makes.
"""
from __future__ import annotations

import hashlib
import os
import pickle
from typing import Any, Dict, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: Where the payloads live.  Working state (`.cache/` is gitignored).
CACHE_DIR = os.environ.get("PLACEMENT_SIDE_CACHE") or os.path.join(ROOT, ".cache", "sidecache")

#: Bump this if `build_side`'s OUTPUT changes without its source digest moving.
SIDE_CACHE_VERSION = "m45-1"

#: (reads, hits, misses, writes) -- read by the harness and by `Topology/m45_prebuild.py`.
STATS: Dict[str, int] = {"reads": 0, "hits": 0, "misses": 0, "writes": 0}


def _digest(obj: Any) -> str:
    try:
        return hashlib.sha1(repr(obj).encode("utf-8", "replace")).hexdigest()
    except Exception:                                        # pragma: no cover - defensive
        return "unhashable"


def key_for(image_u8: Any, bundle_digest: Any, object_of: Any, intra_only: bool) -> str:
    """The side's cache key: the graph's key, the bundle, and the two payload arguments."""
    from matching.placement_cache import key_for as graph_key
    try:
        gk = str(graph_key(image_u8))
    except Exception:                                        # pragma: no cover - defensive
        gk = "no-graph-key"
    obj = "none" if object_of is None else _digest(sorted(object_of.items()))
    return hashlib.sha256(("%s|%s|%s|%r|%s" % (gk, _digest(bundle_digest), obj, bool(intra_only),
                                                SIDE_CACHE_VERSION)).encode()).hexdigest()


def _path(key: str) -> str:
    return os.path.join(CACHE_DIR, key[:2], key + ".pkl")


def get(key: str) -> Optional[Any]:
    p = _path(key)
    STATS["reads"] += 1
    if not os.path.exists(p):
        STATS["misses"] += 1
        return None
    try:
        with open(p, "rb") as fh:
            val = pickle.load(fh)
    except Exception:                                        # pragma: no cover - a torn write
        STATS["misses"] += 1
        return None
    STATS["hits"] += 1
    return val


def put(key: str, value: Any) -> None:
    p = _path(key)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp%d" % os.getpid()
    try:
        with open(tmp, "wb") as fh:
            pickle.dump(value, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, p)                                   # atomic: a reader never sees a torn file
        STATS["writes"] += 1
    except Exception:                                        # pragma: no cover - a full disk
        try:
            os.unlink(tmp)
        except OSError:
            pass


def get_or_build(image_u8: Any, bundle_digest: Any, object_of: Any, intra_only: bool,
                 build) -> Tuple[Any, bool]:
    """(the side, whether it came from disk)."""
    key = key_for(image_u8, bundle_digest, object_of, intra_only)
    got = get(key)
    if got is not None:
        return got, True
    val = build()
    put(key, val)
    return val, False
