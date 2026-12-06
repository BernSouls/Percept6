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
SIDE_CACHE_VERSION = "m60-graph-identity"

#: (reads, hits, misses, writes) -- read by the harness and by `Topology/m45_prebuild.py`.
STATS: Dict[str, int] = {"reads": 0, "hits": 0, "misses": 0, "writes": 0}


def _digest(obj: Any) -> str:
    try:
        return hashlib.sha1(repr(obj).encode("utf-8", "replace")).hexdigest()
    except Exception:                                        # pragma: no cover - defensive
        return "unhashable"


def graph_identity(graph: Any) -> str:
    """A CONTENT identity for the graph a side was built from.

    [M60 / CACHE DEFECT] The key used to be the IMAGE's key alone, which is the same
    for every graph built from those pixels.  `build_side` is a pure function of the
    GRAPH, not of the image: `joint_mcs` builds one side from `a` (the places-only
    view it aligns) while `placement_frontend.pair_details` and the M45/M48 callers
    build one from a joined or full subgraph.  Those have different node sets and
    therefore different payloads -- measured: 768 places from a 2879-node graph and
    768 from the 1506-node places-only graph, two different `Side` objects sharing one
    on-disk entry.

    The identity hashes the NODE SET and the ANCHORS, which is what the payload is a
    function of, plus the edge set (the payload is read off edges).  It is content,
    not `id()`, so it survives a restart -- which is the entire point of the disk
    layer.
    """
    try:
        sub = graph.subgraph
        nodes = tuple(sorted(int(n) for n in sub.nodes))
        anchors = tuple((int(n), tuple(sub.anchor_of_node[n])) for n in nodes
                        if n in getattr(sub, "anchor_of_node", {}))
        edges = tuple(sorted((int(x), int(y), str(et)) for x, y, et in sub.edges))
        h = hashlib.sha256()
        h.update(repr(nodes).encode())
        h.update(repr(anchors).encode())
        h.update(repr(edges).encode())
        return h.hexdigest()
    except Exception:                                        # pragma: no cover - defensive
        return "no-graph-identity"


def key_for(image_u8: Any, bundle_digest: Any, object_of: Any, intra_only: bool,
            graph: Any = None) -> str:
    """The side's cache key: the IMAGE and the GRAPH, the bundle, and the arguments.

    `graph` is REQUIRED for a cache that cannot collide; it is optional only so a
    caller outside the build path (a prebuild script) can still ask for an image-level
    key, and those callers must pass it too or they will keep colliding.
    """
    from matching.placement_cache import key_for as graph_key
    try:
        gk = str(graph_key(image_u8))
    except Exception:                                        # pragma: no cover - defensive
        gk = "no-graph-key"
    gid = "no-graph" if graph is None else graph_identity(graph)
    obj = "none" if object_of is None else _digest(sorted(object_of.items()))
    return hashlib.sha256(("%s|%s|%s|%s|%r|%s" % (
        gk, gid, _digest(bundle_digest), obj, bool(intra_only),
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
                 build, *, graph: Any = None) -> Tuple[Any, bool]:
    """(the side, whether it came from disk).

    `graph` must be the graph the side will be built from: without it the key cannot
    distinguish two graphs over the same pixels (see `graph_identity`).
    """
    key = key_for(image_u8, bundle_digest, object_of, intra_only, graph=graph)
    got = get(key)
    if got is not None:
        return got, True
    val = build()
    put(key, val)
    return val, False
