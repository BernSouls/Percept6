"""[Speedup Step 4] disk cache for unchanged upstream per-frame inputs.

Caches Farneback flow pairs, BoundaryLayers, and enclosure maps
under /tmp/percept6_layer_cache/ so iterating on figure/seed code
or re-running unp/pro/boff modes loads upstream layers in
milliseconds instead of recomputing them.

Design rules:
- Always on (no perception flag); every cache op is fail-soft --
  any error degrades to a plain recompute with identical results.
- Content-addressed: keys hash the exact input bytes + relevant
  config repr + the defining modules' (size, mtime) tags, so any
  input/config/code change auto-invalidates.  A hit is therefore
  bit-identical to recomputing (verified by tests).
- Writes are atomic (tmp file + os.replace) so parallel mode
  processes sharing the cache cannot corrupt entries.
- Small frames (< 4096 px, i.e. synthetic unit tests) bypass the
  cache entirely: no /tmp litter, no per-call IO overhead there.
"""
from __future__ import annotations

import hashlib
import os
import pickle
from typing import Any, Dict, Iterable, List, Optional, Tuple

_MIN_CACHE_PX = 4096
_MISS = object()


def cache_dir() -> str:
    return os.environ.get("PERCEPT6_LAYER_CACHE_DIR",
                          "/tmp/percept6_layer_cache")


def _file_tag(path: str) -> str:
    try:
        st = os.stat(path)
        return "%s:%d:%d" % (path, st.st_size, st.st_mtime_ns)
    except OSError:
        return "%s:missing" % path


def make_key(tag: str, parts: Iterable[Any],
             files: Iterable[str] = ()) -> str:
    """Content key for one cache entry (see module docstring)."""
    h = hashlib.blake2b(digest_size=20)
    h.update(tag.encode())
    for p in parts:
        if isinstance(p, (bytes, bytearray, memoryview)):
            b = bytes(p)
        else:
            b = str(p).encode()
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    for f in files:
        h.update(_file_tag(f).encode())
    return h.hexdigest()


def _path(tag: str, key: str, ext: str) -> str:
    return os.path.join(cache_dir(), "%s_%s.%s" % (tag, key, ext))


def load_pickle(tag: str, key: str) -> Any:
    """Cached object or the _MISS sentinel (any failure = miss)."""
    try:
        with open(_path(tag, key, "pkl"), "rb") as fh:
            return pickle.load(fh)
    except Exception:
        return _MISS


def save_pickle(tag: str, key: str, obj: Any) -> None:
    try:
        d = cache_dir()
        os.makedirs(d, exist_ok=True)
        path = _path(tag, key, "pkl")
        tmp = "%s.tmp%d" % (path, os.getpid())
        with open(tmp, "wb") as fh:
            pickle.dump(obj, fh, protocol=4)
        os.replace(tmp, path)
    except Exception:
        pass


def load_arrays(tag: str, key: str,
                names: Tuple[str, ...]) -> Optional[Dict[str, Any]]:
    try:
        import numpy as np
        with np.load(_path(tag, key, "npz")) as z:
            return {n: z[n] for n in names}
    except Exception:
        return None


def save_arrays(tag: str, key: str, arrays: Dict[str, Any]) -> None:
    try:
        import numpy as np
        d = cache_dir()
        os.makedirs(d, exist_ok=True)
        path = _path(tag, key, "npz")
        tmp = "%s.tmp%d.npz" % (path, os.getpid())
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
    except Exception:
        pass


def load_npy(tag: str, key: str):
    try:
        import numpy as np
        return np.load(_path(tag, key, "npy"))
    except Exception:
        return None


def save_npy(tag: str, key: str, arr: Any) -> None:
    try:
        import numpy as np
        d = cache_dir()
        os.makedirs(d, exist_ok=True)
        path = _path(tag, key, "npy")
        tmp = "%s.tmp%d.npy" % (path, os.getpid())
        np.save(tmp, arr)
        os.replace(tmp, path)
    except Exception:
        pass


def array_part(a: Any) -> bytes:
    """Stable bytes fingerprint part for an optional ndarray."""
    if a is None:
        return b"<none>"
    import numpy as np
    aa = np.asarray(a)
    return b"|".join([str(aa.shape).encode(), str(aa.dtype).encode(),
                      aa.tobytes()])
