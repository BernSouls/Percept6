"""Local graph cache keyed by image content, settings, and writer sources."""
from __future__ import annotations

import hashlib
import os
import pickle
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from mechanisms.contracts.digests import settings_digest, source_digest
from mechanisms.fixed_features.build import ImageGraph, build_graph
from mechanisms.fixed_features.recipe import ensure_recipe

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = Path(os.environ.get("PERCEPT_GRAPH_CACHE", ROOT / ".cache" / "graphcache"))
_SOURCE_DIRS = ("core", "perception", "lenses", "graph", "dynamics", "parameters")
_SOURCE_FILES = ("concept_graph.py",)


def frontend_source_digest(root: Path = ROOT) -> str:
    """Identify the entire graph writer, independent of matcher source."""
    sources = list(_SOURCE_FILES)
    for folder in _SOURCE_DIRS:
        sources.extend(p.relative_to(root).as_posix() for p in (root / folder).glob("*.py"))
    return source_digest(root, sources)


@lru_cache(maxsize=1)
def _loaded_source_digest() -> str:
    # Runtime code was loaded from this checkout. A new process reads new code.
    return frontend_source_digest()


def key_for(image: np.ndarray) -> str:
    image = np.ascontiguousarray(image)
    ensure_recipe()
    h = hashlib.sha256()
    h.update(repr((image.dtype.str, image.shape)).encode())
    h.update(_loaded_source_digest().encode())
    h.update(settings_digest().encode())
    h.update(image.tobytes())
    return h.hexdigest()


@lru_cache(maxsize=4)
def _read_or_build(cache_dir: Path, key: str, shape: tuple[int, ...],
                   dtype: str, pixels: bytes) -> ImageGraph:
    path = cache_dir / f"{key}.pkl"
    try:
        with path.open("rb") as fh:
            graph = pickle.load(fh)  # Local cache only; do not import external pickles.
        if isinstance(graph, ImageGraph):
            return graph
    except (FileNotFoundError, EOFError, pickle.UnpicklingError, ImportError, AttributeError):
        pass

    image = np.frombuffer(pixels, dtype=np.dtype(dtype)).reshape(shape)
    graph = build_graph(image, key[:12])
    cache_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache_dir, suffix=".tmp", delete=False) as fh:
        tmp = Path(fh.name)
        try:
            pickle.dump(graph, fh, protocol=4)
            fh.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return graph


def get_or_build(image: np.ndarray) -> ImageGraph:
    """Return a cached graph or build it from the supplied image."""
    image = np.ascontiguousarray(image)
    return _read_or_build(Path(CACHE_DIR), key_for(image), image.shape,
                          image.dtype.str, image.tobytes())
