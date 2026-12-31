"""Local graph cache keyed by image content, settings, and writer sources."""
from __future__ import annotations

import copy
import hashlib
import os
import pickle
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from contracts.digests import settings_digest, source_digest
from fixed_features.build import ImageGraph, build_graph
from fixed_features.recipe import ensure_recipe

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = Path(os.environ.get("PERCEPT_GRAPH_CACHE", ROOT / ".cache" / "graphcache"))
#: [A1] writer-relevant source dirs (post-flatten layout).  The
#: pre-flatten names hashed only "<missing>" placeholders, so the
#: frontend digest never moved when writer code changed and stale
#: cached graphs survived code edits.
_SOURCE_DIRS = ("fixed_features", "contours_ownership", "enclosure", "contracts")
_SOURCE_FILES: tuple = ()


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


def _copy_graph(graph: ImageGraph) -> ImageGraph:
    """Shallow-copy a cached graph's top-level mutable containers.

    [A1] The LRU/disk master must never escape: callers (load_view's
    without_classes, placemap, tests) were free to mutate the shared
    object's dicts/lists in place.  Scalars and the frozen-set
    subgraph structure are shared; every dict/list field is copied
    (det_counts one level deep), as is subgraph.edge_params."""
    g = copy.copy(graph)
    g.sigs = dict(graph.sigs)
    g.node_anchor = dict(graph.node_anchor)
    g.node_positions = dict(graph.node_positions)
    g.det_counts = {k: dict(v) for k, v in graph.det_counts.items()}
    g.skipped_lenses = list(graph.skipped_lenses)
    g.t_junction_positions = list(graph.t_junction_positions)
    g.vertex_junction_positions = list(graph.vertex_junction_positions)
    g.v1_dets = list(graph.v1_dets)
    if graph.subgraph is not None:
        sg = copy.copy(graph.subgraph)
        # [A3] copy EVERY mutable Subgraph dict: previously only
        # edge_params was copied, so caller mutation of weights /
        # node_weights / anchor_of_node / signature_overrides on a
        # returned graph silently corrupted the cached master.
        for _fld in ("edge_params", "weights", "node_weights",
                     "anchor_of_node", "signature_overrides"):
            if hasattr(sg, _fld):
                setattr(sg, _fld, dict(getattr(graph.subgraph, _fld)))
        g.subgraph = sg
    return g


def get_or_build(image: np.ndarray) -> ImageGraph:
    """Return a cached graph or build it from the supplied image.

    [A1] Always returns a container copy; the cached master object
    stays pristine (identity ``is`` is no longer guaranteed)."""
    image = np.ascontiguousarray(image)
    return _copy_graph(_read_or_build(Path(CACHE_DIR), key_for(image),
                                      image.shape, image.dtype.str,
                                      image.tobytes()))
