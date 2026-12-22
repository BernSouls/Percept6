"""RGB, perceptual anchors/signatures, and dense fields for M70.

The view graph and dense field are separate measurements. No legacy matcher
side, dense-join attachment, gallery record, or memory is constructed here.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from matching.m70 import _require_enabled

if TYPE_CHECKING:
    from graph.build import ImageGraph
    from perception.local_difference import DenseField


@dataclass(frozen=True)
class ViewFields:
    image: np.ndarray
    dense: DenseField


@dataclass(frozen=True)
class ViewInput:
    fields: ViewFields
    graph: ImageGraph


def prepare() -> None:
    """Initialize the shared graph recipe before a build or a cache check."""
    _require_enabled("m70.frontend")
    import _bootstrap  # applies environment overrides before the first recipe
    from graph.recipe import ensure_recipe

    ensure_recipe()


@lru_cache(maxsize=4)
def _fields(encoded: bytes, settings_key: str) -> ViewFields:
    from perception.local_difference import dense_field

    # Key by bytes rather than pathname/mtime, including for overwritten images.
    with Image.open(BytesIO(encoded)) as source:
        rgb = np.asarray(source.convert("RGB"), dtype=np.uint8)
    return ViewFields(rgb, dense_field(rgb, border_mode="reflect", linear_chroma=True))


def load_fields(path: str) -> ViewFields:
    """Load pixels and their dense field, without building a view graph."""
    from matching.core_digests import flag_digest

    prepare()
    return _fields(Path(path).read_bytes(), flag_digest())


@lru_cache(maxsize=4)
def _graph(graph_key: str, shape: tuple[int, ...], pixels: bytes) -> ImageGraph:
    from matching import placement_cache

    rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(shape)
    return placement_cache.get_or_build(rgb, "m70")


def load_view(path: str) -> ViewInput:
    """Read graph evidence and dense measurements from the same RGB input."""
    from matching import placement_cache
    import parameters as P

    fields = load_fields(path)
    rgb = fields.image
    graph = _graph(placement_cache.key_for(rgb), rgb.shape, rgb.tobytes())
    drop = tuple(P.VIEWGRAPH_DROP_CLASSES)
    if drop:
        from graph.build import without_classes

        graph = without_classes(graph, drop)
    return ViewInput(fields, graph)
