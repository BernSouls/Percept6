"""Read both the dense field and graph evidence from one RGB snapshot."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

import parameters as P
from graph.build import ImageGraph, without_classes
from graph.cache import get_or_build
from perception.local_difference import DenseField, dense_settings_key


@dataclass(frozen=True)
class ViewFields:
    image: np.ndarray
    dense: DenseField


@dataclass(frozen=True)
class ViewInput:
    fields: ViewFields
    graph: ImageGraph


@lru_cache(maxsize=4)
def _fields(encoded: bytes, settings_key: tuple) -> ViewFields:
    from perception.local_difference import dense_field

    with Image.open(BytesIO(encoded)) as source:
        rgb = np.asarray(source.convert("RGB"), dtype=np.uint8)
    return ViewFields(rgb, dense_field(rgb))


def load_fields(path: str | Path) -> ViewFields:
    """Read pixels and their dense field, without building a graph."""
    return _fields(Path(path).read_bytes(), dense_settings_key())


def load_view(path: str | Path) -> ViewInput:
    """Read graph evidence and dense measurements from the same RGB input."""
    fields = load_fields(path)
    graph = get_or_build(fields.image)
    if P.VIEWGRAPH_DROP_CLASSES:
        graph = without_classes(graph, P.VIEWGRAPH_DROP_CLASSES)
    return ViewInput(fields, graph)
