"""Read both the dense field and graph evidence from one RGB snapshot."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

import contracts._text as P
from fixed_features.build import ImageGraph, without_classes
from fixed_features.cache import get_or_build
from fixed_features.local_difference import DenseField, dense_settings_key


@dataclass(frozen=True)
class ViewFields:
    image: np.ndarray
    dense: DenseField


@dataclass(frozen=True)
class ViewInput:
    fields: ViewFields
    graph: ImageGraph


def _resize_width(rgb: np.ndarray, width: int) -> np.ndarray:
    """Resize RGB pixels TO `width` px wide, preserving aspect.

    [Build P] honoring the working-size contract at load time bounds
    downstream dense-field/graph memory (native-res extraction OOMs:
    a 3072x2048 decode is ~19MB but the dense field + graph at that
    resolution are not).  Pixels already at `width` return the
    input array untouched, so callers passing the native width (or
    None, below) stay bit-identical."""
    h, w = rgb.shape[:2]
    if w == width or w <= 0:
        return rgb
    nh = max(1, int(round(h * float(width) / float(w))))
    resample = getattr(Image, "BICUBIC", None)
    if resample is None:
        resample = Image.Resampling.BICUBIC
    return np.asarray(
        Image.fromarray(rgb).resize((int(width), nh), resample),
        dtype=np.uint8)


@lru_cache(maxsize=4)
def _fields(encoded: bytes, settings_key: tuple,
            size: int | None = None) -> ViewFields:
    from fixed_features.local_difference import dense_field

    with Image.open(BytesIO(encoded)) as source:
        rgb = np.asarray(source.convert("RGB"), dtype=np.uint8)
    if size is not None:
        rgb = _resize_width(rgb, int(size))
    fields = ViewFields(rgb, dense_field(rgb))
    #: [A1] the LRU master must be immutable: no caller mutates dense
    #: maps in place (verified by grep), so write-protect the shared
    #: arrays once; load_fields copies the containers per call.
    fields.image.setflags(write=False)
    for _arr in fields.dense.maps.values():
        if isinstance(_arr, np.ndarray):
            _arr.setflags(write=False)
    return fields


def _copy_fields(fields: ViewFields) -> ViewFields:
    """Container copy of cached fields (arrays shared, read-only)."""
    import copy as _copy

    dense = _copy.copy(fields.dense)
    dense.maps = dict(fields.dense.maps)
    dense.stats = dict(fields.dense.stats)
    return ViewFields(fields.image, dense)


def load_fields(path: str | Path, size: int | None = None) -> ViewFields:
    """Read pixels and their dense field, without building a graph.

    [Build P] `size` (optional working width in px) resizes the
    decoded pixels BEFORE the dense field is computed, so every
    downstream coordinate (field nodes, graph anchors, placemap
    places) lives in the resized frame consistently.  `size=None`
    (default) or an image already at `size` px wide is
    bit-identical to the historical native-res path."""
    return _copy_fields(_fields(Path(path).read_bytes(),
                                 dense_settings_key(), size))


def load_view(path: str | Path, size: int | None = None) -> ViewInput:
    """Read graph evidence and dense measurements from the same RGB input.

    [Build P] `size` forwards to `load_fields` (see there); the
    image graph is built from the same (possibly resized) pixels,
    so graph anchors share the fields' frame."""
    fields = load_fields(path, size=size)
    graph = get_or_build(fields.image)
    if P.VIEWGRAPH_DROP_CLASSES:
        graph = without_classes(graph, P.VIEWGRAPH_DROP_CLASSES)
    return ViewInput(fields, graph)
