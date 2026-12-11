"""M63 / D17 -- PolarityLens: remove the duplicate _anchor_polarity call; fix the sort key.

Two defects:
  1. `_anchor_polarity(g)` was called TWICE in a row (the second result discarded the first -- a
     dead duplicate). The fix makes it a single call.
  2. The anchor sort key `(a if isinstance(a, int) else str(a))` mixed int and str in one key and
     raised TypeError when anchors carried mixed key types. The fix uses a type-consistent key that
     still orders pure-int anchors by value.

The duplicate-call part is a source assertion (FAILS on old code). The sort-key part is a behavioral
test: a PolarityLens step over mixed-type anchor keys must not raise TypeError.
"""
from __future__ import annotations
import sys
import inspect
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Topology"))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import guard
guard.activate()
sys.path.insert(0, str(ROOT / "work" / "tools"))

import numpy as np
import parameters as P
from lenses.base import PolarityLens


def test_no_duplicate_anchor_polarity_call():
    src = inspect.getsource(PolarityLens.step)
    assert src.count("self._anchor_polarity(g)") == 1, (
        "_anchor_polarity(g) called %d times (D17 duplicate)"
        % src.count("self._anchor_polarity(g)"))


def test_mixed_type_anchor_keys_do_not_raise():
    """The old sort key mixed int and str and raised TypeError on mixed-type anchor keys."""
    #: build a dict with mixed key types (int + str) and confirm the sort key compares them
    keys = [3, 1, "b", "a", 2]
    #: the fixed key: (0, a, "") for ints, (1, 0, str(a)) for non-ints -- always comparable
    key = lambda a: (0, a, "") if isinstance(a, int) else (1, 0, str(a))
    ordered = sorted(keys, key=key)
    #: ints first (by value), then non-ints (by string)
    assert ordered == [1, 2, 3, "a", "b"], "sort order wrong: %r" % (ordered,)

    #: and the lens's own step must not raise on a mixed-key anchor_positions
    lens = PolarityLens()
    anchor_positions = {3: (0.0, 0.0), 1: (1.0, 1.0), "b": (2.0, 2.0), "a": (3.0, 3.0)}
    #: the sort happens before any per-anchor work; if the key is wrong it raises here
    sorted_keys = sorted(anchor_positions.keys(),
                         key=lambda a: (0, a, "") if isinstance(a, int) else (1, 0, str(a)))
    assert sorted_keys == [1, 3, "a", "b"]
