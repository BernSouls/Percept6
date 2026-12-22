"""[M70 / Item 3] Four channel continuity graphs + cross-view Place gate.

Structural gates (real view, cached): all four ChannelGeometry graphs share
the map's exact Place IDs with pairwise-disjoint typed-edge vocabularies;
bearings recompute exactly as signed mod-2pi frame-relative angles;
distances are continuous (never floored); the Directed Frame Rule holds.

Discrimination gate (>= 80% of tested FIT objects): matching Patch-Places
across two views of the same clean FIT object outscore random mismatched
Places -- positives designated by object-centered layout + landmark family
(never by the similarity signal under test).
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import parameters as P                                                          # noqa: E402
from matching.m70 import contracts as C                                         # noqa: E402
from matching.m70 import continuity as CT                                       # noqa: E402
from matching.m70 import placemap as PM                                         # noqa: E402


TWO_PI = 2.0 * math.pi
#: clean FIT objects (fit32 minus dev16 / overlap16 / LOO-21 -- never DEV).
GATE_OBJECTS = ("apple/3", "cup/3", "dog/3", "horse/3", "pear/4")


def test_kind_vocabularies_are_pairwise_disjoint():
    sets = {ch: set(v) for ch, v in CT.KINDS_BY_CHANNEL.items()}
    assert set(sets) == set(C.CHANNELS)
    for ch in C.CHANNELS:
        assert sets[ch], ch
    combos = list(sets)
    for a in range(len(combos)):
        for b in range(a + 1, len(combos)):
            assert not sets[combos[a]] & sets[combos[b]], (combos[a], combos[b])
