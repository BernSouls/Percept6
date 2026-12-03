"""Corpus path helpers for the M57 harness.

The ETH-80 mirror keeps one directory per instance, and the directory NAME is not always the
instance number in the filename (`2/10/car14-090-022.png` is car instance 10).  Every M57 script
therefore resolves a path by GLOB on the `<class><inst>-<view>.png` name inside the class's
instance directory, the way `Topology/m54_close_c_localise.py` does, instead of guessing the name
from the directory.
"""
from __future__ import annotations

import glob
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data", "ETH-80-master")
CLASS_ID = {"apple": 1, "car": 2, "cow": 3, "cup": 4,
            "dog": 5, "horse": 6, "pear": 7, "tomato": 8}
CLASSES = tuple(CLASS_ID)


def _find(obj: str, view: str) -> str:
    cls, inst = obj.split("/")
    cid = CLASS_ID[cls]
    cands = [p for p in glob.glob(os.path.join(DATA, str(cid), str(inst), f"*-{view}.png"))
             if not p.endswith("-map.png")]
    if len(cands) != 1:
        raise FileNotFoundError(f"{obj} view {view}: expected 1 image, found {cands}")
    return cands[0]


def stored_view(obj: str, view: str = "000-000") -> str:
    return _find(obj, view)


def query_path(obj: str, view: str = "090-022") -> str:
    return _find(obj, view)


def all_objects():
    return [f"{c}/{i}" for c in CLASSES for i in range(1, 11)]
