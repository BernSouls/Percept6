"""M63 / D16 -- v4 IllusoryContour MUST read the EndStopped input's theta under "ENDSTOPPED".

Defect: v4's IllusoryContour pairing read `slot_value(d.sigma, "ILLUSORY_CONTOUR", "theta", ...)`
on the INPUT detections, which are EndStopped (class "ENDSTOPPED"), not IllusoryContour. Both class
names map `theta` to slot 0 today, so the value is bit-identical now -- but the class name is
semantically wrong and breaks the moment the slot tables diverge (ILLUSORY_CONTOUR.theta moved).
This is a latent defect; the test asserts the source reads the CORRECT class. It FAILS on old code.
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

from lenses import v4 as V4


def test_illusory_pairing_reads_endstopped_class_for_input_theta():
    src = inspect.getsource(V4.IllusoryContourLens.step)
    #: the input detections are EndStopped; both theta reads must name "ENDSTOPPED"
    assert 'slot_value(d1.sigma, "ENDSTOPPED", "theta"' in src, (
        "theta1 reads the wrong class (D16)")
    assert 'slot_value(d2.sigma, "ENDSTOPPED"' in src, (
        "theta2 reads the wrong class (D16)")
    #: and must NOT read ILLUSORY_CONTOUR on the input detections
    assert 'slot_value(d1.sigma, "ILLUSORY_CONTOUR"' not in src, (
        "theta1 still reads ILLUSORY_CONTOUR on an EndStopped input (D16)")
    assert 'slot_value(d2.sigma, "ILLUSORY_CONTOUR"' not in src, (
        "theta2 still reads ILLUSORY_CONTOUR on an EndStopped input (D16)")


def test_endstopped_and_illusory_theta_share_slot_index_today():
    """Documents WHY the defect is latent: both class names map theta to slot 0, so the value is
    bit-identical now -- the fix is a correctness/robustness fix, not a value change."""
    from core.slots import slot_index
    assert slot_index("ENDSTOPPED", "theta") == slot_index("ILLUSORY_CONTOUR", "theta")
