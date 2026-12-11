"""M63 / D20 -- _run_surface_grouping is a provably dead path; retire with a reason.

VERIFICATION:
  * Surface detections are emitted by SurfaceLens in the HIGHER-LENS tier, which the pipeline
    drives at pipeline.py line ~1406 (inside `if P.HIGHER_LENS_ENABLED:`), AFTER `binder.step`
    (line ~1380). D_bind = D_base ∪ D_op is built BEFORE the higher tier runs, so Surface
    detections NEVER enter the binder's `dets` in the same step.
  * `_run_surface_grouping` builds `normals` only from `d.k == "Surface"` detections in `dets`.
    With no Surface detections, `normals` is empty, `rep` (which requires `d.alpha in normals`)
    is empty, and the function returns at `if len(anchors) < 2: return`.
  * `peaks_to_position_detections` (perception/contour_peak.py) is defined but never called, so
    the Position detections the rep map needs are not produced on that route either.

The audit directs: "fix ordering or retire dead path w/ reason". The ordering fix (moving the call
out of binder.step into the pipeline after the higher tier) is a larger restructuring; the path is
provably dead, so we RETIRE it with an explicit guard + diagnostic counter, preserving the code.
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


def test_surface_grouping_is_guarded_as_dead_path():
    from orchestration.binder import Binder
    src = inspect.getsource(Binder._run_surface_grouping)
    #: the function must carry an explicit dead-path guard with the ordering reason
    assert "DEAD PATH" in src or "dead path" in src, (
        "_run_surface_grouping lacks a dead-path guard/reason (D20)")
    assert "HIGHER" in src or "higher" in src, (
        "the guard must state the higher-tier ordering reason (D20)")


def test_surface_detections_are_not_in_binder_dets_ordering():
    """The pipeline drives the higher tier (Surface) AFTER binder.step, so Surface detections
    cannot reach _run_surface_grouping's dets in the same step."""
    from orchestration import pipeline as PL
    src = inspect.getsource(PL.Pipeline.step)
    #: binder.step call site must appear BEFORE the higher-lens tier driver (_run_higher_lens)
    bi = src.find("self.binder.step")
    hi = src.find("_run_higher_lens")
    assert bi != -1 and hi != -1 and bi < hi, (
        "binder.step does not run before the higher tier (D20 ordering)")
