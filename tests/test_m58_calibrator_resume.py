"""The expensive null calibrator checkpoints atomically and resumes exact plan progress."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Topology import m58_calibrate_null as cal


def test_calibration_resumes_from_checkpoint_without_repeating_completed_pairs(
        tmp_path, monkeypatch):
    refs = ["apple/1", "apple/2", "car/1", "car/2"]
    pairs = [("apple/1", "apple/2"), ("car/1", "car/2")]
    monkeypatch.setattr(cal, "reserve", lambda: {"reference_objects": refs})
    monkeypatch.setattr(cal, "_plan", lambda _refs: pairs)
    monkeypatch.setattr(cal, "ROOT", tmp_path)
    monkeypatch.setattr(cal, "OUT", tmp_path / "places.json")
    monkeypatch.setattr(cal, "OUT_DENSE", tmp_path / "joined.json")
    monkeypatch.setattr(cal, "_stored", lambda *args: "image")

    import parameters as P
    for name in ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN",
                 "PLACEMENT_DOOR_DENSE_WIRING", "MATCH_OBJECTIVE",
                 "PLACEMENT_MATCHER_ENABLED", "PLACEMENT_SCORE_EVIDENCE",
                 "PLACEMENT_NODE_COLOUR", "CHROMATIC_OPPONENT_COLOR_CONSTANCY",
                 "POLARITY_RICH_FIELD_UNIFIED", "EDGE_SURFACE_GROUPING_POST_TIER3"):
        monkeypatch.setattr(P, name, getattr(P, name))
    from matching import placement_frontend as FE
    monkeypatch.setattr(FE, "apply_recipe", lambda: None)
    monkeypatch.setattr(FE, "cell", lambda *_args: (
        None, SimpleNamespace(sigs={"n": ("FakeClass", object())}), None))
    seen = []

    def aligned(_ga, _gb, dense=False):
        seen.append(bool(dense))
        return {"FakeClass": [0.25]}

    monkeypatch.setattr(cal, "_raw_aligned_values", aligned)

    assert cal.main(phase2r=True, batch_size=1, max_pairs=1) == 0
    progress = tmp_path / "Topology" / "results" / "m58_null_progress_places_phase2r.json"
    state = json.loads(progress.read_text())
    assert len(state["pairs"]) == 1
    assert not (tmp_path / "places.json").exists()

    assert cal.main(phase2r=True, batch_size=1, max_pairs=1, resume=True) == 0
    assert len(seen) == 2
    assert not progress.exists()
    profile = json.loads((tmp_path / "places.json").read_text())
    assert profile["reference_pairs"] == [list(p) for p in pairs]
    assert profile["samples_by_lens_class"]["FakeClass"] == 2
