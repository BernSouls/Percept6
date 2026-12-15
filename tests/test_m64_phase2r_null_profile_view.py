"""Phase 2R node-null profiles must match the graph view actually aligned."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from matching.objective import load_node_null_profile


def _profile(view: str) -> dict:
    return {
        "schema": "m58-unrelated-aligner-best-v1",
        "aligner_view": view,
        "null_by_lens_class": {"Color": 0.5},
        "samples_by_lens_class": {"Color": 3},
        "uncalibrated_lens_classes": [],
    }


def test_places_only_null_cannot_be_used_for_joined_graph(tmp_path: Path):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(_profile("places_only")), encoding="utf-8")
    with pytest.raises(ValueError, match="view mismatch"):
        load_node_null_profile(path=path, joined=True)


def test_view_matched_profiles_load(tmp_path: Path):
    for view, joined in (("places_only", False), ("joined", True)):
        path = tmp_path / (view + ".json")
        path.write_text(json.dumps(_profile(view)), encoding="utf-8")
        loaded = load_node_null_profile(path=path, joined=joined)
        assert loaded["aligner_view"] == view
