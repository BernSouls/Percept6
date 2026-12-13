"""M64-A A8: the bundle load/freeze contract.

Two obligations:
  * ``PlacementBundle.load()`` MUST pass on the current tree (the bundle was
    re-frozen after the P0 wiring fix moved ``compute_code_digest``).
  * ``PlacementBundle.load()`` MUST REFUSE when the frozen code_digest does not
    match the current tree -- a drift-failing test.  We build a bundle whose
    ``code_digest`` is deliberately wrong and confirm the refusal fires, so the
    guard cannot silently regress.
"""

import json
import os
import tempfile

import pytest

from matching.placement_bundle import (
    PlacementBundle,
    BundleRefusal,
    compute_code_digest,
    BUNDLE_PATH,
)


def _valid_bundle_dict(digest: str) -> dict:
    """A structurally-valid bundle dict pointing at an arbitrary digest."""
    return {
        "name": "drift-probe",
        "shortlist": 8,
        "rrf_k": 60,
        "rerank": "plain",
        "door": {"kind": "bag", "n_hits": 8},
        "appearance": {"kind": "colour_rings"},
        "matcher": {},
        "frontend": {},
        "references": {"k": 1, "views": ["000-000"]},
        "shortlist_rule": "fixed",
        "margin_tau": 0.0,
        "code_digest": digest,
    }


def test_bundle_load_passes_on_current_tree():
    """The shipped bundle must load on the current code (A8 core obligation)."""
    b = PlacementBundle.load()
    assert b is not None
    assert str(b.code_digest) == compute_code_digest()


def test_bundle_load_refuses_on_code_digest_drift():
    """A bundle frozen for different code MUST be refused, not silently accepted."""
    wrong = "deadbeef" * 8
    assert wrong != compute_code_digest()
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "bundle.json")
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(_valid_bundle_dict(wrong), fh)
        with pytest.raises(BundleRefusal):
            PlacementBundle.load(p)


def test_bundle_load_refuses_on_missing_digest_field():
    """A bundle without a code_digest field MUST be refused (no guessing)."""
    d = _valid_bundle_dict(compute_code_digest())
    del d["code_digest"]
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "bundle.json")
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(d, fh)
        with pytest.raises(BundleRefusal):
            PlacementBundle.load(p)


def test_shipped_bundle_file_matches_current_digest():
    """The committed bundle file on disk matches the current code digest."""
    assert os.path.exists(BUNDLE_PATH)
    with open(BUNDLE_PATH, "rb") as fh:
        d = json.loads(fh.read().decode("utf-8"))
    assert str(d["code_digest"]) == compute_code_digest()
