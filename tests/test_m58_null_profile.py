"""M58 / PART 1a -- `chance_corrected` must ENABLE, and its null must REPRODUCE.

Two verified defects this pins:

  F9c  `chance_corrected` raised `KeyError: node-null profile lacks shared lens classes:
       ColorBoundary` unless a caller monkeypatched `NODE_NULL_PATH`, because the default profile
       was the frozen M56 file, which predates lens classes today's front end produces.
  F11  that frozen profile does not reproduce on this tree at all (19 of 23 classes return).

The default is now `objective_node_null_m58.json`, calibrated after the front-end fixes on 16
RESERVED objects that are excluded from the headline decision set.  Reproduction is an AGGREGATE
property: `--verify` recomputes the whole 36-pair plan and requires 1e-9 (measured: 19/19 classes,
worst 0.000e+00, same flag digest).  A single pair's mean is NOT comparable with the stored
aggregate and was what made the M57 profile look unreproducible.

An uncalibrated lens class (`Onset`, `Orientation`) is scored at chance = 1.0, i.e. it earns ZERO
credit under the corrected term -- never a fabricated baseline.  That is stated in the profile and
asserted here.
"""
import json
import os
import sys

import pytest

from pathlib import Path

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from matching import objective as OBJ  # noqa: E402


def test_default_profile_is_the_m58_one():
    assert OBJ.NODE_NULL_PATH.name == "objective_node_null_m58.json"
    assert "m58-unrelated-aligner-best-v1" in OBJ.NODE_NULL_SCHEMAS


def test_default_profile_loads_without_a_monkeypatch():
    """F9c: this is the call that used to raise KeyError on the frozen M56 file.

    [M58 / PART 3] The default is no longer ONE file: it is the profile calibrated on the graph view
    the caller is aligning (`places_only` for the sparse read, `joined` when the dense node set is
    in the graph).  The assertion is therefore the stronger one -- the default loads, and what it
    loads MATCHES the view -- rather than a fixed filename.
    """
    import parameters as P
    prof = OBJ.load_node_null_profile()
    want = "joined" if bool(getattr(P, "PLACEMENT_DENSE_JOIN", False)) else "places_only"
    assert prof.get("aligner_view", "places_only") == want, \
        "default profile's view does not match the graph view being aligned"
    assert len(prof["null_by_lens_class"]) >= 19
    #: and each view's profile is the one with that view's own schema
    sparse = OBJ.load_node_null_profile(joined=False)
    assert sparse["schema"] == "m58-unrelated-aligner-best-v1"
    assert sparse["null_by_lens_class"] is not prof["null_by_lens_class"]


def test_profile_covers_every_lens_class_the_estimator_emits():
    """The KeyError was a MISSING CLASS; a profile must name every class it cannot calibrate."""
    prof = OBJ.load_node_null_profile()
    named = set(prof["null_by_lens_class"]) | set(prof["uncalibrated_lens_classes"])
    for cls in ("ColorBoundary", "TextureBoundary", "BoundaryArc", "ContourFragment",
                "IllusoryContour", "Onset", "Orientation"):
        assert cls in named, cls


def test_uncalibrated_class_scores_zero_credit_not_a_fabricated_null():
    prof = OBJ.load_node_null_profile()
    for name in prof["uncalibrated_lens_classes"]:
        assert name not in prof["null_by_lens_class"]
        assert int(prof["samples_by_lens_class"][name]) == 0
    #: the scorer's own convention: no calibration => chance 1.0 => (1 - chance) == 0 credit
    assert "chance=1.0" in prof["how_uncalibrated_is_scored"]


def test_profile_declares_its_leakage_posture():
    prof = OBJ.load_node_null_profile()
    assert prof["reference_objects"], "the reserved references must be named"
    res = json.loads((ROOT / "Topology" / "m58_null_reserved.json").read_text())
    #: every reference is excluded from the headline
    for o in prof["reference_objects"]:
        assert o not in set(res["headline_after_exclusion"])
    #: and no reference is in DEV or FRESH
    d = json.loads((ROOT / "Topology" / "m57_splits.json").read_text())
    touched = set(d["dev"]) | {q.split("/")[0] + "/" + q.split("/")[1].split("-")[0]
                               for q in d["fresh"]}
    assert not (set(prof["reference_objects"]) & touched)


def test_old_profiles_are_still_loadable():
    """No revert: every earlier read must stay re-enterable."""
    for f in ("objective_node_null.json", "objective_node_null_m57.json"):
        prof = OBJ.load_node_null_profile(ROOT / "matching" / f)
        assert prof["schema"] in OBJ.NODE_NULL_SCHEMAS
