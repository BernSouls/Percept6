"""M60 / PART 1a -- the shipped bundle loads, and a digest drift FAILS LOUDLY.

THE DEFECT (K3).  `PlacementBundle.load()` REFUSED, and the refusal was correct: the frozen file
carried `code_digest b208b022e1d7` while this tree computes `6cba58e75f66`.  The shipped
configuration named a sigma rule (`largest`) that the tree no longer uses (`matched`), so the
"shipped" recogniser was not runnable at all: every caller that goes through the bundle got an
exception, and the only way to get a number was to bypass the shipped path.

WHY RE-FREEZING IS THE RIGHT REPAIR HERE, AND NOT A SILENCING.  `refreeze_from_current()` reads the
CURRENT file's configuration and hands it back to `freeze()`, so only `code_digest` moves -- it
cannot silently revert the door kind, the content kind, the shortlist or the fusion weights to an
older mission's defaults (M32 hit exactly that).  The configuration this bundle now freezes is the
one this tree actually runs, which is what "shipped" has to mean.

These tests pin both halves: the bundle loads with the shipped settings, and a future edit to the
shipped path that is NOT re-frozen is caught rather than discovered at scoring time.
"""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

BUNDLE = os.path.join(ROOT, "matching", "placement_bundle.json")


def test_the_shipped_bundle_loads():
    from matching.placement_bundle import PlacementBundle
    b = PlacementBundle.load()
    assert b.name == "placement-shipped-v1"


def test_the_frozen_configuration_is_the_one_this_tree_runs():
    """The whole point of K3: the sigma rule in the bundle must be the rule in the code."""
    from matching import placement_frontend as PF
    from matching.placement_bundle import PlacementBundle
    b = PlacementBundle.load()
    assert b.recipe.get("PLACEMENT_FRAME_KEYPOINT_SIGMA") == "matched"
    assert PF.RECIPE.get("PLACEMENT_FRAME_KEYPOINT_SIGMA") == "matched"


def test_the_shipped_settings_survived_the_refreeze():
    """Re-freezing must move the digest and NOTHING else (the M32 regression)."""
    from matching.placement_bundle import PlacementBundle
    b = PlacementBundle.load()
    assert b.shortlist == 8, "S = 8 is part of the shipped configuration"
    assert b.shortlist_rule == "fixed"
    assert abs(b.matcher_weight - 0.375) < 1e-12, "the M19 weight must not move"
    assert b.door_kind == "bag"
    assert b.reference_views == ["000-000"], "M58/M60 baseline: ONE stored view"
    assert b.reserved == ["035-045", "045-180"]


def test_the_weight_comes_from_the_m19_record_not_a_constant():
    from matching.placement_bundle import shipped_weight
    with open(os.path.join(ROOT, "matching", "placement_score_params.json")) as fh:
        assert abs(shipped_weight() - float(json.load(fh)["w"])) < 1e-15


def test_a_code_edit_without_a_refreeze_is_caught():
    """A future drift must fail at LOAD, not at scoring time.  Simulated on a temp copy."""
    import tempfile
    from matching import placement_bundle as PB
    with open(BUNDLE, encoding="utf-8") as fh:
        d = json.load(fh)
    d["code_digest"] = "0" * 64                       # the digest of some other tree
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(d, fh)
        tmp = fh.name
    try:
        with pytest.raises(PB.BundleRefusal) as ei:
            PB.PlacementBundle.load(tmp)
        assert "re-freeze" in str(ei.value)
    finally:
        os.unlink(tmp)


def test_the_digest_covers_the_code_it_claims_to():
    """`compute_code_digest` must hash the modules AND the frozen parameters."""
    from matching import placement_bundle as PB
    assert PB.CODE_MODULES and PB.CODE_DATA
    assert PB.compute_code_digest() == PB.PlacementBundle.load().code_digest
    assert any(m.endswith("joint_mcs.py") for m in PB.CODE_MODULES)


# ------------------------------------------------------------------ PART 1b
def test_the_m58_headline_is_labelled_a_development_number():
    """PART 1b: FRESH was read SEVERAL times, so the headline cannot be a confirmation."""
    t = open(os.path.join(ROOT, "Topology", "M58_STATUS.md"), encoding="utf-8").read()
    assert "read **several times**" in t.lower() or "read several times" in t.lower()
    assert "THIS IS A DEVELOPMENT NUMBER, NOT A CONFIRMATION" in t
    #: the 'read once' claim must be gone, and goneness must be EXPLICIT, not silent
    assert "FRESH was read once and will not be re-scored." in t, \
        "the retracted sentence must remain visible inside the correction"
    assert "### CORRECTION" in t


def test_the_design_and_the_chance_level_are_stated():
    """R6: object counts, gallery size and chance must be in the record."""
    t = open(os.path.join(ROOT, "Topology", "M58_STATUS.md"), encoding="utf-8").read()
    assert "ONE stored view" in t
    assert "8 query objects x 4 views" in t
    assert "8 same-class instances" in t
    assert "chance = 1/8 = 0.1250" in t


def test_the_parameter_carries_the_same_correction():
    t = open(os.path.join(ROOT, "parameters", "_text.py"), encoding="utf-8").read()
    assert "DEVELOPMENT, NOT CONFIRMATION" in t
    assert "read SEVERAL times" in t
    #: and the consequence, in the file that owns the default
    assert "returns to pooled_dice" in t
