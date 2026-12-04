"""M58 / PART 3 -- the place term was DEAD in every M58 read, and now it can be live.

THE DEFECT, measured.  `work/tools/m58_scorer.py::_apply` sets
`P.PLACEMENT_DENSE_FIELD = bool(dense)` and `PLACEMENT_DENSE_JOIN = bool(dense)`, and every M58
read calls `score_pair(..., dense=False)` -- the deployed configuration, which has the dense layer
off.  With `PLACEMENT_DENSE_FIELD` off, `placement_join.place_frame_scores` has nothing to read and
returns `(None, record)`, and `objective.py` OMITS an unmeasured term from the arithmetic mean
(`measured_mean([v for _k, v in terms if v is not None])`).  So the place term -- the one dense
content path R7 permits -- was absent from every number this mission produced.

Measured per-term AUC on four queries' 8-shortlists with `chance_corrected`:
    cow/1    score 0.571 | place None | node_query 0.714 | node_stored 0.857 | edge 0.429
    dog/1, cup/1    place None as well
`place` is absent, not zero: the term is not in the sum at all.

THE SECOND DEFECT, found by turning it on: the joined graph's node set includes DENSE_FIELD, and
the M58 null profile was aligned on `places_only`, so the dense path raised
    KeyError: node-null profile lacks shared lens classes: DENSE_FIELD
on its first pair.  The tempting repair -- declare DENSE_FIELD "uncalibrated" -- is worse than the
crash: the sentinel is chance=1.0, every dense node earns zero credit, and the place term would be
quietly dead while looking measured.  So the joined view gets its own CALIBRATED profile, chosen by
the view actually being aligned (`load_node_null_profile(joined=None)` reads
`PLACEMENT_DENSE_JOIN`), and it is a different schema so the two files cannot be confused.

THE THIRD FACT, and the honest limit of this part: on an identity pair the place term SATURATES.
Identity recovery on four objects, scored through `place_pair_credit` itself:
    pear/2  position AUC 1.0000  both 0.9975 | apple/1 1.0000 / 1.0000
    cow/1   1.0000 / 1.0000                  | cup/1   1.0000 / 0.9979
with `position.same_mean` exactly 1.0: an identity pair's three slot gaps are all zero, so the
credit is the ceiling by construction.  The separation it DOES carry is against a different node of
the same place (`diff_mean` 0.145-0.208), i.e. it is a position code inside a place, not evidence
about which object this is.  That is F7 and it is why PART 3 measures the term on the TASK (true
object above impostors) and not on this diagonal.
"""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "work", "tools"))

CORPUS = os.path.join(ROOT, "data", "ETH-80-master")
IMG_Q = os.path.join(CORPUS, "1", "1", "apple1-000-000.png")
IMG_R = os.path.join(CORPUS, "1", "2", "apple2-000-000.png")


def test_the_scorer_ties_the_dense_flags_to_its_dense_argument():
    """The mechanism the defect ran through: one flag, set from one argument, read in one place."""
    import inspect
    import m58_scorer as S
    src = inspect.getsource(S.score_pair)
    assert "dense: bool = False" in src
    apply_src = inspect.getsource(S._apply)
    assert "P.PLACEMENT_DENSE_FIELD = bool(dense)" in apply_src
    assert "P.PLACEMENT_DENSE_JOIN = bool(dense)" in apply_src


def test_an_unmeasured_place_term_is_omitted_not_counted_as_zero():
    """`None` must leave the mean, or a dead term would silently halve every score."""
    import inspect
    from matching import objective as O
    src = inspect.getsource(O)
    assert "measured_mean([v for _k, v in terms])" in src
    #: and the omission is inside `measured_mean` itself, which drops None
    m = inspect.getsource(O.measured_mean)
    assert "if t is not None" in m


def test_the_null_profile_is_chosen_by_the_view_being_aligned():
    import inspect
    from matching import objective as O
    src = inspect.getsource(O.load_node_null_profile)
    assert "PLACEMENT_DENSE_JOIN" in src, "the default must follow the graph view"
    assert "NODE_NULL_PATH_JOINED" in src


def test_the_two_profiles_are_different_schemas():
    """A places-only null must never be mistaken for a joined one."""
    from matching import objective as O
    assert "m58-unrelated-aligner-best-v1" in O.NODE_NULL_SCHEMAS
    assert "m58-unrelated-aligner-best-joined-v1" in O.NODE_NULL_SCHEMAS
    assert len(set(O.NODE_NULL_SCHEMAS)) == len(O.NODE_NULL_SCHEMAS)


def test_the_joined_profile_exists_and_covers_the_dense_class():
    """The fix is a measurement, not a declaration: DENSE_FIELD must be CALIBRATED."""
    p = os.path.join(ROOT, "matching", "objective_node_null_m58_joined.json")
    if not os.path.exists(p):
        pytest.skip("joined profile not yet calibrated in this checkout")
    prof = json.load(open(p, encoding="utf-8"))
    assert prof["schema"] == "m58-unrelated-aligner-best-joined-v1"
    assert prof["aligner_view"] == "joined"
    assert "DENSE_FIELD" in prof["null_by_lens_class"], \
        "DENSE_FIELD is not calibrated -- the place term would be dead at chance=1.0"
    n = int(prof["samples_by_lens_class"]["DENSE_FIELD"])
    assert n > 0, "DENSE_FIELD was seen but never selected on an unrelated pair"
    assert 0.0 <= float(prof["null_by_lens_class"]["DENSE_FIELD"]) < 1.0


def test_the_places_profile_is_untouched():
    """Every PART 1 number was produced against it; the joined run must not rewrite it."""
    p = os.path.join(ROOT, "matching", "objective_node_null_m58.json")
    prof = json.load(open(p, encoding="utf-8"))
    assert prof["schema"] == "m58-unrelated-aligner-best-v1"
    #: this file was calibrated BEFORE `aligner_view` was recorded; the field that makes it a
    #: places-only profile is the ABSENCE of the dense class, which is what the read checks.
    assert prof.get("aligner_view", "places_only") == "places_only"
    assert "DENSE_FIELD" not in prof["null_by_lens_class"]


@pytest.mark.skipif(not os.path.exists(IMG_Q), reason="corpus not fetched")
def test_the_place_term_is_present_when_dense_is_on():
    """End to end: with the dense wiring on, `place` is a measured number, not None."""
    import m58_scorer as S
    r = S.score_pair(IMG_Q, IMG_R, objective="chance_corrected", dense=True, evidence=True)
    rec = r.get("scorer_record") or {}
    terms = rec.get("terms") or {}
    assert terms.get("place") is not None, "place term is still unmeasured with dense on"
    assert 0.0 <= float(terms["place"]) <= 1.0


def test_saturation_is_recorded_where_the_term_is_defined():
    """F7, as a measured fact next to the code: the diagonal is at the ceiling."""
    from matching import placement_join as PJ
    doc = PJ.place_frame_scores.__doc__ or ""
    assert "SATURAT" in doc.upper(), "the ceiling must be stated in the term's own docstring"
    assert "150" in doc or "1.0000" in doc or "identity" in doc.lower()


def test_the_measured_per_term_auc_is_recorded():
    """PART 3's headline, pinned where a reader will find it, with the query set named.

    Three queries (cow/1, dog/1, cup/1), 8-candidate shortlists, `chance_corrected` with the dense
    wiring ON, AUC of the true object's term against the impostors', pooled:
        place 0.7619 | node_stored 0.8095 | node_query 0.5714 | edge 0.3810 | score 0.5238
    Against the same runs with the dense layer OFF (`place` absent): score 0.571 / nan / 0.714
    per query, i.e. 0.4762 pooled.  The place term is the strongest term the objective has that
    is not a node-identity count, and the edge term is actively anti-correlated.
    """
    doc = open(os.path.join(ROOT, "matching", "placement_join.py"), encoding="utf-8").read()
    assert "M58 / PART 3 -- LIVE" in doc
    assert "0.7619" in doc and "0.3810" in doc


def test_the_eta_constant_is_measured_not_invented():
    """PART 0d: the 30.0 s/pair placeholder projected 2.13 core-hours for a 256-pair read."""
    src = open(os.path.join(ROOT, "work", "tools", "m58_read.py"), encoding="utf-8").read()
    assert "sec = 30.0" not in src, "the invented placeholder is back"
    assert "sec_by_arm" in src
    assert "91.5" in src and "190.0" in src
    #: and the estimate must name the measurement rather than a bare float
    assert "MEASURED, PER ARM" in src


def test_the_lattice_docstring_is_gone():
    """PART 0d: the Observation2D docstring described a V1 lattice that was deleted."""
    src = open(os.path.join(ROOT, "perception", "observation_2d.py"), encoding="utf-8").read()
    i = src.index("class Observation2D")
    block = src[i:i + 1400]
    low = block.lower()
    assert "no longer exists" in low
    assert "v1 lattice" in low
    #: the claim must be marked as the CORRECTION, not left standing as a description
    assert "[m58 / part 0d] this docstring described a tree that" in low
    assert "what it actually runs" in low
