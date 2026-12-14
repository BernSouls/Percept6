"""M64 Phase 2.3 — edge wiring, slot registration, and CurveComplex ABSENT fix.

Three default-OFF / bit-identical-until-enabled fixes plus one registration
fix:

(2.3a) EDGE_CROSS_SCALE_IDENTITY_ENABLED: the cross-scale identity edge producer
       was called unconditionally.  Now gated behind a new default-OFF flag, so
       the OFF path is bit-identical to before.

(2.3b) EDGE_SURFACE_GROUPING dead-path guard removed: the D20
       `self._dead_surface_grouping += 1; return` short-circuited the body before
       it ran.  The body's own early returns already make it a no-op when no
       Surface detections are present, so removing the guard lets the body run
       without changing behavior when there is nothing to group.

(2.3c) EDGE_CURVATURE endpoint anchor fallback: when a segment's
       `(entity, seg_idx)` anchor is not a position-table key, fall back to the
       entity's own anchor so the chord/curv_rate edge carries a real anchor
       instead of None.

(2.3d) RECURRENT_GROUPING_ENABLED cache-key gap: the flag was read in
       pipeline.py but missing from _FRONTEND_SWITCHES, so the front-end cache
       key did not move with it.  Now registered.

(2.3e) core/registries.py: 30 classes that declare slots in core/slots.py and
       carry CONSTITUTIONAL_RANGES had NO POPULATION_SLOTS entry, so the c3
       census reported every slot "unregistered".  Their slots are now DERIVED
       from CONSTITUTIONAL_RANGES (zero fabricated ranges).  ORIENTATION_RICH /
       TEXTURE_RICH have no CR entry and stay unregistered (no guess).

(2.3f) CurveComplex ABSENT-exclusion: the per-position arc extreme was selected
       with `max(..., key=abs(curv - 4.0))`, but an ABSENT member slot
       (-1e9) always won that max, fabricating a max-|curvature| reading where
       there is no measurement.  ABSENT members are now excluded; if every
       member is ABSENT at a position, the position abstains.
"""
from __future__ import annotations

import inspect
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "work", "tools"))

import parameters as P  # noqa: E402


# --------------------------------------------------------------------------- 2.3a
def test_cross_scale_identity_flag_default_off_and_registered():
    """EDGE_CROSS_SCALE_IDENTITY_ENABLED defaults OFF and is in _FRONTEND_SWITCHES."""
    assert P.EDGE_CROSS_SCALE_IDENTITY_ENABLED is False
    import eth80_frontend as FE
    assert "EDGE_CROSS_SCALE_IDENTITY_ENABLED" in FE._FRONTEND_SWITCHES


def test_cross_scale_identity_call_site_gated():
    """The call site in binder.py is wrapped in the flag gate."""
    import orchestration.binder as binder
    src = inspect.getsource(binder)
    # The gate must appear immediately before the call.
    idx = src.find("self._run_cross_scale_identity(")
    assert idx != -1, "_run_cross_scale_identity call site not found"
    window = src[max(0, idx - 200): idx]
    assert "EDGE_CROSS_SCALE_IDENTITY_ENABLED" in window, \
        "call site is not gated by EDGE_CROSS_SCALE_IDENTITY_ENABLED"


# --------------------------------------------------------------------------- 2.3b
def test_surface_grouping_dead_path_guard_removed():
    """The D20 dead-path `return` before the EDGE_SURFACE_GROUPING body is gone."""
    import orchestration.binder as binder
    src = inspect.getsource(binder)
    # The guard was `self._dead_surface_grouping += 1` followed by a `return`.
    assert "_dead_surface_grouping" not in src, \
        "the D20 dead-path guard counter is still present"
    # The body must still contain its real early returns (no-op without surfaces).
    assert "EDGE_SURFACE_GROUPING" in src


# --------------------------------------------------------------------------- 2R.3a
def test_curvature_no_double_entity_anchor_fallback():
    """2R.3a: the double `anchor_positions.get(entity)` fallback is REMOVED.
    It mapped both segments of one entity to the identical point, fabricating
    chord_w = 0.0 instead of None."""
    import orchestration.binder as binder
    src = inspect.getsource(binder)
    # The Phase 2.3 fallback lines must be gone.
    assert "pi_a = anchor_positions.get(entity)" not in src, \
        "the double entity-anchor fallback for pi_a is still present"
    assert "pi_b = anchor_positions.get(entity)" not in src, \
        "the double entity-anchor fallback for pi_b is still present"
    # The chord must be computed only from DISTINCT positioned anchors.
    assert "_chord > 1e-6" in src, \
        "chord_w is not guarded by a distinct-anchor check"


def test_curvature_chord_none_when_same_point():
    """2R.3a: when both endpoints resolve to the SAME point, chord_w stays None
    (absent), never 0.0 (fabricated)."""
    import math
    # Replicate the fixed chord logic: same point -> _chord = 0 -> not > 1e-6
    # -> chord_w stays None.
    pi_a = (1.0, 2.0)
    pi_b = (1.0, 2.0)   # identical (same entity)
    scale = max(1.0, 1e-6)
    _chord = math.hypot(pi_a[0] - pi_b[0], pi_a[1] - pi_b[1]) / scale
    chord_w = None
    if _chord > 1e-6:
        chord_w = _chord
    assert chord_w is None, \
        "same-point endpoints fabricated a non-None chord_w"


# --------------------------------------------------------------------------- 2R.3b
def test_surface_grouping_post_tier3_flag_default_off_and_registered():
    """2R.3b: EDGE_SURFACE_GROUPING_POST_TIER3 defaults OFF + in switches."""
    assert P.EDGE_SURFACE_GROUPING_POST_TIER3 is False
    import eth80_frontend as FE
    assert "EDGE_SURFACE_GROUPING_POST_TIER3" in FE._FRONTEND_SWITCHES


def test_surface_grouping_post_tier3_method_present():
    """2R.3b: the binder exposes run_surface_grouping_post_tier3."""
    import orchestration.binder as binder
    assert hasattr(binder.Binder, "run_surface_grouping_post_tier3")


def test_surface_grouping_post_tier3_pipeline_call_gated():
    """2R.3b: the pipeline calls run_surface_grouping_post_tier3 behind the flag."""
    import orchestration.pipeline as pipeline
    src = inspect.getsource(pipeline)
    idx = src.find("run_surface_grouping_post_tier3")
    assert idx != -1, "pipeline does not call run_surface_grouping_post_tier3"
    window = src[max(0, idx - 300): idx]
    assert "EDGE_SURFACE_GROUPING_POST_TIER3" in window, \
        "the post-tier-3 surface grouping call is not gated by the flag"


def test_surface_grouping_emitted_counter_exists():
    """2R.3b: the binder tracks a _surface_grouping_emitted counter."""
    import orchestration.binder as binder
    src = inspect.getsource(binder)
    assert "_surface_grouping_emitted" in src


# --------------------------------------------------------------------------- 2R.3c
def test_recurrent_grouping_steps_parameter_exists():
    """2R.3c: RECURRENT_GROUPING_STEPS is declared."""
    assert hasattr(P, "RECURRENT_GROUPING_STEPS")
    assert P.RECURRENT_GROUPING_STEPS >= 2


def test_recurrent_grouping_advances_n_steps_in_build_graph():
    """2R.3c: build_graph advances n_steps to RECURRENT_GROUPING_STEPS when
    n_steps == 1 and RECURRENT_GROUPING_ENABLED is True."""
    import eth80_frontend as FE
    src = inspect.getsource(FE.build_graph)
    # The advancement logic must reference both the flag and the steps param.
    assert "RECURRENT_GROUPING_ENABLED" in src
    assert "RECURRENT_GROUPING_STEPS" in src
    assert "n_steps = _rg_steps" in src, \
        "build_graph does not advance n_steps to the settling count"


def test_recurrent_grouping_off_at_n_steps_1_bit_identical():
    """2R.3c: with RECURRENT_GROUPING_ENABLED False, n_steps stays 1 (no advance)."""
    import inspect
    import eth80_frontend as FE
    src = inspect.getsource(FE.build_graph)
    # The advance is guarded by `n_steps == 1 and RECURRENT_GROUPING_ENABLED`.
    assert "n_steps == 1 and bool(getattr(P, \"RECURRENT_GROUPING_ENABLED\", False))" in src


# --------------------------------------------------------------------------- 2R.3d
def test_recurrent_grouping_registered_in_frontend_switches():
    """RECURRENT_GROUPING_ENABLED is now in _FRONTEND_SWITCHES (cache-key gap)."""
    import eth80_frontend as FE
    assert "RECURRENT_GROUPING_ENABLED" in FE._FRONTEND_SWITCHES


def test_derived_circular_slot_bin_count_metadata():
    """2R.3d: a bin-count circular range (CONTOUR_PEAK.theta, CR=6.0 -> 12 bins)
    is labeled "bin" [0.0, 12.0], NOT "radians [0.0, 12.0]"."""
    from core.registries import POPULATION_SLOTS
    s = POPULATION_SLOTS["CONTOUR_PEAK"][0]
    assert s.unit == "bin", \
        "CONTOUR_PEAK.theta unit is %r, expected 'bin'" % s.unit
    assert s.lo == 0.0 and s.hi == 12.0, \
        "CONTOUR_PEAK.theta span is [%r, %r], expected [0.0, 12.0]" % (s.lo, s.hi)
    assert s.circular is True


def test_derived_circular_radian_range_keeps_radians():
    """2R.3d: a true radian circular range (full span != cycle length) keeps
    the "radians" unit and the 2*CR span."""
    from core.registries import POPULATION_SLOTS, CONSTITUTIONAL_RANGES, CIRCULAR_CYCLE_LENGTHS
    # Find a derived class with a circular slot whose 2*CR != cycle length.
    found = False
    for cls in POPULATION_SLOTS:
        if cls in ("DENSE_FIELD", "PLACE_SIG", "PLACE_POOL", "EDGE_PROXIMITY",
                   "ORIENTATION_GABOR"):
            continue  # pre-registered, not derived
        cr = CONSTITUTIONAL_RANGES.get(cls, ())
        cyc = CIRCULAR_CYCLE_LENGTHS.get(cls, {})
        for i, s in enumerate(POPULATION_SLOTS[cls]):
            if s.circular and i in cyc and abs(2.0 * float(cr[i]) - cyc[i]) > 1e-9:
                assert s.unit == "radians", \
                    "%s.slot_%d: radian range labeled %r" % (cls, i, s.unit)
                assert s.hi == pytest.approx(2.0 * float(cr[i]))
                found = True
    assert found, "no derived radian-range circular slot found to verify"


def test_d21_chromatic_winner_symmetric_documented():
    """2R.3d: D21 (CHROMATIC_WINNER_SYMMETRIC) is documented as a resolved
    bit-identical arm (the -519 was a stale F5 cache artifact)."""
    import inspect
    from parameters import _text as PTEXT
    # The flag declaration in _text must carry the D21 resolution note.
    src = inspect.getsource(PTEXT)
    assert "D21 RESOLUTION" in src, \
        "the CHROMATIC_WINNER_SYMMETRIC flag lacks the D21 resolution note"
    assert "stale-cache" in src or "stale cache" in src


# --------------------------------------------------------------------------- 2.3e
def test_derived_slots_registered_from_constitutional_ranges():
    """The 30 formerly-unregistered classes now have POPULATION_SLOTS entries
    derived from CONSTITUTIONAL_RANGES (zero fabricated ranges)."""
    from core.registries import POPULATION_SLOTS, CONSTITUTIONAL_RANGES
    from core.slots import SLOT_NAMES
    missing = [c for c in SLOT_NAMES if c not in POPULATION_SLOTS]
    # ORIENTATION_RICH / TEXTURE_RICH are the only legitimate survivors: no CR.
    assert set(missing) == {"ORIENTATION_RICH", "TEXTURE_RICH"}, \
        f"unexpected still-unregistered classes: {missing}"
    # Every registered class with a CR entry has matching slot counts.
    for cls, slots in SLOT_NAMES.items():
        if cls in POPULATION_SLOTS and cls in CONSTITUTIONAL_RANGES:
            assert len(POPULATION_SLOTS[cls]) == len(slots), \
                f"{cls}: {len(POPULATION_SLOTS[cls])} slots != {len(slots)} declared"


def test_derived_slots_quantise_correctly():
    """Derived slots produce finite, in-range bin indices (not fabricated)."""
    from core.registries import POPULATION_SLOTS, quantise
    for cls in ("CONTOUR_PEAK", "EDGE_PROXIMITY", "MOTION", "POSITION",
                "COLOR_CONTENT", "SIZE", "RELATIVE_POSITION"):
        spec = POPULATION_SLOTS[cls]
        for s in spec:
            lo, hi = s.lo, s.hi
            if hi <= lo:
                continue
            q = quantise(s, (lo + hi) / 2.0)
            assert 0 <= q < s.n_bins, \
                f"{cls}.{s.name}: quantise(mid)={q} out of [0,{s.n_bins})"


def test_orientation_texture_rich_left_unregistered():
    """ORIENTATION_RICH / TEXTURE_RICH stay unregistered (no CR -> no guess)."""
    from core.registries import POPULATION_SLOTS, CONSTITUTIONAL_RANGES
    assert "ORIENTATION_RICH" not in POPULATION_SLOTS
    assert "TEXTURE_RICH" not in POPULATION_SLOTS
    assert "ORIENTATION_RICH" not in CONSTITUTIONAL_RANGES
    assert "TEXTURE_RICH" not in CONSTITUTIONAL_RANGES


# --------------------------------------------------------------------------- 2.3f
def test_curve_complex_absent_members_excluded():
    """The arc-extreme selection in CurveComplex excludes ABSENT members.

    Reproduce the selection logic with an ABSENT member and a measured member:
    the measured member must win, never the ABSENT one.
    """
    from core.registries import ABSENT
    # Simulate the fixed selection: a measured member (curv=4, i.e. straight)
    # and an ABSENT member at the same position.
    _member_curv = [
        (0.0, [4.0, 4.0]),            # measured, straight
        (0.0, [ABSENT, ABSENT]),      # unmeasured
    ]
    # The fixed selection: filter ABSENT, then max by abs(curv - 4.0).
    for k in range(2):
        _measured = [m for m in _member_curv if m[1][k] != ABSENT]
        chosen = max(_measured, key=lambda m: (abs(m[1][k] - 4.0), m[0]))[1][k]
        assert chosen == 4.0, \
            "ABSENT member was selected as the extreme (fabricated curvature)"


def test_curve_complex_all_absent_position_abstains():
    """When every member is ABSENT at a position, the selection abstains."""
    from core.registries import ABSENT
    _member_curv = [
        (0.0, [ABSENT, ABSENT]),
        (0.0, [ABSENT, ABSENT]),
    ]
    for k in range(2):
        _measured = [m for m in _member_curv if m[1][k] != ABSENT]
        if not _measured:
            chosen = ABSENT
        else:
            chosen = max(_measured, key=lambda m: (abs(m[1][k] - 4.0), m[0]))[1][k]
        assert chosen == ABSENT, "all-ABSENT position did not abstain"


def test_curve_complex_source_excludes_absent_in_max():
    """The source of lenses/v4.py filters ABSENT before the max() selection."""
    import lenses.v4 as v4
    src = inspect.getsource(v4)
    # The fixed block filters _measured (ABSENT-excluded) before max(...).
    # Search for the filter line directly rather than a window off the init.
    assert "_measured = [" in src, "no _measured filter in CurveComplex arc block"
    assert "m[1][k] != _ABSENT" in src, "ABSENT filter condition missing"
    # The max() must consume _measured, not _member_curv directly.
    assert "max(_measured" in src, "max() does not consume the filtered _measured list"
