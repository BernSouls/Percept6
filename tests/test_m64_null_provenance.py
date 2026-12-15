"""M64 / STEP 0B -- provenance of the node-null profile, pinned.

Two gaps this fixes (both were live on the previous HEAD):

  * `flag_digest()` hashed `MATCH_*`/`PLACEMENT_*`/`KP_*`/`FE_*` plus two hand-picked extras.
    `RECURRENT_GROUPING_ENABLED` (a graph-producing switch), `CHROMATIC_OPPONENT_COLOR_CONSTANCY`
    and `POLARITY_RICH_FIELD_UNIFIED` (both Phase 2R graph switches) were therefore NOT folded
    into the digest, so a profile calibrated on a four-step or non-Phase-2R graph could be
    stamped with the same digest as the shipped one-step Phase 2R graph.  The fix hashes the
    whole `eth80_frontend._FRONTEND_SWITCHES` tuple plus explicitly named extras.
  * A declared lens class that never fired on the 36 reference pairs (`Onset` on the one-step
    graph: it exists only at t>=1 of a recurrent build) was absent from BOTH
    `null_by_lens_class` and `uncalibrated_lens_classes`.  The loader's contract is "name every
    class it cannot calibrate"; the declared-but-unemitted classes are now listed uncalibrated
    with samples = 0 (chance = 1.0, zero credit).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Topology"))

import parameters as P  # noqa: E402
from Topology import m58_calibrate_null as CAL  # noqa: E402


def _snapshot():
    return {n: getattr(P, n) for n in CAL._digest_names() if hasattr(P, n)}


def _restore(snap):
    for k, v in snap.items():
        setattr(P, k, v)


def test_digest_covers_every_frontend_switch():
    import eth80_frontend as EF
    names = set(CAL._digest_names())
    missing = [n for n in EF._FRONTEND_SWITCHES if n not in names]
    assert missing == [], "graph-producing switches absent from the null digest: %r" % (missing,)


def test_digest_moves_with_the_one_step_and_phase2r_switches():
    snap = _snapshot()
    try:
        base = CAL.flag_digest()
        for name, flipped in (("RECURRENT_GROUPING_ENABLED", True),
                              ("RECURRENT_GROUPING_STEPS", 4 + 1),
                              ("CHROMATIC_OPPONENT_COLOR_CONSTANCY", True),
                              ("POLARITY_RICH_FIELD_UNIFIED", True)):
            old = getattr(P, name)
            setattr(P, name, flipped if old != flipped else (not flipped
                                                             if isinstance(flipped, bool)
                                                             else flipped + 1))
            moved = CAL.flag_digest()
            setattr(P, name, old)
            assert moved != base, "flag_digest did not move when %s changed" % name
            assert CAL.flag_digest() == base
    finally:
        _restore(snap)


def test_declared_lens_classes_include_the_unemitted_ones():
    declared = set(CAL.declared_lens_classes())
    for name in ("Onset", "OrientationPol", "T", "Y", "L", "Arrow",
                 "DENSE_FIELD_CHROMA", "SurfaceFragment", "ColorBoundary",
                 "TextureBoundary", "Blob", "BoundaryArc", "CurveComplex"):
        assert name in declared, name
