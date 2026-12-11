"""M63 / D4 -- the harness MUST snapshot flags BEFORE mutating P, so _restore returns to the
pre-call state.

Old bug: _apply_flags mutated P (and called FE.matcher_flags, which mutates P further) BEFORE
capturing self._mods, so _restore() "restored" the already-mutated values and the harness leaked
its flags into every subsequent call. This test records the full flag state, runs apply+restore,
and requires the state to be IDENTICAL afterwards. It FAILS on the old (mutate-then-snapshot)
order whenever the harness actually changes a flag.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Topology"))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import guard
guard.activate()
sys.path.insert(0, str(ROOT / "work" / "tools"))

import parameters as P
from m62_harness import M62Harness, _FLAG_NAMES


def _flag_state():
    return {n: getattr(P, n, None) for n in _FLAG_NAMES}


def test_apply_restore_returns_to_pre_call_state():
    """Flags before a harness apply+restore MUST equal flags after it."""
    before = _flag_state()
    #: force a state the harness will CHANGE, so a broken restore is detectable
    P.MATCH_CORRESPONDENCE = False
    P.MATCH_CORRESPONDENCE_CHARGE = "off"
    before = _flag_state()
    h = M62Harness(matcher="on", charge="off")
    h._apply_flags()
    h._restore()
    after = _flag_state()
    assert after == before, (
        "harness restore leaked flags: before=%r after=%r" % (before, after))


def test_apply_actually_mutates_so_test_is_meaningful():
    """Sanity: the harness DOES change at least one flag during apply (otherwise the above is
    vacuous)."""
    P.MATCH_CORRESPONDENCE = False
    before = _flag_state()
    h = M62Harness(matcher="on", charge="off")
    applied = h._apply_flags()
    assert applied.get("MATCH_CORRESPONDENCE") is True, "harness did not turn on correspondence"
    assert _flag_state() != before, "harness apply changed no flag -- test would be vacuous"
    h._restore()
