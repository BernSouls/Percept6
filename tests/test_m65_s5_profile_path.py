"""M65 / STAGE 5: the SEPARATE Stage 5 channel null profile path.

The Stage 5 aligner switch (`MATCH_S5_SWAP_BUDGET_SHARE > 0`) changes the per-channel scores
the channel nulls are means of, so it must read a SEPARATE profile
(`matching/channel_null_profile_s5.json`) calibrated under that switch on the same 16 reserved
objects (Stage 4's frozen `channel_null_profile.json` is never rewritten).

PINNED HERE:
  * OFF (the default): `channel_null_profile_path()` is the Stage 4 file, exactly as before;
  * ON: the S5 file is the path -- and when the S5 file is MISSING the loader raises (a missing
    Stage 5 profile is a wiring error, never a silent reuse of Stage 4 nulls);
  * the env override `MATCH_CHANNEL_NULL_PROFILE` still wins over both (Stage 4/5;
    under an S6 arm it must point at `channel_null_profile_s6.json` or set
    `MATCH_S6_PROBE_ALLOW_BASE_NULLS=1` -- see tests/test_m66_s6_fixes.py).
"""
from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

import parameters as P                                                       # noqa: E402
import matching.channel_graphs as CG                                         # noqa: E402


@pytest.fixture(autouse=True)
def _restore(monkeypatch):
    old = {n: getattr(P, n) for n in ("MATCH_S5_SWAP_BUDGET_SHARE",
                                      "MATCH_S6_FEATURE_EVIDENCE",
                                      "MATCH_S6_SWAP_COUNTER",
                                      "MATCH_S6_SWAP_BUDGET_SHARE")}
    try:
        yield
    finally:
        for n, v in old.items():
            setattr(P, n, v)
        monkeypatch.delenv("MATCH_CHANNEL_NULL_PROFILE", raising=False)


def test_off_path_is_the_stage4_profile():
    P.MATCH_S5_SWAP_BUDGET_SHARE = 0.0
    p = CG.channel_null_profile_path()
    assert p.name == "channel_null_profile.json"


def test_share_on_selects_the_s5_profile():
    P.MATCH_S5_SWAP_BUDGET_SHARE = 0.10
    p = CG.channel_null_profile_path()
    assert p.name == "channel_null_profile_s5.json"


def test_s6_score_changing_switch_selects_s6_profile_and_never_falls_back():
    P.MATCH_S5_SWAP_BUDGET_SHARE = 0.10
    P.MATCH_S6_FEATURE_EVIDENCE = True
    p = CG.channel_null_profile_path()
    assert p.name == "channel_null_profile_s6.json"
    if p.exists():
        pytest.skip("S6 profile exists; missing-profile contract is checked separately")
    with pytest.raises(FileNotFoundError):
        CG.load_channel_null_profile()


def test_env_override_still_wins(monkeypatch, tmp_path):
    """[M65 intent, M66/B5 scope] Stage 4/5 (S6 arm OFF): the env override wins over
    the Stage 5 path selection.  Under an S6 arm the SAME override pointing at a
    lower-stage file must REFUSE (fail-closed) -- that contract is pinned in
    tests/test_m66_s6_fixes.py::test_s6_arm_refuses_lower_stage_env_override."""
    P.MATCH_S5_SWAP_BUDGET_SHARE = 0.10
    P.MATCH_S6_FEATURE_EVIDENCE = False
    P.MATCH_S6_SWAP_COUNTER = False
    target = tmp_path / "custom.json"
    monkeypatch.setenv("MATCH_CHANNEL_NULL_PROFILE", str(target))
    assert CG.channel_null_profile_path() == target


def test_missing_s5_profile_raises_never_falls_back_to_stage4(monkeypatch):
    """With the share on and the S5 profile absent, loading must raise FileNotFoundError."""
    P.MATCH_S5_SWAP_BUDGET_SHARE = 0.10
    s5 = CG.channel_null_profile_path()
    if s5.is_file():
        pytest.skip("S5 profile is installed; the missing-file contract is covered by the path test")
    with pytest.raises(FileNotFoundError):
        CG.load_channel_null_profile()
