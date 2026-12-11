"""M63 / D5 -- the harness MUST own MATERIAL_CLIQUE_KNN_K (set + restore), and resume MUST merge
prior rows instead of wiping them.

Old bug: the tools mutated P.MATERIAL_CLIQUE_KNN_K directly outside the harness snapshot/restore
lifecycle, and the tools set `rows = []` after computing done_keys, so a resumed run skipped
finished pairs but never carried their rows into the output (wiping them). This test pins the
harness-owned clique_k restore. The resume-merge is verified by a code-level assertion below.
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


def test_harness_restores_clique_k():
    """A harness armed with clique_k=6 MUST restore MATERIAL_CLIQUE_KNN_K to its pre-call value."""
    P.MATERIAL_CLIQUE_KNN_K = 0
    before = P.MATERIAL_CLIQUE_KNN_K
    h = M62Harness(matcher="on", charge="off", clique_k=6)
    h._apply_flags()
    assert P.MATERIAL_CLIQUE_KNN_K == 6, "harness did not arm clique_k=6 during apply"
    h._restore()
    assert P.MATERIAL_CLIQUE_KNN_K == before, (
        "harness leaked clique_k: before=%r after=%r" % (before, P.MATERIAL_CLIQUE_KNN_K))


def test_resume_merges_prior_rows_not_wipes():
    """[D5] the resume path in m62_m4_dev / m62_m5_confirm MUST carry prior valid rows forward.

    Verified at the source level: both tools initialise `rows` from the prior output's valid rows
    (`rows = list(prev_rows)`), not `rows = []`.
    """
    for tool in ("work/tools/m62_m4_dev.py", "work/tools/m62_m5_confirm.py"):
        src = (ROOT / tool).read_text()
        assert "rows = list(prev_rows)" in src, (
            "%s does not merge prior rows on resume (D5 not fixed)" % tool)
        #: the bare P mutation must be gone
        assert "P.MATERIAL_CLIQUE_KNN_K = args.clique_k" not in src, (
            "%s still mutates P.MATERIAL_CLIQUE_KNN_K outside the harness (D5)" % tool)
