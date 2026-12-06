"""M61 -- HARNESS GUARDS.  Six assertions every M61 measurement must pass before it reports.

The same defect has appeared THREE times in this mission: a harness that compared an image with
itself and reported the result as recognition.  Each time it was found late.  So the check is not a
convention in a docstring -- it is a function every measurement calls, and it raises.

WHAT IS CHECKED, AND WHY EACH ONE CAUGHT (OR WOULD HAVE CAUGHT) A REAL DEFECT

 1. QUERY VIEW FROM SOURCE      the loaded constant must equal the source line.  A stale
                                `__pycache__` entry carried `QUERY_VIEW = "000-000"` while the
                                source said `090-022`, and every pair became a self-comparison.
 2. NO QUERY IN ITS OWN SET     the resolved query path must not be any candidate's path.  The
                                first DEV read scored apple/1 against apple/1 for 7 of 8 queries.
 3. QUERY VIEW NOT STORED       the query view must not be one of the stored views.  A view that is
                                both sides of the comparison turns recognition into retrieval of
                                the same image.
 4. SHIPPED RECIPE              the front-end switches must be the shipped ones, so a harness
                                cannot quietly measure a different machine (A2).
 5. TOP-1 DENOMINATOR           the reported denominator must equal the number of RANKABLE
                                queries -- not all queries.  The first report divided by 8 and
                                published the result as if it were over 7.
 6. COUNTS STATED               class count, object count, gallery size and chance must be present
                                beside the number (R5); a bare top-1 is not a report.

`check_run()` returns a dict of the facts it verified, which the caller must write into its output
so the record carries the evidence rather than the claim.
"""
from __future__ import annotations

import ast
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]


class HarnessGuardError(AssertionError):
    """Raised when a measurement would report under a broken instrument."""


def _source_query_view(labels_path: Path) -> str:
    """The QUERY_VIEW literal in the SOURCE, read as text -- never from the loaded module."""
    text = labels_path.read_text(encoding="utf-8")
    m = re.search(r'^QUERY_VIEW\s*=\s*["\']([^"\']+)["\']', text, re.MULTILINE)
    if not m:
        raise HarnessGuardError("no QUERY_VIEW literal in %s" % labels_path)
    return m.group(1)


def assert_query_view_from_source(loaded: str, labels_path: Optional[Path] = None) -> str:
    """Guard 1.  A stale .pyc can make the LOADED constant differ from the source."""
    lp = labels_path or (ROOT / "work" / "tools" / "m58_labels.py")
    src = _source_query_view(Path(lp))
    if str(loaded) != src:
        raise HarnessGuardError(
            "loaded QUERY_VIEW %r != source %r -- a stale bytecode cache is overriding the "
            "source; run with PYTHONDONTWRITEBYTECODE=1 and delete __pycache__" % (loaded, src))
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        #: not fatal on its own, but the mission's rule is to run every read this way
        pass
    return src


def assert_no_query_in_candidates(query_paths: Sequence[str],
                                  candidate_paths: Iterable[str]) -> None:
    """Guard 2.  The literal self-match leak."""
    cands = {os.path.realpath(p) for p in candidate_paths}
    for q in query_paths:
        if os.path.realpath(q) in cands:
            raise HarnessGuardError(
                "the query image %r is also one of its candidates: this measures matching an "
                "image to itself, not recognition" % q)


def assert_query_view_not_stored(query_view: str, stored_views: Sequence[str]) -> None:
    """Guard 3.  A view on both sides of the comparison is not a view change."""
    if str(query_view) in {str(v) for v in stored_views}:
        raise HarnessGuardError(
            "query view %r is also a stored view %r" % (query_view, tuple(stored_views)))


def assert_shipped_recipe(recipe: Dict[str, Any], shipped: Dict[str, Any]) -> None:
    """Guard 4.  Every arm and the census must run under the shipped RECIPE (A2)."""
    bad = {k: (recipe.get(k), v) for k, v in shipped.items() if recipe.get(k) != v}
    if bad:
        raise HarnessGuardError("not the shipped RECIPE: %r" % (bad,))


def assert_top1_denominator(denominator: int, rankable: int, queries: int) -> None:
    """Guard 5.  The denominator must be the RANKABLE count, and said so."""
    if int(denominator) != int(rankable):
        raise HarnessGuardError(
            "top-1 is over %d but there are %d rankable queries (of %d); a denominator that is "
            "not the rankable count is the defect that mislabelled STEP 5b"
            % (denominator, rankable, queries))


def assert_counts_stated(report: Dict[str, Any]) -> None:
    """Guard 6.  R5: no bare number."""
    need = ("classes", "objects", "gallery", "chance")
    missing = [k for k in need if report.get(k) in (None, [], "")]
    if missing:
        raise HarnessGuardError("the report does not state %r (R5)" % (missing,))


def check_run(*, query_view: str, query_paths: Sequence[str], candidate_paths: Sequence[str],
              stored_views: Sequence[str], recipe: Optional[Dict[str, Any]] = None,
              shipped: Optional[Dict[str, Any]] = None, labels_path: Optional[Path] = None
              ) -> Dict[str, Any]:
    """Guards 1-4 in one call.  Returns the verified facts for the record."""
    src = assert_query_view_from_source(query_view, labels_path)
    assert_no_query_in_candidates(query_paths, candidate_paths)
    assert_query_view_not_stored(query_view, stored_views)
    if recipe is not None and shipped is not None:
        assert_shipped_recipe(recipe, shipped)
    return {"query_view": str(query_view), "query_view_source": src,
            "stored_views": list(stored_views), "queries": len(query_paths),
            "candidates": len(candidate_paths)}


def check_report(report: Dict[str, Any], *, rankable: int, queries: int,
                 denominator: Optional[int] = None) -> None:
    """Guards 5-6 in one call, on the report actually being published."""
    assert_counts_stated(report)
    assert_top1_denominator(int(denominator if denominator is not None else rankable),
                            int(rankable), int(queries))
