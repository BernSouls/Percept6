"""[CORE] Pure-core digest helpers shared by cache-stampers.

The two digests live here (NOT in `Topology/`) so core packages can stamp
provenance without importing a Topology tool -- `matching/` must never import
from `Topology/` (tests/test_m24_core.py::TestNoTopologyImport).

Algorithm + name sets are byte-parity with `Topology/m58_calibrate_null.py`
(flag_digest / kernel_digest); `tests/test_m70_contracts.py` pins the parity,
so any drift on either side fails loudly instead of silently invalidating
cross-tool provenance comparisons.

  flag_digest   every MATCH_*/PLACEMENT_*/KP_*/FE_* parameter plus the
                eth80 frontend switches and the hand-picked extra names.
  kernel_digest sha256 over (relpath, bytes) of the kernel-deciding files.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Tuple

__all__ = ["flag_digest", "kernel_digest", "digest_names"]

#: [parity with Topology/m58_calibrate_null.DIGEST_EXTRA_NAMES] names outside
#: the prefix rules that still move a shipped graph/score.
DIGEST_EXTRA_NAMES: Tuple[str, ...] = (
    "EDGE_SURFACE_GROUPING_POST_TIER3", "RECURRENT_GROUPING_ENABLED",
    "RECURRENT_GROUPING_STEPS", "CHROMATIC_OPPONENT_COLOR_CONSTANCY",
    "POLARITY_RICH_FIELD_UNIFIED", "PLACEMENT_NODE_COLOUR",
    "PLACEMENT_NODE_COLOUR_LAM_L", "PLACEMENT_NODE_COLOUR_W",
    "PLACEMENT_NODE_COLOUR_SIGMA", "PLACEMENT_DENSE_FIELD",
    "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING", "MATCH_OBJECTIVE",
    "PLACEMENT_MATCHER_ENABLED", "PLACEMENT_SCORE_EVIDENCE",
    "PLACEMENT_SCORE_WEIGHT",
    #: [Finding S] graph-deciding parameters outside the prefix rules:
    #: DENSE_NORMALISER picks the local-difference normalisation (emitted
    #: activity values), VIEWGRAPH_DROP_CLASSES prunes lens classes out of
    #: the view graph -- both move what a null/profile describes.
    "DENSE_NORMALISER", "VIEWGRAPH_DROP_CLASSES",
)

#: [parity with m58.kernel_digest] the files a null/feature profile is a
#: property of -- slot encoders, junction kinds, edge-param inputs, the node
#: kernel.
KERNEL_SOURCES: Tuple[str, ...] = (
    "lenses/derived_common.py",   # the slot encoders (curvature, contour)
    "lenses/v2.py",               # the Contour lens + junction family kinds
    "lenses/v4.py",               # the CurveComplex lens (D15)
    "lenses/base.py",             # the Polarity/tiling lens emission (D17)
    "orchestration/binder.py",    # the edge-param kernel inputs (D19)
    "core/registries.py",         # the slot layout and ABSENT
    "matching/structural_similarity.py",   # the node kernel
)

_ROOT = Path(__file__).resolve().parents[1]


def digest_names() -> Tuple[str, ...]:
    """Every parameter/switch name flag_digest hashes, sorted."""
    import parameters as P
    names = {n for n in dir(P)
             if n.startswith(("MATCH_", "PLACEMENT_", "KP_", "FE_"))}
    try:
        import eth80_frontend as _EF
        names |= set(getattr(_EF, "_FRONTEND_SWITCHES", ()) or ())
    except Exception:                                  # pragma: no cover
        pass
    names |= set(DIGEST_EXTRA_NAMES)
    return tuple(sorted(names))


def flag_digest() -> str:
    """sha256 over ``name=repr(value);`` for every :func:`digest_names`."""
    import parameters as P
    h = hashlib.sha256()
    for n in digest_names():
        h.update(("%s=%r;" % (n, getattr(P, n, None))).encode())
    return h.hexdigest()


def kernel_digest(root=None) -> str:
    """sha256 over (relpath, bytes) of :data:`KERNEL_SOURCES` (parity form)."""
    base = Path(root) if root is not None else _ROOT
    h = hashlib.sha256()
    for r in KERNEL_SOURCES:
        f = base / r
        #: [P0-8] normalize CRLF -> LF so cross-platform checkouts hash equal
        data = f.read_bytes() if f.exists() else b"<missing>"
        h.update(r.encode())
        h.update(data.replace(b"\r\n", b"\n"))
    return h.hexdigest()
