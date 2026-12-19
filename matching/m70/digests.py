"""[M70] Cache provenance: flag_digest + kernel_digest + per-kind code digests.

Item-1 gate: caches must never serve a stale M70 payload.  The digests
together key every M70 artifact, split BY ARTIFACT KIND so editing one
module does not invalidate unrelated caches (audit bottleneck fix):

* ``flag_digest`` -- :func:`matching.core_digests.flag_digest`, the byte-parity
  core reimplementation of the m58 flag digest (every
  ``MATCH_*``/``PLACEMENT_*``/``KP_*``/``FE_*`` parameter + frontend switches).
  The M70 flags carry the ``MATCH_*`` prefix, so ``MATCH_M70_ENABLED`` folds in
  automatically and artifacts go stale when it flips.  Core-only: this package
  never imports ``Topology/`` (the m58 calibrator's values are pinned by a
  parity test in ``tests/test_m70_contracts.py``).
* ``kernel_digest`` -- :func:`matching.core_digests.kernel_digest`, the frozen
  node-kernel source closure the shared Place readouts stay consistent with.
* per-kind code digest (exactly one per stamp):
    - ``map_code_digest`` (kind ``"map"``) -- sha256 over
      ``placemap.py`` + ``contracts.py`` + ``digests.py``: everything a
      cached ``PlaceMap`` was BUILT from.  Editing ``retrieval.py`` or
      ``correspondence.py`` does NOT move it, so the ~70-minute map cache
      survives matcher/gate iteration.
    - ``geoms_code_digest`` (kind ``"geoms"``) -- the map closure PLUS
      ``continuity.py`` (channel geometries are built from both).
    - ``m70_code_digest`` (kind ``"code"``) -- sha256 over every ``*.py``
      directly under the package: the full closure, for retrieval/matcher
      artifacts that may depend on any module.  The glob automatically
      registers every v2 module (``variable_similarity.py`` included);
      ``tests/test_m70_v2_synthetic.py`` pins that coverage.  Kept SEPARATE from
      ``kernel_digest`` on purpose: M70's code must be able to change while
      OFF without stamping the frozen Stage-4/5 null profiles stale
      (m63_b3_d14: the OFF path is unchanged, so those profiles remain
      valid).
* ``frontend_digest`` -- [Finding S] sha256 over the perception/placement
  frontend closure M70 BUILDS FROM (``perception/local_difference.py``,
  ``perception/filters.py``, ``matching/placement_frontend.py``).  Those
  files decide every Place anchor and dense-field value, so M70 caches must
  go stale when they change -- but they are deliberately NOT folded into
  ``kernel_digest`` (adding them would invalidate the frozen Stage-4/5
  null/FE profiles whose parity tests pin the old kernel closure).

Every M70 artifact on disk stores ``{"kind": ..., "provenance": ...}``;
readers call :func:`verify` with the SAME kind BEFORE trusting the payload
and refuse on any mismatch or kind confusion (fail-closed: an unknown or
missing kind is a miss, never a serve).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

from matching.core_digests import flag_digest, kernel_digest

__all__ = ["m70_code_digest", "map_code_digest", "geoms_code_digest",
           "frontend_closure_digest", "provenance", "verify",
           "flag_digest", "kernel_digest"]

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parents[1]

#: [Finding S] the frontend closure Place construction reads.  Hashed with
#: repo-relative paths so the digest is stable across checkouts.
FRONTEND_SOURCES: Tuple[str, ...] = (
    "perception/local_difference.py",
    "perception/filters.py",
    "matching/placement_frontend.py",
)

#: [bottleneck split] source closure per artifact kind.  ``"map"`` is the
#: PlaceMap build closure only; ``"geoms"`` adds the continuity graphs built
#: on top of a map; ``"code"`` hashes the whole package (fallback for
#: artifacts whose dependency set is not narrowed).
_MAP_SOURCES: Tuple[str, ...] = ("contracts.py", "digests.py", "placemap.py")
_GEOMS_SOURCES: Tuple[str, ...] = _MAP_SOURCES + ("continuity.py",)
_KIND_SOURCE_KEYS: Dict[str, str] = {
    "map": "map_code_digest",
    "geoms": "geoms_code_digest",
    "code": "m70_code_digest",
}


def _sources_digest(names: Tuple[str, ...],
                    root: Optional[Path] = None) -> str:
    """sha256 over (name, bytes) for each listed source, sorted by name.

    ``root`` defaults to this package's directory.  Missing files hash as
    ``<missing>`` so a stamp and its verify stay consistent (mirrors
    :func:`frontend_closure_digest`).
    """
    base = Path(root) if root is not None else _PKG_DIR
    h = hashlib.sha256()
    for name in sorted(names):
        f = base / name
        data = f.read_bytes() if f.exists() else b"<missing>"
        h.update(name.encode())
        h.update(data.replace(b"\r\n", b"\n"))   #: [P0-8] cross-platform
    return h.hexdigest()


def m70_code_digest(root: Optional[Path] = None) -> str:
    """sha256 over (relpath, bytes) for every ``*.py`` directly under ``root``.

    ``root`` defaults to this package's directory; the parameter exists so the
    hash function is unit-testable against a temporary tree.
    """
    base = Path(root) if root is not None else _PKG_DIR
    h = hashlib.sha256()
    for f in sorted(p for p in base.glob("*.py")):
        h.update(f.name.encode())
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))  #: [P0-8]
    return h.hexdigest()


def map_code_digest(root: Optional[Path] = None) -> str:
    """[bottleneck split] the PlaceMap build closure: placemap + contracts +
    digests only.  Retrieval/correspondence edits do not move it."""
    return _sources_digest(_MAP_SOURCES, root)


def geoms_code_digest(root: Optional[Path] = None) -> str:
    """[bottleneck split] PlaceMap closure + ``continuity.py`` (the channel
    geometries are built from both)."""
    return _sources_digest(_GEOMS_SOURCES, root)


def frontend_closure_digest(root: Optional[Path] = None) -> str:
    """sha256 over (relpath, bytes) of :data:`FRONTEND_SOURCES`.

    ``root`` defaults to the repository root (the test hook mirrors
    ``m70_code_digest``: missing files hash as ``<missing>`` so a stamp and
    its verify stay consistent).
    """
    base = Path(root) if root is not None else _REPO_ROOT
    h = hashlib.sha256()
    for rel in FRONTEND_SOURCES:
        f = base / rel
        data = f.read_bytes() if f.exists() else b"<missing>"
        h.update(rel.encode())
        h.update(data.replace(b"\r\n", b"\n"))           #: [P0-8]
    return h.hexdigest()


def provenance(pkg_root: Optional[Path] = None, kind: str = "code", *,
               repo_root: Optional[Path] = None) -> Dict[str, str]:
    """The digests an M70 artifact of ``kind`` must be stamped with.

    ``kind`` is one of ``"map"`` / ``"geoms"`` / ``"code"`` (see
    :data:`_KIND_SOURCE_KEYS`); an unknown kind raises ``KeyError`` (fail
    loud, never a silent full-package stamp).

    [P0-9] ``pkg_root`` scopes the per-kind PACKAGE code digest only;
    ``repo_root`` scopes ``frontend_closure_digest`` (repo-relative
    paths).  They are deliberately separate: one shared ``root`` used to
    feed a package-directory override into the repo-root hasher, so a
    test hook that pointed ``root`` at a temp package dir also silently
    re-rooted the frontend closure.
    """
    key = _KIND_SOURCE_KEYS[kind]          # KeyError on bad kind = fail loud
    code = {"map": map_code_digest, "geoms": geoms_code_digest,
            "code": m70_code_digest}[kind]
    return {
        "flag_digest": flag_digest(),
        "kernel_digest": kernel_digest(),
        key: code(pkg_root),
        "frontend_digest": frontend_closure_digest(repo_root),
    }


def verify(stored: Mapping[str, str], pkg_root: Optional[Path] = None,
           kind: str = "code", *, repo_root: Optional[Path] = None) -> None:
    """Refuse a stale payload: any digest mismatch raises ``ValueError``.

    Fail-closed on BOTH directions: every digest ``provenance(kind)``
    computes must be present and equal in ``stored`` (missing = stale), and
    any extra key in ``stored`` that the current kind does not carry means
    the stamp was made for a DIFFERENT kind -- refused, never served.
    """
    now = provenance(pkg_root, kind, repo_root=repo_root)
    stale = sorted(k for k in now if stored.get(k) != now[k])
    extra = sorted(k for k in stored if k not in now)
    if stale or extra:
        raise ValueError(
            "stale M70 payload (kind=%s): %s mismatch (stored %s, current %s)"
            % (kind, ", ".join(stale + ["extra:" + e for e in extra]),
               {k: str(stored.get(k))[:12] for k in stale},
               {k: now[k][:12] for k in stale}))
