"""[M70] Cache provenance: flag_digest + kernel_digest + the M70 code digest.

Item-1 gate: caches must never serve a stale M70 payload.  Three digests
together key every M70 artifact:

* ``flag_digest`` -- :func:`matching.core_digests.flag_digest`, the byte-parity
  core reimplementation of the m58 flag digest (every
  ``MATCH_*``/``PLACEMENT_*``/``KP_*``/``FE_*`` parameter + frontend switches).
  The M70 flags carry the ``MATCH_*`` prefix, so ``MATCH_M70_ENABLED`` folds in
  automatically and artifacts go stale when it flips.  Core-only: this package
  never imports ``Topology/`` (the m58 calibrator's values are pinned by a
  parity test in ``tests/test_m70_contracts.py``).
* ``kernel_digest`` -- :func:`matching.core_digests.kernel_digest`, the frozen
  node-kernel source closure the shared Place readouts stay consistent with.
* ``m70_code_digest`` -- sha256 over the bytes of ``matching/m70/*.py``.  This
  is the M70 analogue for code-level staleness, kept SEPARATE from
  ``kernel_digest`` on purpose: M70's code must be able to change while OFF
  without stamping the frozen Stage-4/5 null profiles stale (m63_b3_d14: the
  OFF path is unchanged, so those profiles remain valid).

Every M70 artifact on disk stores :func:`provenance`; readers call
:func:`verify` BEFORE trusting the payload and refuse on any mismatch.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Mapping, Optional

from matching.core_digests import flag_digest, kernel_digest

__all__ = ["m70_code_digest", "provenance", "verify", "flag_digest",
           "kernel_digest"]

_PKG_DIR = Path(__file__).resolve().parent


def m70_code_digest(root: Optional[Path] = None) -> str:
    """sha256 over (relpath, bytes) for every ``*.py`` directly under ``root``.

    ``root`` defaults to this package's directory; the parameter exists so the
    hash function is unit-testable against a temporary tree.
    """
    base = Path(root) if root is not None else _PKG_DIR
    h = hashlib.sha256()
    for f in sorted(p for p in base.glob("*.py")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def provenance(root: Optional[Path] = None) -> Dict[str, str]:
    """The three digests every M70 artifact must be stamped with."""
    return {
        "flag_digest": flag_digest(),
        "kernel_digest": kernel_digest(),
        "m70_code_digest": m70_code_digest(root),
    }


def verify(stored: Mapping[str, str], root: Optional[Path] = None) -> None:
    """Refuse a stale payload: any digest mismatch raises ``ValueError``."""
    now = provenance(root)
    stale = sorted(k for k in now if stored.get(k) != now[k])
    if stale:
        raise ValueError(
            "stale M70 payload: %s mismatch (stored %s, current %s)"
            % (", ".join(stale),
               {k: str(stored.get(k))[:12] for k in stale},
               {k: now[k][:12] for k in stale}))
