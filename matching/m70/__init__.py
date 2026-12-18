"""[M70] Shared-Place matching: one map, one correspondence, four geometries.

The M70 architecture replaces the disconnected-channel matcher (four independent
uniform 12-NN channel graphs + separate alignments + a cross-channel bridge) with:

* ONE shared map of ~100-200 local Patch-Places per view (salient landmarks plus
  non-redundant sampling over active perception / dense-contrast structure);
* ONE shared Place-to-Place correspondence between two views;
* FOUR separable per-channel readout & continuity geometries
  (BOUNDARY / COLOUR / SURFACE / STRUCTURE) defined over those exact same Place
  IDs -- each channel scored separately at the SAME shared correspondence, so
  binding comes free and no ``CrossChannelBridge`` exists.

Everything in this package is gated on ``parameters.MATCH_M70_ENABLED``
(default ``False``): with the flag off, no M70 entry point may run and the
shipped Stage 4/5 path is untouched (alloff golden 0/96).  The flag's name
carries the ``MATCH_*`` prefix, so it auto-folds into
``Topology.m58_calibrate_null.flag_digest()`` and every provenance-stamped
cache goes stale when it flips (see :mod:`matching.m70.digests`).

Conventions every M70 type obeys:
  * frozen dataclasses, tuple-coerced fields, finite floats only (JSON-safe);
  * ``to_dict()`` / ``from_dict()`` round-trips carrying a ``schema`` key --
    caches serialize them and must verify :func:`matching.m70.digests.provenance`
    before serving a payload;
  * the **Directed Frame Rule**: angles are stored signed mod-2pi (canonical
    ``[0, 2*pi)``) relative to a DIRECTED frame axis -- never relative to an
    undirected mod-pi axis (180-degree flips).
"""
from __future__ import annotations

__all__ = ["enabled", "CHANNELS"]


def enabled() -> bool:
    """Live read of ``parameters.MATCH_M70_ENABLED`` (default False).

    Dynamic on purpose: tests flip the attribute without reimporting, and no
    module may cache the flag at import time in a way that outlives the flip.
    """
    import parameters as P
    return bool(getattr(P, "MATCH_M70_ENABLED", False))


def _require_enabled(where: str) -> None:
    """Fail-closed guard for every M70 entry point."""
    if not enabled():
        raise RuntimeError(
            "M70 is disabled (parameters.MATCH_M70_ENABLED is False): %s" % (where,))


#: The four separable channels; the same tuple orders every per-channel record.
CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")
