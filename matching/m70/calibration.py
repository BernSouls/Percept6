"""[M70 Item 6] calibrated pairwise LLR evidence, fit on FIT32 only.

The correspondence pipeline produces RAW agreement statistics in [0, 1]
(node bipartite agreement, typed-edge agreement, aspect-ratio mismatch).
This module converts each into a calibrated log-likelihood-ratio (LLR)
EVIDENCE record fitted class-conditionally (same-object vs cross-object
pairs) on the fit32 objects ONLY -- never on DEV, never on CONFIRM.

Contracts (locked by the plan's Item 6):

* ``chance`` is FROZEN at exactly 0.0.  Zero-signal data (no same pairs,
  or no cross pairs) yields a neutral curve of exact zeros; a non-zero
  chance level is impossible by construction.
* ``MIN_SUPPORT = 4``: a histogram bin backed by fewer than 4 DISTINCT
  fit objects returns neutral LLR 0.0, never a noisy spike.
* LOO-21: ``fit_loo_evidence`` drops every pair touching the held-out
  object (strict object-level LOO) -- :data:`LOO_OBJECTS` are the 21
  fit32 objects shared with the DEV/CONFIRM impostor pools.
* Provenance: profiles are stamped with ``digests.provenance(kind="code")``
  and verified on load; stale code refuses (ValueError), fail-closed.
* RAW SCORES STAY SEPARATE: ``Evidence.score`` takes a raw agreement in
  [0, 1].  Cohort-relative divisive-normalise outputs (retrieval.py) are
  NEVER Evidence input -- they are not calibrated statistics.
* Fail-closed behind ``MATCH_M70_ENABLED``.
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from matching.m70 import _require_enabled, CHANNELS
from matching.m70 import digests as MG

#: Histogram: uniform edges on the [0, 1] agreement axis, 10 bins.
EDGES: Tuple[float, ...] = tuple(float(x) for x in np.linspace(0.0, 1.0, 11))
NBINS = len(EDGES) - 1

#: Support floor: a bin needs >= 4 DISTINCT fit objects behind it.
MIN_SUPPORT = 4

#: Additive (Jeffreys) smoothing for the class-conditional densities.
ALPHA = 0.5

#: The 21 fit32 objects shared with the DEV/CONFIRM impostor pools:
#: the 16-object overlap (manifest ``loo_required_for``) plus the five
#: CONFIRM-shared objects apple/4, apple/9, cow/8, pear/9, tomato/8.
LOO_OBJECTS: Tuple[str, ...] = (
    "apple/7", "car/3", "car/4", "car/8", "car/9", "cow/3", "cow/4",
    "cow/9", "cup/4", "cup/7", "dog/4", "dog/7", "horse/4", "horse/9",
    "pear/3", "pear/8",
    "apple/4", "apple/9", "cow/8", "pear/9", "tomato/8",
)

#: Curve keys: (channel, relation).  GEOM carries the aspect-ratio
#: mismatch curve (relation ``"geom"``); the four real channels carry
#: node + edge relations from the shared correspondence.
GEOM_CHANNEL = "GEOM"


def _cook_recipe() -> None:
    """Apply the shipped PF recipe BEFORE any provenance stamp (the first
    ``PF.cell()`` flips 8 flags and moves flag_digest -- see m70_cache)."""
    from matching import placement_frontend as PF
    PF._recipe_once()


@dataclass(frozen=True)
class LLRCurve:
    """A calibrated LLR curve for one (channel, relation)
    (exported as ``Evidence`` for backward compatibility -- distinct from
    contracts.Evidence, the per-pair record).

    ``llr[i]`` is log p(stat in bin i | same) / p(stat in bin i | cross);
    ``support[i]`` counts distinct fit objects behind bin i -- NOTE:
    a pair's bin collects BOTH endpoints (objs_a and objs_b), so one
    physical pair can contribute two objects to the same bin.  ``chance``
    is frozen at 0.0 (zero-signal contract).
    """
    channel: str
    relation: str
    edges: Tuple[float, ...]
    llr: Tuple[float, ...]
    support: Tuple[int, ...]
    chance: float
    provenance: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.chance != 0.0:
            raise ValueError(
                "LLRCurve.chance must be frozen at exactly 0.0 "
                "(zero-signal contract), got %r" % (self.chance,))
        if len(self.llr) != NBINS or len(self.support) != NBINS:
            raise ValueError("LLRCurve llr/support must have %d bins" % NBINS)
        if len(self.edges) != NBINS + 1:
            raise ValueError("LLRCurve edges must have %d values" % (NBINS + 1,))

    def score(self, value: float) -> float:
        """Calibrated LLR for a raw agreement in [0, 1].  Bins below the
        support floor return neutral 0.0."""
        v = float(value)
        if not math.isfinite(v):
            return 0.0
        v = min(1.0, max(0.0, v))
        idx = int(np.searchsorted(self.edges, v, side="right")) - 1
        idx = min(NBINS - 1, max(0, idx))
        if self.support[idx] < MIN_SUPPORT:
            return 0.0
        return float(self.llr[idx])

    @property
    def max_abs(self) -> float:
        return float(np.max(np.abs(self.llr))) if self.llr else 0.0

    @classmethod
    def neutral(cls, channel: str, relation: str,
                provenance: Optional[Mapping[str, str]] = None) -> "LLRCurve":
        """The zero-signal curve: exact zeros everywhere, chance 0.0."""
        return cls(channel=channel, relation=relation, edges=EDGES,
                   llr=(0.0,) * NBINS, support=(0,) * NBINS, chance=0.0,
                   provenance=dict(provenance or {}))

    def as_dict(self) -> Dict[str, object]:
        return {"channel": self.channel, "relation": self.relation,
                "edges": list(self.edges), "llr": list(self.llr),
                "support": list(self.support), "chance": float(self.chance),
                "provenance": dict(self.provenance)}

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> "LLRCurve":
        return cls(channel=str(d["channel"]), relation=str(d["relation"]),
                   edges=tuple(float(x) for x in d["edges"]),  # type: ignore
                   llr=tuple(float(x) for x in d["llr"]),      # type: ignore
                   support=tuple(int(x) for x in d["support"]),  # type: ignore
                   chance=float(d["chance"]),                  # type: ignore
                   provenance=dict(d.get("provenance") or {}))  # type: ignore


#: Backward-compatible alias (contracts.Evidence is a different record).
Evidence = LLRCurve


def fit_evidence(values: Sequence[float], labels: Sequence[bool],
                 objs_a: Sequence[str], objs_b: Sequence[str],
                 channel: str, relation: str, *,
                 root: Optional[Path] = None) -> LLRCurve:
    """Fit one class-conditional LLR curve on fit32 pairs.

    ``values`` are raw agreements in [0, 1]; ``labels[i]`` True = same
    object pair, False = cross-object.  Zero-signal inputs (no positives
    or no negatives) return the neutral curve -- exact zeros, chance 0.0.
    """
    _require_enabled("m70.calibration.fit_evidence")
    _cook_recipe()
    prov = dict(MG.provenance(root=root, kind="code"))
    if len(values) != len(labels) or len(values) != len(objs_a) \
            or len(values) != len(objs_b):
        raise ValueError("fit_evidence: parallel inputs must have equal length")
    lab = np.asarray(labels, dtype=bool)
    if not lab.any() or lab.all():
        #: zero-signal: nothing to contrast against -> neutral, exactly 0.0
        return LLRCurve.neutral(channel, relation, prov)

    same = np.zeros(NBINS, dtype=np.float64)
    cross = np.zeros(NBINS, dtype=np.float64)
    objs_per_bin = [set() for _ in range(NBINS)]
    for v, y, oa, ob in zip(values, lab, objs_a, objs_b):
        vv = min(1.0, max(0.0, float(v)))
        idx = int(np.searchsorted(EDGES, vv, side="right")) - 1
        idx = min(NBINS - 1, max(0, idx))
        (same if y else cross)[idx] += 1.0
        objs_per_bin[idx].add(oa)
        objs_per_bin[idx].add(ob)
    n_same = float(same.sum())
    n_cross = float(cross.sum())
    if n_same == 0.0 or n_cross == 0.0:          # pragma: no cover - above
        return LLRCurve.neutral(channel, relation, prov)
    p_same = (same + ALPHA) / (n_same + ALPHA * NBINS)
    p_cross = (cross + ALPHA) / (n_cross + ALPHA * NBINS)
    llr = np.log(p_same) - np.log(p_cross)
    support = tuple(len(s) for s in objs_per_bin)
    return LLRCurve(channel=channel, relation=relation, edges=EDGES,
                    llr=tuple(float(x) for x in llr), support=support,
                    chance=0.0, provenance=prov)


def fit_loo_evidence(values: Sequence[float], labels: Sequence[bool],
                     objs_a: Sequence[str], objs_b: Sequence[str],
                     channel: str, relation: str, held_out: str, *,
                     root: Optional[Path] = None) -> LLRCurve:
    """Object-level LOO fit: drop every pair touching ``held_out``."""
    _require_enabled("m70.calibration.fit_loo_evidence")
    keep = [i for i, (a, b) in enumerate(zip(objs_a, objs_b))
            if held_out not in (a, b)]
    return fit_evidence([values[i] for i in keep],
                        [labels[i] for i in keep],
                        [objs_a[i] for i in keep], [objs_b[i] for i in keep],
                        channel, relation, root=root)


# --------------------------------------------------------------------------------
# profile persistence (stale = refuse)
# --------------------------------------------------------------------------------
SCHEMA = "m70-llr-profile-v1"


def save_profile(path: Path, curves: Mapping[str, LLRCurve],
                 extra: Optional[Mapping[str, object]] = None, *,
                 root: Optional[Path] = None) -> None:
    """Atomic save stamped with kind='code' provenance."""
    _require_enabled("m70.calibration.save_profile")
    _cook_recipe()
    payload = {"schema": SCHEMA,
               "curves": {k: ev.as_dict() for k, ev in curves.items()},
               "provenance": dict(MG.provenance(root=root, kind="code"))}
    if extra:
        payload.update(extra)
    tmp = Path(path).with_suffix(Path(path).suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def load_profile(path: Path, root: Optional[Path] = None
                 ) -> Tuple[Dict[str, LLRCurve], Dict[str, object]]:
    """Load + verify; a stale stamp (code moved on) raises ValueError."""
    _require_enabled("m70.calibration.load_profile")
    _cook_recipe()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA:
        raise ValueError("unexpected M70 profile schema %r" % (data.get("schema"),))
    MG.verify(data.get("provenance") or {}, root=root, kind="code")
    curves = {k: LLRCurve.from_dict(v) for k, v in data.get("curves", {}).items()}
    extra = {k: v for k, v in data.items()
             if k not in ("schema", "curves", "provenance")}
    return curves, extra


def curve_key(channel: str, relation: str) -> str:
    return "%s:%s" % (channel, relation)
