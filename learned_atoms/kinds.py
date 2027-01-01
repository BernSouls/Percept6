"""Percept6 Learned Atoms - dev-gated kinds (Part 5, Stage 3).

Kind decisions are DEV-ONLY: the dev instance groups are split
into a *discover* half and a *validation* half (each >= 3 groups,
>= 6 total - otherwise the kind programme is UNDERPOWERED and no
commit happens).  A kind can COMMIT only with >= 6* instances
split >= 3 discover + >= 3 validation, >= 3 non-carried views and
>= 10 non-carried tracks (carried records never count).  Retirement
picks the lowest use count, then the lowest ``self_disc``.
Merges are optimistic with dev rollback: tentatively merge,
re-score on the validation half through the strict dev gate, and
restore the exact pre-merge state when validation does not
strictly improve.  Kind stores migrate by ``dict_version``
(re-assign-on-migrate; future versions hard-reject).

Zero masks, OpenCV-free, LF endings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import learned_atoms.fit_artifacts as FA

SCHEMA = "atoms-kinds-v1"
DICT_VERSION = 1
MIN_INSTANCES_TOTAL = 6
MIN_PER_HALF = 3
MIN_NONCARRIED_VIEWS = 3
MIN_NONCARRIED_TRACKS = 10
STATUS_CANDIDATE = "candidate"
STATUS_COMMITTED = "committed"
STATUS_RETIRED = "retired"


def dev_split(instance_groups: Iterable[Optional[str]], **kw
              ) -> Optional[Dict[str, Tuple[str, ...]]]:
    """Deterministic discover/validation split of dev groups.

    Returns {"discover": (...), "validation": (...)} with >=
    MIN_PER_HALF groups each (sorted round-robin), or None when
    fewer than MIN_INSTANCES_TOTAL distinct labelled groups exist
    (UNDERpowered - no kind decisions may be taken)."""
    FA._reject_mask_kwargs(kw)
    groups = sorted({g for g in instance_groups if g is not None})
    if len(groups) < MIN_INSTANCES_TOTAL:
        return None
    discover = tuple(g for i, g in enumerate(groups) if i % 2 == 0)
    validation = tuple(g for i, g in enumerate(groups) if i % 2 == 1)
    if len(discover) < MIN_PER_HALF or len(validation) < MIN_PER_HALF:
        return None
    return {"discover": discover, "validation": validation}


@dataclass
class Kind:
    kind_id: str
    member_keys: Tuple[str, ...] = ()
    use_count: int = 0
    self_disc: float = 0.0
    status: str = STATUS_CANDIDATE
    dict_version: int = DICT_VERSION

    def to_dict(self) -> Dict[str, object]:
        return {"kind_id": self.kind_id,
                "member_keys": list(self.member_keys),
                "use_count": int(self.use_count),
                "self_disc": float(self.self_disc),
                "status": self.status,
                "dict_version": int(self.dict_version)}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "Kind":
        ver = int(data.get("dict_version", DICT_VERSION))  # type: ignore[arg-type]
        if ver > DICT_VERSION:
            raise ValueError("future kind dict_version %d > %d "
                             "(hard reject)" % (ver, DICT_VERSION))
        return cls(kind_id=str(data["kind_id"]),
                   member_keys=tuple(str(x) for x in  # type: ignore[index]
                                     (data.get("member_keys") or ())),
                   use_count=int(data.get("use_count", 0)),  # type: ignore[arg-type]
                   self_disc=float(data.get("self_disc", 0.0)),  # type: ignore[arg-type]
                   status=str(data.get("status", STATUS_CANDIDATE)),
                   dict_version=DICT_VERSION)


def _record_key_of(r) -> str:
    """Record key for validation records (AtomRecord-shaped)."""
    from learned_atoms.linking import record_key as _rk
    return _rk(r)


def _noncarried_counts(records: Sequence) -> Tuple[int, int]:
    """(distinct non-carried views, distinct non-carried tracks)."""
    views = set()
    tracks = set()
    for r in records:
        if getattr(r, "carried", False):
            continue
        views.add((r.session_id, int(r.frame)))
        tracks.add((r.session_id, int(r.point_id)))
    return len(views), len(tracks)


class KindManager:
    """Dev-only kind registry with commit/retire/merge discipline."""

    def __init__(self, dev_groups: Iterable[Optional[str]],
                 records_by_key: Mapping[str, object]) -> None:
        self.split = dev_split(dev_groups)
        self._records = dict(records_by_key)
        self.kinds: Dict[str, Kind] = {}

    # -- registry ---------------------------------------------------------
    def add_kind(self, kind: Kind) -> None:
        self.kinds[kind.kind_id] = kind

    def _records_of(self, kind: Kind) -> list:
        return [self._records[k] for k in kind.member_keys
                if k in self._records]

    def can_commit(self, kind: Kind) -> Tuple[bool, str]:
        if self.split is None:
            return False, "underpowered: <6 dev instance_groups"
        n_views, n_tracks = _noncarried_counts(self._records_of(kind))
        if n_views < MIN_NONCARRIED_VIEWS:
            return False, "non-carried views %d < %d" % (
                n_views, MIN_NONCARRIED_VIEWS)
        if n_tracks < MIN_NONCARRIED_TRACKS:
            return False, "non-carried tracks %d < %d" % (
                n_tracks, MIN_NONCARRIED_TRACKS)
        return True, ""

    def commit(self, kind_id: str, **kw) -> bool:
        """Dev-gated commit; False (reason via can_commit) when the
        evidence bars are unmet - never a silent commit."""
        FA._reject_mask_kwargs(kw)
        kind = self.kinds[kind_id]
        ok, _reason = self.can_commit(kind)
        if not ok:
            return False
        kind.status = STATUS_COMMITTED
        return True

    def retire_lowest(self, **kw) -> Optional[str]:
        """Retire the lowest-use kind (tie: lowest self_disc)."""
        FA._reject_mask_kwargs(kw)
        live = [k for k in self.kinds.values()
                if k.status != STATUS_RETIRED]
        if not live:
            return None
        victim = min(live, key=lambda k: (int(k.use_count),
                                          float(k.self_disc), k.kind_id))
        victim.status = STATUS_RETIRED
        return victim.kind_id

    def touch(self, kind_id: str, n: int = 1) -> None:
        self.kinds[kind_id].use_count += int(n)

    # -- optimistic merge with dev rollback ----------------------------------
    def propose_merge(self, kind_a: str, kind_b: str,
                      score_fn: Callable[[Sequence], float],
                      validation_records: Sequence, **kw) -> bool:
        """Tentatively merge two kinds; keep the merge only when
        ``score_fn`` (kind-records -> validation quality) strictly
        improves over kind_a alone (strict dev gate), else restore
        the exact pre-merge state.  Returns True when kept."""
        FA._reject_mask_kwargs(kw)
        if self.split is None:
            return False
        ka, kb = self.kinds[kind_a], self.kinds[kind_b]
        snapshot = (tuple(ka.member_keys), tuple(kb.member_keys),
                    ka.status, kb.status, ka.use_count, kb.use_count,
                    ka.self_disc, kb.self_disc)
        # [Audit fix] discovery/validation separation: both scores
        # are computed on the VALIDATION records restricted to the
        # kind(s) under test -- records outside validation_records
        # (discovery pool) never influence the merge decision.
        def _val_for(keys):
            kset = set(keys)
            out = []
            for r in validation_records:
                try:
                    rk = _record_key_of(r)
                except Exception:
                    continue
                if rk in kset:
                    out.append(r)
            return out

        _val_a = _val_for(ka.member_keys)
        _val_merged = _val_for(tuple(dict.fromkeys(
            ka.member_keys + kb.member_keys)))
        if not _val_a and not _val_merged:
            return False
        base_score = float(score_fn(_val_a))
        merged_keys = tuple(dict.fromkeys(ka.member_keys + kb.member_keys))
        ka.member_keys = merged_keys
        merged_score = float(score_fn(_val_merged))
        if merged_score > base_score:
            # absorb b into a (b stays as an empty retired alias)
            ka.use_count = int(snapshot[4]) + int(snapshot[5])
            ka.self_disc = max(float(snapshot[6]), float(snapshot[7]))
            kb.member_keys = ()
            kb.status = STATUS_RETIRED
            return True
        # rollback: exact restoration
        (ka.member_keys, kb.member_keys, ka.status, kb.status,
         ka.use_count, kb.use_count, ka.self_disc, kb.self_disc) = snapshot
        ka.member_keys = tuple(ka.member_keys)
        kb.member_keys = tuple(kb.member_keys)
        return False

    def strict_dev_gate(self, current_score: float,
                        candidate_score: float, **kw) -> bool:
        """Strict improvement only (ties reject)."""
        FA._reject_mask_kwargs(kw)
        return float(candidate_score) > float(current_score)

    # -- serialization / migration ----------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        return {"schema": SCHEMA, "dict_version": DICT_VERSION,
                "split": ({"discover": list(self.split["discover"]),
                           "validation": list(self.split["validation"])}
                          if self.split else None),
                "kinds": [k.to_dict() for k in
                          sorted(self.kinds.values(), key=lambda k: k.kind_id)]}

    @classmethod
    def from_dict(cls, data: Mapping[str, object],
                  records_by_key: Mapping[str, object]) -> "KindManager":
        if data.get("schema") not in (None, SCHEMA):
            raise ValueError("unknown kinds schema %r" % (data.get("schema"),))
        ver = int(data.get("dict_version", DICT_VERSION))  # type: ignore[arg-type]
        if ver > DICT_VERSION:
            raise ValueError("future kinds dict_version %d (hard reject)"
                             % ver)
        split = data.get("split")
        groups: list = []
        if split:
            groups = list(split.get("discover") or []) \
                + list(split.get("validation") or [])  # type: ignore[attr-defined]
        mgr = cls(groups, records_by_key)
        for kd in (data.get("kinds") or []):  # type: ignore[union-attr]
            kind = Kind.from_dict(kd)  # type: ignore[arg-type]
            mgr.kinds[kind.kind_id] = kind
        return mgr
