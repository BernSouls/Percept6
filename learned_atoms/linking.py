"""Percept6 Learned Atoms - reversible linking (Part 5, spec v11.0 Stage 3).

A *link* merges two record groups on the strength of pairwise
matches: it is accepted only with at least ``min_matches`` (5)
pairwise matches at or above ``min_score`` spanning the two
groups.  Accepted links are exactly reversible: each link stores
the pre-merge partition it replaced, and :meth:`LinkStore.undo`
restores it bit-for-bit (LIFO across intersecting links - an
out-of-order undo that would corrupt a later merge raises).

Member roles inside a group derive from the accepted pairwise
match graph: degree >= 2 -> ``core``, degree 1 -> ``context``,
otherwise (including every member of no accepted link) ->
``unknown``.  Hidden/OOF records are NEVER context (or core):
edges touching a hidden key are excluded from degree counts and
the hidden record's role is forced to ``unknown``.

Zero masks, basis-agnostic (records are keyed, not scored here),
OpenCV-free, LF endings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import learned_atoms.fit_artifacts as FA

MIN_MATCHES_DEFAULT = 5
ROLE_CORE = "core"
ROLE_CONTEXT = "context"
ROLE_UNKNOWN = "unknown"


def record_key(rec) -> str:
    """Stable record identity key for linking/constellation stages."""
    return "%s:%s:%s" % (rec.session_id, int(rec.point_id), int(rec.frame))


@dataclass(frozen=True)
class PairMatch:
    a_key: str
    b_key: str
    score: float
    tie: float = 0.0


@dataclass(frozen=True)
class LinkRecord:
    link_id: int
    a_keys: Tuple[str, ...]
    b_keys: Tuple[str, ...]
    pairs: Tuple[PairMatch, ...]
    score: float                      # mean pairwise score
    seq: int                          # acceptance order


class LinkStore:
    """Reversible ≥5-match group linking over keyed records."""

    def __init__(self, min_matches: int = MIN_MATCHES_DEFAULT,
                 min_score: float = 0.0) -> None:
        if int(min_matches) < 1:
            raise ValueError("min_matches must be >= 1")
        self.min_matches = int(min_matches)
        self.min_score = float(min_score)
        self._known: set = set()
        self._groups: List[frozenset] = []      # partition of _known
        self._links: Dict[int, LinkRecord] = {}
        self._undo_stack: Dict[int, Tuple[int, Tuple[frozenset, ...]]] = {}
        self._next_id = 1
        self._seq = 0

    # -- membership --------------------------------------------------------
    def add_record_key(self, key: str) -> None:
        if key not in self._known:
            self._known.add(str(key))
            self._groups.append(frozenset([str(key)]))

    def add_record(self, rec) -> str:
        key = record_key(rec)
        self.add_record_key(key)
        return key

    def groups(self) -> List[frozenset]:
        return [frozenset(g) for g in self._groups]

    def group_of(self, key: str) -> Optional[frozenset]:
        for g in self._groups:
            if key in g:
                return g
        return None

    # -- linking ---------------------------------------------------------------
    def propose(self, a_keys: Iterable[str], b_keys: Iterable[str],
                pairs: Sequence[PairMatch], **kw) -> Optional[int]:
        """Accept a ≥5-match link merging the groups containing
        ``a_keys`` and ``b_keys``; return its link_id or None when
        fewer than ``min_matches`` pairs clear ``min_score`` (or
        the sides are empty / already one group)."""
        FA._reject_mask_kwargs(kw)
        a_keys = tuple(dict.fromkeys(str(k) for k in a_keys))
        b_keys = tuple(dict.fromkeys(str(k) for k in b_keys))
        if not a_keys or not b_keys:
            return None
        # [Stage6 deep bug] add_record_key moved AFTER the
        # min_matches gate below (see there): registering keys
        # here mutated _known/_groups even for proposals that are
        # then rejected, polluting group state with unlinked
        # singletons from failed proposals.
        # [Audit fix] dedupe (a_key, b_key) pairs and require the
        # pair endpoints to lie on their respective proposed sides:
        # repeated copies of one match must not satisfy
        # min_matches, and off-side pairs must not count.
        _aset, _bset = set(a_keys), set(b_keys)
        _seen = set()
        _good = []
        for p in pairs:
            if float(p.score) < self.min_score or p.a_key == p.b_key:
                continue
            if p.a_key not in _aset or p.b_key not in _bset:
                continue
            _k = (p.a_key, p.b_key)
            if _k in _seen:
                continue
            _seen.add(_k)
            _good.append(p)
        good = tuple(_good)
        if len(good) < self.min_matches:
            return None
        # [Stage6] only now (proposal viable) register the keys so
        # group_of below resolves; rejected proposals above leave
        # _known/_groups untouched.
        for k in a_keys + b_keys:
            self.add_record_key(k)
        ga = self.group_of(a_keys[0])
        gb = self.group_of(b_keys[0])
        if ga is None or gb is None:
            return None
        if ga == gb and set(a_keys) <= ga and set(b_keys) <= gb:
            # already linked: extra pairs just strengthen (recorded,
            # partition unchanged - undo restores the same partition)
            merged = ga
            snapshot = (ga,)
            touched = [ga]
        else:
            member_groups = [g for g in self._groups
                             if g & (set(a_keys) | set(b_keys))]
            merged = frozenset().union(*member_groups) if member_groups \
                else frozenset(a_keys) | frozenset(b_keys)
            snapshot = tuple(member_groups)
            touched = member_groups
        link_id = self._next_id
        self._next_id += 1
        self._seq += 1
        rec = LinkRecord(link_id=link_id, a_keys=a_keys, b_keys=b_keys,
                         pairs=good,
                         score=float(sum(float(p.score) for p in good)
                                     / len(good)),
                         seq=self._seq)
        self._links[link_id] = rec
        # snapshot: (creation seq, pre-merge groups) for exact undo
        self._undo_stack[link_id] = (self._seq, snapshot)
        if touched:
            self._groups = [g for g in self._groups if g not in touched]
            self._groups.append(merged)
        return link_id

    def undo(self, link_id: int, **kw) -> None:
        """Exact undo of an accepted link (LIFO over intersecting
        links): restores the pre-merge partition precisely."""
        FA._reject_mask_kwargs(kw)
        if int(link_id) not in self._undo_stack:
            raise ValueError("unknown link_id %r" % (link_id,))
        seq, snapshot = self._undo_stack[int(link_id)]
        merged_keys = set()
        for g in snapshot:
            merged_keys |= set(g)
        # any later link whose snapshot intersects ours blocks LIFO undo
        for other_id, (other_seq, other_snap) in self._undo_stack.items():
            if other_seq <= seq:
                continue
            other_keys = set()
            for g in other_snap:
                other_keys |= set(g)
            if other_keys & merged_keys:
                raise ValueError(
                    "link %d must be undone before link %d (LIFO)"
                    % (other_id, link_id))
        # remove the merged group(s) covering our keys and restore
        self._groups = [g for g in self._groups
                        if not (set(g) & merged_keys)]
        # keys that only existed in our snapshot but were never in a
        # group (defensive): re-add as singletons
        restored = [frozenset(g) for g in snapshot]
        covered = set()
        for g in restored:
            covered |= set(g)
        for k in sorted(merged_keys - covered):
            restored.append(frozenset([k]))
        self._groups.extend(restored)
        del self._undo_stack[int(link_id)]
        del self._links[int(link_id)]

    # -- roles -----------------------------------------------------------------
    def role_of(self, key: str, hidden_keys: Iterable[str] = (),
                **kw) -> str:
        """core (match degree ≥2) | context (degree 1) | unknown.
        Hidden/OOF keys are always unknown and their edges never
        count toward anyone's degree."""
        FA._reject_mask_kwargs(kw)
        hidden = {str(k) for k in hidden_keys}
        key = str(key)
        if key in hidden:
            return ROLE_UNKNOWN
        deg = 0
        for link in self._links.values():
            for p in link.pairs:
                if p.a_key in hidden or p.b_key in hidden:
                    continue
                if p.a_key == key or p.b_key == key:
                    deg += 1
        if deg >= 2:
            return ROLE_CORE
        if deg == 1:
            return ROLE_CONTEXT
        return ROLE_UNKNOWN

    # -- serialization ------------------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        return {
            "schema": "atoms-links-v1",
            "min_matches": self.min_matches, "min_score": self.min_score,
            "known": sorted(self._known),
            "groups": [sorted(g) for g in self._groups],
            "next_id": self._next_id, "seq": self._seq,
            "links": [{
                "link_id": int(l.link_id),
                "a_keys": list(l.a_keys), "b_keys": list(l.b_keys),
                "pairs": [[p.a_key, p.b_key, float(p.score),
                           float(p.tie)] for p in l.pairs],
                "score": float(l.score), "seq": int(l.seq),
            } for l in sorted(self._links.values(),
                              key=lambda x: x.seq)],
            "undo": {str(k): [int(seq), [sorted(g) for g in snap]]
                     for k, (seq, snap) in self._undo_stack.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "LinkStore":
        store = cls(min_matches=int(data.get("min_matches",  # type: ignore[arg-type]
                                             MIN_MATCHES_DEFAULT)),
                    min_score=float(data.get("min_score", 0.0)))  # type: ignore[arg-type]
        for k in (data.get("known") or []):  # type: ignore[union-attr]
            store.add_record_key(str(k))
        store._groups = [frozenset(str(x) for x in g)
                         for g in (data.get("groups") or [])]  # type: ignore[union-attr]
        store._next_id = int(data.get("next_id", 1))  # type: ignore[arg-type]
        store._seq = int(data.get("seq", 0))  # type: ignore[arg-type]
        for ld in (data.get("links") or []):  # type: ignore[union-attr]
            rec = LinkRecord(
                link_id=int(ld["link_id"]),
                a_keys=tuple(str(x) for x in ld["a_keys"]),  # type: ignore[index]
                b_keys=tuple(str(x) for x in ld["b_keys"]),  # type: ignore[index]
                pairs=tuple(PairMatch(str(p[0]), str(p[1]), float(p[2]),  # type: ignore[index]
                                      float(p[3]) if len(p) > 3 else 0.0)
                            for p in ld["pairs"]),  # type: ignore[attr-defined]
                score=float(ld["score"]), seq=int(ld["seq"]))  # type: ignore[index]
            store._links[rec.link_id] = rec
        for k, (seq, snap) in (data.get("undo") or {}).items():  # type: ignore[union-attr]
            store._undo_stack[int(k)] = (
                int(seq), tuple(frozenset(str(x) for x in g) for g in snap))
        return store
