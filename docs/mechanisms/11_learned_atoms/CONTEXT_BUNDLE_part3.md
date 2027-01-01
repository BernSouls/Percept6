### `learned_atoms/vocab.py:1-732`

```python
"""Percept6 Learned Atoms - hierarchical vocabulary (Part 3, spec v11.0).

Deployable vocabulary refit on the FULL labelled FIT split: coarse
atoms (the fast retrieval/backoff level) and fine atoms (each with
a ``parent_id`` pointing at its coarse parent).  Fit discipline:

* centres/spreads from FIT blocks only; unlabelled FIT endpoints
  (``identity=False``) contribute centres/member+view spread only -
  never identity statistics (no fabricated ``identity_weight=1``);
* ``carried=True`` endpoints are excluded from member candidates,
  support counts and promotion entirely;
* ``member_spread / g`` clipped to [0.25, 2.0], ``view_spread / g``
  clipped to [0.5, 2.0] (view spread is the mixture sigma input);
* ``identity_weight`` mean-1 over identity-supported atoms,
  clipped to [0, 4], shrunk toward 1 by ``n / (n + 30)``;
* ``bg_share`` is a soft background share (ranking-only; it never
  enters the mixture evidence ``E_c`` - see metric.py);
* ``self_disc`` (fine) and ``self_disc_c`` (coarse) are filled from
  OUT-OF-FOLD cross-fit statistics inside FIT
  (:func:`apply_oob_self_disc`), shrunk toward the level global
  when sparse; atoms with no OOB data keep 0.0 (honest no-signal).

Assignment (two-stage, over a mutually-valid dim set ``V``):
gate survivors by Mahalanobis distance to the atom centre
(``d_mahal <= C_dust_gate``), rank survivors by a complexity-
penalised cost, keep the top-3, and softmax with temperature
``tau`` against ``C_dust_rank``.  No survivors (or none under the
rank cap) is the dustbin outcome: an empty assignment, which the
metric treats as no overlap (never as a match).

Cross-fitting is STRICTLY by ``instance_group``:
:func:`crossfit_fold_of_group` assigns whole groups to folds and
:func:`pair_oof_fold` only returns a fold when BOTH pair endpoints'
groups land in it.  Session ids alone never define a fold.

Zero masks (``*mask*`` kwargs raise), basis-version hard reject,
OpenCV-free, LF endings.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import learned_atoms.fit_artifacts as FA
import learned_atoms.v3_basis as V3

SCHEMA = "atoms-vocab-v1"
LEVEL_COARSE = "coarse"
LEVEL_FINE = "fine"
LEVELS = (LEVEL_COARSE, LEVEL_FINE)

TAU_DEFAULT = 1.0          # assignment softmax temperature (explicit)
C_DUST_GATE = 2.0          # d_mahal survivor gate
C_DUST_RANK = 3.0          # rank_cost cap for softmax membership
ASSIGN_TOPK = 3            # survivors kept for the softmax
MEMBER_SPREAD_RATIO = (0.25, 2.0)
VIEW_SPREAD_RATIO = (0.5, 2.0)
IDENTITY_WEIGHT_MAX = 4.0
SHRINKAGE_N0 = 30.0        # n / (n + SHRINKAGE_N0) shrinkage
N_COARSE_DEFAULT = 12
FINE_PER_COARSE_DEFAULT = 6
SUBSAMPLE_CAP_DEFAULT = 6000


# ------------------------------------------------------------------- atoms
@dataclass(frozen=True)
class Atom:
    """One vocabulary atom (coarse or fine) for one v3 form."""
    atom_id: int
    form: str
    level: str
    parent_id: int          # fine -> coarse atom_id; coarse -> itself
    center: Tuple[float, ...]
    member_spread: Tuple[float, ...]
    view_spread: Tuple[float, ...]
    self_disc: float = 0.0
    identity_weight: float = 0.0
    bg_share: float = 0.0
    n_support: int = 0
    basis_version: str = V3.BASIS_VERSION

    def __post_init__(self) -> None:
        if self.form not in V3.FORM_DIMS:
            raise ValueError("unknown form %r" % (self.form,))
        if self.level not in LEVELS:
            raise ValueError("unknown level %r" % (self.level,))
        d = V3.FORM_DIMS[self.form]
        for name in ("center", "member_spread", "view_spread"):
            vals = getattr(self, name)
            if len(vals) != d:
                raise ValueError("%s must have %d dims" % (name, d))
            if not all(math.isfinite(float(v)) for v in vals):
                raise ValueError("%s must be finite" % name)
        if any(float(v) <= 0.0 for v in self.member_spread) \
                or any(float(v) <= 0.0 for v in self.view_spread):
            raise ValueError("atom spreads must be > 0")
        if not (0.0 <= float(self.self_disc) <= 1.0):
            raise ValueError("self_disc must be in [0, 1]")
        if not (0.0 <= float(self.identity_weight) <= IDENTITY_WEIGHT_MAX):
            raise ValueError("identity_weight must be in [0, 4]")
        if not (0.0 <= float(self.bg_share) <= 1.0):
            raise ValueError("bg_share must be in [0, 1]")
        if int(self.n_support) < 0 or int(self.atom_id) < 0 \
                or int(self.parent_id) < 0:
            raise ValueError("ids/support must be non-negative")

    def to_dict(self) -> Dict[str, object]:
        return {
            "atom_id": int(self.atom_id), "form": self.form,
            "level": self.level, "parent_id": int(self.parent_id),
            "center": [float(v) for v in self.center],
            "member_spread": [float(v) for v in self.member_spread],
            "view_spread": [float(v) for v in self.view_spread],
            "self_disc": float(self.self_disc),
            "identity_weight": float(self.identity_weight),
            "bg_share": float(self.bg_share),
            "n_support": int(self.n_support),
            "basis_version": self.basis_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "Atom":
        return cls(
            atom_id=int(data["atom_id"]),  # type: ignore[arg-type]
            form=str(data["form"]), level=str(data["level"]),
            parent_id=int(data["parent_id"]),  # type: ignore[arg-type]
            center=tuple(float(v) for v in data["center"]),  # type: ignore[attr-defined]
            member_spread=tuple(float(v) for v in data["member_spread"]),  # type: ignore[attr-defined]
            view_spread=tuple(float(v) for v in data["view_spread"]),  # type: ignore[attr-defined]
            self_disc=float(data.get("self_disc", 0.0)),  # type: ignore[arg-type]
            identity_weight=float(data.get("identity_weight", 0.0)),  # type: ignore[arg-type]
            bg_share=float(data.get("bg_share", 0.0)),  # type: ignore[arg-type]
            n_support=int(data.get("n_support", 0)),  # type: ignore[arg-type]
            basis_version=str(data.get("basis_version") or V3.BASIS_VERSION))


@dataclass(frozen=True)
class Assignment:
    """Soft two-stage assignment of one block to atoms of one level."""
    form: str
    level: str
    u: Tuple[Tuple[int, float], ...]          # (atom_id, weight)
    rank_cost: Tuple[Tuple[int, float], ...]  # kept atoms only
    d_mahal: Tuple[Tuple[int, float], ...]    # kept atoms only
    V: Tuple[int, ...] = ()
    gated: bool = False                       # True = dustbin outcome

    @property
    def as_map(self) -> Dict[int, float]:
        return {int(k): float(v) for k, v in self.u}

    def get(self, atom_id: int) -> float:
        return self.as_map.get(int(atom_id), 0.0)

    def top_atom(self) -> Optional[int]:
        if not self.u:
            return None
        return int(self.u[0][0])


@dataclass(frozen=True)
class HierarchicalVocab:
    basis_version: str
    global_spread: Dict[str, Tuple[float, ...]]
    atoms_by_form: Dict[str, Tuple[Atom, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.basis_version != V3.BASIS_VERSION:
            raise ValueError("basis_version %r != %r (hard reject)"
                             % (self.basis_version, V3.BASIS_VERSION))
        norm: Dict[str, Tuple[Atom, ...]] = {}
        for form in V3.FORM_DIMS:
            atoms = tuple(self.atoms_by_form.get(form, ()))
            g = self.global_spread.get(form)
            if atoms and (g is None or len(g) != V3.FORM_DIMS[form]):
                raise ValueError("vocab needs global_spread for %s" % form)
            coarse_ids = {a.atom_id for a in atoms if a.level == LEVEL_COARSE}
            seen = set()
            for a in atoms:
                if a.form != form:
                    raise ValueError("atom form %r filed under %r"
                                     % (a.form, form))
                if a.basis_version != self.basis_version:
                    raise ValueError("atom basis_version %r != vocab %r "
                                     "(hard reject)"
                                     % (a.basis_version, self.basis_version))
                key = (a.level, a.atom_id)
                if key in seen:
                    raise ValueError("duplicate atom %r" % (key,))
                seen.add(key)
                if a.level == LEVEL_FINE and a.parent_id not in coarse_ids:
                    raise ValueError("fine atom %d parent %d missing"
                                     % (a.atom_id, a.parent_id))
            norm[form] = atoms
        object.__setattr__(self, "atoms_by_form", norm)

    # -- accessors ------------------------------------------------------
    def atoms(self, form: str, level: Optional[str] = None) -> Tuple[Atom, ...]:
        out = self.atoms_by_form.get(form, ())
        if level is None:
            return out
        return tuple(a for a in out if a.level == level)

    def coarse_atoms(self, form: str) -> Tuple[Atom, ...]:
        return self.atoms(form, LEVEL_COARSE)

    def fine_atoms(self, form: str) -> Tuple[Atom, ...]:
        return self.atoms(form, LEVEL_FINE)

    def get(self, form: str, level: str, atom_id: int) -> Optional[Atom]:
        for a in self.atoms(form, level):
            if a.atom_id == int(atom_id):
                return a
        return None

    def parent_of(self, form: str, fine_atom_id: int) -> Optional[Atom]:
        a = self.get(form, LEVEL_FINE, fine_atom_id)
        if a is None:
            return None
        return self.get(form, LEVEL_COARSE, a.parent_id)

    # -- assignment ------------------------------------------------------
    def assign(self, block: V3.V3Block, form: str, level: str,
               V: Optional[Sequence[int]] = None, *,
               tau: float = TAU_DEFAULT, gate: float = C_DUST_GATE,
               rank_cap: float = C_DUST_RANK, topk: int = ASSIGN_TOPK,
               **kw) -> Assignment:
        """Two-stage soft assignment of ``block`` over dims ``V``
        (default: the block's own valid dims).  Basis mismatch is a
        hard reject; an invalid block or a fully gated candidate set
        is an empty (dustbin) assignment, never an exception."""
        FA._reject_mask_kwargs(kw)
        if block.basis_version != self.basis_version:
            raise ValueError("block basis_version %r != vocab %r "
                             "(hard reject)"
                             % (block.basis_version, self.basis_version))
        if form not in V3.FORM_DIMS:
            raise ValueError("unknown form %r" % (form,))
        if level not in LEVELS:
            raise ValueError("unknown level %r" % (level,))
        atoms = self.atoms(form, level)
        if V is None:
            V = tuple(j for j, ok in enumerate(block.valid_mask) if ok) \
                if block.valid else ()
        V = tuple(int(j) for j in V)
        if not block.valid or not V or not atoms:
            return Assignment(form=form, level=level, u=(), rank_cost=(),
                              d_mahal=(), V=V, gated=True)
        x = np.asarray(block.vec, dtype=np.float64)[list(V)]
        return _assign_vec(x, V, atoms, self.global_spread[form],
                           form, level, tau, gate, rank_cap, topk)

    # -- OOB self-disc ---------------------------------------------------
    def with_self_disc(self, updates: Mapping[Tuple[str, str, int], float]
                       ) -> "HierarchicalVocab":
        """New vocab with ``self_disc`` replaced per (form, level, id)."""
        out: Dict[str, Tuple[Atom, ...]] = {}
        for form, atoms in self.atoms_by_form.items():
            new = []
            for a in atoms:
                key = (form, a.level, a.atom_id)
                if key in updates:
                    v = float(updates[key])
                    if not (0.0 <= v <= 1.0):
                        raise ValueError("self_disc update out of [0, 1]")
                    new.append(replace(a, self_disc=v))
                else:
                    new.append(a)
            out[form] = tuple(new)
        return HierarchicalVocab(basis_version=self.basis_version,
                                 global_spread=dict(self.global_spread),
                                 atoms_by_form=out)

    # -- serialization ----------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        return {
            "schema": SCHEMA,
            "basis_version": self.basis_version,
            "global_spread": {f: [float(v) for v in self.global_spread[f]]
                              for f in V3.FORM_DIMS
                              if f in self.global_spread},
            "atoms": [a.to_dict()
                      for f in sorted(self.atoms_by_form)
                      for a in self.atoms_by_form[f]],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "HierarchicalVocab":
        if data.get("schema") != SCHEMA:
            raise ValueError("unknown atoms-vocab schema %r (expected %r)"
                             % (data.get("schema"), SCHEMA))
        by_form: Dict[str, List[Atom]] = {f: [] for f in V3.FORM_DIMS}
        for ad in (data.get("atoms") or []):  # type: ignore[union-attr]
            a = Atom.from_dict(ad)  # type: ignore[arg-type]
            by_form[a.form].append(a)
        return cls(
            basis_version=str(data["basis_version"]),
            global_spread={f: tuple(float(v) for v in vals)  # type: ignore[union-attr]
                           for f, vals in (data.get("global_spread") or {}).items()},
            atoms_by_form={f: tuple(v) for f, v in by_form.items()})

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1,
                                         sort_keys=True) + "\n")

    @classmethod
    def load(cls, path) -> "HierarchicalVocab":
        return cls.from_dict(json.loads(Path(path).read_text()))


#: Backward-compatible alias (the deployable vocabulary IS hierarchical).
AtomVocab = HierarchicalVocab


def _assign_vec(x: np.ndarray, V: Tuple[int, ...], atoms: Tuple[Atom, ...],
                g_form: Sequence[float], form: str, level: str,
                tau: float, gate: float, rank_cap: float,
                topk: int) -> Assignment:
    tau = float(tau)
    if not (math.isfinite(tau) and tau > 0.0):
        raise ValueError("tau must be finite > 0, got %r" % (tau,))
    gate = float(gate)
    rank_cap = float(rank_cap)
    if not ((math.isfinite(gate) and gate > 0.0)
            and (math.isfinite(rank_cap) and rank_cap > 0.0)):
        raise ValueError("gate/rank_cap must be finite > 0")
    topk = int(topk)
    if topk < 1:
        raise ValueError("topk must be >= 1")
    P = np.array([a.center for a in atoms], dtype=np.float64)[:, list(V)]
    M = np.array([a.member_spread for a in atoms],
                 dtype=np.float64)[:, list(V)]
    gV = np.asarray(g_form, dtype=np.float64)[list(V)]
    if not np.all(np.isfinite(x)):
        return Assignment(form=form, level=level, u=(), rank_cost=(),
                          d_mahal=(), V=V, gated=True)
    dz = (x[None, :] - P) / M
    d_mahal = np.mean(dz * dz, axis=1)
    penalty = np.mean(2.0 * np.log(M / gV[None, :]), axis=1)
    rank_cost = d_mahal + penalty
    surv = [i for i in range(len(atoms))
            if math.isfinite(float(d_mahal[i])) and d_mahal[i] <= gate]
    if not surv:
        return Assignment(form=form, level=level, u=(), rank_cost=(),
                          d_mahal=(), V=V, gated=True)
    surv.sort(key=lambda i: (float(rank_cost[i]), atoms[i].atom_id))
    kept = [i for i in surv[:topk] if rank_cost[i] <= rank_cap]
    if not kept:
        return Assignment(form=form, level=level, u=(), rank_cost=(),
                          d_mahal=(), V=V, gated=True)
    costs = np.array([float(rank_cost[i]) for i in kept])
    e = np.exp(-(costs - costs.min()) / tau)
    w = e / float(e.sum())
    order = sorted(range(len(kept)), key=lambda t: (-float(w[t]), atoms[kept[t]].atom_id))
    return Assignment(
        form=form, level=level,
        u=tuple((atoms[kept[t]].atom_id, float(w[t])) for t in order),
        rank_cost=tuple(sorted(((atoms[i].atom_id, float(rank_cost[i]))
                                 for i in kept), key=lambda kv: kv[1])),
        d_mahal=tuple(sorted(((atoms[i].atom_id, float(d_mahal[i]))
                              for i in kept), key=lambda kv: kv[1])),
        V=V, gated=False)


# --------------------------------------------------------------- cross-fit
def crossfit_fold_of_group(groups: Iterable[Optional[str]], K: int = 3,
                           **kw) -> Dict[str, int]:
    """Deterministic whole-group fold assignment (sorted round-robin
    over distinct non-None ``instance_group`` values).  ``None``
    (unlabelled) groups are never assigned a fold."""
    FA._reject_mask_kwargs(kw)
    uniq = sorted({g for g in groups if g is not None})
    if not uniq:
        return {}
    k = max(1, min(int(K), len(uniq)))
    return {g: (i % k) for i, g in enumerate(uniq)}


def pair_oof_fold(group_a: Optional[str], group_b: Optional[str],
                  fold_of: Mapping[str, int], **kw) -> Optional[int]:
    """OOF fold for a pair, or None: BOTH endpoints' groups must be
    assigned to the SAME fold (checked endpoint-wise; a pair whose
    endpoints straddle folds - or touch an unassigned/unlabelled
    group - is never OOF)."""
    FA._reject_mask_kwargs(kw)
    if group_a is None or group_b is None:
        return None
    fa = fold_of.get(group_a)
    fb = fold_of.get(group_b)
    if fa is None or fb is None or int(fa) != int(fb):
        return None
    return int(fa)


# --------------------------------------------------------------------- AUC
def auc_score(pos_values: Sequence[float], neg_values: Sequence[float],
              **kw) -> Optional[float]:
    """Mann-Whitney AUC (ties averaged); None when a class is empty."""
    FA._reject_mask_kwargs(kw)
    p = np.asarray([float(v) for v in pos_values
                    if v is not None and math.isfinite(float(v))])
    n = np.asarray([float(v) for v in neg_values
                    if v is not None and math.isfinite(float(v))])
    if p.size == 0 or n.size == 0:
        return None
    vals = np.concatenate([p, n])
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(vals.size, dtype=np.float64)
    sorted_vals = vals[order]
    i = 0
    while i < vals.size:
        j = i
        while j + 1 < vals.size and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    rp = float(ranks[:p.size].sum())
    return float((rp - p.size * (p.size + 1) / 2.0) / (p.size * n.size))


OobStats = Mapping[Tuple[str, str, int], Tuple[Sequence[float], Sequence[float]]]


def apply_oob_self_disc(vocab: HierarchicalVocab, stats: Mapping[
        Tuple[str, str, int], Tuple[Sequence[float], Sequence[float]]],
        **kw) -> HierarchicalVocab:
    """Fill ``self_disc`` from OOB overlap statistics.

    ``stats`` maps (form, level, atom_id) -> (pos overlaps, neg
    overlaps) gathered under CROSS-FITTED vocabularies (held-out
    groups only).  disc = clip(2*(AUC-0.5), 0, 1), shrunk toward
    the level's global mean disc by ``n/(n+30)`` when sparse.
    Atoms without OOB data keep 0.0."""
    FA._reject_mask_kwargs(kw)
    raw: Dict[Tuple[str, str, int], Tuple[float, int]] = {}
    for key, (pv, nv) in stats.items():
        auc = auc_score(list(pv), list(nv))
        if auc is None:
            continue
        disc = min(1.0, max(0.0, 2.0 * (auc - 0.5)))
        raw[key] = (disc, len(list(pv)) + len(list(nv)))
    by_level: Dict[Tuple[str, str], List[float]] = {}
    for (form, level, _aid), (disc, _n) in raw.items():
        by_level.setdefault((form, level), []).append(disc)
    gmean = {k: float(np.mean(v)) for k, v in by_level.items() if v}
    updates: Dict[Tuple[str, str, int], float] = {}
    for key, (disc, n) in raw.items():
        form, level, _aid = key
        w = n / (n + SHRINKAGE_N0)
        shrunk = w * disc + (1.0 - w) * gmean.get((form, level), 0.0)
        updates[key] = min(1.0, max(0.0, float(shrunk)))
    return vocab.with_self_disc(updates)


# -------------------------------------------------------------------- fit
def _eligible(block: V3.V3Block, form: str) -> bool:
    if not block.valid:
        return False
    if form == "COLOUR" and block.chroma_mean < V3.COLOUR_CHROMA_FLOOR:
        return False
    return True


def _zmatrix(blocks: Sequence[V3.V3Block], mu: np.ndarray,
             g: np.ndarray) -> np.ndarray:
    X = np.array([b.vec for b in blocks], dtype=np.float64)
    Msk = np.array([b.valid_mask for b in blocks], dtype=bool)
    Z = np.where(Msk, (X - mu[None, :]) / g[None, :], 0.0)
    return Z


def _farthest_point(Z: np.ndarray, k: int, seed_idx: int) -> List[int]:
    n = Z.shape[0]
    if n == 0:
        return []
    k = max(1, min(int(k), n))
    chosen = [int(seed_idx) % n]
    dmin = np.sum((Z - Z[chosen[0]]) ** 2, axis=1)
    dmin[chosen[0]] = -np.inf
    while len(chosen) < k:
        nxt = int(np.argmax(dmin))
        if not math.isfinite(float(dmin[nxt])):
            break
        chosen.append(nxt)
        d = np.sum((Z - Z[nxt]) ** 2, axis=1)
        dmin = np.minimum(dmin, d)
        dmin[nxt] = -np.inf
    return chosen


def _atom_stats(members: Sequence[V3.V3Block], mu: np.ndarray,
                g: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(center, member_spread, view_spread) x-space for one atom."""
    d = len(g)
    X = np.array([b.vec for b in members], dtype=np.float64) \
        if members else np.zeros((0, d))
    Msk = np.array([b.valid_mask for b in members], dtype=bool) \
        if members else np.zeros((0, d), dtype=bool)
    center = mu.copy()
    memb = g.copy()
    lo_m, hi_m = MEMBER_SPREAD_RATIO
    lo_v, hi_v = VIEW_SPREAD_RATIO
    for j in range(d):
        col = X[Msk[:, j], j] if members else np.zeros(0)
        if col.size:
            center[j] = float(col.mean())
            sd = float(col.std(ddof=1)) if col.size > 1 else 0.0
            memb[j] = min(max(sd, lo_m * g[j]), hi_m * g[j])
    view = np.minimum(np.maximum(memb, lo_v * g), hi_v * g)
    return center, memb, view


def fit_hierarchical_vocab(
        blocks_by_form: Mapping[str, Sequence[V3.V3Block]],
        global_mean: Mapping[str, Sequence[float]],
        global_spread: Mapping[str, Sequence[float]],
        *, identity_by_form: Optional[Mapping[str, Sequence[bool]]] = None,
        carried_by_form: Optional[Mapping[str, Sequence[bool]]] = None,
        n_coarse: int = N_COARSE_DEFAULT,
        fine_per_coarse: int = FINE_PER_COARSE_DEFAULT,
        subsample_cap: int = SUBSAMPLE_CAP_DEFAULT,
        seed: int = 20261223, **kw) -> HierarchicalVocab:
    """Refit the deployable hierarchical vocabulary on FIT blocks.

    ``identity_by_form`` / ``carried_by_form`` are aligned with
    ``blocks_by_form`` when given (default: all identity, none
    carried).  Carried blocks are excluded before EVERYTHING
    (centres, spreads, support, promotion); non-identity blocks
    still shape centres/spreads (view statistics) but never the
    identity weights.  Clustering is deterministic farthest-point
    sampling in global-standardised space; final member statistics
    use ALL eligible blocks assigned to their nearest parents."""
    FA._reject_mask_kwargs(kw)
    if int(n_coarse) < 1 or int(fine_per_coarse) < 1:
        raise ValueError("n_coarse/fine_per_coarse must be >= 1")
    if int(subsample_cap) < 1:
        raise ValueError("subsample_cap must be >= 1")
    atoms_by_form: Dict[str, Tuple[Atom, ...]] = {}
    form_index = {f: i for i, f in enumerate(sorted(V3.FORM_DIMS))}
    for form in sorted(V3.FORM_DIMS):
        blocks = list(blocks_by_form.get(form, ()))
        ident = list((identity_by_form or {}).get(form, ()))
        carr = list((carried_by_form or {}).get(form, ()))
        if ident and len(ident) != len(blocks):
            raise ValueError("identity flags misaligned for %s" % form)
        if carr and len(carr) != len(blocks):
            raise ValueError("carried flags misaligned for %s" % form)
        for b in blocks:
            if b.basis_version != V3.BASIS_VERSION:
                raise ValueError("block basis_version %r != %r (hard "
                                 "reject)" % (b.basis_version,
                                              V3.BASIS_VERSION))
        idx = [i for i, b in enumerate(blocks)
               if _eligible(b, form) and not (carr and carr[i])]
        if not idx:
            atoms_by_form[form] = ()
            continue
        mu = np.asarray(global_mean.get(
            form, (0.0,) * V3.FORM_DIMS[form]), dtype=np.float64)
        g = np.asarray(global_spread.get(
            form, (1.0,) * V3.FORM_DIMS[form]), dtype=np.float64)
        elig = [blocks[i] for i in idx]
        elig_ident = [bool(ident[i]) if ident else True for i in idx]
        Z = _zmatrix(elig, mu, g)
        rng = np.random.default_rng(int(seed) + 1009 * form_index[form])
        if len(elig) > int(subsample_cap):
            samp = np.sort(rng.choice(len(elig), size=int(subsample_cap),
                                      replace=False))
        else:
            samp = np.arange(len(elig))
        Zs = Z[samp]
        centroid = Zs.mean(axis=0)
        seed_idx = int(np.argmin(np.sum((Zs - centroid[None, :]) ** 2,
                                        axis=1)))
        coarse_seeds = _farthest_point(Zs, int(n_coarse), seed_idx)
        coarse_centers_z = Zs[coarse_seeds]
        d2 = np.sum((Z[:, None, :] - coarse_centers_z[None, :, :]) ** 2,
                    axis=2) if len(elig) * len(coarse_seeds) <= 4_000_000 \
            else None
        if d2 is None:  # chunked fallback for very large eligible sets
            assign_c = np.empty(len(elig), dtype=int)
            for s in range(0, len(elig), 4096):
                Dc = np.sum((Z[s:s + 4096, None, :]
                             - coarse_centers_z[None, :, :]) ** 2, axis=2)
                assign_c[s:s + 4096] = np.argmin(Dc, axis=1)
        else:
            assign_c = np.argmin(d2, axis=1)
        # fine seeds per coarse cluster (sampled space)
        fine_parent: List[int] = []
        fine_seeds_samp: List[int] = []
        samp_pos = {int(s): t for t, s in enumerate(samp)}
        for ci in range(len(coarse_seeds)):
            members_s = [samp_pos[int(s)] for s in samp
                         if int(assign_c[int(s)]) == ci]
            if not members_s:
                continue
            sub = Zs[members_s]
            cen = sub.mean(axis=0)
            s0 = int(np.argmin(np.sum((sub - cen[None, :]) ** 2, axis=1)))
            picks = _farthest_point(sub, int(fine_per_coarse), s0)
            for p in picks:
                fine_parent.append(ci)
                fine_seeds_samp.append(members_s[int(p)])
        # assign every eligible block to nearest fine (z-space)
        fine_centers_z = Zs[fine_seeds_samp]
        if len(elig) * len(fine_centers_z) <= 4_000_000:
            Df = np.sum((Z[:, None, :] - fine_centers_z[None, :, :]) ** 2,
                        axis=2)
            assign_f = np.argmin(Df, axis=1)
        else:
            assign_f = np.empty(len(elig), dtype=int)
            for s in range(0, len(elig), 4096):
                Df = np.sum((Z[s:s + 4096, None, :]
                             - fine_centers_z[None, :, :]) ** 2, axis=2)
                assign_f[s:s + 4096] = np.argmin(Df, axis=1)
        global_rate = (float(np.mean(elig_ident)) if elig_ident else 0.0)
        atoms: List[Atom] = []

        def _weights(member_idx: Sequence[int]) -> float:
            lab = [elig_ident[i] for i in member_idx]
            n_lab = sum(1 for v in lab if v)
            if n_lab == 0 or global_rate <= 0.0:
                return 0.0
            rate = n_lab / max(1, len(member_idx))
            w_raw = min(max(rate / global_rate, 0.0), IDENTITY_WEIGHT_MAX)
            shrink = n_lab / (n_lab + SHRINKAGE_N0)
            return 1.0 + (w_raw - 1.0) * shrink

        # coarse atoms first (ids 0..C-1), then fine (own id space)
        coarse_w_raw: List[float] = []
        coarse_stats = []
        for ci in range(len(coarse_seeds)):
            mem = [i for i in range(len(elig)) if int(assign_c[i]) == ci]
            coarse_stats.append(mem)
            coarse_w_raw.append(_weights(mem))
        fine_w_raw: List[float] = []
        fine_stats = []
        for fi in range(len(fine_parent)):
            mem = [i for i in range(len(elig)) if int(assign_f[i]) == fi]
            fine_stats.append(mem)
            fine_w_raw.append(_weights(mem))

        def _finalize(raws: List[float], supports_id: List[int]) -> List[float]:
            sup = [i for i, n in enumerate(supports_id) if n > 0]
            if not sup:
                return [0.0] * len(raws)
            mean_w = float(np.mean([raws[i] for i in sup]))
            out = []
            for i, w in enumerate(raws):
                if supports_id[i] == 0:
                    out.append(0.0)
                elif mean_w > 0.0:
                    out.append(min(max(w / mean_w, 0.0),
                                   IDENTITY_WEIGHT_MAX))
                else:
                    out.append(1.0)
            return out

        coarse_id_sup = [sum(1 for i in mem if elig_ident[i])
                         for mem in coarse_stats]
        fine_id_sup = [sum(1 for i in mem if elig_ident[i])
                       for mem in fine_stats]
        coarse_w = _finalize(coarse_w_raw, coarse_id_sup)
        fine_w = _finalize(fine_w_raw, fine_id_sup)
        for ci, mem in enumerate(coarse_stats):
            center, memb, view = _atom_stats([elig[i] for i in mem], mu, g)
            atoms.append(Atom(
                atom_id=ci, form=form, level=LEVEL_COARSE, parent_id=ci,
                center=tuple(float(v) for v in center),
                member_spread=tuple(float(v) for v in memb),
                view_spread=tuple(float(v) for v in view),
                self_disc=0.0, identity_weight=float(coarse_w[ci]),
                bg_share=0.0, n_support=len(mem)))
        for fi, mem in enumerate(fine_stats):
            center, memb, view = _atom_stats([elig[i] for i in mem], mu, g)
            atoms.append(Atom(
                atom_id=fi, form=form, level=LEVEL_FINE,
                parent_id=int(fine_parent[fi]),
                center=tuple(float(v) for v in center),
                member_spread=tuple(float(v) for v in memb),
                view_spread=tuple(float(v) for v in view),
                self_disc=0.0, identity_weight=float(fine_w[fi]),
                bg_share=0.0, n_support=len(mem)))
        atoms_by_form[form] = tuple(atoms)
    vocab = HierarchicalVocab(
        basis_version=V3.BASIS_VERSION,
        global_spread={f: tuple(float(v) for v in global_spread.get(
            f, (1.0,) * V3.FORM_DIMS[f])) for f in V3.FORM_DIMS},
        atoms_by_form=atoms_by_form)
    # soft bg_share (ranking-only): mean assignment over sampled
    # eligible blocks per level; renormalised per (form, level).
    bg_updates: Dict[Tuple[str, str, int], float] = {}
    for form in sorted(V3.FORM_DIMS):
        blocks = list(blocks_by_form.get(form, ()))
        carr = list((carried_by_form or {}).get(form, ()))
        idx = [i for i, b in enumerate(blocks)
               if _eligible(b, form) and not (carr and carr[i])]
        if len(idx) > int(subsample_cap):
            rng = np.random.default_rng(int(seed) + 77)
            idx = [idx[int(i)] for i in np.sort(
                rng.choice(len(idx), size=int(subsample_cap),
                           replace=False))]
        for level in LEVELS:
            acc: Dict[int, float] = {}
            tot = 0.0
            for i in idx:
                a = vocab.assign(blocks[i], form, level)
                for aid, w in a.u:
                    acc[aid] = acc.get(aid, 0.0) + w
                    tot += w
            if tot > 0.0:
                for aid, w in acc.items():
                    bg_updates[(form, level, aid)] = float(w / tot)
    if bg_updates:
        rebuilt: Dict[str, Tuple[Atom, ...]] = {}
        for form, atoms in vocab.atoms_by_form.items():
            rebuilt[form] = tuple(
                replace(a, bg_share=float(bg_updates.get(
                    (form, a.level, a.atom_id), 0.0))) for a in atoms)
        vocab = HierarchicalVocab(basis_version=vocab.basis_version,
                                  global_spread=dict(vocab.global_spread),
                                  atoms_by_form=rebuilt)
    return vocab


#: Alias matching the Part 3 entry-point name.
fit_vocab = fit_hierarchical_vocab

```

### `channels_placemap/placemap_v2_precompute.py:207-207` — const `V2_SHADOW_CONF`

```python
V2_SHADOW_CONF = 0.01          # SNR confidence half-saturation luminance
```

### `channels_placemap/placemap_v2_precompute.py:208-208` — const `V2_SNR_ABSTAIN`

```python
V2_SNR_ABSTAIN = 0.20          # confidence below this abstains chroma
```

### `channels_placemap/placemap_v2_precompute.py:209-209` — const `V2_VALID_FRAC_MIN`

```python
V2_VALID_FRAC_MIN = 0.50       # usable-pixel fraction below this abstains
```

### `channels_placemap/placemap_v2_precompute.py:438-591` — def `_view_precompute`

```python
def _view_precompute(grey, rgb, support_r: float) -> Dict[str, Any]:
    """[Build F3 / #8 PERF_TRAP] Per-view masked maps, computed ONCE.

    [Part 3] formerly the v2 descriptor's per-view precompute
    (``_readouts_v2_for`` consumed these slices); the v2 readout is
    deleted, but the atoms v3 basis + fit scripts consume this helper
    directly, so its bit-identity contract is pinned by the golden
    precompute test.  Computes, once on the full frame: masked
    (normalized-convolution over ``valid``) ``log_lum_s`` at sigma,
    sigma*2 and sigma*4; log-opponent planes smoothed over
    ``valid_col``; their gradients; the Di Zenzo tensor components
    with ``mag`` and the dominant gradient angle ``ang0``; and the
    raw-gradient pair.

    Masking: dark (log ~ -9.21) pixels are excluded by normalized
    convolution instead of bleeding across sigma into valid disks.
    ``valid_col`` (per-channel clip, strict) gates only the chromatic
    gradients.  [Build Z8a L3] LUMINANCE validity waives the upper
    clip UNCONDITIONALLY (``g > V2_SHADOW_MIN & g <= 1.0``): clipped
    highlights are blind for COLOUR but keep their silhouette in
    BOUNDARY/SURFACE/STRUCTURE -- the 1-px erosion of ``valid_grad``
    must not erase a clipped-white object against mid-grey clutter.
    [S2.2-4] ``valid_col`` intersects the SNR mask with the
    luminance range UNCONDITIONALLY (clipped/shadow chroma is not
    evidence); the former ``bright_uniform_border`` waiver is
    removed -- it was never passed True by any caller, and the
    Z9.5 F22 retention rationale does not survive a clipped-pixel
    poisoning audit.
    """
    from scipy.ndimage import gaussian_filter as _gf
    from scipy.ndimage import binary_erosion as _erode
    g = np.nan_to_num(np.asarray(grey, dtype=np.float64),
                      nan=0.0, posinf=0.0, neginf=0.0)
    sigma = max(0.5, float(support_r) * SMOOTH_SIGMA_FRAC)
    rgb_arr = None
    if rgb is not None:
        arr = np.asarray(rgb)
        if arr.ndim == 3 and arr.shape[:2] == g.shape[:2]:
            rgb_arr = arr
    valid_col, lin = _snr_valid_mask(g, rgb_arr)
    # [Build Z8a L3] decouple luminance validity from colour
    # validity UNCONDITIONALLY: clipped highlights (g at/above
    # V2_CLIP_MAX) are blind for COLOUR (valid_col stays strict:
    # chroma of a clipped channel is meaningless) but NOT for
    # luminance -- BOUNDARY/SURFACE/STRUCTURE keep the silhouette
    # of a clipped-white object (e.g. the white cat) against
    # mid-grey clutter.  Previously the upper clip gated `valid`
    # too unless the whole frame had a bright uniform border, so
    # clipped objects vanished from every luminance channel.
    valid = (g > V2_SHADOW_MIN) & (g <= 1.0)
    valid_col = valid_col & (g > V2_SHADOW_MIN) & (g < V2_CLIP_MAX)
    valid_grad = (_erode(valid, iterations=1, border_value=1)
                  if valid.size else valid)
    valid_col_grad = (_erode(valid_col, iterations=1, border_value=1)
                      if valid_col.size else valid_col)

    def _masked_smooth(vals, mask, sig, fallback):
        den = _gf(mask.astype(np.float64), sigma=sig)
        safe = den > 1e-8
        num = _gf(np.where(mask, vals, 0.0), sigma=sig)
        return np.where(safe, num / np.maximum(den, 1e-8), fallback)

    log_raw = np.log(np.maximum(g, 0.0) + V2_LOG_EPS)
    log_lum_s = _masked_smooth(log_raw, valid, sigma, log_raw)
    m2 = _masked_smooth(log_raw, valid, 2.0 * sigma, log_lum_s)
    m3 = _masked_smooth(log_raw, valid, 4.0 * sigma, log_lum_s)
    surface_maps = (np.abs(np.where(valid, log_raw, log_lum_s) - log_lum_s),
                    np.abs(log_lum_s - m2),
                    np.abs(m2 - m3))
    # [Build Z8b L5a] frozen-contract alignment guard: the 3-band
    # DoG spectrum consumer (figure.py) relies on exactly three
    # (H, W)-aligned band maps; assert here at the source.
    assert len(surface_maps) == 3 and all(
        m.shape == log_raw.shape for m in surface_maps), \
        "surface_maps contract: 3-band (H, W) alignment"
    gy_lg, gx_lg = _grad2_full(log_lum_s)
    gx_lg = np.where(valid_grad, gx_lg, 0.0)
    gy_lg = np.where(valid_grad, gy_lg, 0.0)
    eps = V2_LOG_EPS
    r_ch, g_ch, b_ch = lin[..., 0], lin[..., 1], lin[..., 2]
    o1 = (np.log(np.maximum(r_ch, 0.0) + eps)
          - np.log(np.maximum(g_ch, 0.0) + eps))
    o2 = (np.log(np.maximum(0.5 * (r_ch + g_ch), 0.0) + eps)
          - np.log(np.maximum(b_ch, 0.0) + eps))
    o1_s = _masked_smooth(o1, valid_col, sigma, 0.0)
    o2_s = _masked_smooth(o2, valid_col, sigma, 0.0)
    #: [Atoms 2.5a-audit] smoothed CIELAB planes, exposed for the v3
    #: COLOUR form (luminance-normalized Lab opponents).  Purely
    #: additive: no v2 consumer reads these keys (golden-pinned).
    #: When no usable rgb was supplied the planes are zeros (the v3
    #: COLOUR block then abstains via its SNR/validity gates downstream
    #: only if masks say so; values are simply uninformative).
    if rgb_arr is not None:
        #: [S2.2-4/-15] frame-level colour constancy UNIFIED with the
        #: m70 colour_fields rule over the lin already computed
        #: above (no second _rgb_to_lab pass): shared uniform-border
        #: gate over valid_col border pixels only (clipped/shadow
        #: border pixels cannot poison the estimate), then the
        #: shared multiplicative linear-light gains.  valid_col
        #: carries the same _illuminant_valid_mask definition
        #: (_snr_valid_mask core, ANDed with the grey SNR terms).
        #: (The former subtractive smoothed-Lab median rule gated
        #: on mask-filled planes ignoring valid_col and diverged
        #: from m70 on the same frame.)
        _L_lab, _A_lab, _B_lab = _lab_from_linear(lin)
        _uniform, _mL, _mA, _mB = _uniform_border_stats(
            _L_lab, _A_lab, _B_lab, valid=valid_col)
        if _uniform:
            _L_lab, _A_lab, _B_lab = _lab_from_linear(
                lin * _border_illuminant_gains(lin, valid=valid_col))
        l_s = _masked_smooth(_L_lab, valid_col, sigma, 0.0)
        a_s = _masked_smooth(_A_lab, valid_col, sigma, 0.0)
        b_s = _masked_smooth(_B_lab, valid_col, sigma, 0.0)
        a_raw = np.where(valid_col, _A_lab, 0.0)
        b_raw = np.where(valid_col, _B_lab, 0.0)
    else:
        l_s = np.zeros_like(log_raw)
        a_s = np.zeros_like(log_raw)
        b_s = np.zeros_like(log_raw)
        a_raw = np.zeros_like(log_raw)
        b_raw = np.zeros_like(log_raw)
    gy_o1, gx_o1 = _grad2_full(o1_s)
    gy_o2, gx_o2 = _grad2_full(o2_s)
    gx_o1 = np.where(valid_col_grad, gx_o1, 0.0)
    gy_o1 = np.where(valid_col_grad, gy_o1, 0.0)
    gx_o2 = np.where(valid_col_grad, gx_o2, 0.0)
    gy_o2 = np.where(valid_col_grad, gy_o2, 0.0)
    jxx = gx_lg * gx_lg + gx_o1 * gx_o1 + gx_o2 * gx_o2
    jyy = gy_lg * gy_lg + gy_o1 * gy_o1 + gy_o2 * gy_o2
    jxy = gx_lg * gy_lg + gx_o1 * gy_o1 + gx_o2 * gy_o2
    #: [Commit G2/F33] shared Di Zenzo tail (elementwise identical)
    _tr_t, disc, _coh_t, ang0 = structure_tensor_stats(jxx, jyy, jxy)
    lam_max = 0.5 * (jxx + jyy + disc)
    mag = np.sqrt(np.maximum(lam_max, 0.0))
    log_struct = np.where(valid, log_raw, log_lum_s)
    gy_raw, gx_raw = _grad2_full(log_struct)
    gx_raw = np.where(valid_grad, gx_raw, 0.0)
    gy_raw = np.where(valid_grad, gy_raw, 0.0)
    return {
        "valid": valid, "valid_col": valid_col,
        "valid_grad": valid_grad, "valid_col_grad": valid_col_grad,
        "log_raw": log_raw, "log_lum_s": log_lum_s,
        "gx_lg": gx_lg, "gy_lg": gy_lg,
        "gx_o1": gx_o1, "gy_o1": gy_o1, "gx_o2": gx_o2, "gy_o2": gy_o2,
        #: [Atoms Part 1] smoothed log-opponent planes, exposed for
        #: the v3 basis (matching/atoms).  Purely additive: no v2
        #: consumer reads these keys (golden-pinned).
        "o1_s": o1_s, "o2_s": o2_s,
        "l_s": l_s, "a_s": a_s, "b_s": b_s,
        "a_raw": a_raw, "b_raw": b_raw,
        "mag": mag, "ang0": ang0,
        "gx_raw": gx_raw, "gy_raw": gy_raw,
        "surface_maps": surface_maps, "sigma": sigma,
    }
```

### `similarity_scoring/calibration.py:119-244` — class `LLRCurve`

```python
class LLRCurve:
    """A calibrated LLR curve for one (channel, relation)
    (exported as ``Evidence`` for backward compatibility -- distinct from
    contracts.Evidence, the per-pair record).

    ``llr[i]`` is the PAVA-monotone, shrinkage-attenuated log p(stat in
    quantile bin i | same) / p(stat in bin i | cross) computed for EVERY
    bin (pure tails included); ``support[i]`` = min(distinct same-label,
    distinct cross-label objects) behind bin i and ``n_same``/``n_cross``
    the pair counts -- AUDIT ONLY, score() never floors on them.
    ``chance`` is frozen at 0.0 (zero-signal contract).
    """
    channel: str
    relation: str
    edges: Tuple[float, ...]
    llr: Tuple[float, ...]
    support: Tuple[int, ...]
    chance: float
    n_same: Tuple[int, ...] = ()
    n_cross: Tuple[int, ...] = ()
    provenance: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.chance != 0.0:
            raise ValueError(
                "LLRCurve.chance must be frozen at exactly 0.0 "
                "(zero-signal contract), got %r" % (self.chance,))
        k = len(self.edges) - 1
        if k < 1 or len(self.edges) < 2:
            raise ValueError("LLRCurve needs >= 2 edges, got %r"
                             % (self.edges,))
        if len(self.llr) != k or len(self.support) != k:
            raise ValueError(
                "LLRCurve llr/support must have len(edges)-1 = %d bins" % k)
        if any(s < 0 for s in self.support):
            raise ValueError("support must be non-negative")
        if not all(math.isfinite(float(x)) for x in self.llr):
            raise ValueError("llr must be finite")
        #: [P0-2] the calibrator output is non-decreasing (isotonic)
        for a, b in zip(self.llr, self.llr[1:]):
            if b < a - 1e-9:
                raise ValueError(
                    "LLRCurve llr must be non-decreasing (PAVA), "
                    "got %r then %r" % (a, b))
        ns = tuple(int(x) for x in self.n_same) or (0,) * k
        nc = tuple(int(x) for x in self.n_cross) or (0,) * k
        if len(ns) != k or len(nc) != k:
            raise ValueError("n_same/n_cross must have %d bins" % k)
        object.__setattr__(self, "n_same", ns)
        object.__setattr__(self, "n_cross", nc)
        #: knot midpoints for continuous interpolation at score time
        mids = tuple(0.5 * (a + b)
                     for a, b in zip(self.edges, self.edges[1:]))
        object.__setattr__(self, "_mids", mids)

    def score(self, value: float) -> float:
        """Calibrated LLR for a raw agreement in [0, 1].

        Continuous midpoint interpolation of the knots -- NO per-bin floor
        (a hard ``support < MIN_SUPPORT -> 0`` check zeroed 54% of knots,
        broke monotonicity at score time, and wiped the discriminative
        pure tails; the zero-signal guarantee is the CURVE-LEVEL guard in
        ``fit_evidence`` instead).  Non-decreasing because the knots are.
        """
        v = float(value)
        if not math.isfinite(v):
            return 0.0
        v = min(1.0, max(0.0, v))
        k = len(self.llr)
        mids = self._mids                                  # type: ignore[attr-defined]
        if k == 1 or v <= mids[0]:
            return float(self.llr[0])
        if v >= mids[-1]:
            return float(self.llr[-1])
        j = int(np.searchsorted(mids, v, side="right")) - 1
        j = min(k - 2, max(0, j))
        lo, hi = mids[j], mids[j + 1]
        t = (v - lo) / (hi - lo) if hi > lo else 0.0
        return float(self.llr[j] + t * (self.llr[j + 1] - self.llr[j]))

    def score2(self, value: float) -> Tuple[float, float]:
        """(llr, clamped raw value) for tie-break-aware ranking.

        [1C.1] ``score`` flat-clamps beyond the end knots, so every
        raw value in the top region ties at the same LLR.  Ranking
        consumers (``fit_artifacts.tpr_at_fpr``) break those ties
        lexicographically on the returned raw value -- exact, with
        no epsilon perturbation of the calibrated LLR itself (the
        zero-signal ``channel_llr == 0.0`` contract is preserved)."""
        v = float(value)
        cv = min(1.0, max(0.0, v)) if math.isfinite(v) else 0.0
        return self.score(value), cv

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
        #: [M15] round float-noise out of the serialized knots/edges
        return {"channel": self.channel, "relation": self.relation,
                "edges": [round(float(x), 10) for x in self.edges],
                "llr": [round(float(x), 6) for x in self.llr],
                "support": [int(x) for x in self.support],
                "n_same": [int(x) for x in self.n_same],
                "n_cross": [int(x) for x in self.n_cross],
                "chance": float(self.chance),
                "provenance": dict(self.provenance)}

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> "LLRCurve":
        return cls(channel=str(d["channel"]), relation=str(d["relation"]),
                   edges=tuple(float(x) for x in d["edges"]),  # type: ignore
                   llr=tuple(float(x) for x in d["llr"]),      # type: ignore
                   support=tuple(int(x) for x in d["support"]),  # type: ignore
                   n_same=tuple(int(x) for x in d.get("n_same") or ()),
                   n_cross=tuple(int(x) for x in d.get("n_cross") or ()),
                   chance=float(d["chance"]),                  # type: ignore
                   provenance=dict(d.get("provenance") or {}))  # type: ignore
```

### `similarity_scoring/calibration.py:543-611` — def `fit_combo_weights`

```python
def fit_combo_weights(llr_matrix: Sequence[Sequence[float]],
                      labels: Sequence[bool], *,
                      channels: Sequence[str] = CHANNELS,
                      ridge: float = 1.0, shrink_k: float = 8.0,
                      max_iter: int = 100) -> Dict[str, float]:
    """[Build J / L2] Non-negative combo weights for channel LLRs.

    Ridge-regularized logistic regression ([Build L] bounded L-BFGS-B
    on the summed NLL, intercept unpenalized) of same-instance on the
    per-channel LLRs, fitted on
    FIT pairs only; weights are clipped to [0, COMBO_WEIGHT_MAX] and
    shrunk toward their own mean (uniform) by ``s = shrink_k /
    (min(n_same, n_cross) + shrink_k)`` so low-support fits stay near
    equal weighting.  The ridge is what stops two correlated channels
    (e.g. BOUNDARY/SURFACE, corr ~0.7 on same-category lookalikes)
    from double-counting: the penalty prefers splitting one unit of
    evidence across duplicates over stacking two units.  Zero-signal
    input (single class, empty, or all-nonpositive fit) returns the
    uniform model {ch: 1.0}.
    """
    chs = tuple(str(c) for c in channels)
    uniform = {ch: 1.0 for ch in chs}
    X = np.atleast_2d(np.asarray(llr_matrix, dtype=np.float64))
    y = np.asarray(labels, dtype=bool)
    if y.size == 0 or X.ndim != 2 or X.shape[0] != y.size \
            or X.shape[1] != len(chs) or not np.isfinite(X).all():
        raise ValueError("llr_matrix shape %r incompatible with %d labels / "
                         "%d channels" % (X.shape, y.size, len(chs)))
    n_same = int(y.sum())
    n_cross = int((~y).sum())
    if n_same == 0 or n_cross == 0:
        return dict(uniform)
    k = len(chs)
    Xa = np.hstack([X, np.ones((X.shape[0], 1))])
    yf = y.astype(np.float64)
    #: [Build L / #4] bounded L-BFGS-B on the SUMMED (not mean) NLL +
    #: ridge — the same gradient scaling the undamped Newton loop had
    #: (Xa.T @ (p - y) + ridge*beta), but with box bounds [0, MAX] on
    #: the channel weights enforced DURING the fit instead of a
    #: post-fit np.clip that inflated post-clip logits.  The intercept
    #: stays free.  ``max_iter`` caps the L-BFGS-B iterations.
    from scipy.optimize import minimize

    def _nll(beta):
        z = Xa @ beta
        return float(np.sum(np.logaddexp(0.0, z) - yf * z)
                     + 0.5 * float(ridge) * np.sum(beta[:k] ** 2))

    def _grad(beta):
        z = Xa @ beta
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
        g = Xa.T @ (p - yf)
        g[:k] += float(ridge) * beta[:k]
        return g

    res = minimize(_nll, np.zeros(k + 1, dtype=np.float64), jac=_grad,
                   method="L-BFGS-B",
                   bounds=[(0.0, COMBO_WEIGHT_MAX)] * k + [(None, None)],
                   options={"ftol": 1e-12, "gtol": 1e-10,
                            "maxiter": int(max_iter)})
    beta = np.asarray(res.x, dtype=np.float64)
    w = np.clip(beta[:k], 0.0, COMBO_WEIGHT_MAX)
    if float(w.max()) <= 0.0:
        return dict(uniform)
    n_eff = float(min(n_same, n_cross))
    s = float(shrink_k) / (n_eff + float(shrink_k))
    w = (1.0 - s) * w + s * float(w.mean())
    w = np.clip(w, 0.0, COMBO_WEIGHT_MAX)
    return {ch: float(w[i]) for i, ch in enumerate(chs)}
```

### `similarity_scoring/calibration.py:251-382` — def `fit_evidence`

```python
def fit_evidence(values: Sequence[float], labels: Sequence[bool],
                 objs_a: Sequence[str], objs_b: Sequence[str],
                 channel: str, relation: str, *,
                 alpha: Optional[float] = None,
                 shrink: Optional[float] = None,
                 max_abs_llr: Optional[float] = None,
                 root: Optional[Path] = None) -> LLRCurve:
    """Fit one monotone LLR curve on fit32 values (P0-1 + P0-2).

    CURVE-LEVEL zero-signal guard: no positive pairs, no negative pairs,
    or < MIN_SUPPORT distinct objects overall -> exact neutral curve.
    Otherwise quantile bins; EVERY bin (including pure tails) gets a
    Jeffreys-smoothed log-odds; knots shrink by the bin's total distinct
    objects and PAVA is weighted by pair counts (n_same + n_cross).
    ``support`` = min(per-class distinct objects), audit-only.

    [Build K / L2-fix; Part 4] smoothing is the SOLE path: ``alpha``
    pseudo-count replacing ALPHA, ``shrink`` replacing SHRINK,
    ``max_abs_llr`` hard bound on |LLR| (applied after PAVA; clipping
    preserves monotonicity), and one monotone-preserving 3-tap
    ([0.25, 0.5, 0.25]) smoothing pass over the PAVA knots so a
    pure-tail jump ramps over neighbouring bins instead of stepping
    at a single knot.  (The ``smooth_knots`` opt-in is deleted.)
    """
    vals = np.asarray(values, dtype=np.float64)
    labs = np.asarray(labels, dtype=bool)
    #: [Audit] drop non-finite evidence rows (aligned across vals /
    #: labs / objs_a / objs_b) BEFORE the empty/single-class guard and
    #: the length assert, so a NaN/inf pair can neither poison the
    #: quantile bins nor masquerade as a class by itself.
    _keep = np.isfinite(vals)
    if not _keep.all():
        vals = vals[_keep]
        labs = labs[_keep]
        objs_a = [o for o, _k in zip(objs_a, _keep) if _k]
        objs_b = [o for o, _k in zip(objs_b, _keep) if _k]
    if vals.size == 0 or not np.any(labs) or not np.any(~labs):
        return LLRCurve.neutral(channel, relation)
    assert len(objs_a) == len(objs_b) == vals.size
    #: [P0-1 curve-level] too few distinct objects overall -> no evidence
    if len(set(objs_a) | set(objs_b)) < MIN_SUPPORT:
        return LLRCurve.neutral(channel, relation)

    #: quantile edges on the pooled fit values (deduped, rounded -- M15);
    #: [Part 2A1] FIT_NBINS levels warped toward 1 for tail resolution
    _u = np.linspace(0.0, 1.0, FIT_NBINS + 1)
    _levels = 1.0 - (1.0 - _u) ** 1.5
    q = np.quantile(vals, _levels)
    edges = np.unique(np.round(q, 10))
    if edges.size < 3:
        return LLRCurve.neutral(channel, relation)
    k = edges.size - 1

    n_same = np.zeros(k, dtype=np.int64)
    n_cross = np.zeros(k, dtype=np.int64)
    sup = np.zeros(k, dtype=np.int64)
    tot = np.zeros(k, dtype=np.int64)
    for b in range(k):
        lo, hi = float(edges[b]), float(edges[b + 1])
        #: outer bins are open-ended so M15's edge rounding can never drop
        #: the min/max value out of every bin (counts must sum to n)
        if k == 1:
            mask = np.ones(vals.size, dtype=bool)
        elif b == 0:
            mask = vals < hi
        elif b == k - 1:
            mask = vals >= lo
        else:
            mask = (vals >= lo) & (vals < hi)
        s_idx = np.flatnonzero(mask & labs)
        c_idx = np.flatnonzero(mask & ~labs)
        n_same[b] = s_idx.size
        n_cross[b] = c_idx.size
        #: [P0-1 audit] distinct objects per class (both endpoints count)
        s_objs = {objs_a[i] for i in s_idx} | {objs_b[i] for i in s_idx}
        c_objs = {objs_a[i] for i in c_idx} | {objs_b[i] for i in c_idx}
        sup[b] = min(len(s_objs), len(c_objs))
        #: [P0-2] TOTAL distinct objects in the bin -- the shrink weight
        tot[b] = len(s_objs | c_objs)

    a_s = ALPHA if alpha is None else float(alpha)
    s_k = SHRINK if shrink is None else float(shrink)
    if not (math.isfinite(a_s) and a_s > 0.0):
        raise ValueError("alpha must be finite > 0, got %r" % (alpha,))
    if not (math.isfinite(s_k) and s_k >= 0.0):
        raise ValueError("shrink must be finite >= 0, got %r" % (shrink,))
    cap = None
    if max_abs_llr is not None:
        cap = float(max_abs_llr)
        if not (math.isfinite(cap) and cap >= 0.0):
            raise ValueError("max_abs_llr must be finite >= 0, got %r"
                             % (max_abs_llr,))
    n_s = int(n_same.sum())
    n_c = int(n_cross.sum())
    raw = np.zeros(k, dtype=np.float64)
    w = np.zeros(k, dtype=np.float64)
    for b in range(k):
        #: [bugfix] Jeffreys-smoothed log-odds for EVERY bin, pure tails
        #: included (the old `continue` wiped exactly the most
        #: discriminative bins and their evidence)
        raw[b] = (math.log((n_same[b] + a_s) / (n_s + a_s * k))
                  - math.log((n_cross[b] + a_s) / (n_c + a_s * k)))
        #: PAVA weight = pair counts: empty/sparse knots never distort
        #: well-supported neighbours
        w[b] = float(n_same[b] + n_cross[b])
    #: [P0-2] shrink by TOTAL bin distinct objects BEFORE the isotonic fit
    #: (so PAVA's output stays non-decreasing; min(same,cross) here would
    #: zero every pure-tail bin -- the Phase-B floor bug)
    shrunk = [raw[b] * (tot[b] / (tot[b] + s_k)) for b in range(k)]
    llr_list = _pava_non_decreasing(shrunk, w)
    if len(llr_list) >= 3:  # [Part 4] knot smoothing sole path
        #: [Build K] 3-tap smoothing of a non-decreasing sequence stays
        #: non-decreasing (each output difference is a non-negative
        #: combination of input differences) while spreading a tail
        #: jump over the neighbouring knots.
        sm = list(llr_list)
        sm[0] = 0.75 * llr_list[0] + 0.25 * llr_list[1]
        sm[-1] = 0.25 * llr_list[-2] + 0.75 * llr_list[-1]
        for i in range(1, len(llr_list) - 1):
            sm[i] = (0.25 * llr_list[i - 1] + 0.5 * llr_list[i]
                     + 0.25 * llr_list[i + 1])
        llr_list = sm
    if cap is not None:
        llr_list = [min(cap, max(-cap, float(x))) for x in llr_list]
    llr = tuple(float(x) for x in llr_list)
    return LLRCurve(channel=channel, relation=relation,
                    edges=tuple(float(x) for x in edges),
                    llr=llr,
                    support=tuple(int(x) for x in sup),
                    n_same=tuple(int(x) for x in n_same),
                    n_cross=tuple(int(x) for x in n_cross),
                    chance=0.0)
```

### `similarity_scoring/retrieval.py:215-247` — def `pre_gate`

```python
def pre_gate(query_summary: np.ndarray, cand_summaries: np.ndarray,
             top_m: int = PRE_GATE_TOP_M) -> Tuple[np.ndarray, np.ndarray]:
    """Rank stored candidates for a query; return (top indices, cohort-
    normalized scores for ALL candidates).

    Similarity is a COHORT z-scored cosine: per-dim mean/std over the
    candidate set (the query transforms with the same stats -- no per-view
    centering of readouts, this is only the retrieval ranking space), then
    divisively normalized across the cohort.  The z-scoring validated at
    20+/32 top-3 vs 13/32 raw cosine by suppressing cohort "hubs" (objects
    whose summaries sit near the global centre).  `top indices` are the
    survivors (best first, <= top_m); callers must rank gated-out
    candidates below every survivor.
    """
    q = np.asarray(query_summary, dtype=np.float64)
    C = np.atleast_2d(np.asarray(cand_summaries, dtype=np.float64))
    if not len(C):
        return np.zeros(0, dtype=int), np.zeros(0, dtype=np.float64)
    mu = C.mean(axis=0)
    sd = C.std(axis=0) + 1e-9
    #: clip the robust z so near-constant dims (sd ~ 0 across the cohort)
    #: cannot blow a hairline query deviation into a dominant term
    Cz = np.clip((C - mu) / sd, -4.0, 4.0)
    qz = np.clip((q - mu) / sd, -4.0, 4.0)
    cn = np.linalg.norm(Cz, axis=1) + 1e-12
    qn = float(np.linalg.norm(qz)) + 1e-12
    sims = (Cz @ qz) / (cn * qn)
    normed = divisive_normalize(sims)
    #: [v2 determinism] quantize the ULP-noise scale and use the candidate
    #: index as explicit tie-break: identical content gives identical order.
    order = np.lexsort((np.arange(sims.size), -np.round(sims, 12)))
    top = np.asarray(order[:max(int(top_m), 0)], dtype=int)
    return top, normed
```

### caller `scripts/analyze_2_5b_phaseE.py:1-25` (references `dz2_vector`)

```python
#!/usr/bin/env python3
"""[Phase E] 2.5b hardening analysis on the --full artifact:

  * Wilson 95% CIs for TPR@1%FPR (raw distances, production-gated
    lists) per form x split, plus rec-cluster bootstrap CIs
    (pairs sharing a positive/negative record are not independent;
    Wilson alone is anti-conservative -- both reported, bootstrap
    is the headline).
  * Abstention breakdown by cause per form x split:
    block_invalid / achromatic_pair / mask_overlap_lt_min_dims /
    scored (replicating dz2_vector's gates on the selected form).
  * BOUNDARY-collapsed d~0 diagnosis: negative/positive distance
    mass at exactly 0 / <1e-6 / <1e-3, quantiles, and the raw
    (mean_mag_inner, mean_mag_outer) vectors of near-zero pairs.
  * sim_cal vs sim_inv parity + dspace behaviour read from the
    --full report variants (verification, no recomputation).

Reads atoms_mining/atoms_fit_full.{json,report.json} (build via
build_atoms_fit.py --full after mine_atom_tracks.py).  Writes
docs/verification/xray_2_5b/phaseE_analysis.json and prints tables.
tier_agreement is NOT wired (report-only, unchanged).

[Phase 3.3] bootstrap honesty fix.  The legacy "cluster" bootstrap
resampled POSITIVE recs only, with the 1%-quantile threshold fixed
at its full-sample value, and rec ids were bare per-stem indices
```

### caller `scripts/analyze_2_5b_phaseE.py:80-108` (references `dz2_vector`)

```python
SEED = 20261223


def wilson(k, n, z=1.959964):
    if n == 0:
        return (None, None)
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(max(0.0, cen - half)), float(min(1.0, cen + half)))


def classify_abstain(artifact, form, fa, fb):
    """Replicate dz2_vector gates for the selected form's blocks."""
    blk_a = fa.get(form) if hasattr(fa, "get") else None
    blk_b = fb.get(form) if hasattr(fb, "get") else None
    if blk_a is None or blk_b is None:
        return "block_missing"
    if not (blk_a.valid and blk_b.valid):
        return "block_invalid"
    if (blk_a.chroma_mean < V3.COLOUR_CHROMA_FLOOR
            and blk_b.chroma_mean < V3.COLOUR_CHROMA_FLOOR):
        return "achromatic_pair"
    both = sum(1 for x, y in zip(blk_a.valid_mask, blk_b.valid_mask)
               if x and y)
    if both < int(V3.MIN_DIMS[form]):
        return "mask_overlap_lt_min_dims"
    return "scored"
```

### caller `scripts/analyze_2_5b_phaseE.py:118-146` (references `tpr_at_fpr`)

```python


def _boot_ci(boots):
    if not boots:
        return None
    return [float(np.quantile(boots, 0.025)),
            float(np.quantile(boots, 0.975))]


def _draw_counts(rng, n):
    return np.bincount(rng.integers(0, n, size=n), minlength=n)


def exact_budget_stats(pos, neg, fpr=0.01):
    """Production tpr_at_fpr semantics in distance space: largest
    threshold with FP <= fpr * n_neg (strict <), returned as
    (thr, tpr, fpr_actual, fp_budget).  At small n_neg the budget
    is 0 FP -- the interpolated-quantile rule silently admits
    1 FP instead (FPR 0.0303 at n_neg=33)."""
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    max_fp = int(fpr * len(neg))
    thr = float(np.sort(neg)[max_fp])
    return (thr, float((pos < thr).mean()),
            float((neg < thr).mean()), int(max_fp))


def boot_tpr_option_a(pos, pos_rec, thr, rng, n_boot=1000):
    """[Phase 3.3 Option A, legacy] resample POSITIVE rec-clusters
```

### caller `scripts/bench_atoms_latency.py:79-107` (references `detect_by_tier`)

```python
    n_anchors = n_pairs = n_scored = 0
    prev = None  # tier radius -> list of (xy, forms)
    used = 0
    try:
        while used < int(n_frames):
            ok, frame_bgr = cap.read()
            if not ok:
                break
            used += 1
            frame = _resize_short(frame_bgr, short_side)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            grey_u8 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            t0 = time.perf_counter()
            by_tier = detector.detect_by_tier(grey_u8)
            t_detect.append((time.perf_counter() - t0) * 1e3)

            radii = sorted(by_tier, reverse=True)
            cur = {}
            for r in radii:
                grey_sm = smoothed_grey_grad(rgb, r)[0]
                ms = V3.MultiScaleV3(grey_sm, rgb)
                lst = []
                for det in by_tier[r][: int(anchors_per_tier)]:
                    lst.append(((det.x, det.y), ms.forms((det.x, det.y), r)))
                cur[float(r)] = lst
            t_extract.append((time.perf_counter() - t0) * 1e3
                             - t_detect[-1])
            n_anchors += sum(len(v) for v in cur.values())
```

### caller `scripts/bench_atoms_latency.py:125-153` (references `MODE_COARSE`)

```python
                    if not prev_list or made >= int(max_pairs):
                        continue
                    parr = np.array([xy for xy, _f in prev_list])
                    for xy, forms in lst:
                        if made >= int(max_pairs):
                            break
                        d = np.hypot(parr[:, 0] - xy[0], parr[:, 1] - xy[1])
                        j = int(np.argmin(d))
                        if float(d[j]) > 2.0 * r:
                            continue
                        made += 1
                        n_pairs += 1
                        for ch in CHANNELS:
                            res = metric.compare(
                                ch, prev_list[j][1], forms, ME.MODE_COARSE)
                            if res is not None and res.llr is not None:
                                scored_here += 1
            t_compare.append((time.perf_counter() - t0) * 1e3)
            n_scored += scored_here
            prev = cur
    finally:
        cap.release()

    def per(xs, denom):
        return round(float(statistics.mean(xs)) / denom, 4) \
            if xs and denom else None

    total = [(a + b + c) for a, b, c in
             zip(t_extract, t_assign, t_compare)]
```

### caller `scripts/bench_atoms_latency.py:170-198` (references `AtomsFit`)

```python
                         <= TARGETS_MS.get(int(short_side), float("inf"))),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="cat1.mov")
    ap.add_argument("--fit", default="atoms_mining/atoms_fit_full.json")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--anchors-per-tier", type=int, default=60)
    ap.add_argument("--max-pairs-per-frame", type=int, default=200)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    fit = FA.AtomsFit.load(args.fit)
    vocab = VO.HierarchicalVocab.from_dict(fit.vocab) if fit.vocab else None
    metric = ME.MixtureMetric(fit, vocab=vocab)
    report = {
        "video": args.video, "fit": args.fit,
        "basis_version": fit.basis_version,
        "cpu": platform.processor() or _cpu_name(),
        "cpu_count": os.cpu_count(),
        "opencv_threads": 1,
        "anchors_per_tier_cap": int(args.anchors_per_tier),
        "sizes": {},
    }
    for short_side in (128, 512):
        report["sizes"][str(short_side)] = bench_size(
            args.video, fit, vocab, metric, short_side, args.frames,
```

### caller `scripts/build_atoms_fit.py:1-21` (references `assign_splits`)

```python
#!/usr/bin/env python3
"""Build frozen Learned Atoms FIT artifacts (Part 2.5a raw mode).

Reads mined pair JSONL from ``scripts/mine_atom_tracks.py`` plus the
source videos, extracts v3 forms at every pair endpoint, and fits
pair endpoint, and fits - on the FIT split ONLY (instance_group
disjoint splits via ``tracks.assign_splits``, fail-closed hygiene):

* per-form ``global_mean`` / ``global_spread`` over FIT blocks
  (unlabelled FIT sessions contribute globals/view-spread only),
* per-form kernel temperatures ``T_dim`` + ``READOUT_TEMPERATURE_V3``
  (label-free bisections on FIT negatives),
* per-form raw LLR curves ``L_c^raw`` over the bounded-kernel
  distance (abstain < 200 pos + 200 neg).

Negatives are deterministic within-session mismatches: for each
positive pair, one endpoint-matched other point (same frame pair +
radius tier, spatially > 2.5 radii away), seeded RNG.  Objects for
calibration support are ``session:point_id``.

[Part 3] Arm A (the placemap v2 calibration comparison,
```

### caller `scripts/build_atoms_fit.py:71-99` (references `PairRecord`)

```python
VOCAB_FINE_PER_COARSE = 6
VOCAB_SUBSAMPLE_CAP = 6000
OOF_MAX_RECORDS_PER_FOLD = 20000


# ------------------------------------------------------------------ io
def _load_pairs(mining_dir: str, stem: str) -> List[dict]:
    path = os.path.join(mining_dir, "%s_pairs.jsonl" % stem)
    if not os.path.exists(path):
        raise SystemExit("pairs file not found: %s" % path)
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _pair_records(recs: List[dict]) -> List[tracks.PairRecord]:
    out = []
    for r in recs:
        d = dict(r)
        d["channels"] = tuple(d.get("channels") or ())
        out.append(tracks.PairRecord(**d))
    return out


# --------------------------------------------------------------- negatives
def _make_negatives(recs: List[dict], rng: np.random.Generator
                    ) -> Dict[int, int]:
    """positive index -> negative partner index (deterministic).

    Partner: another positive in the same (frame_a, frame_b, radius)
```

### caller `scripts/build_atoms_fit.py:177-205` (references `extract_forms`)

```python
                break
            frame_idx += 1
            pts = wanted.pop(frame_idx, None)
            if pts is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            by_radius: Dict[float, List[Tuple[float, float]]] = {}
            for (x, y, rad) in pts:
                by_radius.setdefault(rad, []).append((x, y))
            for rad, xy_list in by_radius.items():
                grey, _s, _x, _y, _gm = smoothed_grey_grad(
                    rgb, rad)
                pre = _view_precompute(grey, rgb, rad)
                for (x, y) in xy_list:
                    forms = V3.extract_forms(pre, (x, y), rad)
                    key = data.key(frame_idx, x, y, rad)

                    data.endpoints[key] = (forms,)
    finally:
        cap.release()
    missing = sorted(wanted)
    if missing:
        raise SystemExit("video %r ended before frames %s"
                         % (video_path, missing[:5]))
    if _cache_file:
        import pickle as _pickle
        os.makedirs(cache_dir, exist_ok=True)
        with open(_cache_file, "wb") as _fh:
            _pickle.dump(data.endpoints, _fh)
```

### caller `scripts/diag_atoms_curves.py:1-17` (references `sim_cal`)

```python
#!/usr/bin/env python3
"""[Part 2.5b diagnostic (a)] Curve-variant comparison on ONE mined
corpus.  Variants: sim_cal (current) vs d-space (-d/T) vs sim_inv
(exp(-d/T)).  Per form x split (dev/test) prints raw TPR@1%FPR
(score-only on -d/T), post-curve score-only, post-curve tie-broken
(production score2 semantics), coverage.  FIT split only for curves;
globals/temps mirror build_atoms_fit.build() exactly.
"""
import sys, os, math
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)
sys.path.insert(0, _HERE)

import numpy as np
import build_atoms_fit as BAF
import learned_atoms.fit_artifacts as FA
```

### caller `scripts/diag_atoms_curves.py:25-53` (references `select_form`)

```python
    dz_pos = {f: [] for f in FA.FORMS}
    dz_neg = {f: [] for f in FA.FORMS}
    o_pos = {f: [] for f in FA.FORMS}
    o_neg = {f: [] for f in FA.FORMS}
    tot = {f: [0, 0] for f in FA.FORMS}
    for stem in stems:
        if split_map[stem] != split:
            continue
        recs, data = sessions[stem]
        for i, r in enumerate(recs):
            if not r.get('use_for_identity'):
                continue
            for ch in (r.get('channels') or ()):
                fa, fb = BAF._endpoints_of(data, r, None, recs)
                form = FA.select_form(ch, fa, fb)
                z = FA.dz2_vector(fa[form], fb[form], spread[form],
                                  V3.MIN_DIMS[form])
                tot[form][0] += 1
                dz_pos[form].append(z)
                o_pos[form].append((BAF._obj(stem, r['point_id']),
                                    BAF._obj(stem, r['point_id'])))
                j = negs[stem].get(i)
                if j is not None:
                    fa2, fb2 = BAF._endpoints_of(data, r, j, recs)
                    form2 = FA.select_form(ch, fa2, fb2)
                    z2 = FA.dz2_vector(fa2[form2], fb2[form2],
                                       spread[form2], V3.MIN_DIMS[form2])
                    tot[form2][1] += 1
                    dz_neg[form2].append(z2)
```

### caller `scripts/diag_atoms_curves.py:54-82` (references `sim_inv`)

```python
                    o_neg[form2].append(
                        (BAF._obj(stem, r['point_id']),
                         BAF._obj(stem, recs[j]['point_id'])))
                else:
                    dz_neg[form].append(None)
                    o_neg[form].append((BAF._obj(stem, r['point_id']),
                                        BAF._obj(stem, r['point_id'])))
    return dz_pos, dz_neg, o_pos, o_neg, tot


def _xforms(T):
    return {
        'sim_cal': lambda d: FA.sim_cal(d, T),
        'dspace': lambda d: -float(d) / T,
        'sim_inv': lambda d: FA.sim_inv(d, T),
    }


def _fit_variant(form, d_pos, o_pos, d_neg, o_neg, xf):
    vp = [(xf(d), o) for d, o in zip(d_pos, o_pos)
          if d is not None and math.isfinite(float(d))]
    vn = [(xf(d), o) for d, o in zip(d_neg, o_neg)
          if d is not None and math.isfinite(float(d))]
    if len(vp) < FA.MIN_PAIRS_PER_CURVE or len(vn) < FA.MIN_PAIRS_PER_CURVE:
        return None
    curve = fit_evidence([v for v, _ in vp + vn],
                         [True] * len(vp) + [False] * len(vn),
                         [o for _, o in vp + vn], [o for _, o in vp + vn],
                         form, FA.RELATION_RAW)
```

### caller `scripts/eval_learned_atoms.py:1-16` (references `Part`)

```python
#!/usr/bin/env python3
"""[Part 6] Learned Atoms one-shot evaluation (scripts-only).

Arms (all on mined pair records, uniform/combo as noted):
  * A        - placemap v2 baseline, DELETED with the v2 descriptor
               in Part 3; reported SKIPPED (never fabricated).
  * B own    - raw distance through ``L_c^raw`` (production 2.5a),
               uniform channel mean.
  * B shared - raw distance through the shared (blend-coarse)
               curve: isolates distance vs curve effects.
  * C        - Parts/Arm C: ``sum_c w_c * rel_pair_c * E_c`` with
               the single FIT estimator weights from 2-fold
               instance_group OOF features; coarse-only is the
               PRIMARY arm, fine is logged alongside.
  * D        - Arm D non-stacking combiner: constellation LLR
               REPLACES the covered LAYOUT term (FIT-fitted
```

### caller `scripts/eval_learned_atoms.py:62-90` (references `CHANNELS`)

```python

import cv2  # scripts-only
cv2.setNumThreads(1)

import build_atoms_fit as BAF
import learned_atoms.constellations as CO
import learned_atoms.fit_artifacts as FA
import learned_atoms.kinds as KI
import learned_atoms.linking as LI
import learned_atoms.metric as ME
import learned_atoms.model as MO
import learned_atoms.parts as PA
import learned_atoms.vocab as VO

CHANNELS = PA.CHANNELS
ARMS = ("A", "B_own", "B_shared", "C_coarse", "C_fine", "D", "BAG")
HELDOUT_MIN_SESSIONS = 20
HELDOUT_MIN_INSTANCES = 18
HELDOUT_MIN_KINDS = 3
HELDOUT_MIN_NEGATIVES = 1000
POWERED_MIN_GROUPS = 8
POWERED_MIN_NEGATIVES = 1000
DEFAULT_IOU_MASK_DIR = "docs/verification/iou_masks"
OOF_RECORDS_PER_FOLD = 8000
ARM_D_FIT_RECORDS = 3000


# --------------------------------------------------------------------- utils
def _tpr_entry(pos, neg, postie, negtie, tot_p):
```

### caller `scripts/eval_learned_atoms.py:213-241` (references `FORMS`)

```python
        if key not in cache:
            p = root / ("%s_f%d.npy" % (session, int(frame)))
            cache[key] = np.load(str(p)) if p.exists() else None
        m = cache[key]
        if m is None or m.ndim < 2:
            continue
        xi = min(max(int(round(x)), 0), m.shape[1] - 1)
        yi = min(max(int(round(y)), 0), m.shape[0] - 1)
        vals.append(0.0 if float(m[yi, xi]) > 0 else 1.0)
    return float(np.mean(vals)) if vals else None


# --------------------------------------------------------------- OOF weights
def _gather_entries(sessions, stems, mining_dir):
    entries = {f: [] for f in FA.FORMS}
    for stem in stems:
        recs, data = sessions[stem]
        carr = BAF._carried_map(mining_dir, stem) \
            if os.path.isdir(mining_dir) else {}
        seen = set()
        for r in recs:
            gid = r.get("instance_group")
            ident = bool(r.get("use_for_identity") and gid is not None)
            for (fr, x, y) in ((r["frame_a"], r["x_a"], r["y_a"]),
                               (r["frame_b"], r["x_b"], r["y_b"])):
                kkey = (int(fr), int(r["point_id"]), float(r["radius"]))
                if kkey in seen:
                    continue
                seen.add(kkey)
```

### caller `scripts/make_xray_2_5b.py:25-53` (references `AtomsFit`)

```python
spec.loader.exec_module(BAF)
import learned_atoms.fit_artifacts as FA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MINING = ROOT / "atoms_mining"
OUT = ROOT / "docs" / "verification" / "xray_2_5b"
OUT.mkdir(parents=True, exist_ok=True)
VIDEOS = {"cat1": ROOT / "cat1.mov", "cat3": ROOT / "cat3.mov",
          "cat5": ROOT / "cat5.mov", "white": Path("/tmp/white.mp4")}
SPLIT_MAP = {"cat3": "fit", "cat1": "fit", "cat5": "dev", "white": "test"}
CACHE = "/tmp/atoms_endpoints_cache"

artifact = FA.AtomsFit.load(str(MINING / "atoms_fit_full.json"))
report = json.loads((MINING / "atoms_fit_full.report.json").read_text())
assert report["split_map"] == SPLIT_MAP, report["split_map"]

stems = sorted(VIDEOS)
rng = np.random.default_rng(20261223)
sessions, negs = {}, {}
for stem in stems:
    recs = BAF._load_pairs(str(MINING), stem)
    negs[stem] = BAF._make_negatives(recs, rng)
    sessions[stem] = (recs, BAF._extract_session(str(VIDEOS[stem]), recs,
                                                 cache_dir=CACHE))
print("sessions extracted (cache-warm expected)", file=sys.stderr)

lists = {}
```

### caller `scripts/make_xray_2_5b.py:67-95` (references `FORMS`)

```python
                form, d = artifact.form_distance(
                    ch, *BAF._endpoints_of(data, r, None, recs))
                if d is not None and artifact.curves_raw.get(form):
                    detail.setdefault((form, split), []).append(
                        (stem, i, None, float(d), 1))
                j = negs[stem].get(i)
                if j is not None:
                    form2, d2 = artifact.form_distance(
                        ch, *BAF._endpoints_of(data, r, j, recs))
                    if d2 is not None and artifact.curves_raw.get(form2):
                        detail.setdefault((form2, split), []).append(
                            (stem, i, j, float(d2), 0))
print("detail lists built", file=sys.stderr)

FORMS = list(FA.FORMS)

# ---- 1. raw distance histograms -------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, f in zip(axes.ravel(), FORMS):
    for split, ls in (("dev", "-"), ("test", "--")):
        (dp, dn), _ = lists[split][0][f], lists[split][1]
        if dp:
            ax.hist(dp, bins=60, alpha=0.45, density=True, ls=ls,
                    color="tab:blue", label="%s pos" % split)
        if dn:
            ax.hist(dn, bins=60, alpha=0.45, density=True, ls=ls,
                    color="tab:orange", label="%s neg" % split)
    ax.set_title("%s  raw d (verdict %s)" % (f, report["verdicts"][f]))
    ax.set_xlabel("raw distance d"); ax.set_ylabel("density")
```

### caller `scripts/make_xray_2_5b.py:119-147` (references `sim_cal`)

```python
                       0, len(centers) - 1)
        idxn = np.clip(np.searchsorted(edges, sn, side="right") - 1,
                       0, len(centers) - 1)
        emp, ctr = [], []
        for b in range(len(centers)):
            npb = int((idxp == b).sum()); nnb = int((idxn == b).sum())
            if npb + nnb >= 10:
                emp.append(np.log((npb + 0.5) / (len(dp) + 0.5))
                           - np.log((nnb + 0.5) / (len(dn) + 0.5)))
                ctr.append(centers[b])
        ax.plot(ctr, emp, "o", ms=4, color="tab:red",
                label="empirical LLR (dev+test pooled)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title("%s LLR calibration" % f)
    ax.set_xlabel("sim_cal bin"); ax.set_ylabel("LLR")
    ax.legend(fontsize=7)
fig.suptitle("Part 2.5b: fitted LLR curve vs empirical held-out LLR")
fig.tight_layout(); fig.savefig(OUT / "llr_calibration.png", dpi=110)
plt.close(fig)

# ---- 3. ROC + coverage ------------------------------------------------
def roc(pos, neg):
    order = np.argsort(-np.concatenate([pos, neg]))
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])[order]
    tp = np.cumsum(y == 1) / max(len(pos), 1)
    fp = np.cumsum(y == 0) / max(len(neg), 1)
    return np.concatenate([[0], fp]), np.concatenate([[0], tp])

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
```

### caller `scripts/mine_atom_tracks.py:1-23` (references `SessionBuilder`)

```python
#!/usr/bin/env python3
"""Mine LK track pairs for Percept6 Learned Atoms (Part 2).

The ONLY place cv2 (PyrLK) is used - strictly scripts-only,
single-threaded for determinism.  Detector + all schema/pairing
rules live in ``matching/atoms/`` (pure NumPy/SciPy); this script
is glue: decode frames, step LK chains frame-to-frame, and at
each keyframe hand detections + LK endpoints + patch photometric
deltas to ``tracks.SessionBuilder``.  Zero masks (enforced by the
library, fail-closed).

Usage:
    python scripts/mine_atom_tracks.py cat1.mov cat3.mov cat5.mov \
        --out atoms_mining --max-frames 300
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict

```

### caller `scripts/mine_atom_tracks.py:86-114` (references `fit_affine_ls`)

```python
    raises BOTH medians, so the min stays sensitive to real
    photometric change while suppressing motion artifacts.

    MEDIAN, not mean: exposure/blur shifts move the whole disk,
    while a few-px endpoint error on high-frequency texture moves
    only edge pixels - the median responds to the former and is
    robust to the latter.  Shadow pixels (grey <= 0.01 in either
    frame) are excluded so log-noise in the dark cannot masquerade
    as photometric change."""
    h, w = log_a.shape
    out: Dict[int, float] = {}
    pids_all = [p for p in incoming if p in anchor_pos]
    if len(pids_all) >= 3:
        try:
            A = tracks.fit_affine_ls(
                np.array([anchor_pos[p] for p in pids_all],
                         dtype=np.float64),
                np.array([(incoming[p][0], incoming[p][1])
                          for p in pids_all], dtype=np.float64))
            log_bw = cv2.warpAffine(
                log_b, A.astype(np.float64), (w, h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE)
            grey_bw = cv2.warpAffine(
                grey_b, A.astype(np.float64), (w, h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE)
        except Exception:
            log_bw, grey_bw = log_b, grey_b
```

### caller `scripts/mine_atom_tracks.py:225-253` (references `SessionBuilder`)

```python
    ok = (st.reshape(-1).astype(bool) & bst.reshape(-1).astype(bool)
          & np.isfinite(fb))
    return {p: float(min(fb[i], _KF_FB_CAP))
            for i, p in enumerate(pids) if ok[i]}


def mine_video(path: str, *, gap: int = 8, stride: int = 1,
               max_frames=None, max_points_per_tier: int = 700,
               grid_spacing_frac: float = 1.25,
               instance_group=None, labelled: bool = True,
               max_carried_streak: int = 3):
    session_id = os.path.splitext(os.path.basename(path))[0]
    group = (instance_group if instance_group is not None
             else (session_id if labelled else None))
    builder = tracks.SessionBuilder(session_id, group)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit("cannot open video %r" % path)
    active: dict = {}
    chain_fb: dict = {}
    anchor_pos: dict = {}
    radii: dict = {}
    carried_streak: dict = {}
    prev_grey_u8 = None
    prev_kf_log = None
    prev_kf_grey = None
    prev_kf_u8 = None
    frame_idx = -1
    proc_idx = -1
```
