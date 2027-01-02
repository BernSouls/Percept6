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
    # [Stage6 deep bug] clip the spread ratio to the documented
    # MEMBER_SPREAD_RATIO band: _atom_stats clips at fit time, but
    # stored/hand-built atoms can carry member_spread/g -> 0,
    # sending the logdet-style penalty to -inf and letting a
    # degenerate narrow atom win every ranking (and trivially
    # pass rank_cap) regardless of fit quality.
    _lo_m, _hi_m = MEMBER_SPREAD_RATIO
    penalty = np.mean(2.0 * np.log(
        np.clip(M / gV[None, :], _lo_m, _hi_m)), axis=1)
    # [Stage E1 adjudication: MDL intended, behaviour unchanged]
    # rank_cost is deliberately NOT pure proximity.  Algebra:
    # d_mahal + mean(2*log(M/g)) = (2/n)[0.5*sum(dz^2) + sum(log M)]
    # - (2/n)*sum(log g) -- twice the diagonal-Gaussian NLL up to a
    # per-query constant (MDL: residual code + precision code).
    # Proximity alone (d_mahal) favours WIDE atoms (dz shrinks as M
    # grows); the logdet term is the normalizer that prices that
    # width.  Gate above reads d_mahal; ranking reads NLL.  Do not
    # "simplify" to d_mahal alone without revisiting the
    # complexity-penalised design + rank_cap semantics.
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
