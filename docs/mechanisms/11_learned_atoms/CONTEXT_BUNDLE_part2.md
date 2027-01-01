### `learned_atoms/model.py:1-528`

```python
"""Percept6 Learned Atoms - gated model + full records (Part 4, Stage 2).

``AtomRecord`` is the stored unit: the FULL v3 basis record (all
six form blocks) plus vocabulary assignments (``fine_ids``,
``top_k_coarse_ids``, ``defining_sig``), tier ``level``, anchor
``xy``, 3D/motion fields (``rel_pos_3d``, ``reproj_err``,
``motion``), ``distinctiveness``, ``cluster_disc`` (None for
static records), ``visibility_history``, per-channel ``rel_c`` and
the ``carried`` flag.  Records NEVER store LLRs/scores - only
measurements and parameters; every score is computed on demand by
``AtomsModel`` from the sealed FIT artifact (globals, sealed
``L_c^raw`` / ``L_c^blend`` curves, deployable vocabulary).

``AtomsModel`` scoring surface:

* coarse-only fast path and fine mode via
  ``metric.MixtureMetric`` (masked mixture E_c; basis mismatch is
  the ONLY hard reject - curve/distance abstentions are None);
* Arm C combo: ``sum_c w_c * rel_pair_c * E_c`` over available
  channels with the single FIT estimator weights from
  :func:`fit_combo_weights_oof` (fold-specific rel_c during FIT
  cross-fitting -> OOF ``rel_pair_c * E_c`` features -> one
  ``similarity_scoring.calibration.fit_combo_weights`` fit);
* fine-mode retrieval shortlist through
  ``similarity_scoring.retrieval.pre_gate`` (top-M coarse cohort)
  before comparison;
* scale-free 3D gate: pure 2D/camera rotation (significant
  rotation, unit log-scales, rigid residual) or high residual
  abstains the 3D-dependent score only; 2D scores unaffected.
  Upstream ``geometry_3d.bundle3d`` / ``verify3d`` products enter
  as record fields (``rel_pos_3d`` / ``reproj_err``).

``dict_version`` migration (:func:`migrate_records`) re-assigns
vocabulary ids from the stored forms, then (when a constellation
builder is injected) rebuilds constellations; the FIT refit and
dev-gate rerun are the ``build_atoms_fit --full`` pipeline steps
documented there.  Zero masks, OpenCV-free, LF endings.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import learned_atoms.fit_artifacts as FA
import learned_atoms.metric as ME
import learned_atoms.parts as PA
import learned_atoms.tracks as TR
import learned_atoms.v3_basis as V3
import learned_atoms.vocab as VO

SCHEMA = "atoms-model-v1"
DICT_VERSION = 1
CHANNELS = PA.CHANNELS
#: 3D neighbour-residual ceiling: 2x the tracks rigidity floor.
RESIDUAL_MAX_PX_DEFAULT = 2.0 * TR.DEFORM_MIN_PX


# ------------------------------------------------------------------- blocks
def block_to_dict(b: V3.V3Block) -> Dict[str, object]:
    return {
        "vec": [float(v) for v in b.vec],
        "valid": bool(b.valid),
        "valid_mask": [bool(x) for x in b.valid_mask],
        "dir_valid": bool(b.dir_valid),
        "coherence": float(b.coherence),
        "polarity_valid": bool(b.polarity_valid),
        "axial_valid": bool(b.axial_valid),
        "contrast": float(b.contrast),
        "chroma_mean": float(b.chroma_mean),
        "basis_version": b.basis_version,
    }


def block_from_dict(d: Mapping[str, object]) -> V3.V3Block:
    return V3.V3Block(
        vec=tuple(float(v) for v in d["vec"]),  # type: ignore[attr-defined]
        valid=bool(d["valid"]),
        valid_mask=tuple(bool(x) for x in d["valid_mask"]),  # type: ignore[attr-defined]
        dir_valid=bool(d["dir_valid"]),
        coherence=float(d["coherence"]),  # type: ignore[arg-type]
        polarity_valid=bool(d.get("polarity_valid", True)),
        axial_valid=bool(d.get("axial_valid", True)),
        contrast=float(d.get("contrast", 0.0)),  # type: ignore[arg-type]
        chroma_mean=float(d.get("chroma_mean", float("inf"))),  # type: ignore[arg-type]
        basis_version=str(d.get("basis_version") or V3.BASIS_VERSION))


# ------------------------------------------------------------------ records
@dataclass(frozen=True)
class AtomRecord:
    session_id: str
    instance_group: Optional[str]
    point_id: int
    frame: int
    xy: Tuple[float, float]
    radius: float
    level: str
    forms: Mapping[str, V3.V3Block]
    fine_ids: Mapping[str, Tuple[int, ...]] = field(default_factory=dict)
    top_k_coarse_ids: Mapping[str, Tuple[int, ...]] = field(default_factory=dict)
    defining_sig: Tuple[float, ...] = ()
    rel_c: Mapping[str, float] = field(default_factory=dict)
    rel_pos_3d: Optional[Tuple[float, float, float]] = None
    reproj_err: Optional[float] = None
    motion: Optional[Tuple[float, ...]] = None
    distinctiveness: float = 0.0
    cluster_disc: Optional[float] = None
    visibility_history: Tuple[int, ...] = ()
    carried: bool = False
    basis_version: str = V3.BASIS_VERSION
    dict_version: int = DICT_VERSION

    @property
    def identity_eligible(self) -> bool:
        return not self.carried

    @classmethod
    def from_part(cls, part: PA.Part, *,
                  rel_c: Optional[Mapping[str, float]] = None,
                  rel_pos_3d: Optional[Tuple[float, float, float]] = None,
                  reproj_err: Optional[float] = None,
                  motion: Optional[Sequence[float]] = None,
                  distinctiveness: Optional[float] = None,
                  cluster_disc: Optional[float] = None,
                  visibility_history: Sequence[int] = (),
                  vocab: Optional[VO.HierarchicalVocab] = None) -> "AtomRecord":
        if rel_c is None:
            rel_c = {ch: PA.rel_c_for_part(part, ch, vocab)
                     for ch in CHANNELS}
        if distinctiveness is None:
            hits = [1.0 if part.top_k_coarse_ids.get(f) else 0.0
                    for f in FA.FORMS]
            distinctiveness = float(sum(hits) / len(hits)) if hits else 0.0
        return cls(
            session_id=part.session_id, instance_group=part.instance_group,
            point_id=part.point_id, frame=part.frame, xy=part.xy,
            radius=part.radius, level=part.level, forms=dict(part.forms),
            fine_ids=dict(part.fine_ids),
            top_k_coarse_ids=dict(part.top_k_coarse_ids),
            defining_sig=tuple(part.defining_sig),
            rel_c={str(k): float(v) for k, v in rel_c.items()},
            rel_pos_3d=(tuple(float(v) for v in rel_pos_3d)
                        if rel_pos_3d is not None else None),
            reproj_err=(float(reproj_err) if reproj_err is not None
                        else None),
            motion=(tuple(float(v) for v in motion)
                    if motion is not None else None),
            distinctiveness=float(distinctiveness),
            cluster_disc=(float(cluster_disc)
                          if cluster_disc is not None else None),
            visibility_history=tuple(int(v) for v in visibility_history),
            carried=bool(part.carried), basis_version=part.basis_version)

    def to_dict(self) -> Dict[str, object]:
        return {
            "dict_version": int(self.dict_version),
            "session_id": self.session_id,
            "instance_group": self.instance_group,
            "point_id": int(self.point_id), "frame": int(self.frame),
            "xy": [float(self.xy[0]), float(self.xy[1])],
            "radius": float(self.radius), "level": self.level,
            "forms": {f: block_to_dict(b) for f, b in self.forms.items()},
            "fine_ids": {k: [int(x) for x in v]
                         for k, v in self.fine_ids.items()},
            "top_k_coarse_ids": {k: [int(x) for x in v]
                                 for k, v in self.top_k_coarse_ids.items()},
            "defining_sig": [float(x) for x in self.defining_sig],
            "rel_c": {k: float(v) for k, v in self.rel_c.items()},
            "rel_pos_3d": (list(self.rel_pos_3d)
                           if self.rel_pos_3d is not None else None),
            "reproj_err": self.reproj_err,
            "motion": (list(self.motion) if self.motion is not None
                       else None),
            "distinctiveness": float(self.distinctiveness),
            "cluster_disc": self.cluster_disc,
            "visibility_history": [int(x) for x in self.visibility_history],
            "carried": bool(self.carried),
            "basis_version": self.basis_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "AtomRecord":
        forms = {str(f): block_from_dict(b)  # type: ignore[arg-type]
                 for f, b in (data.get("forms") or {}).items()}  # type: ignore[attr-defined]
        versions = {b.basis_version for b in forms.values()}
        basis = str(data.get("basis_version") or V3.BASIS_VERSION)
        if versions and versions != {basis}:
            raise ValueError("record basis_version mismatch %r vs %r "
                             "(hard reject)" % (sorted(versions), basis))
        rp = data.get("rel_pos_3d")
        mot = data.get("motion")
        return cls(
            session_id=str(data.get("session_id", "")),
            instance_group=(str(data["instance_group"])  # type: ignore[index]
                            if data.get("instance_group") is not None
                            else None),
            point_id=int(data.get("point_id", -1)),  # type: ignore[arg-type]
            frame=int(data.get("frame", -1)),  # type: ignore[arg-type]
            xy=(float(data["xy"][0]), float(data["xy"][1])),  # type: ignore[index]
            radius=float(data.get("radius", 0.0)),  # type: ignore[arg-type]
            level=str(data.get("level", "")),
            forms=forms,
            fine_ids={str(k): tuple(int(x) for x in v)  # type: ignore[union-attr]
                      for k, v in (data.get("fine_ids") or {}).items()},
            top_k_coarse_ids={str(k): tuple(int(x) for x in v)  # type: ignore[union-attr]
                              for k, v in (data.get("top_k_coarse_ids") or {}).items()},
            defining_sig=tuple(float(x) for x in (data.get("defining_sig") or ())),  # type: ignore[union-attr]
            rel_c={str(k): float(v)  # type: ignore[union-attr]
                   for k, v in (data.get("rel_c") or {}).items()},
            rel_pos_3d=(tuple(float(v) for v in rp) if rp is not None else None),  # type: ignore[union-attr]
            reproj_err=(float(data["reproj_err"])  # type: ignore[arg-type]
                        if data.get("reproj_err") is not None else None),
            motion=(tuple(float(v) for v in mot) if mot is not None else None),  # type: ignore[union-attr]
            distinctiveness=float(data.get("distinctiveness", 0.0)),  # type: ignore[arg-type]
            cluster_disc=(float(data["cluster_disc"])  # type: ignore[arg-type]
                          if data.get("cluster_disc") is not None else None),
            visibility_history=tuple(int(x) for x in  # type: ignore[union-attr]
                                     (data.get("visibility_history") or ())),
            carried=bool(data.get("carried", False)),
            basis_version=basis,
            dict_version=int(data.get("dict_version", DICT_VERSION)))  # type: ignore[arg-type]


def migrate_records(record_dicts: Sequence[Mapping[str, object]],
                    vocab: VO.HierarchicalVocab, *,
                    constellation_builder=None, **kw) -> Dict[str, object]:
    """Dict-version migration pipeline (Stage 2 contract):

    1. re-assign vocabulary ids/signature from the stored FULL v3
       forms (basis mismatch hard-rejects; unknown future
       dict_version hard-rejects);
    2. rebuild constellations when a builder callable is injected
       (Stage 3 ``constellations.build_constellations``);
    3. FIT refit + dev-gate rerun happen in the caller pipeline
       (``scripts/build_atoms_fit.py --full`` regenerates the
       deployable vocabulary/curves and re-logs the C0 gate);
       this function returns the migrated record dicts plus any
       rebuilt constellation payload under ``"constellations"``.
    """
    FA._reject_mask_kwargs(kw)
    out: list = []
    records: list = []
    for d in record_dicts:
        ver = int(d.get("dict_version", DICT_VERSION))  # type: ignore[arg-type]
        if ver > DICT_VERSION:
            raise ValueError("future dict_version %d > %d (hard reject)"
                             % (ver, DICT_VERSION))
        rec = AtomRecord.from_dict(d)
        part = PA.make_part(
            rec.forms, xy=rec.xy, radius=rec.radius, level=rec.level,
            session_id=rec.session_id, instance_group=rec.instance_group,
            point_id=rec.point_id, frame=rec.frame, carried=rec.carried,
            vocab=vocab)
        migrated = replace(
            rec, fine_ids=dict(part.fine_ids),
            top_k_coarse_ids=dict(part.top_k_coarse_ids),
            defining_sig=tuple(part.defining_sig),
            dict_version=DICT_VERSION)
        records.append(migrated)
        out.append(migrated.to_dict())
    result: Dict[str, object] = {"dict_version": DICT_VERSION,
                                 "records": out}
    if constellation_builder is not None:
        result["constellations"] = constellation_builder(records)
    return result


# ------------------------------------------------------------------ combo fit
def fit_combo_weights_oof(features_by_channel: Mapping[str, Sequence[Optional[float]]],
                          labels: Sequence[bool], **kw) -> Dict[str, float]:
    """ONE FIT combo-weights estimator on OOF ``rel_pair_c * E_c``
    features (fold-specific rel_c applied during cross-fitting by
    the caller).  Channels with < MIN_PAIRS_PER_CURVE non-None
    scored pairs are excluded (weight 0.0); abstentions fill 0.0 in
    the feature matrix.  Uses
    ``similarity_scoring.calibration.fit_combo_weights``."""
    FA._reject_mask_kwargs(kw)
    from similarity_scoring.calibration import fit_combo_weights as _fcw
    chans = [c for c in CHANNELS if c in features_by_channel]
    if not chans:
        raise ValueError("no known channels in features_by_channel")
    y = [bool(v) for v in labels]
    n = len(y)
    kept: list = []
    cols: Dict[str, list] = {}
    for ch in chans:
        vals = list(features_by_channel[ch])
        if len(vals) != n:
            raise ValueError("channel %s length %d != labels %d"
                             % (ch, len(vals), n))
        n_scored = sum(1 for v in vals
                       if v is not None and math.isfinite(float(v)))
        cols[ch] = vals
        if n_scored >= FA.MIN_PAIRS_PER_CURVE:
            kept.append(ch)
    out: Dict[str, float] = {ch: 0.0 for ch in CHANNELS}
    if not kept or n == 0 or not any(y) or all(y):
        return out
    matrix = [[(float(cols[ch][i])
                if cols[ch][i] is not None
                and math.isfinite(float(cols[ch][i])) else 0.0)
               for ch in kept] for i in range(n)]
    w = _fcw(matrix, y, channels=tuple(kept))
    for ch in kept:
        out[ch] = float(w[ch])
    return out


# ----------------------------------------------------------------------- 3D
def three_d_abstain(geom: TR.GeomMetrics,
                    residual_max_px: float = RESIDUAL_MAX_PX_DEFAULT
                    ) -> Tuple[bool, str]:
    """(abstain, reason): pure-2D-rotation or high-residual gate
    (scale-free log-scale criteria from ``tracks``)."""
    rmax = float(residual_max_px)
    if not (math.isfinite(rmax) and rmax > 0.0):
        raise ValueError("residual_max_px must be finite > 0")
    if float(geom.deform_px) > rmax:
        return True, "high_residual"
    if (abs(float(geom.rot_rad)) >= TR.ROT_MIN_RAD
            and abs(float(geom.log_s1)) <= TR.SCALE_LOG_MIN
            and abs(float(geom.log_s2)) <= TR.SCALE_LOG_MIN
            and float(geom.deform_px) <= TR.DEFORM_MIN_PX):
        return True, "pure_2d_rotation"
    return False, ""


# -------------------------------------------------------------------- model
@dataclass(frozen=True)
class AtomsModel:
    fit: FA.AtomsFit
    metric: ME.MixtureMetric
    combo_weights: Optional[Mapping[str, float]] = None
    dict_version: int = DICT_VERSION
    residual_max_px: float = RESIDUAL_MAX_PX_DEFAULT

    def __post_init__(self) -> None:
        if self.metric.fit.basis_version != self.fit.basis_version:
            raise ValueError("metric/fit basis_version mismatch "
                             "(hard reject)")
        if self.metric.vocab is not None \
                and self.metric.vocab.basis_version != self.fit.basis_version:
            raise ValueError("vocab/fit basis_version mismatch "
                             "(hard reject)")

    @classmethod
    def from_fit_artifact(cls, fit: FA.AtomsFit, *,
                          combo_weights: Optional[Mapping[str, float]] = None,
                          residual_max_px: float = RESIDUAL_MAX_PX_DEFAULT
                          ) -> "AtomsModel":
        vocab = (VO.HierarchicalVocab.from_dict(fit.vocab)
                 if fit.vocab else None)
        return cls(fit=fit, metric=ME.MixtureMetric(fit, vocab=vocab),
                   combo_weights=combo_weights,
                   residual_max_px=float(residual_max_px))

    @property
    def vocab(self) -> Optional[VO.HierarchicalVocab]:
        return self.metric.vocab

    # -- records ---------------------------------------------------------
    def _check_record_basis(self, rec: AtomRecord) -> None:
        if rec.basis_version != self.fit.basis_version:
            raise ValueError("record basis_version %r != fit %r "
                             "(hard reject)"
                             % (rec.basis_version, self.fit.basis_version))

    def record_from_part(self, part: PA.Part, **kw2) -> AtomRecord:
        kw2.setdefault("vocab", self.vocab)
        if part.basis_version != self.fit.basis_version:
            raise ValueError("part basis_version %r != fit %r (hard reject)"
                             % (part.basis_version, self.fit.basis_version))
        return AtomRecord.from_part(part, **kw2)

    @staticmethod
    def finalize_rel_c(records: Sequence[AtomRecord]) -> list:
        """Deployable rel_c: per-channel mean-1 normalisation over
        non-carried records (carried stay 0.0)."""
        out = list(records)
        for ch in CHANNELS:
            vals = [float(r.rel_c.get(ch, 0.0)) for r in out]
            class _P:
                carried = False
            parts_like = []
            for r in out:
                p = _P()
                p.carried = bool(r.carried)  # type: ignore[attr-defined]
                parts_like.append(p)
            normed = PA.normalize_rel_c(vals, parts_like)  # type: ignore[arg-type]
            out = [replace(r, rel_c={**r.rel_c, ch: float(normed[i])})
                   for i, r in enumerate(out)]
        return out

    # -- scoring -----------------------------------------------------------
    def channel_scores(self, rec_a: AtomRecord, rec_b: AtomRecord,
                       mode: str = ME.MODE_COARSE, **kw
                       ) -> Dict[str, Optional[Tuple[float, float]]]:
        """Per-channel (E_c, tie) or None - computed, never stored."""
        FA._reject_mask_kwargs(kw)
        self._check_record_basis(rec_a)
        self._check_record_basis(rec_b)
        return {ch: self.metric.score2(ch, rec_a.forms, rec_b.forms,
                                       mode=mode) for ch in CHANNELS}

    def score_pair(self, rec_a: AtomRecord, rec_b: AtomRecord,
                   mode: str = ME.MODE_COARSE, **kw
                   ) -> Optional[Tuple[float, float]]:
        """Arm C combo score: sum_c w_c * rel_pair_c * E_c over the
        channels that scored (tie = mean -d_blend/T).  None when no
        combo weights are fitted or every channel abstains."""
        FA._reject_mask_kwargs(kw)
        if self.combo_weights is None:
            return None
        per = self.channel_scores(rec_a, rec_b, mode=mode)
        total = 0.0
        ties: list = []
        any_scored = False
        for ch in CHANNELS:
            s2 = per.get(ch)
            if s2 is None:
                continue
            any_scored = True
            w = float(self.combo_weights.get(ch, 0.0))
            rp = PA.rel_pair_c(float(rec_a.rel_c.get(ch, 0.0)),
                               float(rec_b.rel_c.get(ch, 0.0)))
            total += w * rp * float(s2[0])
            ties.append(float(s2[1]))
        if not any_scored:
            return None
        return (float(total), float(sum(ties) / len(ties)))

    def score_pair_3d(self, rec_a: AtomRecord, rec_b: AtomRecord,
                      geom: TR.GeomMetrics, mode: str = ME.MODE_COARSE,
                      **kw) -> Optional[Tuple[float, float]]:
        """3D-gated combo score: None on pure-2D-rotation, high
        neighbour residual, or excessive stored reprojection error."""
        FA._reject_mask_kwargs(kw)
        abstain, _reason = three_d_abstain(geom, self.residual_max_px)
        if abstain:
            return None
        for rec in (rec_a, rec_b):
            if rec.reproj_err is not None \
                    and float(rec.reproj_err) > float(self.residual_max_px):
                return None
        return self.score_pair(rec_a, rec_b, mode=mode)

    # -- retrieval ----------------------------------------------------------
    @staticmethod
    def _summary(rec: AtomRecord) -> Tuple[float, ...]:
        # [Stage6 deep bug] defining_sig (per-form top coarse atom
        # ids, -1 = abstain) is CATEGORICAL: feeding raw ids into
        # pre_gate's cohort-z-scored cosine imposed ordinal
        # geometry on arbitrary id numbers (id 5 vs 6 "close",
        # 5 vs 500 "far") and let padded 0.0 collide with real
        # id 0.  The retrieval summary is rel_c only; defining_sig
        # stays on the record for the lexicographic tie-breaks
        # that consume it categorically (parts.py).
        return tuple(float(rec.rel_c.get(ch, 0.0)) for ch in CHANNELS)

    def shortlist(self, query: AtomRecord, candidates: Sequence[AtomRecord],
                  top_m: int, **kw) -> Tuple[int, ...]:
        """Fine-mode shortlist via ``retrieval.pre_gate`` over the
        rel_c cohort summaries (best first; defining_sig is
        categorical and excluded -- Stage6)."""
        FA._reject_mask_kwargs(kw)
        from similarity_scoring.retrieval import pre_gate
        if not candidates:
            return ()
        import numpy as _np
        C = _np.array([self._summary(c) for c in candidates],
                      dtype=_np.float64)
        top, _scores = pre_gate(_np.array(self._summary(query),
                                          dtype=_np.float64), C,
                                top_m=int(top_m))
        return tuple(int(i) for i in top)

    def score_candidates(self, query: AtomRecord,
                         candidates: Sequence[AtomRecord],
                         mode: str = ME.MODE_COARSE,
                         top_m: Optional[int] = None, **kw) -> list:
        """Combo scores aligned with ``candidates``; in fine mode
        with ``top_m`` only the pre_gate shortlist is compared
        (others None - gated out, never scored)."""
        FA._reject_mask_kwargs(kw)
        allowed = None
        if mode == ME.MODE_FINE and top_m is not None:
            allowed = set(self.shortlist(query, candidates, int(top_m)))
        out: list = []
        for i, cand in enumerate(candidates):
            if allowed is not None and i not in allowed:
                out.append(None)
            else:
                out.append(self.score_pair(query, cand, mode=mode))
        return out

    # -- serialization (parameters only - never scores) ---------------------
    def to_dict(self) -> Dict[str, object]:
        return {
            "schema": SCHEMA,
            "dict_version": int(self.dict_version),
            "fit": self.fit.to_dict(),
            "combo_weights": (dict(self.combo_weights)
                              if self.combo_weights else None),
            "residual_max_px": float(self.residual_max_px),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "AtomsModel":
        if data.get("schema") != SCHEMA:
            raise ValueError("unknown atoms-model schema %r (expected %r)"
                             % (data.get("schema"), SCHEMA))
        fit = FA.AtomsFit.from_dict(data["fit"])  # type: ignore[arg-type]
        cw = data.get("combo_weights")
        return cls.from_fit_artifact(
            fit, combo_weights=(dict(cw) if cw else None),  # type: ignore[arg-type]
            residual_max_px=float(data.get("residual_max_px",  # type: ignore[arg-type]
                                           RESIDUAL_MAX_PX_DEFAULT)))

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1,
                                         sort_keys=True) + "\n")

    @classmethod
    def load(cls, path) -> "AtomsModel":
        return cls.from_dict(json.loads(Path(path).read_text()))

```

### `learned_atoms/parts.py:1-220`

```python
"""Percept6 Learned Atoms - detection parts (Part 4, spec v11.0 Stage 2).

A ``Part`` is one detection at one radii tier: session/group/point
identity, anchor, tier radius, the FULL v3 form record, and the
vocabulary assignments made at construction (fine atom ids, top-k
coarse atom ids, ``defining_sig``).  Parts are the unit Arm C
scores; ``model.AtomRecord`` wraps a Part with the stored 3D/motion
fields.

Semantics (package invariants):

* Carried parts (``carried=True`` - tracked/propagated, not freshly
  detected) are APPEARANCE-ONLY: ``identity_eligible`` is False and
  their ``rel_c`` is 0.0, so they never contribute identity support
  or promotion evidence downstream.
* ``rel_c`` is a per-channel part reliability: the identity weight
  of the part's top coarse atom for the channel's selected form
  times the block's valid-dim fraction (0.0 when carried or no
  coarse atom survives).  During FIT cross-fitting a FOLD-SPECIFIC
  rel_c (train-fold vocabulary weights) produces the OOF features
  ``rel_pair_c * E_c`` for the single FIT combo-weights estimator
  (``model.fit_combo_weights_oof``); the deployable rel_c is refit
  on full labelled FIT, mean-1 normalised over non-carried parts
  (:func:`normalize_rel_c`) with spatial NMS available for
  candidate pruning (:func:`spatial_nms`).
* Basis consistency hard-rejects at construction (mixed
  basis_version inside one part, or != live BASIS_VERSION).

Zero masks (``*mask*`` kwargs raise), OpenCV-free, LF endings.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import learned_atoms.fit_artifacts as FA
import learned_atoms.v3_basis as V3
import learned_atoms.vocab as VO

CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "LAYOUT")
TOPK_COARSE_DEFAULT = 3


@dataclass(frozen=True)
class Part:
    session_id: str
    instance_group: Optional[str]
    point_id: int
    frame: int
    xy: Tuple[float, float]
    radius: float
    level: str                       # tier label ("coarse"/"medium"/"fine")
    forms: Mapping[str, V3.V3Block]  # FULL v3 record (all six forms)
    fine_ids: Mapping[str, Tuple[int, ...]] = ()
    top_k_coarse_ids: Mapping[str, Tuple[int, ...]] = ()
    defining_sig: Tuple[float, ...] = ()
    carried: bool = False
    basis_version: str = V3.BASIS_VERSION

    @property
    def identity_eligible(self) -> bool:
        """Carried parts are appearance-only (never identity support)."""
        return not self.carried


def _top_ids(vocab: Optional[VO.HierarchicalVocab], form: str, level: str,
             block: V3.V3Block, k: int) -> Tuple[int, ...]:
    if vocab is None or not block.valid:
        return ()
    asg = vocab.assign(block, form, level)
    return tuple(aid for aid, _w in asg.u[:int(k)])


def make_part(forms: Mapping[str, V3.V3Block], *, xy, radius: float,
              level: str, session_id: str = "",
              instance_group: Optional[str] = None, point_id: int = -1,
              frame: int = -1, carried: bool = False,
              vocab: Optional[VO.HierarchicalVocab] = None,
              top_k: int = TOPK_COARSE_DEFAULT, **kw) -> Part:
    """Validated Part constructor; computes vocabulary assignments.

    ``defining_sig`` is the per-form top-coarse-id tuple in
    ``FA.FORMS`` order (-1 where no coarse atom survives) - the
    lexicographic signature constellation tie-breaks consume.
    Basis mismatch (mixed inside the part, or vs the vocabulary)
    is a hard reject."""
    FA._reject_mask_kwargs(kw)
    if not forms:
        raise ValueError("part requires at least one form block")
    versions = {b.basis_version for b in forms.values()}
    if len(versions) != 1:
        raise ValueError("mixed basis_version inside one part: %r "
                         "(hard reject)" % (sorted(versions),))
    basis = next(iter(versions))
    if basis != V3.BASIS_VERSION:
        raise ValueError("part basis_version %r != %r (hard reject)"
                         % (basis, V3.BASIS_VERSION))
    if vocab is not None and vocab.basis_version != basis:
        raise ValueError("vocab basis_version %r != part %r (hard reject)"
                         % (vocab.basis_version, basis))
    fine_ids: Dict[str, Tuple[int, ...]] = {}
    top_k_ids: Dict[str, Tuple[int, ...]] = {}
    sig: list = []
    for form in FA.FORMS:
        block = forms.get(form)
        if block is None:
            sig.append(-1.0)
            continue
        fids = _top_ids(vocab, form, VO.LEVEL_FINE, block, TOPK_COARSE_DEFAULT)
        cids = _top_ids(vocab, form, VO.LEVEL_COARSE, block, int(top_k))
        fine_ids[form] = fids
        top_k_ids[form] = cids
        sig.append(float(cids[0]) if cids else -1.0)
    return Part(session_id=str(session_id), instance_group=instance_group,
                point_id=int(point_id), frame=int(frame),
                xy=(float(xy[0]), float(xy[1])), radius=float(radius),
                level=str(level), forms=dict(forms), fine_ids=fine_ids,
                top_k_coarse_ids=top_k_ids, defining_sig=tuple(sig),
                carried=bool(carried), basis_version=basis)


def _selected_form(channel: str, part: Part, other: Optional[Part] = None
                   ) -> str:
    """Form the two-sided selector picks for this channel/profile."""
    if other is not None:
        return FA.select_form(channel, part.forms, other.forms)
    if channel == "BOUNDARY":
        return "BOUNDARY-full" if part.forms["BOUNDARY-full"].dir_valid \
            else "BOUNDARY-collapsed"
    if channel == "LAYOUT":
        return "LAYOUT-pol" if part.forms["LAYOUT-pol"].polarity_valid \
            else "LAYOUT-ax"
    return channel


def rel_c_for_part(part: Part, channel: str,
                   vocab: Optional[VO.HierarchicalVocab],
                   other: Optional[Part] = None, **kw) -> float:
    """Per-channel part reliability in [0, ~]: top-coarse identity
    weight x valid-dim fraction of the selected form block.
    Carried parts and gated-out parts score 0.0; with the
    deployable (full-FIT refit) vocabulary the batch is then
    mean-1 normalised by :func:`normalize_rel_c`."""
    FA._reject_mask_kwargs(kw)
    if part.carried:
        return 0.0
    form = _selected_form(channel, part, other)
    block = part.forms.get(form)
    if block is None or not block.valid:
        return 0.0
    valid_frac = block.valid_dims / max(1, len(block.vec))
    if vocab is None:
        return float(valid_frac)
    cids = part.top_k_coarse_ids.get(form, ())
    if not cids:
        return 0.0
    atom = vocab.get(form, VO.LEVEL_COARSE, int(cids[0]))
    if atom is None:
        return 0.0
    return float(atom.identity_weight) * float(valid_frac)


def rel_pair_c(rel_a: float, rel_b: float) -> float:
    """Pair reliability: weakest link (min). OOF features are
    ``rel_pair_c * E_c`` per channel."""
    return float(min(float(rel_a), float(rel_b)))


def compute_rel_c(parts: Sequence[Part], channel: str,
                  vocab: Optional[VO.HierarchicalVocab], **kw
                  ) -> list:
    """Per-part rel_c values for ONE channel, aligned with
    ``parts`` (fold-specific when ``vocab`` is a train-fold vocab
    during FIT cross-fitting)."""
    FA._reject_mask_kwargs(kw)
    return [rel_c_for_part(p, channel, vocab) for p in parts]


def normalize_rel_c(values: Sequence[float], parts: Sequence[Part],
                    **kw) -> list:
    """Mean-1 normalisation over non-carried parts (deployable rel_c
    convention).  Zero-mean input stays zero (honest no-signal);
    carried entries remain 0.0."""
    FA._reject_mask_kwargs(kw)
    if len(values) != len(parts):
        raise ValueError("values/parts length mismatch")
    live = [float(v) for v, p in zip(values, parts) if not p.carried]
    if not live:
        return [0.0] * len(values)
    mean_v = sum(live) / len(live)
    if mean_v <= 0.0:
        return [0.0] * len(values)
    return [0.0 if p.carried else float(v) / mean_v
            for v, p in zip(values, parts)]


def spatial_nms(parts: Sequence[Part], values: Sequence[float],
                min_dist_frac: float = 0.5, **kw) -> list:
    """Greedy spatial NMS indices: keep highest-value parts first,
    suppress any part within ``min_dist_frac * radius`` of a kept
    part (same session/frame).  Returns kept indices (value desc)."""
    FA._reject_mask_kwargs(kw)
    if len(values) != len(parts):
        raise ValueError("values/parts length mismatch")
    order = sorted(range(len(parts)), key=lambda i: (-float(values[i]), i))
    kept: list = []
    for i in order:
        p = parts[i]
        suppressed = False
        for j in kept:
            q = parts[j]
            if q.session_id != p.session_id or q.frame != p.frame:
                continue
            d = ((p.xy[0] - q.xy[0]) ** 2 + (p.xy[1] - q.xy[1]) ** 2) ** 0.5
            if d < float(min_dist_frac) * max(p.radius, q.radius):
                suppressed = True
                break
        if not suppressed:
            kept.append(i)
    return kept

```

### `learned_atoms/tracks.py:1-1050`

```python
"""Percept6 Learned Atoms - track schema + positive-pair rules (Part 2).

A *session* is one video sequence (all frames, one ``instance_group``
or ``None`` when unlabelled).  Detections are anchored at keyframes;
LK chains propagate them frame-to-frame (the PyrLK stepping itself
lives only in ``scripts/mine_atom_tracks.py``).  This module owns
everything downstream of the raw LK endpoints:

* ``TrackRow`` - the row schema (one observation at one frame).
* ``independent_affine`` - per point, the previous-keyframe->frame
  affine from
  NEIGHBOUR CONSENSUS (leave-one-out: neighbours within 2r fitted
  robustly, the point's own track never used) or, when no local
  consensus exists, an independent global keyframe alignment
  (leave-one-out).  It NEVER comes from the validated LK track.
* ``affine_keyframe_fb_err`` = ||A^{-1}(p_frame) - p_anchor|| under
  that independent affine (motion-compensated consistency).
* Positives: ``step_fb_err <= 1.0`` AND ``affine_keyframe_fb_err
  <= 1.5`` AND local consensus within 2r (>=5 neighbours, majority
  inliers; grid chains may instead validate via the global voter
  consensus - see ``_maybe_pair``); both endpoints non-carried.  BOUNDARY/LAYOUT require
  geometric change (rotation / scale / non-rigid deformation of the
  consensus affine); photometric-only change (exposure/blur) is a
  COLOUR/SURFACE view_spread positive.  Identical frames and pure
  pans therefore emit zero pairs.
* Carried rows (LK-propagated, not re-detected at that keyframe)
  never appear in pairs and never increment support.
* Unlabelled sessions (``instance_group is None``) are fit-only:
  their pairs carry ``use_for_identity=False`` (view_spread/globals
  only) and ``assert_split_hygiene`` rejects them in dev/test.
* Zero masks: any ``*mask*`` keyword raises (fail-closed).

All pure NumPy/SciPy (cKDTree); OpenCV-free by construction.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

CHANNELS: Tuple[str, ...] = ("BOUNDARY", "COLOUR", "SURFACE", "LAYOUT")
GEOM_CHANNELS = frozenset(("BOUNDARY", "LAYOUT"))
PHOTO_CHANNELS = frozenset(("COLOUR", "SURFACE"))

STEP_FB_MAX = 1.0            # px, LK forward-backward (chain max)
AFFINE_KF_FB_MAX = 1.5       # px, independent-affine FB error
CONSENSUS_MIN_NEIGHBORS = 5  # VOTER neighbours within 2r;
GRID_MAX_BAD_STREAK = 3      # consecutive inconsistent grid rows -> retire
                             # 3 points fit an affine exactly
                             # (resid 0, inlier_frac 1 vacuously)
CONSENSUS_MIN_INLIER_FRAC = 0.5
CONSENSUS_NEIGHBOR_MULT = 2.0
ROT_MIN_RAD = 0.05           # ~2.9 deg of consensus rotation
SCALE_LOG_MIN = 0.05         # ~5% consensus scale change
DEFORM_MIN_PX = 1.5          # median neighbour residual (non-rigid);
                             # 0.75 sat in normal tracker noise and
                             # labelled pure pans as geometric
PHOTO_DELTA_MIN = 0.04       # mean |d log-lum| over the disk

IDENTITY_AFFINE: Tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


def _reject_mask_kwargs(kw: dict) -> None:
    bad = sorted(k for k in kw if "mask" in k.lower())
    if bad:
        raise ValueError(
            "mask inputs are forbidden in atom mining/fitting "
            "(offending arguments: %s)" % ", ".join(bad))


# ---------------------------------------------------------------- schema
@dataclass(frozen=True)
class TrackRow:
    session_id: str
    instance_group: Optional[str]
    frame: int
    point_id: int
    x: float
    y: float
    radius: float
    independent_affine: Tuple[float, ...]   # 2x3, prev-keyframe->frame
    step_fb_err: float
    affine_keyframe_fb_err: float
    carried: bool
    is_grid: bool
    kind: str                                # "harris" | "grid"


@dataclass(frozen=True)
class PairRecord:
    session_id: str
    instance_group: Optional[str]
    point_id: int
    frame_a: int
    frame_b: int
    x_a: float
    y_a: float
    x_b: float
    y_b: float
    radius: float
    is_grid: bool
    kind: str
    channels: Tuple[str, ...]                # subset of CHANNELS
    step_fb_err: float
    affine_keyframe_fb_err: float
    geometric_change: bool
    photometric_change: bool
    photo_delta: float
    use_for_identity: bool                   # False for unlabelled
    use_for_view_spread: bool


# ------------------------------------------------------------------ affine
def _as_pts(pts, name: str) -> np.ndarray:
    a = np.asarray(pts, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError("%s must be Nx2, got shape %r" % (name, a.shape))
    if not np.all(np.isfinite(a)):
        raise ValueError("%s contains non-finite values" % name)
    return a


def fit_affine_ls(src, dst) -> np.ndarray:
    """Least-squares 2x3 affine src->dst (n=0: identity, n<3: shift/lstsq).

    n>=3 uses centred normal equations (2x2 solve - far cheaper than
    SVD lstsq on the thousands of tiny neighbour fits mining needs),
    falling back to lstsq when the centred scatter is singular."""
    s, d = _as_pts(src, "src"), _as_pts(dst, "dst")
    if s.shape != d.shape:
        raise ValueError("src/dst shape mismatch %r vs %r"
                         % (s.shape, d.shape))
    n = s.shape[0]
    if n == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    if n < 3:
        design = np.column_stack([s, np.ones(n)])
        sol, *_ = np.linalg.lstsq(design, d, rcond=None)
        return sol.T.copy()
    cs, cd = s.mean(axis=0), d.mean(axis=0)
    S, D = s - cs, d - cd
    try:
        Lt = np.linalg.solve(S.T @ S, S.T @ D)   # D ~= S @ Lt
    except np.linalg.LinAlgError:
        design = np.column_stack([s, np.ones(n)])
        sol, *_ = np.linalg.lstsq(design, d, rcond=None)
        return sol.T.copy()
    A = np.zeros((2, 3))
    A[:, :2] = Lt.T
    A[:, 2] = cd - Lt.T @ cs
    return A


def apply_affine(A, pts) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    p = _as_pts(pts, "pts")
    return p @ A[:, :2].T + A[:, 2]


def affine_residuals(A, src, dst) -> np.ndarray:
    return np.linalg.norm(apply_affine(A, src) - _as_pts(dst, "dst"),
                          axis=1)


def fit_affine_robust(src, dst, *, iters: int = 3,
                      resid_px: float = 3.0):
    """LS affine with inlier refits.  Returns (A, inlier_mask, resid)."""
    s, d = _as_pts(src, "src"), _as_pts(dst, "dst")
    if s.shape[0] == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), \
            np.zeros(0, dtype=bool), np.zeros(0)
    A = fit_affine_ls(s, d)
    for _ in range(int(iters)):
        resid = affine_residuals(A, s, d)
        inl = resid <= float(resid_px)
        if int(inl.sum()) < 3 or bool(inl.all()):
            break
        A = fit_affine_ls(s[inl], d[inl])
    resid = affine_residuals(A, s, d)
    return A, resid <= float(resid_px), resid


def invert_affine(A) -> Optional[np.ndarray]:
    A = np.asarray(A, dtype=np.float64)
    M = A[:, :2]
    det = float(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0])
    scale = max(1e-12, float(np.max(np.abs(M))) ** 2)
    if not math.isfinite(det) or abs(det) <= 1e-12 * scale:
        return None
    Mi = np.linalg.inv(M)
    out = np.zeros((2, 3))
    out[:, :2] = Mi
    out[:, 2] = -(Mi @ A[:, 2])
    return out


def decompose_affine(A) -> Tuple[float, float, float]:
    """(rotation_rad, s1, s2) via polar decomposition; s1 >= s2 >= 0."""
    M = np.asarray(A, dtype=np.float64)[:, :2]
    U, S, Vt = np.linalg.svd(M)
    if S.size < 2:
        return 0.0, 0.0, 0.0
    R = U @ Vt
    rot = float(math.atan2(R[1, 0], R[0, 0]))
    return rot, float(S[0]), float(S[1])


@dataclass(frozen=True)
class GeomMetrics:
    rot_rad: float          # |rotation| of the consensus affine
    log_s1: float
    log_s2: float
    deform_px: float        # median neighbour residual (non-rigid)
    changed: bool


def _pooled_noise_sigma(results: Sequence[ConsensusResult]) -> float:
    """Pooled endpoint-noise sigma (px) for adaptive geom floors.

    Dof-corrected per-fit variance estimates (resid_ss / Wilson-
    Hilferty median chi2) from LOCAL fits with dof >= 1 (3-point
    fits interpolate and cannot estimate sigma - excluded), pooled
    by median over RIGID fits only (deform_px <= DEFORM_MIN_PX).
    [2.5a audit] pooling over ALL fits let widespread non-rigid
    motion (moving fur/limbs) inflate sigma_e and with it the
    rotation/scale floors, suppressing legitimate moderate
    rotations frame-wide.  Falls back to all dof>=1 fits when no
    rigid fit exists this keyframe."""
    rigid: List[float] = []
    allv: List[float] = []
    for c in results:
        if not (c.used_local and math.isfinite(c.resid_ss)):
            continue
        dof = 2 * int(c.n_inliers) - 6
        if dof < 1:
            continue
        med_chi2 = dof * (1.0 - 2.0 / (9.0 * dof)) ** 3
        var = float(c.resid_ss) / med_chi2
        allv.append(var)
        if float(c.deform_px) <= DEFORM_MIN_PX:
            rigid.append(var)
    pool = rigid if rigid else allv
    return float(np.sqrt(np.median(pool))) if pool else 0.0


def geometric_change_metrics(A, deform_px: float,
                             nbr_sigma_factor: float = 0.0, *,
                             rot_min: float = ROT_MIN_RAD,
                             scale_log_min: float = SCALE_LOG_MIN,
                             deform_min: float = DEFORM_MIN_PX,
                             noise_mult: float = 5.0,
                             noise_sigma_px: float = 0.0,
                             n_inliers: int = 0,
                             resid_ss: float = 0.0
                             ) -> GeomMetrics:
    """Geometric-change test with NOISE-ADAPTIVE rotation/scale floors.

    Endpoint noise sigma_e is estimated dof-corrected from fit
    residuals (per-point when dof >= 1, else the builder's pooled
    per-keyframe estimate ``noise_sigma_px`` - 3-neighbour fits
    interpolate noise exactly, so their own residuals read ~0 and
    cannot certify sigma).  Rotation/log-scale estimator sigma is
    ``sigma_e * nbr_sigma_factor`` with the factor from the actual
    neighbour scatter (anisotropic/thin sets inflate automatically);
    floors are ``max(absolute, noise_mult * that)`` - clean tracks
    keep the spec floors (2.9deg / 5%), noisy tracks must show
    proportionally more rotation/scale before BOUNDARY/LAYOUT
    positives fire.  (Fixed floors false-fired ~25% of points on
    0.8px pan jitter.)  Deformation itself is floored absolutely."""
    rot, s1, s2 = decompose_affine(A)
    eps = 1e-9
    ls1 = float(math.log(max(s1, eps)))
    ls2 = float(math.log(max(s2, eps)))
    sigma_e = float(noise_sigma_px or 0.0)
    dof = 2 * int(n_inliers) - 6
    if dof >= 1 and resid_ss and float(resid_ss) > 0.0:
        sigma_e = max(sigma_e,
                      math.sqrt(float(resid_ss) / float(dof)))
    if nbr_sigma_factor and float(nbr_sigma_factor) > 0.0:
        noise_floor = float(noise_mult) * sigma_e \
            * float(nbr_sigma_factor)
    else:
        noise_floor = 0.0
    # [Audit] inf sigma_factor (collinear neighbours) with sigma_e==0
    # multiplies to nan, and max(rot_min, nan) would silently fall
    # back to the absolute floor.  Fail closed instead: an
    # uncertifiable rotation/scale estimate never fires geometric
    # change (deformation below can still).
    if math.isfinite(noise_floor):
        rot_eff = max(float(rot_min), noise_floor)
        scale_eff = max(float(scale_log_min), noise_floor)
    else:
        rot_eff = scale_eff = float("inf")
    # [Audit C1] deform floor uses the POOLED rigid noise estimate
    # only (noise_sigma_px).  sigma_e here also folds in this
    # neighbourhood's own residuals, so a genuinely deforming
    # neighbourhood raises its own threshold past the clipped
    # median and the test can almost never fire.  (Jitter-only
    # neighbourhoods have resid ~ pooled noise, so the pooled
    # floor still suppresses pan-jitter false positives.)
    deform_floor = max(float(deform_min),
                       3.0 * float(noise_sigma_px or 0.0))
    deformed = float(deform_px) >= deform_floor
    changed = bool(abs(rot) >= rot_eff or abs(ls1) >= scale_eff
                   or abs(ls2) >= scale_eff or deformed)
    return GeomMetrics(rot_rad=abs(rot), log_s1=ls1, log_s2=ls2,
                       deform_px=float(deform_px), changed=changed)


def positive_channels(geometric_change: bool,
                      photometric_change: bool) -> Tuple[str, ...]:
    if geometric_change:
        return CHANNELS
    if photometric_change:
        return tuple(c for c in CHANNELS if c in PHOTO_CHANNELS)
    return ()


# --------------------------------------------------------------- consensus
@dataclass(frozen=True)
class ConsensusResult:
    affine: np.ndarray                 # 2x3, prev-keyframe->frame
    n_neighbors: int                   # neighbours within 2r (excl. self)
    inlier_frac: float                 # over those neighbours
    deform_px: float                   # median inlier residual
    used_local: bool
    nbr_rms_px: float = 0.0            # RMS neighbour distance from query
    sigma_factor: float = 0.0          # sqrt(0.5*tr(Sxx^-1)) over inliers:
                                       # estimator sigma = sigma_e * factor
    n_inliers: int = 0                 # inlier count of the fit
    resid_ss: float = 0.0              # sum sq inlier residuals (dof noise)


def consensus_affine(src_all, dst_all, query_idx: int, radius: float, *,
                     neighbor_mult: float = CONSENSUS_NEIGHBOR_MULT,
                     resid_px: float = 2.5,
                     neighbor_idx: Optional[Sequence[int]] = None
                     ) -> Optional[ConsensusResult]:
    """Leave-one-out neighbour-consensus affine for one point.

    Neighbours are the other tracked points within
    ``neighbor_mult * radius`` of the query's previous-keyframe
    row position,
    robustly fitted.  ``neighbor_idx`` may supply a precomputed
    neighbour set (e.g. from a KD-tree); it is still filtered to
    spec (excl. self, within 2r).  Returns None when fewer than
    ``CONSENSUS_MIN_NEIGHBORS`` neighbours exist (caller falls back
    to the independent global alignment)."""
    s, d = _as_pts(src_all, "src_all"), _as_pts(dst_all, "dst_all")
    q = s[int(query_idx)]
    if neighbor_idx is None:
        dist = np.linalg.norm(s - q, axis=1)
        nbr = np.nonzero((dist > 0.0)
                         & (dist <= float(neighbor_mult)
                            * float(radius)))[0]
    else:
        nbr = np.array(sorted({int(j) for j in neighbor_idx}), dtype=int)
        if nbr.size:
            dist = np.linalg.norm(s[nbr] - q, axis=1)
            nbr = nbr[(dist > 0.0)
                      & (dist <= float(neighbor_mult) * float(radius))]
    nbr = nbr[nbr != int(query_idx)] if nbr.size else nbr
    return _consensus_core(s, d, nbr, resid_px, query_xy=q)


def _consensus_core(s: np.ndarray, d: np.ndarray, nbr: np.ndarray,
                    resid_px: float,
                    query_xy: Optional[np.ndarray] = None
                    ) -> Optional[ConsensusResult]:
    """Robust neighbour fit on pre-validated arrays (builder path)."""
    if nbr.size < CONSENSUS_MIN_NEIGHBORS:
        return None
    A, inl, resid = fit_affine_robust(s[nbr], d[nbr], resid_px=resid_px)
    frac = float(inl.mean()) if inl.size else 0.0
    # [Audit] deform over ALL neighbours (residuals clipped at
    # 2*resid_px), not inliers only: genuine non-rigid motion beyond
    # the inlier cap was discarded as outliers before the median, so
    # the deform test rarely fired.  The clip + majority-inlier_frac
    # gate (in _maybe_pair) keep foreground/background borders from
    # false-firing on rigid scenes.
    deform = float(np.median(np.minimum(resid, 2.0 * float(resid_px)))) \
        if resid.size else float("inf")
    if inl.any():
        ctr = s[nbr[inl]]
        q = ctr.mean(axis=0) if query_xy is None \
            else np.asarray(query_xy, dtype=np.float64)
        rms = float(np.sqrt(np.mean(
            np.linalg.norm(ctr - q, axis=1) ** 2)))
        # estimator-noise factor from the actual neighbour scatter:
        # Var(rotation) ~= Var(log-scale) ~= sigma_e^2 * 0.5*tr(Sxx^-1)
        # (Sxx = centred inlier scatter).  Near-collinear/thin
        # neighbour sets blow up automatically (fail-closed).
        cen = ctr - ctr.mean(axis=0)
        sxx = cen.T @ cen
        det = float(sxx[0, 0] * sxx[1, 1] - sxx[0, 1] * sxx[1, 0])
        tr_max = float(sxx[0, 0] + sxx[1, 1])
        if det > 1e-12 * max(tr_max, 1e-30) ** 2:
            sigma_factor = float(np.sqrt(
                0.5 * tr_max / det))
        else:
            sigma_factor = float("inf")
    else:
        rms = 0.0
        sigma_factor = 0.0
    return ConsensusResult(affine=A, n_neighbors=int(nbr.size),
                           inlier_frac=frac, deform_px=deform,
                           used_local=True, nbr_rms_px=rms,
                           sigma_factor=sigma_factor,
                           n_inliers=int(inl.sum()),
                           resid_ss=float(np.sum(resid[inl] ** 2))
                           if inl.any() else 0.0)


def global_affine_loo(src_all, dst_all, exclude_idx: int, *,
                      resid_px: float = 3.0) -> ConsensusResult:
    """Independent global keyframe alignment excluding the query point."""
    s, d = _as_pts(src_all, "src_all"), _as_pts(dst_all, "dst_all")
    keep = np.ones(len(s), dtype=bool)
    keep[int(exclude_idx)] = False
    if int(keep.sum()) == 0:
        A = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        return ConsensusResult(affine=A, n_neighbors=0, inlier_frac=0.0,
                               deform_px=float("inf"), used_local=False)
    A, inl, resid = fit_affine_robust(s[keep], d[keep], resid_px=resid_px)
    frac = float(inl.mean()) if inl.size else 0.0
    deform = float(np.median(np.minimum(resid, 2.0 * float(resid_px)))) \
        if resid.size else float("inf")
    rms = 0.0
    if inl.any():
        kept_idx = np.nonzero(keep)[0]
        ctr = s[kept_idx[inl]]
        rms = float(np.sqrt(np.mean(
            np.linalg.norm(ctr - s[int(exclude_idx)], axis=1) ** 2)))
    return ConsensusResult(affine=A, n_neighbors=int(keep.sum()),
                           inlier_frac=frac, deform_px=deform,
                           used_local=False, nbr_rms_px=rms,
                           n_inliers=int(inl.sum()),
                           resid_ss=float(np.sum(resid[inl] ** 2))
                           if inl.any() else 0.0)


# ----------------------------------------------------------------- builder
@dataclass
class _Chain:
    point_id: int
    radius: float
    is_grid: bool
    kind: str
    last_row: TrackRow
    bad_streak: int = 0      # grid only: consecutive kf-inconsistent rows


def _det_parts(det) -> Tuple[float, float, float, str]:
    if hasattr(det, "x"):
        x, y = float(det.x), float(det.y)
        r = float(det.radius)
        kind = str(getattr(det, "kind", "harris"))
    else:
        x, y, r, kind = det
        x, y, r, kind = float(x), float(y), float(r), str(kind)
    if not (math.isfinite(x) and math.isfinite(y)
            and math.isfinite(r) and r > 0.0):
        raise ValueError("bad detection %r" % (det,))
    return x, y, r, kind


class SessionBuilder:
    """Assembles TrackRows + positive pairs keyframe by keyframe.

    Feed detections anchored at each keyframe plus, for chains
    propagated by the script's LK, their endpoints
    ``incoming[point_id] = (x, y, step_fb_err)`` (chain-max FB since
    the previous keyframe) and optional per-point ``photo_deltas``
    (mean |d log-lum| over the disk, PREVIOUS keyframe vs current
    frame — the pair being judged, not the chain anchor).
    Chains not fed are dropped (LK death).  Carried rows never pair.
    """

    def __init__(self, session_id: str,
                 instance_group: Optional[str] = None, *,
                 redetect_tol_frac: float = 0.35,
                 grid_redetect_tol_frac: float = 0.9,
                 redetect_tol_min: float = 2.5,
                 photo_delta_min: float = PHOTO_DELTA_MIN,
                 **kw):
        _reject_mask_kwargs(kw)
        self.session_id = str(session_id)
        self.instance_group = instance_group
        self.redetect_tol_frac = float(redetect_tol_frac)
        self.grid_redetect_tol_frac = float(grid_redetect_tol_frac)
        self.redetect_tol_min = float(redetect_tol_min)
        self.photo_delta_min = float(photo_delta_min)
        self._chains: Dict[int, _Chain] = {}
        self._rows: List[TrackRow] = []
        self._pairs: List[PairRecord] = []
        self._next_pid = 0
        self._last_frame: Optional[int] = None

    # -- internals -----------------------------------------------------
    def _anchor_row(self, frame_idx: int, x: float, y: float,
                    radius: float, is_grid: bool, kind: str) -> TrackRow:
        return TrackRow(session_id=self.session_id,
                        instance_group=self.instance_group,
                        frame=int(frame_idx), point_id=self._next_pid,
                        x=float(x), y=float(y), radius=float(radius),
                        independent_affine=IDENTITY_AFFINE,
                        step_fb_err=0.0, affine_keyframe_fb_err=0.0,
                        carried=False, is_grid=bool(is_grid),
                        kind=str(kind))

    def _global_loo_voters(self, src, dst, qidx: int,
                           voters: List[int], cache: dict
                           ) -> ConsensusResult:
        """Global alignment over the VOTER pool excluding ``qidx``
        (cached robust fit on voters, one LS refit on inliers)."""
        if not voters:
            return ConsensusResult(
                affine=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
                n_neighbors=0, inlier_frac=0.0,
                deform_px=float("inf"), used_local=False)
        vi = np.array(voters, dtype=int)
        if "inl" not in cache:
            _A, inl, _r = fit_affine_robust(src[vi], dst[vi],
                                            resid_px=3.0)
            cache["inl"] = set(vi[inl].tolist())
            cache["A"] = _A
        keep = [v for v in voters if v != qidx and v in cache["inl"]]
        if len(keep) >= 3:
            A = fit_affine_ls(src[keep], dst[keep])
        else:
            others = [v for v in voters if v != qidx]
            A = fit_affine_ls(src[others], dst[others]) \
                if others else cache["A"]
        others = [v for v in voters if v != qidx]
        rms = 0.0
        ss = 0.0
        nin = 0
        if others:
            resid = affine_residuals(A, src[others], dst[others])
            inl = resid <= 3.0
            frac = float(inl.mean())
            deform = float(np.median(np.minimum(resid, 6.0))) \
                if resid.size else float("inf")
            nin = int(inl.sum())
            ss = float(np.sum(resid[inl] ** 2)) if inl.any() else 0.0
            if inl.any():
                ctr = src[np.array(others, dtype=int)[inl]]
                rms = float(np.sqrt(np.mean(
                    np.linalg.norm(ctr - src[qidx], axis=1) ** 2)))
        else:
            frac, deform = 0.0, float("inf")
        return ConsensusResult(affine=A, n_neighbors=len(others),
                               inlier_frac=frac, deform_px=deform,
                               used_local=False, nbr_rms_px=rms,
                               n_inliers=nin, resid_ss=ss)

    def _consensus_for_fed(self, fed_pids, src, dst,
                           voter_ok: Sequence[bool]):
        """Per-chain ConsensusResult (local LOO, else global LOO).

        Only VOTER chains (re-detected this keyframe AND
        step_fb_err <= STEP_FB_MAX) may vote: carried or drifting
        endpoints must never corrupt a valid point's independent
        affine / deform / kf_err.  Every fed chain still RECEIVES a
        consensus (from the voter pool); the query point's own track
        is always excluded (leave-one-out)."""
        out: Dict[int, ConsensusResult] = {}
        if not fed_pids:
            return out
        voters = [i for i, ok in enumerate(voter_ok) if ok]
        tree = cKDTree(src[voters]) if voters else None
        glob_cache: dict = {}
        for i, pid in enumerate(fed_pids):
            local = None
            if tree is not None:
                r = float(self._chains[pid].radius)
                ball = tree.query_ball_point(
                    src[i], CONSENSUS_NEIGHBOR_MULT * r)
                nbr = np.array(sorted({voters[j] for j in ball
                                       if voters[j] != i}), dtype=int)
                if nbr.size:
                    dd = np.linalg.norm(src[nbr] - src[i], axis=1)
                    nbr = nbr[dd > 0.0]
                if nbr.size < CONSENSUS_MIN_NEIGHBORS and len(voters) > 1:
                    # [Audit] sparse voter fields (e.g. lattice
                    # spacing whose diagonals fall just outside 2r)
                    # must not silently demote every point to the
                    # global fallback, which _maybe_pair rejects:
                    # take the nearest voters instead - still local,
                    # still leave-one-out.
                    kk = min(len(voters),
                             CONSENSUS_MIN_NEIGHBORS + 3)
                    # [Audit C3] capped neighbourhood: an uncapped
                    # kNN let voters hundreds of px away masquerade
                    # as a LOCAL consensus (used_local=True).
                    _dd, idxs = tree.query(
                        src[i], k=kk, distance_upper_bound=4.0 * r)
                    nbr = np.array(sorted(
                        {voters[int(j)] for j in np.atleast_1d(idxs)
                         if int(j) < len(voters)
                         and voters[int(j)] != i}), dtype=int)
                local = _consensus_core(src, dst, nbr, resid_px=2.5,
                                        query_xy=src[i])
            out[pid] = local if local is not None else \
                self._global_loo_voters(src, dst, i, voters, glob_cache)
        return out

    # -- public --------------------------------------------------------
    def add_keyframe(self, frame_idx: int, detections,
                     incoming: Optional[Mapping[int, Tuple[float, float, float]]] = None,
                     photo_deltas: Optional[Mapping[int, float]] = None,
                     **kw) -> List[TrackRow]:
        _reject_mask_kwargs(kw)
        frame_idx = int(frame_idx)
        if self._last_frame is not None and frame_idx <= self._last_frame:
            raise ValueError("keyframe frames must strictly increase "
                             "(%r after %r)" % (frame_idx, self._last_frame))
        dets = [_det_parts(d) for d in detections]
        incoming = dict(incoming or {})
        photo_deltas = dict(photo_deltas or {})
        for pid, val in incoming.items():
            if int(pid) not in self._chains:
                raise ValueError("incoming point_id %r has no live chain"
                                 % (pid,))
            ex, ey, fb = (float(val[0]), float(val[1]), float(val[2]))
            if not (math.isfinite(ex) and math.isfinite(ey)
                    and math.isfinite(fb) and fb >= 0.0):
                raise ValueError("bad LK endpoint for point %r: %r"
                                 % (pid, val))
        # [Audit] _last_frame advances only AFTER all validation, so a
        # rejected call leaves the builder retryable at the same frame.
        self._last_frame = frame_idx
        fed_pids = sorted(int(p) for p in incoming)
        # chains the LK did not feed are dead
        for pid in [p for p in self._chains if p not in set(fed_pids)]:
            del self._chains[pid]

        # greedy re-detection matching (endpoint <-> detection),
        # SAME radius tier AND SAME kind only (a detection at one
        # tier/kind must never be stolen by a chain of another:
        # [Audit B5] a lost corner must not claim a grid lattice
        # node and thereby vote/count as re-detected).  KD-tree ball
        # queries per (tier, kind, tol) group give the in-tolerance
        # candidate set without an O(P x D) scan.
        cands = []
        if dets and fed_pids:
            det_xy = np.array([(dx, dy) for (dx, dy, _r, _k) in dets],
                              dtype=np.float64)
            by_tier: Dict[Tuple[float, str], List[int]] = {}
            for j, (_dx, _dy, dr, dk) in enumerate(dets):
                by_tier.setdefault((round(float(dr), 6), str(dk)),
                                   []).append(j)
            tier_trees = {rk: (cKDTree(det_xy[idxs]), idxs)
                          for rk, idxs in by_tier.items()}
            groups: Dict[Tuple[float, str, float],
                         List[Tuple[int, float, float]]] = {}
            for pid in fed_pids:
                ch = self._chains[pid]
                cr = float(ch.radius)
                _frac = self.grid_redetect_tol_frac if ch.is_grid \
                    else self.redetect_tol_frac
                tol = max(self.redetect_tol_min, _frac * cr)
                groups.setdefault((round(cr, 6), str(ch.kind), float(tol)),
                                  []).append(
                    (pid, float(incoming[pid][0]),
                     float(incoming[pid][1])))
            for (rk, ckind, tol), group in groups.items():
                tk = (rk, ckind)
                if tk not in tier_trees:
                    continue
                tree_r, idxs_r = tier_trees[tk]
                pts_q = np.array([(x, y) for (_p, x, y) in group])
                for gi, ball in enumerate(
                        tree_r.query_ball_point(pts_q, tol)):
                    pid, ex, ey = group[gi]
                    for jj in ball:
                        j = idxs_r[jj]
                        dx, dy = det_xy[j]
                        cands.append(
                            (float(math.hypot(dx - ex, dy - ey)),
                             pid, int(j)))
        cands.sort()
        claimed_det: Dict[int, int] = {}
        used_det = set()
        for _dist, pid, j in cands:
            if pid in claimed_det or j in used_det:
                continue
            claimed_det[pid] = j
            used_det.add(j)

        # consensus affines over fed chains (prev row -> endpoint)
        src = np.array([(self._chains[p].last_row.x,
                         self._chains[p].last_row.y) for p in fed_pids],
                       dtype=np.float64).reshape(-1, 2)
        dst = np.array([(incoming[p][0], incoming[p][1])
                        for p in fed_pids],
                       dtype=np.float64).reshape(-1, 2)
        # consensus voters: re-detected NON-GRID chains with clean
        # step-FB.  Carried / high-FB chains receive a consensus but
        # never vote, and GRID chains never vote at all [Audit C2]:
        # on flat interiors LK returns ~zero flow with ~zero FB
        # error, which would let meaningless endpoints validate
        # each other.  Grid points are judged by voter consensus.
        voter_ok = [(not self._chains[pid].is_grid
                     and pid in claimed_det
                     and float(incoming[pid][2]) <= STEP_FB_MAX)
                    for pid in fed_pids]
        cons = self._consensus_for_fed(fed_pids, src, dst, voter_ok) \
            if fed_pids else {}
        # pooled endpoint-noise estimate for adaptive geom floors
        # (rigid fits only - see _pooled_noise_sigma).
        noise_sigma = _pooled_noise_sigma(list(cons.values()))

        new_rows: List[TrackRow] = []
        for i, pid in enumerate(fed_pids):
            chain = self._chains[pid]
            prev_row = chain.last_row
            ex, ey, fb = incoming[pid]
            cres = cons[pid]
            A = cres.affine
            if chain.is_grid:
                # [Audit C2] grid chains emit the LK ENDPOINT and
                # are non-carried on clean step-FB alone - requiring
                # a fixed lattice node within tol dropped ~75% of
                # endpoints (hit area at r=8/16), so consecutive
                # non-carried grid rows were rare.  A nearby node is
                # still CONSUMED via the wider grid tol (claim) so
                # duplicate chains don't pile up; the position/
                # consistency of the row is judged at the endpoint
                # under NON-GRID voter consensus (grid never votes),
                # which is also the flat-area guard: zero-flow LK
                # on flat interiors fails kf_err under real motion.
                row_x, row_y = float(ex), float(ey)
                carried = bool(float(fb) > STEP_FB_MAX)
            elif pid in claimed_det:
                dx, dy, _dr, _dk = dets[claimed_det[pid]]
                row_x, row_y, carried = float(dx), float(dy), False
            else:
                row_x, row_y, carried = float(ex), float(ey), True
            # kf consistency is evaluated at the EMITTED point (the
            # position downstream actually uses), under the voter
            # consensus affine - never the point's own track.
            Ainv = invert_affine(A)
            if Ainv is None:
                kf_err = float("inf")
            else:
                back = apply_affine(Ainv, np.array([[row_x, row_y]]))[0]
                kf_err = float(np.linalg.norm(
                    back - np.array([prev_row.x, prev_row.y])))
            if chain.is_grid:
                # [Part 1.3a] a grid row is only as good as its
                # consensus consistency: zero-flow LK on flat
                # interiors has step_fb ~ 0 but fails kf_err under
                # real motion.  Such rows go carried, and
                # GRID_MAX_BAD_STREAK consecutive bad rows RETIRE
                # the chain (row suppressed, chain dropped) so
                # flat chains don't linger forever.  Valid interior
                # tracks keep kf_err small under voter consensus
                # (local or global - see _maybe_pair) and survive.
                bad = bool(float(fb) > STEP_FB_MAX
                           or kf_err > AFFINE_KF_FB_MAX)
                chain.bad_streak = chain.bad_streak + 1 if bad else 0
                carried = bool(carried or bad)
                if chain.bad_streak >= GRID_MAX_BAD_STREAK:
                    del self._chains[pid]
                    continue
            row = TrackRow(
                session_id=self.session_id,
                instance_group=self.instance_group,
                frame=frame_idx, point_id=pid, x=row_x, y=row_y,
                radius=chain.radius,
                independent_affine=tuple(float(v) for v in A.ravel()),
                step_fb_err=float(fb), affine_keyframe_fb_err=kf_err,
                carried=carried, is_grid=chain.is_grid, kind=chain.kind)
            new_rows.append(row)
            self._maybe_pair(prev_row, row, cres,
                             float(photo_deltas.get(pid, 0.0)),
                             noise_sigma_px=noise_sigma)
            chain.last_row = row

        for j, (dx, dy, dr, dk) in enumerate(dets):
            if j in used_det:
                continue
            row = self._anchor_row(frame_idx, dx, dy, dr,
                                   dk == "grid", dk)
            self._next_pid += 1
            self._chains[row.point_id] = _Chain(
                point_id=row.point_id, radius=dr,
                is_grid=(dk == "grid"), kind=dk, last_row=row)
            new_rows.append(row)

        self._rows.extend(new_rows)
        return new_rows

    def _maybe_pair(self, prev_row: TrackRow, row: TrackRow,
                    cres: ConsensusResult, photo_delta: float,
                    noise_sigma_px: float = 0.0) -> None:
        if prev_row.carried or row.carried:
            return
        if row.step_fb_err > STEP_FB_MAX:
            return
        if row.affine_keyframe_fb_err > AFFINE_KF_FB_MAX:
            return
        local_ok = (cres.used_local
                    and cres.n_neighbors >= CONSENSUS_MIN_NEIGHBORS
                    and cres.inlier_frac >= CONSENSUS_MIN_INLIER_FRAC)
        if not local_ok and row.is_grid:
            # [Part 1.3a] valid FLAT-INTERIOR grid tracks have no
            # Harris voters within 4r, so no LOCAL consensus exists;
            # they may still pair when the GLOBAL voter consensus
            # (harris-only voters, grid never votes) certifies the
            # motion: majority inliers + the kf_err gate above
            # applied at the emitted endpoint.  Harris chains keep
            # the strict local requirement.
            local_ok = bool(cres.n_neighbors >= CONSENSUS_MIN_NEIGHBORS
                            and cres.n_inliers >= 3
                            and cres.inlier_frac
                            >= CONSENSUS_MIN_INLIER_FRAC)
        if not local_ok:
            return
        A = np.array(row.independent_affine,
                     dtype=np.float64).reshape(2, 3)
        geom = geometric_change_metrics(A, cres.deform_px,
                                        cres.sigma_factor,
                                        noise_sigma_px=noise_sigma_px,
                                        n_inliers=cres.n_inliers,
                                        resid_ss=cres.resid_ss)
        photo_change = bool(photo_delta >= self.photo_delta_min)
        channels = positive_channels(geom.changed, photo_change)
        if not channels:
            return
        self._pairs.append(PairRecord(
            session_id=self.session_id,
            instance_group=self.instance_group,
            point_id=row.point_id,
            frame_a=prev_row.frame, frame_b=row.frame,
            x_a=prev_row.x, y_a=prev_row.y, x_b=row.x, y_b=row.y,
            radius=row.radius, is_grid=row.is_grid, kind=row.kind,
            channels=channels, step_fb_err=row.step_fb_err,
            affine_keyframe_fb_err=row.affine_keyframe_fb_err,
            geometric_change=bool(geom.changed),
            photometric_change=photo_change,
            photo_delta=float(photo_delta),
            use_for_identity=self.instance_group is not None,
            use_for_view_spread=True))

    def finalize(self) -> Tuple[List[TrackRow], List[PairRecord]]:
        return list(self._rows), list(self._pairs)

    @property
    def rows(self) -> List[TrackRow]:
        return list(self._rows)

    @property
    def pairs(self) -> List[PairRecord]:
        return list(self._pairs)


# ------------------------------------------------------------- diagnostics
def support_count(rows: Sequence[TrackRow],
                  session_id: Optional[str] = None) -> int:
    """Detected (non-carried) rows only: carried never counts."""
    return sum(1 for r in rows if not r.carried
               and (session_id is None or r.session_id == session_id))


def channel_yield(pairs: Sequence[PairRecord],
                  session_ids: Optional[Sequence[str]] = None
                  ) -> Dict[Tuple[str, str], int]:
    """Per (session, channel) positive counts, zeros included."""
    if session_ids is None:
        session_ids = sorted({p.session_id for p in pairs})
    counts = {(s, c): 0 for s in session_ids for c in CHANNELS}
    for p in pairs:
        for c in p.channels:
            counts[(p.session_id, c)] = \
                counts.get((p.session_id, c), 0) + 1
    return counts


def median_channel_yield(pairs: Sequence[PairRecord],
                         session_ids: Sequence[str]) -> Dict[str, float]:
    counts = channel_yield(pairs, session_ids)
    return {c: float(np.median([counts.get((s, c), 0)
                                 for s in session_ids]))
            for c in CHANNELS}


@dataclass(frozen=True)
class YieldReport:
    sessions: Tuple[str, ...]
    counts: Dict[Tuple[str, str], int]
    medians: Dict[str, float]


def yield_report(pairs: Sequence[PairRecord],
                 session_ids: Sequence[str]) -> YieldReport:
    sessions = tuple(session_ids)
    return YieldReport(sessions=sessions,
                       counts=channel_yield(pairs, sessions),
                       medians=median_channel_yield(pairs, sessions))


# ------------------------------------------------------------------- splits
def assign_splits(metas: Sequence[Tuple[str, Optional[str]]],
                  smoke_sessions: Sequence[str] = (),
                  sizes: Optional[Mapping[str, int]] = None
                  ) -> Dict[str, str]:
    """session_id -> "fit"|"dev"|"test", split BY INSTANCE_GROUP.

    All sessions of one instance_group share a split (no group ever
    spans splits - checked by ``assert_split_hygiene``).  Each group
    is assigned by a STABLE hash of its ID (md5): non-smoke groups
    over (fit, dev, test), smoke groups over (fit, dev) only - smoke
    clips are NEVER test.  [Audit] the hash (vs sorted rotation)
    means adding/removing groups never moves existing assignments.
    A group containing any smoke session is treated as smoke.
    Unlabelled sessions are always fit (identity-excluded by
    construction; operators must not pool clips of test animals as
    unlabelled - that leakage is not detectable from metadata)."""
    out: Dict[str, str] = {}
    smoke = set(smoke_sessions or ())
    groups: Dict[str, List[str]] = {}
    for s, g in metas:
        if g is None:
            out[s] = "fit"
        else:
            groups.setdefault(g, []).append(s)
    def _hash_idx(group: str, n: int) -> int:
        return int(hashlib.md5(group.encode("utf-8"))
                   .hexdigest()[:8], 16) % n

    smoke_groups = {g for g, ss in groups.items()
                    if any(s in smoke for s in ss)}
    if sizes is not None:
        #: [1C.1 balanced FIT] greedy by group pair-count: largest
        #: groups first (deterministic tie-break on group id) into
        #: the currently lightest eligible split.  The md5 hash path
        #: (default, sizes=None) can strand a single tiny clip as
        #: the whole FIT split (the cat5-only FIT imbalance); with
        #: sizes known the splits balance by mined-pair mass instead
        #: of relying on manual --split-override.  Unlabelled
        #: sessions pre-load the fit total (they are fit-only).
        # NOTE: the sizes path trades the hash path's add-one-group
        # stability for balance -- callers opt in explicitly.
        totals = {"fit": 0, "dev": 0, "test": 0}
        for s, g in metas:
            if g is None:
                totals["fit"] += int(sizes.get(s, 0))
        gsize = {g: sum(int(sizes.get(s, 0)) for s in ss)
                 for g, ss in groups.items()}
        #: smoke groups first: they may only take fit/dev, so dealing
        #: them before the open groups keeps "test" reachable for the
        #: remaining groups instead of stranding it empty.
        _order = sorted(groups, key=lambda gg: (gg not in smoke_groups,
                                                -gsize[gg], gg))
        for g in _order:
            eligible = ("fit", "dev") if g in smoke_groups \
                else ("fit", "dev", "test")
            split = min(eligible,
                        key=lambda sp: (totals[sp], eligible.index(sp)))
            totals[split] += gsize[g]
            for s in groups[g]:
                out[s] = split
        return out
    for g, ss in groups.items():
        if g in smoke_groups:
            split = ("fit", "dev")[_hash_idx(g, 2)]
        else:
            split = ("fit", "dev", "test")[_hash_idx(g, 3)]
        for s in ss:
            out[s] = split
    return out


def assert_split_hygiene(pairs: Sequence[PairRecord],
                         split_map: Mapping[str, str],
                         smoke_sessions: Sequence[str] = ()) -> None:
    """Fail-closed split hygiene over mined pairs:
    unlabelled sessions are fit-only and never carry identity
    weight; smoke sessions never sit in test; every instance_group
    is disjoint across splits (zero group overlap)."""
    smoke = set(smoke_sessions or ())
    group_splits: Dict[str, set] = {}
    for p in pairs:
        split = split_map.get(p.session_id)
        if split is None:
            raise AssertionError(
                "session %r missing from split_map" % (p.session_id,))
        if p.instance_group is None:
            if split != "fit":
                raise AssertionError(
                    "unlabelled session %r assigned to %r (fit-only)"
                    % (p.session_id, split))
            if p.use_for_identity:
                raise AssertionError(
                    "unlabelled pair (session %r, point %r) claims "
                    "identity weight" % (p.session_id, p.point_id))
            continue
        if p.session_id in smoke and split == "test":
            raise AssertionError(
                "smoke session %r assigned to test (smoke clips are "
                "excluded from test)" % (p.session_id,))
        group_splits.setdefault(p.instance_group, set()).add(split)
    for g, splits in sorted(group_splits.items()):
        if len(splits) > 1:
            raise AssertionError(
                "instance_group %r spans splits %s (must be disjoint)"
                % (g, sorted(splits)))


def assert_session_hygiene(metas: Sequence[Tuple[str, Optional[str]]],
                           split_map: Mapping[str, str],
                           smoke_sessions: Sequence[str] = ()) -> None:
    """Fail-closed split hygiene over ALL session metadata (not just
    sessions that happen to have pairs).  [Audit] zero-pair /
    globals-only sessions must not slip past unchecked: every meta
    session must appear in split_map exactly once, groups disjoint,
    smoke never test, unlabelled fit-only."""
    smoke = set(smoke_sessions or ())
    group_splits: Dict[str, set] = {}
    seen = set()
    for s, g in metas:
        if s in seen:
            raise AssertionError("duplicate session %r in metas" % (s,))
        seen.add(s)
        split = split_map.get(s)
        if split is None:
            raise AssertionError("session %r missing from split_map"
                                 % (s,))
        if g is None:
            if split != "fit":
                raise AssertionError(
                    "unlabelled session %r assigned to %r (fit-only)"
                    % (s, split))
            continue
        if s in smoke and split == "test":
            raise AssertionError(
                "smoke session %r assigned to test (smoke clips are "
                "excluded from test)" % (s,))
        group_splits.setdefault(g, set()).add(split)
    for g, splits in sorted(group_splits.items()):
        if len(splits) > 1:
            raise AssertionError(
                "instance_group %r spans splits %s (must be disjoint)"
                % (g, sorted(splits)))

```
