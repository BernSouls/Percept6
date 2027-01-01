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
