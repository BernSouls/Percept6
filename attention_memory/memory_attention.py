"""[Build Z6] Memory-verified attention: multi-cue verification
against a pose-safe keyframe bank.

Extracted from the Z5 single-channel checks that used to live in
``p6ext/runner.py`` (median STRUCTURE cosine vs one frozen seeded
reference, thresholds 0.66/0.50).  Z6 replaces that with:

* Independent per-cue scores -- COLOUR, SURFACE, BOUNDARY,
  STRUCTURE (median cosine over greedy proximity-matched place
  pairs) plus COVERAGE (Dice overlap of the two anchor sets at the
  enrollment support radius).  A cue that cannot be measured
  abstains as ``None``; it never votes 0.0.
* An inspectable combine rule calibrated offline (<1 s) on the
  saved cat1+cat5 Z5 traces over the 90 healthy coast decision
  points plus the cat5 t238/t239 false lock:

      relax  iff  median(cues) < tau_relax_median
               or (mean(cues) < tau_relax_mean and >= 2 cues
                   below their warn floors)
      veto   iff  median(cues) < tau_veto_median
               or (mean(cues) < tau_veto_mean and >= 2 cues
                   below their warn floors)

  Calibration result (see docs/verification/xray_z6/findings.md):
  on those decision points the Z5 STRUCTURE-only < 0.66 rule
  false-relaxes 14/90 healthy coast points (healthy STRUCTURE
  dips to 0.40 while the wrong lock's pre-build STRUCTURE is
  0.646 -- the advertised 0.014 margin), whereas the multi-cue
  rule false-relaxes 0/90 and still catches the wrong lock at
  the t239 gate (first gate scoring the wrong build; median
  0.61 vs healthy-coast median floor 0.63).  The median makes a
  single corrupted cue unable to move the decision either way
  (verified cue-by-cue on trace points); the mean+corroboration
  clause restores sensitivity when the corrupted cue was the
  already-weakest one.  STRUCTURE abstains when the candidate /
  reference descriptor regimes differ (gated vs ungated build):
  comparing across regimes would fabricate a mismatch.
* A bounded keyframe bank (``max_keyframes``, slot 0 = anchor
  frozen from the first verified motion-seeded build, never
  overwritten).  Further keyframes are admitted only when the
  candidate verifies clearly against the existing bank AND is
  sufficiently distinct in layout (fraction of candidate anchors
  with no bank anchor within one support radius).  Verification
  scores against every bank entry and keeps the best, so a
  genuine pose change holding its own keyframe keeps holding;
  a slot-0 floor stops a poisoned entry from vouching alone.
  Unverified sway/drift frames (cat5 t193-203: median ~0.73-0.79
  vs slot 0, distinctness ~0.00 by candidate anchors) fail both
  bars and never enter.

All thresholds live in :class:`AttentionConfig`; this module has
no knowledge of videos, coordinates, or runner state beyond the
place-map snapshots it is handed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover - scipy is a hard dep elsewhere
    cKDTree = None  # type: ignore[assignment]

DESCRIPTOR_CUES: Tuple[str, ...] = ("COLOUR", "SURFACE", "BOUNDARY",
                                    "STRUCTURE")
ALL_CUES: Tuple[str, ...] = DESCRIPTOR_CUES + ("COVERAGE",)
_CUE_ATTR = {"COLOUR": "colour", "SURFACE": "surface",
             "BOUNDARY": "boundary", "STRUCTURE": "structure"}


class SnapshotError(ValueError):
    """A place map could not be snapshotted (typed, expected)."""


@dataclass(frozen=True)
class AttentionConfig:
    """Every knob of the memory-attention rule (Z5 literals retired
    to here: relax 0.66 -> tau_relax_median, veto 0.50 ->
    tau_veto_median, coast horizon 90 stays a runner gate-age
    concern, pair floor 8 -> min_pairs)."""
    min_places: int = 8
    min_pairs: int = 8
    coast_horizon_calls: int = 90
    min_cues: int = 3
    tau_relax_median: float = 0.62
    tau_relax_mean: float = 0.645
    # [Build Z7b] half-width of the borderline abstain band around
    # tau_relax_median: entry medians inside
    # [tau_relax_median - abstain_band, tau_relax_median + abstain_band]
    # abstain ("borderline_band") instead of knife-edge relaxing or
    # blindly holding.  Default 0.0 = disabled (Z6 contract preserved
    # bit-for-bit); the runner enables 0.04.  Width evidence (Z7a
    # traces, slot-0-relative): healthy-hold minima cat1 0.706 /
    # cat5 0.655, historical wrong-pm point 0.61; untouched cat3 was
    # NOT used to tune this (its 0.607 minimum is a check, not a fit).
    abstain_band: float = 0.0
    # [Build Z7f] bottom-up information-content floor for slot-0
    # freezing: freeze_anchor defers (returns False, counted on
    # MemoryAttention.deferred_low_info) while the candidate gated
    # build's snapshot_richness is below this floor, instead of
    # permanently locking slot 0 onto the first gated build even
    # when it spans a flat, low-information uniform surface.
    # Default 0.0 = disabled (Z6/Z7e contract preserved bit-for-bit:
    # richness is below 0.0 never); the live runner opts in.
    # Threshold evidence (fitted on synthetic archetypes + cat1/
    # cat5 gated builds ONLY; cat3/white measured afterwards as
    # untouched checks): with the audit-revised metric (stripped
    # COLOUR MAD + local BOUNDARY variation) accepted freeze
    # builds score cat1 t41 3.43 / cat5 t5 3.24; full gated-series
    # minima 2.86 (cat1) / 2.44 (cat5).  The runner floor sits
    # between the textured-flat synthetic archetype and the
    # weakest gated cat build (see tests for the archetype values
    # under this metric).
    freeze_min_info: float = 0.0
    # [Build Z7f audit revision] provisional warm-up: when the
    # floor is enabled, slot 0 freezes only after this many
    # CONSECUTIVE gated, richness-clearing frames whose stripped-
    # COLOUR prototypes stay within freeze_proto_gate of the
    # streak's first frame (common-fate/fg coherence proxy from
    # existing mats).  A low-info gated frame or a prototype jump
    # restarts the streak.  [Build Z7g bug #5] an UNGATED frame
    # also resets it (note_ungated_frame, called by the runner):
    # Z7f's neutral ungated handling let non-consecutive gated
    # builds complete the streak.  Inert when freeze_min_info == 0
    # (legacy).
    # Consecutive-frame prototype distances on cat1/cat5 gated
    # series: median ~0.9, p90 ~4-5, max 13.7 -- gate 15.0 sits
    # just above the genuine-motion max.
    freeze_warmup_frames: int = 3
    freeze_proto_gate: float = 15.0
    # [Build Z8d L7] pre-pop enclosure-contrast floor for slot-0
    # freezing: when > 0, freeze_anchor additionally defers while
    # the same-frame enclosure contrast at the candidate snapshot
    # anchors (median enc_map at anchors minus frame-border
    # median, measured by the RUNNER on the current frame -- never
    # a stale t-1 map, never an F-mask enc-delta that cannot exist
    # before the first pop) is below this floor.  Default 0.0 =
    # disabled (legacy bit-for-bit); the live runner opts in at
    # 0.05, calibrated from measured freeze-attempt contrasts:
    # cat1 attempts 0.063-0.161 (its gated-snapshot contrast p50
    # is ~0.01, so any floor >= ~0.1 would block slot 0
    # indefinitely), cat5 >= 0.318, cat3 >= 0.485, white >= 0.912.
    # The witness only ever DEFERS (streak reset, counted on
    # deferred_low_enc); it never loosens the richness floor or
    # the gating/warm-up guards, and an unmeasured contrast
    # (None) never defers.
    freeze_min_enc_contrast: float = 0.0
    # [L7 completion; Part 4 split] the fg-motion enclosure rescue
    # and the 10-frame provisional revocation (note_slot0_verdict)
    # are UNCONDITIONAL.  The border-fraction deferral and the
    # periodic-regularity (``median_reg``/L5c) deferral are DELETED:
    # both blocked legitimate freezes (border-touching subjects;
    # tabby fur rating 0.99 periodic).
    tau_veto_median: float = 0.55
    tau_veto_mean: float = 0.60
    min_low_cues: int = 2
    warn_floors: Tuple[Tuple[str, float], ...] = (
        ("COLOUR", 0.80), ("SURFACE", 0.70), ("BOUNDARY", 0.60),
        ("STRUCTURE", 0.55), ("COVERAGE", 0.62))
    slot0_floor_median: float = 0.50
    nonanchor_hold_median: float = 0.72
    # keyframe bank
    max_keyframes: int = 5
    admit_median_min: float = 0.80
    admit_mean_min: float = 0.78
    admit_slot0_median_min: float = 0.65
    admit_distinct_min: float = 0.15
    # memory-verified region expansion (defect-2 repair)
    expand_min_median: float = 0.60
    expand_pair_structure_min: float = 0.30


@dataclass
class PlaceSnapshot:
    anchors: np.ndarray                      # (n, 2) float64
    mats: Dict[str, np.ndarray]              # cue -> (n, d) float64
    support_radius: float
    gated: bool
    #: [L11] optional per-anchor anisotropy side-car, row-aligned
    #: with ``anchors``: ``(theta, var_across, var_along, dim)`` or
    #: None per row.  Metadata ONLY -- never part of any descriptor
    #: matrix; None (the default) leaves scoring bit-identical.
    aniso_meta: Optional[Sequence[Optional[Tuple[float, float, float,
                                                  int]]]] = None

    @property
    def n(self) -> int:
        return int(self.anchors.shape[0])


@dataclass
class PairScore:
    cue_scores: Dict[str, Optional[float]]
    n_matched: int
    median: Optional[float]
    mean: Optional[float]
    cand_idx: np.ndarray                     # matched candidate rows
    ref_idx: np.ndarray                      # matched reference rows
    structure_cos: Optional[np.ndarray]      # aligned with pairs
    regime_guarded: bool


@dataclass
class AttentionVerdict:
    action: str                              # hold|relax|veto|abstain
    combined_score: Optional[float]          # mean over available cues
    median_score: Optional[float]
    cue_scores: Dict[str, Optional[float]] = field(default_factory=dict)
    n_matched: int = 0
    active_kf_count: int = 0
    best_kf: Optional[int] = None
    slot0_median: Optional[float] = None
    regime_guarded: bool = False  # True only on regime_mismatch abstain (see score_against)
    reason: str = ""


def snapshot_from_pm(pm, gated: bool,
                     cfg: AttentionConfig) -> PlaceSnapshot:
    """Snapshot (anchors, per-cue readout matrices, support) from a
    place map.  Raises :class:`SnapshotError` with a typed reason on
    any shape/alignment problem (stub maps included); unexpected
    errors propagate so real bugs fail loudly."""
    try:
        anchors = np.asarray([tuple(map(float, p.anchor))
                              for p in pm.places], float)
    except (AttributeError, TypeError, ValueError, IndexError) as e:
        raise SnapshotError(f"anchors_unreadable:{e}") from e
    if anchors.ndim != 2 or anchors.shape[1:] != (2,) \
            or len(anchors) < cfg.min_places:
        raise SnapshotError("anchors_bad_shape")
    if not np.isfinite(anchors).all():
        raise SnapshotError("anchors_nonfinite")
    mats: Dict[str, np.ndarray] = {}
    for cue in DESCRIPTOR_CUES:
        attr = _CUE_ATTR[cue]
        try:
            readouts = pm.readouts
            mat = np.asarray([tuple(map(float, getattr(r, attr)))
                              for r in readouts], float)
        except (AttributeError, TypeError, ValueError, IndexError) as e:
            raise SnapshotError(f"readout_{attr}_unreadable:{e}") from e
        if mat.ndim != 2 or mat.shape[0] != len(anchors) \
                or mat.shape[1] < 1:
            raise SnapshotError(f"readout_{attr}_bad_shape")
        if not np.isfinite(mat).all():
            raise SnapshotError(f"readout_{attr}_nonfinite")
        mats[cue] = mat
    sup = float(getattr(pm, "support_radius", 0.0) or 0.0)
    return PlaceSnapshot(anchors=anchors, mats=mats,
                         support_radius=sup, gated=bool(gated))


def try_snapshot(pm, gated: bool,
                 cfg: AttentionConfig) -> Optional[PlaceSnapshot]:
    """Snapshot or None (abstain) on expected shape problems only."""
    if pm is None:
        return None
    try:
        return snapshot_from_pm(pm, gated, cfg)
    except SnapshotError:
        return None


def _aniso_params(meta):
    """[L11] Validate one anisotropy side-car tuple
    ``(theta, var_across, var_along, dim)`` (``theta`` = NORMAL
    angle; ``n = (cos, sin)``, ``t = (-sin, cos)``).  Returns
    ``((nx, ny), (tx, ty), ratio)`` or None (isotropic fallback:
    missing/malformed, non-finite or negative variance, ``dim``
    not in (1, 2)).  ``ratio = 1/sqrt(10)`` for dim 1, else
    ``clip(sqrt(var_across / max(eps, var_along)), 1/sqrt(10), 1.0)``
    -- the lower clamp matches the dim-1 ratio so a degenerate
    ``var_across = 0`` corner cannot claim a 1000x discount; the
    same law as ``p6ext.deform._aniso_params``."""
    if meta is None:
        return None
    try:
        theta, var_across, var_along, dim = meta
    except (TypeError, ValueError):
        return None
    if isinstance(dim, bool) or dim not in (1, 2):
        return None
    # [p6ext audit] bools are ints: float(True) == 1.0 would pass
    # the finite/variance guards below as a degenerate angle of 1.
    if isinstance(theta, bool) or isinstance(var_across, bool) \
            or isinstance(var_along, bool):
        return None
    try:
        theta = float(theta)
        var_across = float(var_across)
        var_along = float(var_along)
    except (TypeError, ValueError):
        return None
    if not all(np.isfinite(v) for v in (theta, var_across, var_along)):
        return None
    if var_across < 0.0 or var_along < 0.0:
        return None
    if dim == 1:
        ratio = 1.0 / np.sqrt(10.0)
    else:
        ratio = min(1.0, max(1.0 / np.sqrt(10.0), float(np.sqrt(
            var_across / max(1e-12, var_along)))))
    c, s = float(np.cos(theta)), float(np.sin(theta))
    return ((c, s), (-s, c), float(ratio))


def _aniso_distance(delta, meta):
    """[L11] Anisotropic displacement magnitude in PIXEL units:
    ``sqrt(d_n^2 + (ratio*d_t)^2)`` for displacement ``delta``.
    No sigma normalisation: a huge ``var_across`` must not shrink
    a real displacement toward zero.  Without valid metadata the
    Euclidean length is returned."""
    prm = _aniso_params(meta)
    if prm is None:
        return float(np.linalg.norm(delta))
    (nx, ny), (tx, ty), ratio = prm
    dn = float(delta[0]) * nx + float(delta[1]) * ny
    dt = float(delta[0]) * tx + float(delta[1]) * ty
    return float(np.sqrt(dn * dn + (ratio * dt) ** 2))


def _greedy_pairs(ref_a: np.ndarray, cand_a: np.ndarray,
                  radius: float,
                  aniso_meta=None,
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """Greedy one-to-one proximity matching (ascending distance,
    deterministic tie-break), vectorised via KD-tree ball query.

    [L11; Part 4 sole path] With ``aniso_meta``
    (row-aligned with ``ref_a``, in the ref frame), the sort
    distance of a pair is the pixel-unit anisotropic distance
    ``d_tilde`` instead of the Euclidean one.  The KD-tree ball
    radius is unchanged (``d_tilde <= euclid``, so
    ``{euclid <= r} ⊆ {d_tilde <= r}``: the unchanged Euclidean
    ball is a SUBSET of the anisotropic gate -- it drops long
    along-axis pairs where ``d_tilde <= r < euclid``, an accepted
    recall trade for the pixel-unit discount) and the (distance,
    i, j) sort/tie-break is unchanged."""
    if cKDTree is not None:
        ref_tree = cKDTree(ref_a)
        cand_tree = cKDTree(cand_a)
        raw = ref_tree.query_ball_tree(cand_tree, radius)
        cand_pairs = []
        for i, js in enumerate(raw):
            for j in js:
                cand_pairs.append(
                    (float(np.linalg.norm(ref_a[i] - cand_a[j])), i, j))
    else:  # pragma: no cover - scipy present in this repo
        d = np.linalg.norm(ref_a[:, None, :] - cand_a[None, :, :], axis=2)
        ii, jj = np.where(d <= radius)
        cand_pairs = [(float(d[i, j]), int(i), int(j))
                      for i, j in zip(ii, jj)]
    if aniso_meta is not None:  # [Part 4] meta presence is the switch
        _metas = list(aniso_meta)
        cand_pairs = [
            ((_aniso_distance(cand_a[j] - ref_a[i],
                               _metas[i] if i < len(_metas) else None)
              if _aniso_params(_metas[i] if i < len(_metas) else None)
              is not None else _dist),
             i, j)
            for _dist, i, j in cand_pairs]
    cand_pairs.sort()
    used_r, used_c = set(), set()
    ri, ci = [], []
    for _dist, i, j in cand_pairs:
        if i in used_r or j in used_c:
            continue
        used_r.add(i)
        used_c.add(j)
        ri.append(i)
        ci.append(j)
    return (np.asarray(ri, int), np.asarray(ci, int))


def _median_cosine(ref_m: np.ndarray, cand_m: np.ndarray,
                   ri: np.ndarray, ci: np.ndarray,
                   min_pairs: int,
                   use_cols: Optional[slice] = None,
                   pair_valid: Optional[np.ndarray] = None
                   ) -> Tuple[Optional[float],
                              Optional[np.ndarray]]:
    a = ref_m[ri]
    b = cand_m[ci]
    if use_cols is not None:
        a = a[:, use_cols]
        b = b[:, use_cols]
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    ok = (na > 0) & (nb > 0)
    if pair_valid is not None:
        ok = ok & np.asarray(pair_valid, bool)
    cos = np.full(len(ri), np.nan)
    if ok.any():
        cos[ok] = np.einsum("ij,ij->i", a[ok], b[ok]) / (na[ok] * nb[ok])
    if int(ok.sum()) < min_pairs:
        return None, cos
    return float(np.median(cos[ok])), cos


def _colour_pair_valid(ref_m: np.ndarray, cand_m: np.ndarray,
                       ri: np.ndarray, ci: np.ndarray) -> np.ndarray:
    """[Build Z7f audit fix] per-pair validity for COLOUR v2 cosine.

    The 8-slot COLOUR descriptor ends with metadata (slot 6 =
    confidence, slot 7 = abstain flag): scoring all 8 dims made
    two abstained places (identical flag vectors) and two neutral
    achromatic surfaces (black vs white, both ~zero chroma) score
    cosine +1.000 -- perfect agreement harvested from absence of
    evidence.  A pair counts only when BOTH patches actually
    measured colour (slot 7 < 0.5 abstain flag clear, slot 6 >=
    0.2 confidence) AND both are chromatic enough for a direction
    to exist (||(a*, b*)|| >= 3 Lab on the first pooled pair).
    Cosine itself is computed on slots :6 by the caller.  Mats
    without the v2 metadata tail (< 8 dims, legacy stubs) pass
    every pair -- no evidence was ever claimed there.
    [Phase A] this helper is v2-layout-only: the production v1
    COLOUR (61 dims) has NO conf/abstain slots -- slots 6/7 there
    are sector-3 (a*, b*), and every v1 row is a measured Lab
    mean (there is no abstained-row concept).  Mats of any width
    other than exactly 8 therefore pass every pair; the old
    `< 8` guard wrongly filtered v1-width mats on sector-3 Lab
    values whenever a caller reached this helper directly.

    [Build Z7g bug #1 fix] the chroma-existence test now also
    accepts a genuinely chromatic OUTER ring (slots 2:4) when the
    inner patch is neutral: a place centred on a grey surface
    next to a vivid coloured boundary carries real colour
    evidence in its outer ring, and the inner-only test dropped
    those pairs wholesale.  Neutral-on-neutral pairs (both rings
    achromatic, e.g. black vs white) still abstain."""
    a = ref_m[ri]
    b = cand_m[ci]
    # [p6ext audit] guard BOTH mats: a short/degenerate candidate
    # mat raised IndexError on b[:, 7] instead of passing pairs.
    # [Phase A] exactly-8 only (see docstring): wider mats (v1
    # 61-dim) have no metadata tail to test.
    if a.ndim != 2 or a.shape[1] != 8 or b.ndim != 2 or b.shape[1] != 8:
        return np.ones(len(ri), bool)
    ok = (a[:, 7] < 0.5) & (b[:, 7] < 0.5) \
        & (a[:, 6] >= 0.2) & (b[:, 6] >= 0.2) \
        & (np.maximum(np.hypot(a[:, 0], a[:, 1]),
                      np.hypot(a[:, 2], a[:, 3])) >= 3.0) \
        & (np.maximum(np.hypot(b[:, 0], b[:, 1]),
                      np.hypot(b[:, 2], b[:, 3])) >= 3.0)
    return ok


def score_against(ref: PlaceSnapshot, cand: PlaceSnapshot,
                  cfg: AttentionConfig) -> PairScore:
    """Score ``cand`` against one bank entry.  Abstentions are
    honest ``None`` per cue (never 0.0).

    [Build Z7a hygiene] ``regime_guarded`` (STRUCTURE abstains when
    the two snapshots' gated regimes differ) is defence-in-depth
    for direct ``score_against`` callers only.

    [Build Z7e regime contract] ``verify`` no longer abstains
    wholesale on a candidate/bank regime mismatch: bank entries
    remain gated-only (``freeze_anchor``/``consider_admission``
    require ``gated=True``), but live candidates are legitimately
    ungated whenever the motion gate abstains, and the patch-local
    cues stay comparable across that divide (measured same-image
    gated-vs-ungated: COLOUR 0.84 / SURFACE 1.00 / BOUNDARY 0.82;
    STRUCTURE is population/object-frame dependent and abstains).
    Cross-regime verdicts carry ``regime_guarded=True``.

    [L11; Part 4 sole path] the greedy pair matching is re-sorted by
    the ref snapshot's ``aniso_meta`` pixel-unit distances whenever
    the side-car is present; cue descriptors are never altered."""
    rad = float(cand.support_radius or ref.support_radius or 0.0)
    regime_guarded = bool(ref.gated != cand.gated)
    scores: Dict[str, Optional[float]] = {c: None for c in ALL_CUES}
    empty = PairScore(scores, 0, None, None,
                      np.zeros(0, int), np.zeros(0, int), None,
                      regime_guarded)
    if rad <= 0.0 or ref.n < cfg.min_places or cand.n < cfg.min_places:
        return empty
    #: [L11] the ref snapshot's anisotropy side-car (ref frame)
    #: re-sorts the greedy pairs by pixel-unit d_tilde; the
    #: descriptors/cues below are untouched either way.
    ri, ci = _greedy_pairs(ref.anchors, cand.anchors, rad,
                           aniso_meta=getattr(ref, "aniso_meta", None))
    if len(ri) < cfg.min_pairs:
        return empty
    struct_cos: Optional[np.ndarray] = None
    for cue in DESCRIPTOR_CUES:
        if regime_guarded and cue == "STRUCTURE":
            continue  # descriptors incomparable across regimes
        if cue == "COLOUR" and ref.mats[cue].shape[1] == 8:
            # [Build Z7f audit fix] v2 metadata slots (conf/abstain)
            # never enter the cosine, and pairs without a genuine
            # chromatic measurement on both sides abstain instead
            # of scoring +1.000 on flag agreement.
            # [Phase A] v2-stub-only branch: the compact v2
            # descriptor is deleted and production v1 COLOUR (61
            # dims, every slot appearance -- 48 sector Lab + 3
            # circular + anchor Lab + coarse + appended) has no
            # metadata tail to mask, so v1 always takes the plain
            # full-width cosine below.
            s, cos = _median_cosine(
                ref.mats[cue], cand.mats[cue], ri, ci, cfg.min_pairs,
                use_cols=slice(0, 6),
                pair_valid=_colour_pair_valid(ref.mats[cue],
                                              cand.mats[cue], ri, ci))
        else:
            s, cos = _median_cosine(ref.mats[cue], cand.mats[cue], ri, ci,
                                    cfg.min_pairs)
        scores[cue] = s
        if cue == "STRUCTURE":
            struct_cos = cos
    # [Build Z7f audit fix] asymmetric recall coverage when a
    # gated bank entry scores an ungated (foveal/still) candidate:
    # Dice penalises the candidate's smaller place count twice and
    # biases borderline medians into the abstain band.  Recall
    # (matched bank places / bank places) asks the production
    # question -- how much of the frozen reference did this build
    # re-observe?  Same-regime pairs keep symmetric Dice.
    if regime_guarded and ref.gated and not cand.gated:
        scores["COVERAGE"] = float(len(ri) / max(int(ref.n), 1))
    else:
        scores["COVERAGE"] = float(2.0 * len(ri) / (ref.n + cand.n))
    avail = [scores[c] for c in ALL_CUES if scores[c] is not None]
    med = float(np.median(avail)) if avail else None
    mean = float(np.mean(avail)) if avail else None
    return PairScore(scores, int(len(ri)), med, mean, ci, ri,
                     struct_cos, regime_guarded)


def _low_cue_count(scores: Dict[str, Optional[float]],
                   cfg: AttentionConfig) -> int:
    floors = dict(cfg.warn_floors)
    return sum(1 for c, f in floors.items()
               if scores.get(c) is not None and scores[c] < f)


def _classify(ps: PairScore, cfg: AttentionConfig) -> Tuple[str, str]:
    """(action, reason) for one scored entry (hold/relax/veto)."""
    if ps.median is None or ps.mean is None:
        return "abstain", "unscorable"
    if ps.median < cfg.tau_veto_median or (
            ps.mean < cfg.tau_veto_mean
            and _low_cue_count(ps.cue_scores, cfg) >= cfg.min_low_cues):
        return "veto", "multi_cue_veto"
    _band = float(getattr(cfg, "abstain_band", 0.0) or 0.0)
    if _band > 0.0 and abs(ps.median - cfg.tau_relax_median) <= _band:
        return "abstain", "borderline_band"
    if ps.median < cfg.tau_relax_median or (
            ps.mean < cfg.tau_relax_mean
            and _low_cue_count(ps.cue_scores, cfg) >= cfg.min_low_cues):
        return "relax", "multi_cue_mismatch"
    return "hold", "verified"


def _colour_stripped(mat: np.ndarray) -> np.ndarray:
    """COLOUR descriptor mat with v2 metadata slots removed: for
    exactly-8-dim mats (the production v2 layout) slots 6:8 are
    confidence/abstain bookkeeping, not appearance -- they must
    never contribute to richness or prototype coherence (a flat
    build's near-constant conf slot previously inflated/deflated
    the old global-std metric arbitrarily)."""
    m = np.asarray(mat, float)
    return m[:, :6] if m.ndim == 2 and m.shape[1] == 8 else m


def _colour_prototype(snap: PlaceSnapshot
                      ) -> Optional[np.ndarray]:
    """Median stripped-COLOUR descriptor over places (the build's
    dominant appearance); None when no COLOUR mat is available.

    [Build Z7g bug #5 fix] for v2 (exactly-8-dim) mats, abstained
    or low-confidence rows (slot 7 set / slot 6 < 0.2) are EXCLUDED
    before the median: a build with fewer than two valid rows
    must return None
    (no dominant appearance was measured) instead of a confident-
    looking median over flag vectors.  Legacy stub mats keep the
    unfiltered median.
    [Phase A] the row filter is v2-stub-only (== 8 dims): v1
    COLOUR rows are always measured Lab means with no abstain
    flag, so the v1 path takes the unfiltered median over all
    rows -- flag-like values in v1 slots 6/7 are sector-3 Lab
    appearance and must NOT exclude rows."""
    m = snap.mats.get("COLOUR") if snap.mats else None
    if m is None or getattr(m, "ndim", 0) != 2 or m.shape[0] < 1:
        return None
    mm = np.asarray(m, float)
    if mm.shape[1] == 8:
        keep = (mm[:, 7] < 0.5) & (mm[:, 6] >= 0.2)
        # [Build Z7h] a single valid row is not a measured dominant
        # appearance either: abstain below two valid rows.
        if int(keep.sum()) < 2:
            return None
        mm = mm[keep]
    return np.median(_colour_stripped(mm), axis=0)


def snapshot_richness(snap: PlaceSnapshot) -> float:
    """Bottom-up information content of a candidate anchor build.

    [Build Z7f audit revision] per-cue statistics are now robust
    and local, replacing the v1 global mean-std (which the audit
    showed is dominated by the fg/bg edge slab and includes COLOUR
    metadata slots):

    - COLOUR: mean per-slot MEDIAN ABSOLUTE DEVIATION across
      places over the stripped slots (v2 slots 6:8 removed),
      /3.0.  MAD tracks the typical place-to-place appearance
      spread without letting the edge slab's bimodality inflate it.
    - SURFACE: legacy mean per-slot std /0.12 (unchanged).
    - BOUNDARY: LOCAL variation -- per-place RMS descriptor
      difference to its 6 nearest anchor neighbours, summarised
      by (median + p75)/2, /0.12.  A build spanning one flat
      surface has near-zero local variation everywhere; a build
      crossing structured texture maintains it place-to-place,
      independent of how the global descriptor distribution is
      split by the subject edge.
    [Build Z7g] BOUNDARY slots 0:16 are unit-sum orientation
    histograms (two rings x 8 bins): on a flat JPEG-noise surface
    the histogram still varies place-to-place (noise picks a
    random dominant orientation per patch) while the edge
    magnitude slot 16 stays ~0 -- unweighted, that noise cleared
    the freeze floor (cat3 t5 measured 2.319 as a report-only
    check).  When the mat is exactly 17-dim the histogram slots
    are weighted by the magnitude slot before diffing, so flat
    noise blankets collapse toward zero while genuinely
    structured boundaries (magnitude ~1, varying histograms)
    stay high.  Archetype re-measurement (uniform / textured /
    structured synthetics) and cat1/cat5 gated builds only --
    cat3/white never tuned on.
    [Phase A] the 58-dim v1 layout has NO strength slot (slot 16
    is sector cell 16 of the 24 pooled gradient densities, which
    are already magnitude-scaled), but its axial histograms ARE
    unit-sum normalized (slots 31:39 lum, 39:47 chroma), so the
    same flat-noise jitter pathology is live there.  For
    exactly-58-dim mats those histogram slots are weighted by
    the mean sector density (slots 0:24) -- the v1 magnitude
    proxy, on the same scale family as the sector cells
    themselves.  The 17-dim legacy branch is unchanged.

    STRUCTURE is excluded as before (object-frame geometry, not
    photometric information).  Pure function of the snapshot's
    existing mats/anchors -- no new features.
    """
    if snap is None:
        return 0.0
    mats = snap.mats or {}
    total = 0.0
    m = mats.get("COLOUR")
    if m is not None and getattr(m, "ndim", 0) == 2 and m.shape[0] >= 2:
        # [Build Z9.5 F11] v2 abstained/low-valid rows (slot 7 set
        # or slot 6 < 0.2) are excluded before the MAD, matching
        # _colour_prototype: zero-flag rows otherwise fabricate
        # MAD spread and can clear the freeze richness floor on
        # an unmeasured build.  <2 valid rows -> COLOUR term 0.
        _mv = np.asarray(m, float)
        if _mv.shape[1] == 8:
            _keep = (_mv[:, 7] < 0.5) & (_mv[:, 6] >= 0.2)
            _mv = _mv[_keep] if int(_keep.sum()) >= 2 else None
        if _mv is not None and _mv.shape[0] >= 2:
            mm = _colour_stripped(_mv)
            mad = np.median(np.abs(mm - np.median(mm, axis=0)), axis=0)
            total += float(mad.mean()) / 3.0
    m = mats.get("SURFACE")
    if m is not None and getattr(m, "ndim", 0) == 2 and m.shape[0] >= 2:
        total += float(np.std(m, axis=0).mean()) / 0.12
    m = mats.get("BOUNDARY")
    if m is not None and getattr(m, "ndim", 0) == 2 and m.shape[0] >= 2:
        term = None
        m = np.asarray(m, float)
        if m.shape[1] == 17:
            # [Build Z7g] magnitude-weighted histograms (see the
            # docstring): slot 16 is the measured edge magnitude;
            # flat-noise orientation jitter at magnitude ~0 must
            # not read as information.
            _mw = m.copy()
            _mw[:, :16] = m[:, :16] * m[:, 16:17]
            m = _mw
        elif m.shape[1] == 58:
            # [Phase A] v1 restoration of Z7g: slots 31:39 (lum
            # axial hist8) and 39:47 (chroma axial hist8) are
            # unit-sum normalized, so flat-noise orientation
            # jitter reads as information exactly as in the v2
            # 17-dim pathology.  v1 has no strength slot (slot 16
            # is a sector cell); the magnitude proxy is the mean
            # sector density over slots 0:24 (pooled gradient
            # magnitudes -- measured 0.054 on flat sigma=1 noise
            # vs ~34 on strong stripes), which suppresses the
            # jitter on flat blankets and is ~neutral on
            # structured boundaries (sector cells already carry
            # that scale).  Presence/curvature slots 24:31 and
            # the extended slots 47:58 are not histograms and
            # are left untouched.
            _mw = m.copy()
            _mw[:, 31:47] = m[:, 31:47] * m[:, :24].mean(
                axis=1, keepdims=True)
            m = _mw
        anchors = snap.anchors
        if (cKDTree is not None and anchors is not None
                and getattr(anchors, "ndim", 0) == 2
                and anchors.shape[0] == m.shape[0] and m.shape[0] >= 4):
            try:
                k = min(7, m.shape[0])
                _d, idx = cKDTree(anchors).query(anchors, k=k)
                dif = m[:, None, :] - m[idx[:, 1:], :]
                lv = np.sqrt((dif ** 2).mean(axis=(1, 2)))
                term = float((np.median(lv)
                              + np.percentile(lv, 75.0)) / 2.0) / 0.12
            except Exception:
                term = None
        if term is None:
            term = float(np.std(m, axis=0).mean()) / 0.12
        total += term
    return total



class MemoryAttention:
    """Pose-safe keyframe bank + multi-cue verdicts."""

    def __init__(self, cfg: Optional[AttentionConfig] = None):
        self.cfg = cfg or AttentionConfig()
        self._bank: list = []
        # [Build Z7f] freeze-guard observability: last candidate
        # richness seen by freeze_anchor and how many gated
        # candidates were deferred as low-information.
        self.last_freeze_info: Optional[float] = None
        self.deferred_low_info: int = 0
        # [Build Z8d L7] enclosure-witness observability (mirror).
        self.last_freeze_enc: Optional[float] = None
        self.deferred_low_enc: int = 0
        # [Build Z7f audit revision] warm-up streak observability.
        self.freeze_streak: int = 0
        self.deferred_warmup: int = 0
        self._streak_proto: Optional[np.ndarray] = None
        # [Part 4] provisional-revocation state (slot-0 age in frames
        # since freeze, consecutive veto streak, revocation count).
        # (deferred_border_frac / deferred_periodic_reg counters
        # deleted with their guards.)
        self.revoked_provisional: int = 0
        self._slot0_age: int = 0
        self._slot0_veto_streak: int = 0

    # -- bank management -------------------------------------------------
    @property
    def bank_size(self) -> int:
        return len(self._bank)

    @property
    def has_anchor(self) -> bool:
        return bool(self._bank)

    def freeze_anchor(self, snap: PlaceSnapshot,
                      enc_contrast: Optional[float] = None, *,
                      fg_motion_frac: Optional[float] = None) -> bool:
        """Slot 0: frozen forever from the first verified seeded
        build; never overwritten (anti-ratchet).

        [Build Z7f] when ``cfg.freeze_min_info > 0`` the candidate
        must also clear the bottom-up information-content floor
        (:func:`snapshot_richness`): a low-information gated build
        (places spanning one flat uniform surface) is DEFERRED --
        counted on ``deferred_low_info``, richness recorded on
        ``last_freeze_info`` -- and slot 0 stays open for a later,
        richer seeded build instead of locking forever onto the
        blanket.  Default floor 0.0 disables the guard entirely
        (legacy behaviour bit-for-bit)."""
        if self._bank or snap is None or not snap.gated:
            return False
        _floor = float(getattr(self.cfg, "freeze_min_info", 0.0) or 0.0)
        _efloor = float(getattr(
            self.cfg, "freeze_min_enc_contrast", 0.0) or 0.0)
        _info = None
        if _floor > 0.0 or _efloor > 0.0:
            _info = snapshot_richness(snap)
            self.last_freeze_info = _info
        # [p6ext audit] _as_float hoisted above its first use so
        # enc_contrast gets the same bool/finite guard as the
        # other guard kwargs (was a raw float()).
        def _as_float(_v):
            # [Audit fix 4] bool is an int subclass (True -> 1.0
            # would spuriously defer/rescue) and inf/nan are not
            # measurements: both read as unmeasured (None).
            if _v is None or isinstance(_v, bool):
                return None
            try:
                _val = float(_v)
            except (TypeError, ValueError):
                return None
            return _val if math.isfinite(_val) else None

        _enc_f = _as_float(enc_contrast)
        if _enc_f is not None:
            self.last_freeze_enc = _enc_f
        # [Part 4] border-fraction and periodic-regularity (L5c)
        # deferrals DELETED (see AttentionConfig note).  Unparseable
        # guard kwargs read as unmeasured (None): they never rescue
        # and must not raise out of freeze_anchor.
        # [Build Z8d L7] independent enclosure witness: a
        # near-zero-contrast candidate (anchors in open,
        # unenclosed surface) defers slot 0 exactly like a
        # low-information one.  Unmeasured (None) never defers.
        # [L7 completion] OR-branch rescue: strong moving-foreground
        # anchor coverage (>= 0.40) overrides the enclosure deferral
        # (the candidate is anchored on the moving subject even
        # though the frame enclosure contrast is low).
        _enc_low = (_efloor > 0.0 and _enc_f is not None
                    and _enc_f < _efloor)
        _fmf = _as_float(fg_motion_frac)
        _enc_rescue = (_fmf is not None and _fmf >= 0.40)  # [Part 4] unconditional
        if _enc_low and not _enc_rescue:
            self.deferred_low_enc += 1
            self.freeze_streak = 0
            self._streak_proto = None
            return False
        if _floor > 0.0:
            if _info < _floor:
                self.deferred_low_info += 1
                self.freeze_streak = 0
                self._streak_proto = None
                return False
            # [Build Z7f audit revision] provisional warm-up:
            # require freeze_warmup_frames consecutive gated,
            # richness-clearing frames with coherent stripped-
            # COLOUR prototypes before the permanent freeze.
            _warm = int(getattr(self.cfg, "freeze_warmup_frames", 3)
                        or 0)
            if _warm > 1:
                _proto = _colour_prototype(snap)
                _pgate = float(getattr(self.cfg, "freeze_proto_gate",
                                       15.0))
                if (_proto is not None and self._streak_proto is not None
                        and float(np.linalg.norm(
                            _proto - self._streak_proto)) > _pgate):
                    # view changed under the streak: restart here
                    self._streak_proto = _proto
                    self.freeze_streak = 1
                else:
                    if self._streak_proto is None and _proto is not None:
                        self._streak_proto = _proto
                    self.freeze_streak += 1
                if self.freeze_streak < _warm:
                    self.deferred_warmup += 1
                    return False
        self._bank.append(snap)
        # [L7 completion] the provisional-revocation clock starts
        # at freeze (10 frames to prove slot 0, then permanent).
        self._slot0_age = 0
        self._slot0_veto_streak = 0
        return True

    def note_slot0_verdict(self, verdict) -> bool:
        """[L7 completion] once-per-frame slot-0 verdict ageing.

        The runner calls this AT MOST once per frame (never from
        code paths that can run 0-2x per frame).  While the bank
        is non-empty and the slot-0 age is under 10 frames, each
        call ages slot 0 by one frame; at age 10 slot 0 is
        permanent and verdicts have no effect.  Within the
        provisional window: three CONSECUTIVE vetoes revoke the
        provisional freeze (bank cleared, streak/age/proto reset,
        ``revoked_provisional`` incremented, True returned so the
        runner can drop dependent state immediately); a hold
        resets the veto streak; an abstain neither increments nor
        resets it (absence of evidence is not evidence either
        way).  Inert (False, no state change) when the bank is empty.
        [Part 4] unconditional (the L7 flag is deleted)."""
        if not self._bank:
            return False
        if self._slot0_age >= 10:
            return False                       # permanent after frame 10
        self._slot0_age += 1
        action = getattr(verdict, "action", None)
        if action == "veto":
            self._slot0_veto_streak += 1
            if self._slot0_veto_streak >= 3:
                self._bank.clear()
                self.freeze_streak = 0
                self._streak_proto = None
                self._slot0_age = 0
                self._slot0_veto_streak = 0
                self.revoked_provisional += 1
                return True
        elif action == "hold":
            self._slot0_veto_streak = 0
        # abstain / unknown: streak untouched, never revokes here
        return False

    def note_ungated_frame(self) -> None:
        """[Build Z7g bug #5 fix] reset the provisional freeze
        warm-up streak.  The warm-up requires CONSECUTIVE gated,
        richness-clearing frames; Z7f left ungated frames neutral
        (neither advancing nor resetting), so gated builds
        separated by ungated frames could still complete a
        'consecutive' streak.  The runner calls this on every
        ungated frame before slot 0 freezes.  Once the bank is
        frozen the streak is meaningless and untouched."""
        if not self._bank:
            self.freeze_streak = 0
            self._streak_proto = None

    def distinctness(self, cand: PlaceSnapshot) -> float:
        """Fraction of candidate anchors with no bank anchor within
        one support radius (0 when the bank is empty/unmeasured)."""
        if not self._bank or cKDTree is None:
            return 0.0
        sup = float(cand.support_radius
                    or self._bank[0].support_radius or 0.0)
        if sup <= 0.0:
            return 0.0
        bank_anchors = np.vstack([e.anchors for e in self._bank])
        tree = cKDTree(bank_anchors)
        dist, _ = tree.query(cand.anchors, distance_upper_bound=sup)
        return float((~np.isfinite(dist)).mean())

    def consider_admission(
            self, cand: PlaceSnapshot
    ) -> Tuple[bool, AttentionVerdict, float]:
        """Admit ``cand`` as a new keyframe iff it clearly verifies
        against the bank AND is sufficiently distinct in layout.
        Slot 0 must never be bypassed: with an empty bank this only
        freezes the anchor (via :meth:`freeze_anchor` callers)."""
        verdict = self.verify(cand)
        distinct = self.distinctness(cand)
        cfg = self.cfg
        ok = (cand.gated and self._bank
              and len(self._bank) < cfg.max_keyframes
              and verdict.median_score is not None
              and verdict.median_score >= cfg.admit_median_min
              and (verdict.combined_score or 0.0) >= cfg.admit_mean_min
              and (verdict.slot0_median is None
                   or verdict.slot0_median >= cfg.admit_slot0_median_min)
              and distinct >= cfg.admit_distinct_min)
        if ok:
            self._bank.append(cand)
        return bool(ok), verdict, distinct

    # -- verification ------------------------------------------------------
    def _score_bank(self, cand: PlaceSnapshot) -> list:
        return [score_against(entry, cand, self.cfg)
                for entry in self._bank]

    def verify(self, cand: Optional[PlaceSnapshot]) -> AttentionVerdict:
        """Best-entry multi-cue verdict for a candidate snapshot."""
        cfg = self.cfg
        base = AttentionVerdict(action="abstain", combined_score=None,
                                median_score=None,
                                cue_scores={c: None for c in ALL_CUES},
                                active_kf_count=len(self._bank))
        if cand is None:
            base.reason = "bad_snapshot"
            return base
        if not self._bank:
            base.reason = "no_bank"
            return base
        # [Build Z7e regime contract] A gated/ungated candidate
        # mismatch no longer abstains wholesale.  Bank entries are
        # frozen/admitted gated-only (descriptor regime pure), but
        # LIVE builds are legitimately ungated whenever the motion
        # gate abstains (cold start, still subject, caller fg mask)
        # -- that is a production regime, not an error, and the Z7d
        # harness's post-hoc snapshot-flag flips were papering over
        # exactly this.  score_against abstains per-cue where the
        # descriptor spaces genuinely differ (STRUCTURE: object
        # frame + landmark-population density), while the patch-local
        # cues (COLOUR/SURFACE/BOUNDARY) and COVERAGE remain
        # comparable -- measured on same-image gated-vs-ungated
        # builds: COLOUR 0.84 / SURFACE 1.00 / BOUNDARY 0.82.
        # The verdict still carries regime_guarded=True whenever the
        # surviving report was scored cross-regime, and min_cues /
        # min_pairs abstentions below still apply unchanged.
        # Cross-regime HOLDs are honoured; veto/relax downgrade to
        # abstain further below (destructive actions need full-cue
        # evidence).
        scored = self._score_bank(cand)
        slot0 = scored[0]
        best_i, best = 0, slot0
        for i, ps in enumerate(scored):
            if ps.median is not None and (
                    best.median is None or ps.median > best.median):
                best_i, best = i, ps
        avail = [best.cue_scores[c] for c in ALL_CUES
                 if best.cue_scores.get(c) is not None]
        base.cue_scores = dict(best.cue_scores)
        base.n_matched = best.n_matched
        base.best_kf = best_i if best.n_matched else None
        base.slot0_median = slot0.median
        base.regime_guarded = best.regime_guarded
        base.active_kf_count = len(self._bank)
        if best.n_matched < cfg.min_pairs:
            base.reason = "too_few_pairs"
            return base
        if len(avail) < cfg.min_cues:
            base.reason = "too_few_cues"
            return base
        # Anti-hostage combine across entries: the frozen anchor
        # holds on its own verdict.  A non-anchor keyframe may
        # rescue a pose the anchor no longer recognises only with
        # a STRONG match (median >= nonanchor_hold_median) and
        # only while the anchor does not egregiously disagree --
        # a merely-adequate extra entry (cat5 wrong lock vs the
        # legitimately admitted t49 keyframe: median 0.638 vs
        # slot-0 0.607) must not vouch for a false lock.  An
        # abstaining anchor (no measurable overlap, e.g. a rotated
        # pose) does not block a strong keyframe rescue.
        # [p6ext audit] an under-cued slot 0 (fewer available cues
        # than cfg.min_cues -- a cross-regime or partially scored
        # frozen anchor) abstains as too_few_cues without _classify:
        # it must neither hold on its own nor veto/block a valid
        # keyframe rescue via the floor-median test below.  A fully
        # cued slot 0 keeps the _classify verdict (and its veto).
        slot0_avail = [slot0.cue_scores[c] for c in ALL_CUES
                       if slot0.cue_scores.get(c) is not None]
        slot0_under_cued = len(slot0_avail) < cfg.min_cues
        if slot0_under_cued:
            slot0_action, slot0_reason = "abstain", "too_few_cues"
        else:
            slot0_action, slot0_reason = _classify(slot0, cfg)
        best_action, best_reason = _classify(best, cfg)
        report, report_i = best, best_i
        if slot0_action == "hold":
            action, reason = "hold", "verified"
            report, report_i = slot0, 0
        elif best_action == "hold" and best_i != 0 \
                and best.median is not None \
                and best.median >= cfg.nonanchor_hold_median \
                and (slot0_under_cued or slot0.median is None
                     or slot0.median >= cfg.slot0_floor_median):
            action, reason = "hold", "verified_keyframe"
        elif slot0_action == "veto" and best_action == "veto":
            action, reason = "veto", "multi_cue_veto"
        elif slot0_action == "abstain" and best_action == "abstain":
            if "borderline_band" in (slot0_reason, best_reason):
                # [Build Z7b] scored but borderline: keep the best
                # report (median/cues stay visible to consumers such
                # as memory-verified seeding expansion).
                action, reason = "abstain", "borderline_band"
            else:
                action, reason = "abstain", "unscorable"
                report = None
        elif slot0_action == "abstain" and best_action == "hold":
            # [Build Z7a fix] unscorable anchor + merely-adequate
            # non-anchor entry: neither verifies nor refutes --
            # abstain honestly instead of falling through to relax.
            # [Build Z7b] a borderline (band) anchor abstention is
            # labelled as such rather than as unscorable.
            if slot0_reason == "borderline_band":
                action, reason = "abstain", "borderline_band"
            else:
                action, reason = "abstain", "anchor_unscorable_weak_keyframe"
        elif slot0_action == "veto":
            # [Build Z7f audit fix] the frozen anchor vetoes and no
            # keyframe met the rescue bar above: the anchor's veto
            # stands.  (Previously this fell into the generic else
            # and emitted relax/"verified" -- _classify's hold
            # reason leaking through a veto override.)
            action, reason = "veto", "slot0_floor_failed"
        else:
            action, reason = "relax", best_reason
        # [Build Z7e regime contract, safety half] cross-regime
        # evidence may HOLD (positive match on the comparable cues)
        # but may not VETO or RELAX: those are the destructive /
        # region-releasing actions consumers act on (the motion
        # gate clears its coasted region on veto), and they must
        # rest on full-cue evidence.  A cross-regime veto/relax is
        # downgraded to an honest abstention (median/cues stay
        # visible for diagnostics; matched-anchor expansion is
        # separately gated on hold, see matched_anchors).
        if cand.gated != self._bank[0].gated \
                and action in ("veto", "relax"):
            action, reason = "abstain", "regime_guarded_abstain"
        if report is not None:
            base.cue_scores = dict(report.cue_scores)
            base.n_matched = report.n_matched
            base.best_kf = report_i if report.n_matched else None
            base.regime_guarded = report.regime_guarded
            base.median_score = report.median
            base.combined_score = report.mean
        else:
            base.median_score = None
            base.combined_score = None
        base.action = action
        base.reason = reason
        return base

    def matched_anchors(self, cand: Optional[PlaceSnapshot],
                        verdict: Optional[AttentionVerdict] = None
                        ) -> Optional[np.ndarray]:
        """Current-map anchors verified against the bank (best
        entry's greedy pairs, STRUCTURE-cosine gated when available)
        -- the memory-verified cloud for region seeding.  None when
        the candidate does not verify (never expand on faith)."""
        if cand is None or not self._bank:
            return None
        if verdict is None:
            verdict = self.verify(cand)
        # [Build Z7e] cross-regime expansion requires an actual
        # hold (borderline-band medians stay visible for same-
        # regime consumers; cross-regime pairs have no STRUCTURE
        # gate, so the verdict itself must carry the verification).
        # [Build Z9.5 F4] hold required UNCONDITIONALLY: same-regime
        # pairs DO have a STRUCTURE gate, but a same-regime veto /
        # relax / abstain verdict means the bank entry contradicts
        # the candidate -- expanding on it seeds the figure from a
        # rejected snapshot (slot0 veto 0.301 must not expand kf1).
        if verdict.action != "hold":
            return None
        if verdict.median_score is None \
                or verdict.median_score < self.cfg.expand_min_median \
                or verdict.best_kf is None:
            return None
        scored = self._score_bank(cand)
        ps = scored[verdict.best_kf]
        if ps.structure_cos is not None:
            keep = ps.structure_cos >= self.cfg.expand_pair_structure_min
            idx = ps.cand_idx[keep]
        else:
            idx = ps.cand_idx
        if len(idx) < self.cfg.min_pairs:
            return None
        return cand.anchors[idx]

    def matched_anchor_pairs(
            self, cand: Optional[PlaceSnapshot],
            verdict: Optional[AttentionVerdict] = None,
            with_idx: bool = False
            ) -> Optional[Tuple]:
        """[Build Z7e] :meth:`matched_anchors` plus the per-pair
        multi-cue descriptor cosine (median over the cues that
        scored for that pair; STRUCTURE abstains cross-regime).

        Returns ``(anchors, pair_cos)`` aligned row-for-row (plus
        candidate-snapshot row indices when ``with_idx=True``, for
        callers that intersect the pairs with a per-place mask
        such as current-frame foreground identity), or ``None``
        exactly when :meth:`matched_anchors` would return ``None``
        (same verdict gates, same STRUCTURE pair gate).
        The figure seed filter consumes ``pair_cos`` as its
        appearance evidence (see ``figure.filter_seed_points``), so
        the production path computes it here instead of callers
        recomputing descriptor cosines ad hoc -- and, crucially,
        with honest snapshot regime flags (no flag mutation)."""
        if cand is None or not self._bank:
            return None
        if verdict is None:
            verdict = self.verify(cand)
        # [Build Z9.5 F4] hold required unconditionally (see
        # matched_anchors); regime_guarded only affects cue gating.
        if verdict.action != "hold":
            return None
        if verdict.median_score is None \
                or verdict.median_score < self.cfg.expand_min_median \
                or verdict.best_kf is None:
            return None
        scored = self._score_bank(cand)
        ps = scored[verdict.best_kf]
        ref = self._bank[verdict.best_kf]
        if ps.structure_cos is not None:
            keep = ps.structure_cos >= self.cfg.expand_pair_structure_min
        else:
            keep = np.ones(len(ps.cand_idx), bool)
        idx = np.flatnonzero(keep)
        if len(idx) < self.cfg.min_pairs:
            return None
        # per-pair median cosine over the scored descriptor cues
        cols = []
        for cue in DESCRIPTOR_CUES:
            if ps.regime_guarded and cue == "STRUCTURE":
                continue  # cross-regime: not comparable (see verify)
            if cue == "COLOUR" and ref.mats[cue].shape[1] == 8:
                # [Build Z7f audit fix] same v2 masking as
                # score_against: metadata slots excluded, pairs
                # without a chromatic measurement on both sides
                # contribute NaN (nanmedian over remaining cues).
                # [Phase A] v2-stub-only, as in score_against:
                # production v1 COLOUR (61 dims) has no metadata
                # tail and takes the plain full-width cosine.
                _, cos = _median_cosine(
                    ref.mats[cue], cand.mats[cue],
                    ps.ref_idx, ps.cand_idx, 1,
                    use_cols=slice(0, 6),
                    pair_valid=_colour_pair_valid(
                        ref.mats[cue], cand.mats[cue],
                        ps.ref_idx, ps.cand_idx))
            else:
                _, cos = _median_cosine(ref.mats[cue], cand.mats[cue],
                                        ps.ref_idx, ps.cand_idx, 1)
            cols.append(cos)
        if not cols:
            return None
        import warnings as _warnings
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", RuntimeWarning)
            pair_cos = np.nanmedian(np.vstack(cols), axis=0)
        pair_cos = np.where(np.isfinite(pair_cos), pair_cos, 0.0)
        sel = idx
        if with_idx:
            return (cand.anchors[ps.cand_idx[sel]], pair_cos[sel],
                    ps.cand_idx[sel])
        return cand.anchors[ps.cand_idx[sel]], pair_cos[sel]
