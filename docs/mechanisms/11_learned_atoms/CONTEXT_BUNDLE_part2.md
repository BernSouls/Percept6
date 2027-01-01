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

### `learned_atoms/v3_basis.py:1-915`

```python
"""Percept6 Learned Atoms - patch basis (spec v11.0; BASIS_VERSION below).

Six atom forms over the per-view v2 precompute (placemap
``_view_precompute``, which also exposes smoothed opponent planes).
Every block returns
``(vec, valid, valid_dims, dir_valid, coherence)`` plus
``basis_version="v7"`` (see :class:`V3Block`); LAYOUT blocks add
``polarity_valid`` / ``axial_valid`` / ``contrast``.

Forms (dims / min_dims frozen for Part 1):
  BOUNDARY-full      18 / 9   Di Zenzo tensor, 2 rings x 8 axial
                              soft bins relative to the pooled inner-disk
                              orientation + mean magnitude + [1D.5]
                              chroma log energy share.  Validity: mean
                              tensor trace over the valid disk
                              >= TRACE_FLOOR (total Di Zenzo trace,
                              so isoluminant chroma edges - zero
                              luminance gradient, nonzero opponent
                              gradients - stay valid).  ang0 is kept
                              at low centre coherence
                              (dir_valid=False then).
  BOUNDARY-collapsed 2 / 1   (mean_mag_inner, mean_mag_outer) raw
                              Di Zenzo magnitude means - never a
                              normalised histogram.  Used iff either
                              side's dir_valid is False.
  COLOUR              8 / 3   inner/outer means + disk std of
                              luminance-normalized Lab opponents
                              (a_s, b_s scaled by the patch cube-root
                              luminance factor) over valid_col, with
                              the v2 SNR abstain restored per region,
                              + [1D.5] centre-surround vector dAB and
                              dL in the same per-ring denom units.
                              Flat, non-dark/non-clipped patches are
                              valid (no chroma-presence requirement).
  SURFACE            12 / 5   As v2 (3 log-lum DoG bands, log std,
                              directionality rotated to the pooled
                              orientation, coherence, band-0
                              std/p90/patchiness) + [1D.5] log-band
                              energy ratios log(E1/E0), log(E2/E0).
                              Valid unless dark/clipped/empty.
  LAYOUT-pol         35 / 14  Polar sampling of log-lum smoothed at
                              r/8 (8 rings x 64 bins, mean
                              subtracted), aligned to ang0 with the
                              +pi flip toward the brighter
                              half-disk when |half_diff|/c_pol
                              >= POLARITY_FLOOR (else
                              polarity_valid=False).  vec = 4 ring
                              groups x 8 angular sectors (pi/4 each,
                              centred at ang0 + k*pi/4) + (centre -
                              outer) + [1D.5] log(c_pol) +
                              normalized polarity, sectors / c_pol -
                              distinguishes
                              junctions (+, T, L, line-end) that
                              BOUNDARY cannot.  Invalid if
                              c_pol < CONTRAST_FLOOR.
  LAYOUT-ax          18 / 1   Independent axial form: recomputed
                              from the raw zero-mean polar samples
                              (fold s <-> s+32), c_ax = std of the
                              folded samples, vec = 4 ring groups
                              x 4 axial sectors (pi/4 each, centred
                              at ang0 + k*pi/4) + (centre - outer)
                              + [1D.5] log(c_ax), sectors / c_ax.
                              axial_valid=False
                              if c_ax < CONTRAST_FLOOR.  Used iff
                              either side's polarity_valid is False.

STRUCTURE (24) is context-only in the spec and deliberately NOT
one of the six atom forms; it never enters an atom.  Radii are
short_side / {32, 22, 16} tiers (detector scaling is Prompt 2).
No GT masks anywhere: inputs are the pipeline's own validity
planes only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter as _gf

BASIS_VERSION = "v7"  # [S2.2-3] COLOUR vec[7] raw dL* -> log-luminance contrast (was v6: [1D.5] SURFACE band ratios; LAYOUT 4-group + logcontrast/polarity; BOUNDARY chroma share; COLOUR centre-surround dims)
RADII_DIVISORS: Tuple[int, ...] = (32, 22, 16)

#: Frozen Part-1 floors (spec starred values; dev-tunable later).
TRACE_FLOOR = 1e-3          # mean Di Zenzo trace (log-grad^2 units)
#: pair-level: both sides below this mean chroma (Lab units) abstain
COLOUR_CHROMA_FLOOR = 0.5
#: cube-root luminance denominator floor for COLOUR (L* ~ 25)
COLOUR_DENOM_FLOOR = 0.35
#: per-ring/disk valid-pixel coverage floor for dim validity
COVERAGE_RING_MIN = 0.5
DIR_COHERENCE_MIN = 0.30    # pooled inner-disk tensor coherence for dir_valid
POLARITY_FLOOR = 0.20       # |half_diff| / c_pol
CONTRAST_FLOOR = 0.05       # c_pol / c_ax floor (log-lum std units)

FORM_DIMS: Dict[str, int] = {
    "BOUNDARY-full": 18, "BOUNDARY-collapsed": 2, "COLOUR": 8,
    "SURFACE": 12, "LAYOUT-pol": 35, "LAYOUT-ax": 18,
}
MIN_DIMS: Dict[str, int] = {
    #: [1A.3] BOUNDARY-collapsed 2->1 and LAYOUT-ax 5->1: both are
    #: designed fallbacks whose whole point is scoring on a REDUCED
    #: dim set (one surviving ring under partial occlusion; the
    #: rotation-invariant centre-outer dim alone when the alignment
    #: axis is unreliable).  At 2/5 those pairs abstained in
    #: dz2_vector (|mask_a & mask_b| < min_dims) exactly when the
    #: form was selected as the fallback.
    "BOUNDARY-full": 9, "BOUNDARY-collapsed": 1, "COLOUR": 3,
    "SURFACE": 5, "LAYOUT-pol": 14, "LAYOUT-ax": 1,
}
BOUNDARY_FORMS = ("BOUNDARY-full", "BOUNDARY-collapsed")
LAYOUT_FORMS = ("LAYOUT-pol", "LAYOUT-ax")


@dataclass(frozen=True)
class V3Block:
    """One form's measurement on one patch (the spec block contract).

    ``valid_mask`` is the per-dimension validity tuple
    (``len == len(vec)``); ``valid_dims`` is its count.  Pairwise
    distances AND the two masks: V = mask(a) & mask(b) (Prompt 3),
    so a half-clipped ring invalidates only its own dims."""
    vec: Tuple[float, ...]
    valid: bool
    valid_mask: Tuple[bool, ...]
    dir_valid: bool
    coherence: float
    basis_version: str = BASIS_VERSION
    #: LAYOUT gates (True = not polarity/axial gated; only
    #: meaningful on LAYOUT-pol / LAYOUT-ax blocks).
    polarity_valid: bool = True
    axial_valid: bool = True
    #: c_pol (LAYOUT-pol) / c_ax (LAYOUT-ax) in log-lum units.
    contrast: float = 0.0
    #: mean chroma magnitude (Lab units) over the disk; COLOUR
    #: blocks only (``inf`` elsewhere).  Pair-level achromatic
    #: abstention lives in ``fit_artifacts.dz2_vector`` — a single
    #: grey patch is a valid measurement vs a chromatic one.
    chroma_mean: float = float("inf")

    def __post_init__(self) -> None:
        if len(self.valid_mask) != len(self.vec):
            raise ValueError(
                "valid_mask len %d != vec len %d"
                % (len(self.valid_mask), len(self.vec)))

    @property
    def valid_dims(self) -> int:
        return int(sum(self.valid_mask))


def radii_for_shape(shape) -> Tuple[int, ...]:
    """Tier radii: short_side / {32, 22, 16} (never whole-frame).
    Duplicates from very small frames are collapsed (order kept)."""
    short = int(min(int(shape[0]), int(shape[1])))
    return tuple(dict.fromkeys(
        max(2, short // d) for d in RADII_DIVISORS))


# ------------------------------------------------------------- geometry
class _Patch:
    """Bbox-sliced disk geometry + plane slices for one anchor."""

    def __init__(self, pre, anchor, radius):
        self.pre = pre
        h, w = np.asarray(pre["log_raw"]).shape[:2]
        r = max(float(radius), 0.5)
        self.r = r
        x0, y0 = float(anchor[0]), float(anchor[1])
        self.cx = int(np.clip(round(x0), 0, w - 1))
        self.cy = int(np.clip(round(y0), 0, h - 1))
        rad = int(math.ceil(r)) + 1
        self.xmin, self.xmax = max(0, int(math.floor(x0 - rad))), \
            min(w, int(math.ceil(x0 + rad)) + 1)
        self.ymin, self.ymax = max(0, int(math.floor(y0 - rad))), \
            min(h, int(math.ceil(y0 + rad)) + 1)
        yy, xx = np.mgrid[self.ymin:self.ymax, self.xmin:self.xmax]
        self.dx = xx.astype(np.float64) - x0
        self.dy = yy.astype(np.float64) - y0
        self.rr = np.hypot(self.dx, self.dy)
        self.disk = self.rr <= r
        self.inner = self.disk & (self.rr <= 0.5 * r)
        self.outer = self.disk & (self.rr > 0.5 * r)

    def plane(self, key):
        return np.asarray(self.pre[key])[self.ymin:self.ymax,
                                         self.xmin:self.xmax]

    def _pooled_stats(self) -> Tuple[float, float, float]:
        """(ang0, coherence, mean_trace) of the Di Zenzo tensor pooled
        over inner & valid_grad — the reference orientation for every
        form.  [2.5a audit] replaces the single unpooled centre pixel
        (which spun bins on 1px shifts and incoherently gated
        dir_valid at corners/textures).  Falls back to the centre
        pixel angle with zero coherence when no inner pixel is valid."""
        cached = self.__dict__.get("_pooled_stats_cache")
        if cached is not None:
            return cached
        m = self.inner & self.plane("valid_grad")
        if m.any():
            def pl(k):
                return self.plane(k).astype(np.float64)
            gx_lg, gy_lg = pl("gx_lg"), pl("gy_lg")
            gx_o1, gy_o1 = pl("gx_o1"), pl("gy_o1")
            gx_o2, gy_o2 = pl("gx_o2"), pl("gy_o2")
            jxx = float(np.mean(
                (gx_lg * gx_lg + gx_o1 * gx_o1 + gx_o2 * gx_o2)[m]))
            jyy = float(np.mean(
                (gy_lg * gy_lg + gy_o1 * gy_o1 + gy_o2 * gy_o2)[m]))
            jxy = float(np.mean(
                (gx_lg * gy_lg + gx_o1 * gy_o1 + gx_o2 * gy_o2)[m]))
            tr = jxx + jyy
            disc = math.sqrt(max((jxx - jyy) ** 2 + 4.0 * jxy * jxy, 0.0))
            coh = disc / tr if tr > 0.0 else 0.0
            ang = 0.5 * math.atan2(2.0 * jxy, jxx - jyy)
            out = (float(ang), float(coh), float(tr))
        elif self.disk.any():
            ang = float(self.plane("ang0")[self.cy - self.ymin,
                                           self.cx - self.xmin])
            out = (float(ang), 0.0, 0.0)
        else:
            out = (0.0, 0.0, 0.0)
        self.__dict__["_pooled_stats_cache"] = out
        return out

    @property
    def ang0_center(self) -> float:
        return self._pooled_stats()[0]

    @property
    def ang0_coherence(self) -> float:
        return self._pooled_stats()[1]

    @property
    def ang0_trace(self) -> float:
        return self._pooled_stats()[2]

    def _lum_stats(self) -> Tuple[float, float, float]:
        """(ang0, coherence, mean_trace) of the LUMINANCE-ONLY pooled
        tensor (gx_lg, gy_lg) over inner & valid_grad [Part 2B1].
        SURFACE dims 4-5 and LAYOUT alignment use this reference so
        chroma cannot rotate luminance channels; the mixed Di Zenzo
        pooled stats above remain BOUNDARY's reference."""
        cached = self.__dict__.get("_lum_stats_cache")
        if cached is not None:
            return cached
        m = self.inner & self.plane("valid_grad")
        if m.any():
            gx = self.plane("gx_lg").astype(np.float64)
            gy = self.plane("gy_lg").astype(np.float64)
            jxx = float(np.mean((gx * gx)[m]))
            jyy = float(np.mean((gy * gy)[m]))
            jxy = float(np.mean((gx * gy)[m]))
            tr = jxx + jyy
            disc = math.sqrt(max((jxx - jyy) ** 2 + 4.0 * jxy * jxy, 0.0))
            coh = disc / tr if tr > 0.0 else 0.0
            ang = 0.5 * math.atan2(2.0 * jxy, jxx - jyy)
            out = (float(ang), float(coh), float(tr))
        elif self.disk.any():
            gx = float(self.plane("gx_lg")[self.cy - self.ymin,
                                            self.cx - self.xmin])
            gy = float(self.plane("gy_lg")[self.cy - self.ymin,
                                            self.cx - self.xmin])
            ang = 0.5 * math.atan2(2.0 * gx * gy, gx * gx - gy * gy)
            out = (float(ang), 0.0, 0.0)
        else:
            out = (0.0, 0.0, 0.0)
        self.__dict__["_lum_stats_cache"] = out
        return out

    @property
    def lum_ang0_center(self) -> float:
        return self._lum_stats()[0]

    @property
    def lum_coherence(self) -> float:
        return self._lum_stats()[1]

    @property
    def lum_trace(self) -> float:
        return self._lum_stats()[2]


def _tensor(planes):
    """Di Zenzo (jxx, jyy, jxy, trace, coherence) from gradient planes."""
    gx_lg, gy_lg = planes["gx_lg"], planes["gy_lg"]
    gx_o1, gy_o1 = planes["gx_o1"], planes["gy_o1"]
    gx_o2, gy_o2 = planes["gx_o2"], planes["gy_o2"]
    jxx = gx_lg * gx_lg + gx_o1 * gx_o1 + gx_o2 * gx_o2
    jyy = gy_lg * gy_lg + gy_o1 * gy_o1 + gy_o2 * gy_o2
    jxy = gx_lg * gy_lg + gx_o1 * gy_o1 + gx_o2 * gy_o2
    trace = jxx + jyy
    disc = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4.0 * jxy * jxy, 0.0))
    coh = np.where(trace > 0.0, disc / np.maximum(trace, 1e-30), 0.0)
    return jxx, jyy, jxy, trace, coh


def _dir_valid(patch: _Patch) -> Tuple[float, bool]:
    """(pooled inner coherence, dir_valid) for BOUNDARY selection:
    pooled trace must be positive and pooled coherence must clear
    DIR_COHERENCE_MIN (spec: collapsed iff either side lacks it)."""
    co_c = float(patch.ang0_coherence)
    return co_c, bool(patch.ang0_trace >= TRACE_FLOOR
                      and co_c >= DIR_COHERENCE_MIN)


# --------------------------------------------------------------- forms
def _sync_mask(mask, valid: bool):
    """[Part 2B2] block.valid=False => every valid_mask bit False,
    so no per-dim consumer can treat an invalid block as measured."""
    return tuple(bool(x) for x in mask) if valid else (False,) * len(mask)


def _boundary_blocks(patch: _Patch):
    mag = patch.plane("mag").astype(np.float64)
    ang0 = patch.plane("ang0").astype(np.float64)
    valid_grad = patch.plane("valid_grad")
    _jxx, _jyy, _jxy, trace, coh = _tensor(
        {k: patch.plane(k).astype(np.float64)
         for k in ("gx_lg", "gy_lg", "gx_o1", "gy_o1", "gx_o2", "gy_o2")})
    co_c, dir_valid = _dir_valid(patch)
    disk_v = patch.disk & valid_grad
    mean_trace = float(trace[disk_v].mean()) if disk_v.any() else 0.0
    valid = bool(disk_v.any() and mean_trace >= TRACE_FLOOR)
    rel = (ang0 - patch.ang0_center) % math.pi
    vec = np.zeros(18, dtype=np.float64)
    full_mask = [False] * 18
    collapsed = np.zeros(2, dtype=np.float64)
    coll_mask = [False, False]
    for ring_i, ring_mask in enumerate((patch.inner, patch.outer)):
        rm = ring_mask & valid_grad
        # [Part 2B4/4.1d] ring coverage floor: a ring measured on a
        # small valid fragment does not normalize into a histogram.
        _ring_cov = float(rm.sum()) / max(1, int(ring_mask.sum())) \
            if ring_mask.any() else 0.0
        #: [1A.3] the collapsed (per-ring mean magnitude) form must
        #: stay usable on a partially occluded ring -- a mean over
        #: the surviving fragment is exactly its robustness point.
        #: Only the normalized full histogram is coverage-gated.
        if rm.any():
            collapsed[ring_i] = float(mag[rm].mean())
            coll_mask[ring_i] = True
        if _ring_cov < COVERAGE_RING_MIN:
            continue
        if rm.any() and float(mag[rm].sum()) > 1e-12:
            pos = (rel[rm] / math.pi * 8.0) % 8.0
            i0 = np.floor(pos).astype(int) % 8
            frac = pos - np.floor(pos)
            hist = (np.bincount(i0, weights=mag[rm] * (1.0 - frac),
                                minlength=8)
                    + np.bincount((i0 + 1) % 8,
                                  weights=mag[rm] * frac,
                                  minlength=8)).astype(float)
            tot = float(hist.sum())
            if tot > 1e-12:
                vec[ring_i * 8:(ring_i + 1) * 8] = hist / tot
                for k in range(8):
                    full_mask[ring_i * 8 + k] = True
    _dcov_b = float(disk_v.sum()) / max(1, int(patch.disk.sum())) \
        if patch.disk.any() else 0.0
    if disk_v.any() and _dcov_b >= COVERAGE_RING_MIN:
        vec[16] = float(mag[disk_v].mean())
        full_mask[16] = True
        #: [1D.5] chroma energy share: log density ratio of opponent
        #: gradient energy (o1+o2) to luminance gradient energy --
        #: the v3 analogue of the m70 BOUNDARY[47] slot.  Relative
        #: floor; both sides measured over the same disk population.
        _e_lum = 0.0
        _e_chr = 0.0
        for _k in ("gx_lg", "gy_lg"):
            _p = patch.plane(_k).astype(np.float64)[disk_v]
            _e_lum += float(np.mean(_p * _p)) if _p.size else 0.0
        for _k in ("gx_o1", "gy_o1", "gx_o2", "gy_o2"):
            _p = patch.plane(_k).astype(np.float64)[disk_v]
            _e_chr += float(np.mean(_p * _p)) if _p.size else 0.0
        _f = 1e-9 * (_e_lum + _e_chr) + 1e-18
        vec[17] = float(math.log((_e_chr + _f) / (_e_lum + _f)))
        full_mask[17] = True
    full = V3Block(vec=tuple(float(v) for v in vec), valid=valid,
                   valid_mask=_sync_mask(full_mask, valid),
                   dir_valid=dir_valid, coherence=float(co_c))
    coll = V3Block(vec=tuple(float(v) for v in collapsed), valid=valid,
                   valid_mask=_sync_mask(coll_mask, valid),
                   dir_valid=dir_valid, coherence=float(co_c))
    return full, coll


def _colour_block(patch: _Patch):
    """COLOUR = luminance-normalized Lab opponents (2.5a audit).

    Raw log-opponent (o1_s/o2_s) chrominance lost ~30pts TPR@1%FPR
    to v2's Lab on real (dark/muted) fur under every combination
    rule: 8-bit quantization steps in log ratios are not compressed
    the way perceptual Lab compresses them.  We therefore measure
    smoothed a*/b* but divide by the patch's cube-root luminance
    factor (L̄*+16)/116 — under a global linear exposure scale s the
    Lab opponents scale by ~s^(1/3) exactly like that factor (in the
    cube-root regime), so the normalized dims keep Lab's
    discrimination AND exposure invariance.  The v2 SNR abstain is
    restored: disk-mean luminance confidence g/(g+V2_SHADOW_CONF)
    below V2_SNR_ABSTAIN (or valid fraction below V2_VALID_FRAC_MIN)
    invalidates every dim instead of emitting dark-noise chroma.
    """
    from channels_placemap.placemap_v2_precompute import V2_SHADOW_CONF, V2_SNR_ABSTAIN, V2_VALID_FRAC_MIN
    valid_col = patch.plane("valid_col")
    a_s = patch.plane("a_s").astype(np.float64)
    b_s = patch.plane("b_s").astype(np.float64)
    l_s = patch.plane("l_s").astype(np.float64)
    vec = np.zeros(8, dtype=np.float64)
    mask_out = [False] * 8
    vm = patch.disk & valid_col
    frac = float(vm.sum()) / max(1, int(patch.disk.sum())) \
        if patch.disk.any() else 0.0
    g_lin = np.maximum(np.exp(patch.plane("log_raw").astype(np.float64))
                       - 1e-4, 0.0)
    conf_map = np.where(valid_col, g_lin / (g_lin + V2_SHADOW_CONF), 0.0)
    conf = float(conf_map[patch.disk].mean()) if patch.disk.any() else 0.0
    # block-level valid mirrors the v2 abstain (whole-vector);
    # per-dim masks gate each measurement region by its OWN mean
    # confidence, so a half-clipped patch keeps its measured ring
    # dims (phase-A per-dim honesty) instead of fabricating the rest.
    # [Audit C5] achromaticity is a PAIR-level rule, not a block
    # gate: a grey/white/black patch is a legitimate COLOUR
    # measurement against a chromatic one (grey vs orange must
    # count as a mismatch).  Only when BOTH sides are achromatic
    # does dz2_vector abstain (distance ~0 to every flat patch =
    # false-positive fuel).  Record the magnitude for that check.
    chroma_mean = float(np.sqrt(a_s[vm] ** 2 + b_s[vm] ** 2).mean()) \
        if vm.any() else 0.0
    valid = bool(patch.disk.any() and frac >= V2_VALID_FRAC_MIN
                 and conf >= V2_SNR_ABSTAIN)
    if vm.any():
        # [Part 2B3] per-region cube-root denominator with a floor:
        # in the dark linear toe (mean L* ~ 0-8) (L+16)/116 ~ 0.14
        # amplifies 8-bit shadow noise 3-7x vs bright patches and
        # couples dark/bright sides of straddling patches through
        # one global denom.  Floor 0.35 (~L*=25) per region.
        def _denom(region_mask):
            return max((float(l_s[region_mask].mean()) + 16.0) / 116.0,
                       COLOUR_DENOM_FLOOR)
        _ring_ab = {}
        _ring_l = {}
        for base, ring in ((0, patch.inner), (2, patch.outer)):
            rm = ring & valid_col
            # [Part 2B4] ring coverage floor (>=50% valid pixels)
            _rcov = float(rm.sum()) / max(1, int(ring.sum())) \
                if ring.any() else 0.0
            if _rcov < COVERAGE_RING_MIN:
                continue
            if rm.any() and float(conf_map[rm].mean()) \
                    >= V2_SNR_ABSTAIN:
                dn = _denom(rm)
                vec[base] = float(a_s[rm].mean()) / dn
                vec[base + 1] = float(b_s[rm].mean()) / dn
                mask_out[base] = mask_out[base + 1] = True
                _ring_ab[base] = (vec[base], vec[base + 1])
                _ring_l[base] = float(l_s[rm].mean())
        #: [1D.5] centre-surround dims: vector dAB ||outer-inner||
        #: in per-ring _denom units (hue rotations count, not only
        #: saturation change), and [S2.2-3] vec[7] = log-luminance
        #: contrast log((L_out+16)/(L_in+16)) over smoothed ring L*
        #: means -- exposure-invariant (a linear exposure gain
        #: multiplies both (L+16) terms by the same s or s^(1/3)
        #: factor), matching the _denom invariance contract of
        #: vec[0..3]/vec[6].  (Raw outer-inner dL* scaled as
        #: ~s^(1/3) under exposure gain and broke that contract.)
        #: Both rings must be measured.
        if 0 in _ring_ab and 2 in _ring_ab:
            vec[6] = float(np.linalg.norm(
                np.array(_ring_ab[2]) - np.array(_ring_ab[0])))
            vec[7] = float(np.log((_ring_l[2] + 16.0)
                                  / (_ring_l[0] + 16.0)))
            mask_out[6] = mask_out[7] = True
        if (frac >= COVERAGE_RING_MIN
                and float(conf_map[vm].mean()) >= V2_SNR_ABSTAIN):
            dn = _denom(vm)
            vec[4] = float(a_s[vm].std()) / dn
            vec[5] = float(b_s[vm].std()) / dn
            mask_out[4] = mask_out[5] = True
    return V3Block(vec=tuple(float(v) for v in vec), valid=valid,
                   valid_mask=_sync_mask(mask_out, valid), dir_valid=True,
                   coherence=float(min(1.0, max(0.0, conf))),
                   chroma_mean=float(chroma_mean))


def _surface_block(patch: _Patch):
    valid_grad = patch.plane("valid_grad")
    disk_v = patch.disk & valid_grad
    vec = np.zeros(12, dtype=np.float64)
    mask_out = [False] * 12
    # [Part 2B4] disk coverage floor: below 50% valid pixels the
    # block abstains instead of normalizing a fragment.
    _dcov = float(disk_v.sum()) / max(1, int(patch.disk.sum())) \
        if patch.disk.any() else 0.0
    valid = bool(disk_v.any() and _dcov >= COVERAGE_RING_MIN)
    coherence = 0.0
    dir_valid = False
    if valid:
        for k in range(4):
            mask_out[k] = True
        maps = patch.pre["surface_maps"]
        for k in range(3):
            mk = np.nan_to_num(
                np.asarray(maps[k])[patch.ymin:patch.ymax,
                                    patch.xmin:patch.xmax].astype(
                                        np.float64),
                nan=0.0, posinf=0.0, neginf=0.0)
            vec[k] = float(mk[disk_v].mean())
        #: [1D.5] log-band energy ratios: vec[0..2] are absolute band
        #: mean energies (contrast/exposure coupled); the ratios are
        #: the scale-free spectral shape.  Relative floor; masked
        #: valid only when the patch carries real band energy.
        _etot = float(vec[0] + vec[1] + vec[2])
        #: absolute dust floor: a flat patch's band means are
        #: ~1e-16 round-off, and ratios of dust are fabrication.
        if _etot > 1e-12:
            _f = 1e-9 * _etot + 1e-18
            vec[10] = float(math.log((vec[1] + _f) / (vec[0] + _f)))
            vec[11] = float(math.log((vec[2] + _f) / (vec[0] + _f)))
            mask_out[10] = mask_out[11] = True
        log_s = np.nan_to_num(patch.plane("log_lum_s").astype(np.float64),
                              nan=0.0, posinf=0.0, neginf=0.0)
        vec[3] = float(log_s[disk_v].std())
        gx = patch.plane("gx_lg").astype(np.float64)[disk_v]
        gy = patch.plane("gy_lg").astype(np.float64)[disk_v]
        jxx_s = float(np.mean(gx * gx))
        jyy_s = float(np.mean(gy * gy))
        jxy_s = float(np.mean(gx * gy))
        tr_s = jxx_s + jyy_s
        if tr_s > 1e-12:
            a2 = 2.0 * patch.lum_ang0_center   # [Part 2B1] lum-only reference
            c2 = (jxx_s - jyy_s) / tr_s
            s2 = 2.0 * jxy_s / tr_s
            vec[4] = float(c2 * math.cos(a2) + s2 * math.sin(a2))
            vec[5] = float(-c2 * math.sin(a2) + s2 * math.cos(a2))
            coherence = float(min(1.0, math.hypot(c2, s2)))
            vec[6] = coherence
            mask_out[6] = True
            # [2.5a audit] dims 4-5 are rotated by the pooled reference
            # angle; when the inner-disk orientation itself is
            # incoherent they are rotated noise — mask them invalid
            # instead of emitting them (dim 6, the rotation-invariant
            # coherence magnitude, stays valid).
            if (patch.lum_coherence >= DIR_COHERENCE_MIN
                    and patch.lum_trace >= TRACE_FLOOR):
                mask_out[4] = mask_out[5] = True
                dir_valid = True
        mk0 = np.nan_to_num(
            np.asarray(maps[0])[patch.ymin:patch.ymax,
                                patch.xmin:patch.xmax].astype(np.float64),
            nan=0.0, posinf=0.0, neginf=0.0)[disk_v]
        if mk0.size:
            mu, sd = float(mk0.mean()), float(mk0.std())
            vec[7] = sd
            vec[8] = float(np.percentile(mk0, 90))
            z_patch = (mk0 - mu) / max(sd, 1e-6)
            vec[9] = float(np.mean(1.0 / (1.0 + np.exp(
                -np.clip(z_patch - 1.0, -30.0, 30.0)))))
            mask_out[7] = mask_out[8] = mask_out[9] = True
    return V3Block(vec=tuple(float(v) for v in vec), valid=valid,
                   valid_mask=_sync_mask(mask_out, valid),
                   dir_valid=bool(valid and dir_valid),
                   coherence=float(coherence))


# -------------------------------------------------------------- LAYOUT
def _smooth_r8(patch: _Patch) -> np.ndarray:
    """Masked log-lum smoothed at sigma = r/8, cached per precompute.

    When sigma equals the precompute's own smoothing sigma
    (patch radius == precompute support radius) this IS
    ``pre["log_lum_s"]`` (identical normalized convolution) and is
    reused; otherwise the plane is computed once per (pre, sigma)
    and stashed on the precompute dict - never per patch."""
    pre = patch.pre
    #: [1A.3] floor 0.5 (was 1.0): at r=4..8 the 1.0 floor upscaled
    #: sigma up to 2x, over-smoothing small patches toward flat.
    sigma = max(0.5, float(patch.r) / 8.0)
    if abs(sigma - float(pre.get("sigma", -1.0))) < 1e-9:
        return np.asarray(pre["log_lum_s"], dtype=np.float64)
    cache = pre.setdefault("_v3_smooth_cache", {})
    key = round(float(sigma), 4)
    if key not in cache:
        log_raw = np.asarray(pre["log_raw"], dtype=np.float64)
        valid = np.asarray(pre["valid"], dtype=bool)
        den = _gf(valid.astype(np.float64), sigma=sigma)
        num = _gf(np.where(valid, log_raw, 0.0), sigma=sigma)
        cache[key] = np.where(den > 1e-8,
                              num / np.maximum(den, 1e-8), log_raw)
    return cache[key]


#: minimum valid pixels for a LAYOUT sector/ring dim to be measured
LAYOUT_SECTOR_MIN_PX = 4


def _polar_samples(patch: _Patch):
    """Raw (uncentered) 8x64 polar cell means of log-lum smoothed at
    r/8, with per-cell valid-pixel counts [Part 2B4].

    Returns (Zraw, present, cnt).  Centering is the caller's job so
    the axial fold can happen BEFORE mean subtraction (folding
    already-centered samples leaks polarity into LAYOUT-ax when
    missing data is asymmetric)."""
    smooth = _smooth_r8(patch)
    sm = smooth[patch.ymin:patch.ymax, patch.xmin:patch.xmax]
    vm = patch.plane("valid") & patch.disk
    theta = np.mod(np.arctan2(patch.dy, patch.dx), 2.0 * math.pi)
    sector = np.clip((theta / (2.0 * math.pi) * 64.0).astype(int), 0, 63)
    ring = np.clip((patch.rr / patch.r * 8.0).astype(int), 0, 7)
    Z = np.zeros((8, 64), dtype=np.float64)
    cnt = np.zeros((8, 64), dtype=np.float64)
    vals = sm[vm]
    if vals.size:
        np.add.at(Z, (ring[vm], sector[vm]), vals)
        np.add.at(cnt, (ring[vm], sector[vm]), 1.0)
        Z = np.where(cnt > 0, Z / np.maximum(cnt, 1.0), 0.0)
    return Z, cnt > 0, cnt


def _wmean(vals, wts):
    w = np.asarray(wts, dtype=np.float64)
    return float(np.sum(np.asarray(vals, dtype=np.float64) * w)
                 / max(1e-30, float(w.sum())))


def _wstd(vals, wts):
    v = np.asarray(vals, dtype=np.float64)
    w = np.asarray(wts, dtype=np.float64)
    if v.size == 0 or float(w.sum()) <= 0.0:
        return 0.0
    mu = float(np.sum(v * w) / float(w.sum()))
    return float(math.sqrt(max(0.0, float(
        np.sum(w * (v - mu) ** 2) / float(w.sum())))))


def _layout_blocks(patch: _Patch):
    Zraw, present, cnt = _polar_samples(patch)
    # polarized path: center the RAW samples (count-weighted), then
    # downstream stats weight cells by their valid-pixel counts so
    # 1-pixel cells never count as full cells [Part 2B4].
    Z = Zraw.copy()
    if present.any():
        Z = np.where(present, Zraw - _wmean(Zraw[present], cnt[present]),
                     0.0)
    # [Audit B2] coverage = valid disk pixels / disk pixels.  The old
    # present.mean() over the 8x64 polar grid can never reach 0.5 at
    # small radii (an r=8 disk has ~200 px < 256 cells), making
    # LAYOUT structurally invalid exactly where tiers live.
    _vm = patch.disk & patch.plane("valid")
    present_frac = float(_vm.sum()) / max(1, int(patch.disk.sum())) \
        if patch.disk.any() else 0.0
    c_pol = _wstd(Z[present], cnt[present]) if present.any() else 0.0
    ang0c = patch.lum_ang0_center % math.pi   # [Part 2B1] lum-only
    shift = int(round(ang0c / (2.0 * math.pi) * 64.0)) % 64
    bright0 = [(shift - 16 + k) % 64 for k in range(32)]
    dark0 = [(shift + 16 + k) % 64 for k in range(32)]
    prof = np.where(present, Z, np.nan)
    _halves_ok = bool(present[:, bright0].any()
                      and present[:, dark0].any())
    if _halves_ok:
        half_diff = float(
            _wmean(Z[:, bright0][present[:, bright0]],
                   cnt[:, bright0][present[:, bright0]])
            - _wmean(Z[:, dark0][present[:, dark0]],
                     cnt[:, dark0][present[:, dark0]]))
    else:
        half_diff = 0.0
    ratio = abs(half_diff) / c_pol if c_pol > 0.0 else 0.0
    # [Audit C7] sector alignment trusts ang0_center only when the
    # pooled orientation is coherent AND above the trace floor -
    # on isotropic blobs/crosses the axis spins arbitrarily between
    # frames and aligned sectors become noise.
    _dir_ok = bool(patch.lum_coherence >= DIR_COHERENCE_MIN
                   and patch.lum_trace >= TRACE_FLOOR)
    polarity_valid = bool(c_pol >= CONTRAST_FLOOR
                          and present_frac >= 0.5
                          and ratio >= POLARITY_FLOOR
                          and _dir_ok)
    base_shift = (shift + 32) % 64 if half_diff < 0.0 else shift
    center_c = _wmean(Z[0][present[0]], cnt[0][present[0]]) \
        if present[0].any() else 0.0
    outer_c = _wmean(Z[7][present[7]], cnt[7][present[7]]) \
        if present[7].any() else 0.0
    center_ok = bool(cnt[0].sum() >= LAYOUT_SECTOR_MIN_PX
                     and cnt[7].sum() >= LAYOUT_SECTOR_MIN_PX)
    # ---- polarized (spec v11.0 + [1D.5] finer radial profile):
    # 4 ring groups x 8 angular sectors (pi/4 sectors centred at
    # ang0 + k*pi/4 over the full circle, bright half toward ang0
    # after the pi flip) + centre-outer [32] + log-contrast [33] +
    # normalized polarity [34].
    pol_vec = np.zeros(35, dtype=np.float64)
    pol_mask = [False] * 35
    if c_pol > 0.0:
        for gi, rows in enumerate(((0, 1), (2, 3), (4, 5), (6, 7))):
            sub_z = Z[list(rows)]
            sub_p = present[list(rows)]
            sub_c = cnt[list(rows)]
            for k in range(8):
                cols = [(base_shift + 8 * k - 4 + j) % 64
                        for j in range(8)]
                sel = sub_p[:, cols]
                _px = float(sub_c[:, cols][sel].sum()) if sel.any() else 0.0
                if sel.any() and _px >= LAYOUT_SECTOR_MIN_PX:
                    pol_vec[gi * 8 + k] = _wmean(
                        sub_z[:, cols][sel], sub_c[:, cols][sel]) / c_pol
                    pol_mask[gi * 8 + k] = True
        if center_ok:
            pol_vec[32] = (center_c - outer_c) / c_pol
            pol_mask[32] = True
        #: [1D.5] log contrast (c_pol was metadata-only) and the
        #: normalized polarity magnitude.  The polarity sign is
        #: consumed by the pi-flip canonicalization (bright half
        #: toward ang0), so the stored canonical value is
        #: +|half_diff|/c_pol; a pre-flip signed value would break
        #: pi-rotation invariance of the form.
        pol_vec[33] = float(math.log(max(c_pol, 1e-12)))
        pol_mask[33] = True
        if _halves_ok:
            pol_vec[34] = float(abs(half_diff) / c_pol)
            pol_mask[34] = True
    pol = V3Block(vec=tuple(float(v) for v in pol_vec),
                  valid=bool(polarity_valid),
                  valid_mask=_sync_mask(pol_mask, polarity_valid),
                  dir_valid=bool(polarity_valid),
                  coherence=float(min(1.0, ratio)),
                  polarity_valid=bool(polarity_valid),
                  axial_valid=False, contrast=float(c_pol))
    # ---- axial: fold the RAW samples FIRST, then center the folded
    # field [Part 2B4] - folding the pol-centered Z leaked polarity
    # into ax under asymmetric missing data.  Folded cells weight by
    # their combined pixel counts.
    F = np.zeros((8, 32), dtype=np.float64)
    Fcnt = np.zeros((8, 32), dtype=np.float64)
    fpresent = np.zeros((8, 32), dtype=bool)
    for s_ in range(32):
        ca, cb = cnt[:, s_], cnt[:, s_ + 32]
        tot = ca + cb
        both = present[:, s_] & present[:, s_ + 32]
        F[both, s_] = (Zraw[both, s_] * ca[both]
                       + Zraw[both, s_ + 32] * cb[both]) \
            / np.maximum(tot[both], 1.0)
        only_a = present[:, s_] & ~present[:, s_ + 32]
        only_b = present[:, s_ + 32] & ~present[:, s_]
        F[only_a, s_] = Zraw[only_a, s_]
        F[only_b, s_] = Zraw[only_b, s_ + 32]
        Fcnt[:, s_] = tot
        fpresent[:, s_] = both | only_a | only_b
    if fpresent.any():
        F = np.where(fpresent,
                     F - _wmean(F[fpresent], Fcnt[fpresent]), 0.0)
    c_ax = _wstd(F[fpresent], Fcnt[fpresent]) if fpresent.any() else 0.0
    # ax centre/outer from the FOLDED centered field (not pol's Z)
    ax_center_c = _wmean(F[0][fpresent[0]], Fcnt[0][fpresent[0]]) \
        if fpresent[0].any() else 0.0
    ax_outer_c = _wmean(F[7][fpresent[7]], Fcnt[7][fpresent[7]]) \
        if fpresent[7].any() else 0.0
    ax_center_ok = bool(Fcnt[0].sum() >= LAYOUT_SECTOR_MIN_PX
                        and Fcnt[7].sum() >= LAYOUT_SECTOR_MIN_PX)
    # [Part 1.1] LAYOUT-ax is the low-coherence FALLBACK for
    # LAYOUT-pol: it must NOT share pol's _dir_ok gate (that starved
    # the fallback exactly when needed).  Instead, sector dims are
    # orientation-aligned and are masked off when the axis is
    # unreliable; the rotation-invariant centre-outer dim (and the
    # folded radial profile it summarises) stays valid.
    axial_valid = bool(c_ax >= CONTRAST_FLOOR and present_frac >= 0.5)
    shift_ax = int(round(ang0c / math.pi * 32.0)) % 32
    # ---- axial (spec v11.0 + [1D.5] finer radial profile): 4 ring
    # groups x 4 axial sectors (pi/4 each) CENTRED at ang0 + k*pi/4
    # - sector k covers folded bins shift_ax+8k-4 .. shift_ax+8k+3
    # (NOT split at ang0) - plus centre-outer [16] and log(c_ax)
    # [17], normalised by the true axial contrast c_ax.
    ax_vec = np.zeros(18, dtype=np.float64)
    ax_mask = [False] * 18
    if c_ax > 0.0 and _dir_ok:
        for gi, rows in enumerate(((0, 1), (2, 3), (4, 5), (6, 7))):
            sub_f = F[list(rows)]
            sub_p = fpresent[list(rows)]
            sub_c = Fcnt[list(rows)]
            for k in range(4):
                cols = [(shift_ax + 8 * k - 4 + j) % 32
                        for j in range(8)]
                sel = sub_p[:, cols]
                _px = float(sub_c[:, cols][sel].sum()) if sel.any() else 0.0
                if sel.any() and _px >= LAYOUT_SECTOR_MIN_PX:
                    ax_vec[gi * 4 + k] = _wmean(
                        sub_f[:, cols][sel], sub_c[:, cols][sel]) / c_ax
                    ax_mask[gi * 4 + k] = True
    if c_ax > 0.0 and ax_center_ok:
        # rotation-invariant centre-outer dim: valid even when the
        # alignment axis is unreliable (sector dims stay masked then)
        ax_vec[16] = (ax_center_c - ax_outer_c) / c_ax
        ax_mask[16] = True
    if c_ax > 0.0:
        #: [1D.5] log-contrast: valid with the centre-outer fallback
        #: (rotation/reflection invariant scalar), so the axial
        #: fallback pair is dims {16, 17}.
        ax_vec[17] = float(math.log(max(c_ax, 1e-12)))
        ax_mask[17] = True
    #: [1A.3 typo fix] with no orientation-aligned sector dims the
    #: axial form stands or falls with the rotation-invariant
    #: centre-outer dim [16] (was ax_mask[0] over ax_mask[1:];
    #: index moved by the [1D.5] finer radial profile).
    if not any(ax_mask[:16]):
        axial_valid = bool(axial_valid and ax_mask[16])
    ax = V3Block(vec=tuple(float(v) for v in ax_vec),
                 valid=bool(axial_valid),
                 valid_mask=_sync_mask(ax_mask, axial_valid),
                 dir_valid=False, coherence=float(min(1.0, ratio)),
                 polarity_valid=False, axial_valid=bool(axial_valid),
                 contrast=float(c_ax))
    return pol, ax


# ------------------------------------------------------------- public
def extract_forms(precompute, anchor, radius) -> Dict[str, V3Block]:
    """All six v3 forms for one (anchor, radius) on a precompute dict.

    ``precompute`` is a placemap ``_view_precompute`` return (with
    ``o1_s``/``o2_s`` exposed).  ``anchor`` is pixel ``(x, y)``."""
    patch = _Patch(precompute, anchor, radius)
    full, coll = _boundary_blocks(patch)
    pol, ax = _layout_blocks(patch)
    return {
        "BOUNDARY-full": full,
        "BOUNDARY-collapsed": coll,
        "COLOUR": _colour_block(patch),
        "SURFACE": _surface_block(patch),
        "LAYOUT-pol": pol,
        "LAYOUT-ax": ax,
    }


def extract_form(precompute, anchor, radius, form) -> V3Block:
    return extract_forms(precompute, anchor, radius)[form]


def select_boundary_form(a: V3Block, b: V3Block) -> str:
    """Two-sided rule: collapsed iff either side lacks dir_valid."""
    return "BOUNDARY-full" if (a.dir_valid and b.dir_valid) \
        else "BOUNDARY-collapsed"


def select_layout_form(a: V3Block, b: V3Block) -> str:
    """Two-sided rule: axial iff either side lacks polarity_valid.

    Inputs are the two patches' LAYOUT-pol blocks."""
    return "LAYOUT-pol" if (a.polarity_valid and b.polarity_valid) \
        else "LAYOUT-ax"


class MultiScaleV3:
    """Lazy per-tier v2 precompute cache + v3 form extraction.

    Radii come from :func:`radii_for_shape` (short_side /
    {32, 22, 16}); each tier's precompute is built once via
    placemap ``_view_precompute`` and cached."""

    def __init__(self, grey, rgb):
        self.grey = grey
        self.rgb = rgb
        self._cache: Dict[float, dict] = {}

    def radii(self) -> Tuple[int, ...]:
        return radii_for_shape(np.asarray(self.grey).shape)

    def precompute(self, radius) -> dict:
        key = float(radius)
        if key not in self._cache:
            from channels_placemap.placemap_v2_precompute import _view_precompute
            self._cache[key] = _view_precompute(self.grey, self.rgb, key)
        return self._cache[key]

    def forms(self, anchor, radius) -> Dict[str, V3Block]:
        return extract_forms(self.precompute(radius), anchor, radius)

    def tier_agreement(self, anchor) -> Dict[str, V3Block]:
        """[1D.5] cross-scale tier agreement per pair-form.

        Extracts BOUNDARY-full / COLOUR / SURFACE / LAYOUT-pol at
        every tier radius and reports adjacent-tier agreement dims
        [agree(t1,t2), agree(t2,t3)] on shared-valid dims:
        agree = mean_d clip(1 - |a-b|/(|a|+|b|+eps), 0, 1) with a
        relative floor eps = 1e-9*(|a|+|b|) + 1e-18 (two identical
        zero dims agree at 1.0 but only count when both sides
        measured them).  These blocks are measurement-only: mining
        records carry a single radius per endpoint, so FIT
        registration (FORM_DIMS / artifact curves) lands with the
        Step-2 refit, not here."""
        pair_forms = ("BOUNDARY-full", "COLOUR", "SURFACE",
                      "LAYOUT-pol")
        tiers = [self.forms(anchor, r) for r in self.radii()]
        out: Dict[str, V3Block] = {}
        for f in pair_forms:
            vec = np.zeros(2, dtype=np.float64)
            mask = [False, False]
            for i in range(min(2, len(tiers) - 1)):
                a, b = tiers[i][f], tiers[i + 1][f]
                _sh = [d for d in range(len(a.vec))
                       if a.valid_mask[d] and b.valid_mask[d]]
                if _sh:
                    _ag = []
                    for d in _sh:
                        _den = abs(float(a.vec[d])) + abs(float(b.vec[d]))
                        _ag.append(1.0 - abs(float(a.vec[d])
                                             - float(b.vec[d]))
                                   / (_den + 1e-9 * _den + 1e-18))
                    vec[i] = float(np.clip(np.mean(_ag), 0.0, 1.0))
                    mask[i] = True
            out[f] = V3Block(vec=tuple(float(v) for v in vec),
                             valid=any(mask),
                             valid_mask=_sync_mask(mask, any(mask)),
                             dir_valid=False, coherence=0.0)
        return out

```
