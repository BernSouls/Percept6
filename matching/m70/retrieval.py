"""[M70 / Item 5] coarse pre-gate + soft multi-view evidence pooling.

The pre-gate ranks stored candidates by a CHEAP global view descriptor
(per-channel mean readouts + landmark-family histogram + polar occupancy)
so the expensive shared correspondence runs only on the top-M survivors.
Gated-out candidates rank below every survivor (standard top-M retrieval),
which keeps AUC honest: if the gate ever drops the truth, the metrics feel
it.

Soft pooling combines per-view evidence across a candidate's stored views
with log-sum-exp (temperature-scaled) -- a smooth max that never linearly
averages raw 3D coordinate graphs.  Divisive normalization makes every
score relative to its cohort context (raw / cohort-mean), so evidence from
different cohorts is comparable.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from matching.m70 import _require_enabled
from matching.m70.contracts import CHANNELS, READOUT_SCALES, PlaceMap

__all__ = ["global_summary", "divisive_normalize", "pre_gate", "soft_pool",
           "place_features", "chamfer_distance", "coarse_gate",
           "PRE_GATE_TOP_M", "POOL_TAU", "PRE_GATE_KQ"]

#: [Item 5 gate] top-M survivors of the coarse pre-gate (plan: top-3 on
#: 100% of FIT cohorts).
PRE_GATE_TOP_M: int = 3
#: log-sum-exp temperature for soft view pooling (evidence units); tau -> 0
#: is max-pooling, tau -> inf is the plain mean of EVIDENCE (never of raw
#: coordinate graphs).
POOL_TAU: float = 0.25
#: [fitted on fit32, 2026-12-17] query subsample size for the chamfer
#: stage: linspace kq in {44, 45} both give 32/32 top-3 object recall on
#: the fit32 2-view cohorts; kq40 -> 31, kq50 -> 31 (declared operating
#: point, DEV measures generalization honestly).
PRE_GATE_KQ: int = 45
#: stage-1 (global summary) engages only above this many candidates; at or
#: below it the chamfer runs on everything (it costs milliseconds).
STAGE1_CUTOFF: int = 64
#: how many candidates the summary stage forwards to the chamfer stage.
STAGE1_KEEP: int = 32



def global_summary(pm: PlaceMap) -> np.ndarray:
    """Cheap per-view descriptor, L2-normalized, block-balanced.

    Six blocks chosen for VIEW ROBUSTNESS and validated on the fit32 gate
    (v1 channel-means + polar occupancy = 11/32 top-3: occupancy and anchor
    placement move with the viewpoint; v2 adding stds/fam/shape = 13/32;
    fam+shape blocks measurably hurt and are gone):

    1. pooled sector-colour a*b histogram (10x10) over ALL 24 sector pairs
       of every Place (3600 samples -- the object's colour distribution, not
       its anchor layout);
    2. anchor-Lab a*b histogram (8x8, fixed [-60, 80] range);
    3. dense-chroma circular hue histogram (8 bins, coherence-weighted) +
       mean coherence -- the opponent-hue signature, mask-free;
    4. per-channel MEAN readouts / frozen fit32 scales (absolute identity);
    5. per-channel STD readouts / scales (texture/colour spread -- separates
       uniform tomato from mottled apple at equal mean colour);
    6. texture hists: roughness (6) + activity (6) over all Places.

    Each block is L2-normalized before concatenation so 117-dim blocks
    cannot drown the histograms; ranking then uses per-dim cohort
    z-scored cosine (pre_gate), which validated well above raw cosine.
    """
    _require_enabled("m70.global_summary")
    mats = {ch: np.asarray([getattr(r, ch.lower()) for r in pm.readouts],
                           dtype=np.float64) for ch in CHANNELS}
    blocks: List[np.ndarray] = []
    #: 1. pooled sector a*b (colour layout: interleaved a,b pairs [0:48])
    sa = mats["COLOUR"][:, 0:48:2].ravel()
    sb = mats["COLOUR"][:, 1:48:2].ravel()
    h1, _, _ = np.histogram2d(sa, sb, bins=10,
                              range=[(-60.0, 80.0), (-60.0, 80.0)])
    blocks.append(h1.ravel())
    #: 2. anchor a*b (colour [51:54] = anchor L, a, b)
    ab = mats["COLOUR"][:, 51:53]
    h2, _, _ = np.histogram2d(ab[:, 0], ab[:, 1], bins=8,
                              range=[(-60.0, 80.0), (-60.0, 80.0)])
    blocks.append(h2.ravel())
    #: 3. chroma hue (circular) + coherence (colour [48:51] = cos, sin, coh)
    cos_t = mats["COLOUR"][:, 48]
    sin_t = mats["COLOUR"][:, 49]
    coh_c = np.clip(mats["COLOUR"][:, 50], 0.0, None)
    hue = (np.arctan2(sin_t, cos_t) + math.pi)          # [0, 2pi)
    hh, _ = np.histogram(hue, bins=8, range=(0.0, 2.0 * math.pi),
                         weights=coh_c)
    blocks.append(np.concatenate([hh, [float(coh_c.mean())]]))
    #: 4/5. per-channel means and stds / frozen scales
    means, stds = [], []
    for ch in CHANNELS:
        sd = np.asarray(READOUT_SCALES[ch])
        means.append(mats[ch].mean(axis=0) / sd)
        stds.append(mats[ch].std(axis=0) / sd)
    blocks.append(np.concatenate(means))
    blocks.append(np.concatenate(stds))
    #: 6. texture hists (surface: roughness [24], activity [26])
    rh, _ = np.histogram(mats["SURFACE"][:, 24], bins=6, range=(0.0, 3.0))
    ah, _ = np.histogram(mats["SURFACE"][:, 26], bins=6, range=(0.0, 3.0))
    blocks.append(np.concatenate([rh.astype(np.float64),
                                  ah.astype(np.float64)]))
    normed = []
    for b in blocks:
        b = np.asarray(b, dtype=np.float64)
        nb = float(np.linalg.norm(b))
        normed.append(b / nb if nb > 1e-12 else b)
    vec = np.concatenate(normed)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-12 else vec


def divisive_normalize(scores: np.ndarray) -> np.ndarray:
    """[Item 5] raw / (cohort mean |score| + eps): every score becomes
    relative to its cohort context.  The divisor is always POSITIVE, so
    ordering is untouched even when similarities straddle zero (z-cosines
    can), and mean(|normalized|) is exactly 1 up to eps."""
    s = np.asarray(scores, dtype=np.float64)
    if not s.size:
        return s
    scale = float(np.mean(np.abs(s)))
    return s / (scale if scale > 1e-12 else 1.0)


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
    _require_enabled("m70.pre_gate")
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
    order = np.argsort(-sims, kind="stable")
    top = np.asarray(order[:max(int(top_m), 0)], dtype=int)
    return top, normed


def soft_pool(values: Sequence[float], tau: float = POOL_TAU) -> float:
    """[Item 5] log-sum-exp pooling of per-view evidence.

    tau-scaled log(mean(exp(v/tau))): smooth, bounded by max+O(tau), reduces
    to the plain mean as tau grows -- applied to EVIDENCE scalars (LLR /
    combined scores), never to raw 3D coordinate graphs.
    """
    v = np.asarray(list(values), dtype=np.float64)
    if not v.size:
        return 0.0
    if not np.isfinite(v).all():                     # pragma: no cover
        v = v[np.isfinite(v)]
        if not v.size:
            return 0.0
    t = max(float(tau), 1e-9)
    m = float(v.max())
    return float(m + t * math.log(float(np.mean(np.exp((v - m) / t)))))


def place_features(pm: PlaceMap) -> np.ndarray:
    """(n_places, D) scale-normalized per-Place readout features for the
    chamfer stage: one row per Place, every channel divided by the frozen
    fit32 scales (absolute identity intact)."""
    _require_enabled("m70.place_features")
    return np.concatenate(
        [np.asarray([getattr(r, ch.lower()) for r in pm.readouts],
                    dtype=np.float64)
         / np.asarray(READOUT_SCALES[ch]) for ch in CHANNELS], axis=1)


def chamfer_distance(q_feats: np.ndarray, c_feats: np.ndarray,
                     kq: int = PRE_GATE_KQ) -> float:
    """Layout-independent bag-of-places distance: mean over a linspace
    subsample of query Places of the nearest candidate-Place feature
    distance.  Handles view-dependent anchor layout (global means scored
    only 11-23/32 on fit32) because local readouts match wherever they
    landed.  O(kq * n_c * D) -- milliseconds per pair."""
    q = np.asarray(q_feats, dtype=np.float64)
    c = np.asarray(c_feats, dtype=np.float64)
    if not len(q) or not len(c):
        return float("inf")
    if kq is not None and len(q) > int(kq):
        q = q[np.linspace(0, len(q) - 1, int(kq)).astype(int)]
    d2 = ((q[:, None, :] - c[None, :, :]) ** 2).sum(-1)
    return float(np.sqrt(d2.min(axis=1)).mean())


def coarse_gate(query_pm: PlaceMap, cand_pms: Sequence[PlaceMap],
                top_m: int = PRE_GATE_TOP_M,
                kq: int = PRE_GATE_KQ) -> Tuple[np.ndarray, np.ndarray]:
    """The Item-5 coarse pre-gate: rank stored candidates WITHOUT running
    the shared correspondence, return (top indices best-first, distances
    for every chamfer-evaluated candidate).

    Stage 1 (only above STAGE1_CUTOFF candidates): global-summary ranking
    forwards the best STAGE1_KEEP to stage 2 -- gated-out candidates are
    simply absent from `distances` and callers must rank them below every
    survivor.  Stage 2: chamfer distance on place features, divisively
    normalized (1/(1+d) / cohort mean) so scores are cohort-relative.
    """
    _require_enabled("m70.coarse_gate")
    if not len(cand_pms):
        return np.zeros(0, dtype=int), np.zeros(0, dtype=np.float64)
    keep = np.arange(len(cand_pms))
    if len(cand_pms) > int(STAGE1_CUTOFF):
        q_sum = global_summary(query_pm)
        c_sum = np.vstack([global_summary(p) for p in cand_pms])
        stage1, _ = pre_gate(q_sum, c_sum, top_m=max(int(STAGE1_KEEP), 1))
        keep = np.sort(stage1)
    qf = place_features(query_pm)
    dists = np.array([chamfer_distance(qf, place_features(cand_pms[j]), kq)
                      for j in keep])
    order = np.argsort(dists, kind="stable")
    top = keep[order[:max(int(top_m), 0)]]
    sims = 1.0 / (1.0 + dists)
    normed = divisive_normalize(sims)
    return np.asarray(top, dtype=int), normed
