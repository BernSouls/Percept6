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
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import contracts as CT
from matching.m70.contracts import (CHANNELS, KERNEL_MODE, KERNEL_MODES,
                                    READOUT_DIMS, READOUT_SCALES,
                                    READOUT_TEMPERATURE, PlaceMap)

def _version_from_width(width: int) -> str:
    """Recover descriptor version from the concatenated feature width."""
    for ver in CT.DESCRIPTOR_VERSIONS:
        dims = CT.readout_dims_for(ver)
        if sum(dims[ch] for ch in FEATURE_CHANNELS) == int(width):
            return ver
    raise ValueError("unknown feature width %r" % (width,))
from matching.m70.placemap import _in_region

__all__ = ["global_summary", "divisive_normalize", "pre_gate", "soft_pool",
           "place_features", "chamfer_distance", "coarse_gate",
           "PRE_GATE_TOP_M", "POOL_TAU", "PRE_GATE_KQ",
           "STAGE1_CUTOFF", "STAGE1_KEEP"]

#: [Item 5 gate] top-M survivors of the coarse pre-gate (plan: top-3 on
#: 100% of FIT cohorts).
PRE_GATE_TOP_M: int = 3
#: [audit 2C / Finding T, RESOLVED on fit32 2026-12-18] the chamfer stage
#: scores ALL FOUR channels (V1: BOUNDARY + COLOUR + SURFACE + STRUCTURE,
#: each temp/dim balanced in :func:`place_features`).  Finding T said
#: STRUCTURE (r_norm, theta -- object-centered layout) cannot live in a
#: channel set that CLAIMS layout independence; the honest resolution is to
#: drop the claim, not the channel: stage-2 is a bag-of-places distance
#: over local readouts (no global layout is compared), and including
#: STRUCTURE makes top-3 fit32 recall kq-INVARIANT -- a constant 31/32 at
#: every subset size in {32, 45, 64, None}, versus a brittle 29..32 spread
#: without it (measured; tests/test_m70_retrieval.py pins the ladder).
#: The correspondence still scores all four channels at the shared pair.
FEATURE_CHANNELS: Tuple[str, ...] = CHANNELS
#: log-sum-exp temperature for soft view pooling (evidence units); tau -> 0
#: is max-pooling, tau -> inf is the plain mean of EVIDENCE (never of raw
#: coordinate graphs).
POOL_TAU: float = 0.25
#: [audit 2C] chamfer query subsample: None = ALL query Places.  The
#: old integer kq=45 overfit one fit32 view pair (kq40 -> 31/32, kq44/45
#: -> 32/32, kq50 -> 31/32) AND sliced salience order.  Using every Place
#: is order-independent; tests/test_m70_retrieval.py asserts recall is
#: stable across subset sizes {32, 45, 64, None} instead of trusting one
#: brittle integer.
PRE_GATE_KQ: Optional[int] = None
#: stage-1 (global summary) engages only above this many candidates; at or
#: below it the chamfer runs on everything (it costs milliseconds).
STAGE1_CUTOFF: int = 64
#: how many candidates the summary stage forwards to the chamfer stage.
STAGE1_KEEP: int = 32



def global_summary(pm: PlaceMap,
                   region: Optional[Sequence[float]] = None) -> np.ndarray:
    """Cheap per-view descriptor, L2-normalized, block-balanced.

    STAGE-1 ONLY: this runs above ``STAGE1_CUTOFF`` candidates (the fit32 /
    dev16 gates at <= 64 stored views bypass it, so their 32/32 + 16/16
    results are stage-2 chamfer results; stage-1 recall itself is pinned by
    the forced-cutoff test in tests/test_m70_retrieval.py).

    Six blocks (audit 2D reconciliation -- chroma-edge orientation/texture
    were reported dropped in the Item-5 milestone but were never removed
    here; they stay as COARSE prefilter features, disqualified by the fusion
    ladder only for fine ranking where their same-object cosines go negative):

    1. pooled sector-colour a*b histogram (10x10) over ALL 24 sector pairs
       of every Place (3600 samples -- the object's colour distribution, not
       its anchor layout);
    2. anchor-Lab a*b histogram (8x8, fixed [-60, 80] range);
    3. dense-chroma-edge AXIAL orientation histogram (8 bins over [0, pi),
       coherence-weighted) + mean coherence -- note the column is the
       double-angle local chroma EDGE orientation (not a hue angle), already
       canonical-frame relative; mask-free (Finding G);
    4. per-channel MEAN readouts / frozen fit32 scales (absolute identity);
    5. per-channel STD readouts / scales (texture/colour spread -- separates
       uniform tomato from mottled apple at equal mean colour);
    6. texture hists: roughness (6 bins over [0, 50] -- the clip range of
       the std/mean activity ratio, audit 2D: the old (0, 3) range stuffed
       every value >= 3 into one bin) + activity (6 bins over [0, 3]).

    fam+shape blocks measurably hurt in the v2 ladder (13/32) and are gone.
    Each block is L2-normalized before concatenation so the readout
    blocks cannot drown the histograms; ranking then uses per-dim cohort
    z-scored cosine (pre_gate), which validated well above raw cosine.
    """
    places, readouts = list(pm.places), list(pm.readouts)
    version = CT.descriptor_version_of_readouts(readouts)
    if region is not None:
        #: [v2 / section 7 fovea] the descriptor reads ONLY Places inside
        #: the ROI; out-of-region anchors cannot shift the summary.
        keep = _in_region(np.asarray([p.anchor for p in places],
                                     dtype=np.float64), region)
        if not keep.any():
            raise ValueError("region contains no Places for %r"
                             % (pm.view_id,))
        places = [p for p, k in zip(places, keep) if k]
        readouts = [r for r, k in zip(readouts, keep) if k]
    mats = {ch: np.asarray([getattr(r, ch.lower()) for r in readouts],
                           dtype=np.float64) for ch in CHANNELS}
    #: [Build A2] soft figure_weight enters downstream scoring: Places that
    #: are mostly backdrop contribute less to the coarse descriptor; default
    #: 1.0 (uniform masks / cluttered-border abstention) leaves it unchanged.
    w_fig = np.asarray([float(getattr(p, "figure_weight", 1.0))
                        for p in places], dtype=np.float64)
    w_fig = np.clip(w_fig, 0.0, 1.0)
    w_tot = float(w_fig.sum())
    blocks: List[np.ndarray] = []
    col = mats["COLOUR"]
    srf = mats["SURFACE"]
    if version == "v1":
        #: 1. pooled sector a*b (v1 colour layout: interleaved [0:48])
        sa = col[:, 0:48:2].ravel()
        sb = col[:, 1:48:2].ravel()
        h1, _, _ = np.histogram2d(sa, sb, bins=10,
                                  range=[(-60.0, 80.0), (-60.0, 80.0)],
                                  weights=np.repeat(w_fig, 24))
        blocks.append(h1.ravel())
        #: 2. anchor a*b (v1 [51:54] = anchor L, a, b -> a*,b* = [52:54])
        ab = col[:, 52:54]
        h2, _, _ = np.histogram2d(ab[:, 0], ab[:, 1], bins=8,
                                  range=[(-60.0, 80.0), (-60.0, 80.0)],
                                  weights=w_fig)
        blocks.append(h2.ravel())
        #: 3. chroma-edge orientation (AXIAL double-angle [48:51])
        cos_t = col[:, 48]
        sin_t = col[:, 49]
        coh_c = np.clip(col[:, 50], 0.0, None)
        chroma_theta = np.mod(0.5 * np.arctan2(sin_t, cos_t), math.pi)
        hh, _ = np.histogram(chroma_theta, bins=8, range=(0.0, math.pi),
                             weights=coh_c * w_fig)
        mean_coh = (float(np.sum(coh_c * w_fig) / w_tot) if w_tot > 1e-12
                    else float(coh_c.mean()))
        blocks.append(np.concatenate([hh, [mean_coh]]))
    else:
        #: [Build F2] v2 COLOUR (8 dims) = inner/outer a*,b* (0:4),
        #: spread a*,b* (4:6), SNR confidence (6), abstain flag (7).
        #: Abstained Places do not contribute colour histograms/spread.
        if col.shape[1] != 8:
            raise ValueError("v2 COLOUR expects 8 dims, got %d" % col.shape[1])
        conf = np.clip(np.nan_to_num(col[:, 6], nan=0.0), 0.0, 1.0)
        valid = col[:, 7] <= 0.5
        w_col = w_fig * np.where(valid, np.maximum(conf, 1e-6), 0.0)
        w_col_tot = float(w_col.sum())
        sa = col[:, [0, 2]].ravel()
        sb = col[:, [1, 3]].ravel()
        h1, _, _ = np.histogram2d(sa, sb, bins=10,
                                  range=[(-60.0, 80.0), (-60.0, 80.0)],
                                  weights=np.repeat(w_col, 2))
        blocks.append(h1.ravel())
        ab = np.column_stack([col[:, [0, 2]].mean(axis=1),
                              col[:, [1, 3]].mean(axis=1)])
        h2, _, _ = np.histogram2d(ab[:, 0], ab[:, 1], bins=8,
                                  range=[(-60.0, 80.0), (-60.0, 80.0)],
                                  weights=w_col)
        blocks.append(h2.ravel())
        sp = col[:, 4:6]
        if w_col_tot > 1e-12:
            sp_mean = np.sum(sp * w_col[:, None], axis=0) / w_col_tot
            conf_mean = float(np.sum(conf * w_col) / w_col_tot)
            abst_mean = float(np.sum(col[:, 7] * w_fig) / max(w_tot, 1e-12))
        elif w_tot > 1e-12:
            sp_mean = np.sum(sp * w_fig[:, None], axis=0) / w_tot
            conf_mean = 0.0
            abst_mean = 1.0
        else:
            sp_mean = sp.mean(axis=0)
            conf_mean = 0.0
            abst_mean = 1.0
        blocks.append(np.concatenate([sp_mean, [float(np.mean(sp_mean)),
                                                conf_mean, abst_mean]]))
    #: 4/5. per-channel means and stds / version-specific scales
    #: [Build F3 / #2] for v2 COLOUR the mean/std blocks pool with `w_col`
    #: (figure_weight x confidence x NOT-abstained): abstained Places are
    #: EXCLUDED from the denominator, not 0.0 samples.
    if version == "v2":
        _w_col_pool = w_col
    else:
        _w_col_pool = w_fig
    scales = CT.readout_scales_for(version)
    #: [Build F] figure_weight is border/colour-derived: only COLOUR pooling
    #: uses it.  BOUNDARY / SURFACE / STRUCTURE statistics stay unweighted
    #: so colour cannot leak into non-colour retrieval blocks.
    w_ones = np.ones_like(w_fig)
    w_tot_ones = float(w_ones.sum())
    means, stds = [], []
    for ch in CHANNELS:
        sd = np.asarray(scales[ch])
        w_ch = _w_col_pool if ch == "COLOUR" else w_ones
        tot_ch = float(_w_col_pool.sum()) if ch == "COLOUR" else w_tot_ones
        if tot_ch > 1e-12:
            mu = np.sum(mats[ch] * w_ch[:, None], axis=0) / tot_ch
            var = np.sum(((mats[ch] - mu[None, :]) ** 2)
                         * w_ch[:, None], axis=0) / tot_ch
            sdev = np.sqrt(np.maximum(var, 0.0))
        else:
            mu = mats[ch].mean(axis=0)
            sdev = mats[ch].std(axis=0)
        # [Audit] v2 COLOUR metadata dims [6, 7] (conf/abstain) carry
        # no summary statistics: zero their mean/std entries (width
        # stays 8) in BOTH pooling branches, so neither enters the
        # global-summary distances.
        _fsl = CT.feature_dim_slice(ch, version)
        if _fsl is not None:
            _keep = np.zeros(mu.shape[0], dtype=bool)
            _keep[_fsl] = True
            mu = np.where(_keep, mu, 0.0)
            sdev = np.where(_keep, sdev, 0.0)
        means.append(mu / sd)
        stds.append(sdev / sd)
    blocks.append(np.concatenate(means))
    blocks.append(np.concatenate(stds))
    if version == "v1":
        rh, _ = np.histogram(srf[:, 24], bins=6, range=(0.0, 50.0))
        ah, _ = np.histogram(srf[:, 26], bins=6, range=(0.0, 3.0))
    else:
        #: v2 SURFACE = [fine, med, coarse, contrast, ...]; coarse energy
        #: and contrast keep non-collapsed absolute ranges.
        rh, _ = np.histogram(srf[:, 2], bins=6, range=(0.0, 5.0))
        ah, _ = np.histogram(srf[:, 3], bins=6, range=(0.0, 3.0))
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
    can), and mean(|normalized|) is exactly 1 up to eps.

    [Finding V] RANKING ONLY.  These cohort-relative numbers must NEVER be
    fed raw into the fixed ``chance == 0.0`` LLR calibration (Evidence):
    their scale depends on the candidate cohort, while the zero-signal LLR
    contract requires an absolute, cohort-independent evidence scale."""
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


def soft_pool(values: Sequence[float], tau: float = POOL_TAU,
              mode: str = "soft_pool") -> float:
    """[Item 5] pooling of per-view evidence across stored gallery views.

    Modes:
    * ``"soft_pool"`` (default): tau-scaled log(mean(exp(v/tau))): smooth,
      bounded by max + O(tau), reduces to the plain mean as tau grows.
    * ``"max"``: hard max across views.
    * ``"sum_llr"``: unnormalised sum over stored views. NOTE: ``sum_llr``
      assumes conditional independence across views -- experimental ablation only!
    * ``"lse_tau"``: log-sum-exp tau-scaled without mean normalisation.

    [M12 relabel] ``soft_pool`` is a SOFT-MAX log-sum-exp pooling of per-view
    evidence -- NOT a statistical sum of independent log-likelihoods.
    """
    if mode not in ("soft_pool", "max", "sum_llr", "lse_tau"):
        raise ValueError("unknown view_pool_mode %r" % (mode,))
    v = np.asarray(list(values), dtype=np.float64)
    if not v.size:
        return 0.0
    if not np.isfinite(v).all():                     # pragma: no cover
        v = v[np.isfinite(v)]
        if not v.size:
            return 0.0
    if mode == "max":
        return float(np.max(v))
    if mode == "sum_llr":
        return float(np.sum(v))
    t = max(float(tau), 1e-9)
    m = float(v.max())
    if mode == "lse_tau":
        return float(m + t * math.log(float(np.sum(np.exp((v - m) / t)))))
    return float(m + t * math.log(float(np.mean(np.exp((v - m) / t)))))


def place_features(pm: PlaceMap,
                   region: Optional[Sequence[float]] = None,
                   kernel_mode: str = KERNEL_MODE,
                   bag_channel_weights: Optional[Mapping[str, float]] = None
                   ) -> np.ndarray:
    """(n_places, D) per-Place readout features for the chamfer stage.

    [audit 2C] each channel block is divided by the frozen fit32 scales
    AND by ``sqrt(dim_ch * READOUT_TEMPERATURE[ch])``, so a channel's
    mean squared contribution equals ``mean(z^2) / T_ch``.  Without it
    COLOUR (v2.1: 57 dims) drowned STRUCTURE (5 dims) and the high-dim blocks
    dominated the distance.

    [v2.1 kernel consistency] ``kernel_mode`` matches the correspondence
    kernel: the stored vector is always the divided scale vector; for
    ``per_dim`` chamfer_distance converts a squared component back to
    ``dz_d^2 / T_ch = dim_ch * dv_d^2`` and uses the bounded
    ``mean_d exp(-dz_d^2 / T_ch)`` per channel (so one outlier dim cannot
    dominate the distance either); ``legacy`` keeps the L2 chamfer.

    [Finding T / V1] ``FEATURE_CHANNELS`` = all four channels (see the
    constant's ledger): STRUCTURE's object-centered polar descriptors are
    included, so this vector is NOT claimed to be layout-independent --
    the honest claim is narrower (bag of local readout vectors).
    """
    if kernel_mode not in KERNEL_MODES:
        raise ValueError("unknown kernel_mode %r" % (kernel_mode,))
    readouts = list(pm.readouts)
    version = CT.descriptor_version_of_readouts(readouts)
    if region is not None:
        #: [v2 fovea] restrict the query Places to the ROI.
        keep = _in_region(np.asarray([p.anchor for p in pm.places],
                                     dtype=np.float64), region)
        if not keep.any():
            raise ValueError("region contains no Places for %r"
                             % (pm.view_id,))
        readouts = [r for r, k in zip(readouts, keep) if k]
    scales = CT.readout_scales_for(version)
    temps = CT.readout_temperature_for(version)
    blocks = []
    for ch in FEATURE_CHANNELS:
        w_ch = 1.0
        if bag_channel_weights is not None:
            w_ch = float(bag_channel_weights.get(ch, 1.0))
            if w_ch <= 0.0:
                continue
        z = (np.asarray([getattr(r, ch.lower()) for r in readouts],
                        dtype=np.float64)
             / np.asarray(scales[ch]))
        block = z / math.sqrt(z.shape[1] * temps[ch])
        if ch == "COLOUR" and version == "v2" and block.shape[1] == 8:
            #: [Build F3 / #2] abstained rows (colour[7] > 0.5) carry NO
            #: colour measurement: NaN block -> excluded from chamfer
            #: channel means, never a fabricated zero match.
            _abst = np.asarray([r.colour for r in readouts],
                                dtype=np.float64)[:, 7] > 0.5
            block[_abst] = np.nan
        if w_ch != 1.0:
            block = block * math.sqrt(w_ch)
        blocks.append(block)
    return np.concatenate(blocks, axis=1) if blocks else np.zeros((len(readouts), 0))


def chamfer_distance(q_feats: np.ndarray, c_feats: np.ndarray,
                     kq: Optional[int] = PRE_GATE_KQ,
                     kernel_mode: str = KERNEL_MODE) -> float:
    """Mean over the query Places of the nearest candidate-Place feature
    distance (one-sided query->candidate).  O(kq * n_c * D) per pair --
    milliseconds.

    [v2.1] ``per_dim`` (default): distance = 1 - mean_ch mean_d
    exp(-dz_d^2 / T_ch), consistent with ``_score`` / ``_agr``;
    ``legacy``: the old sqrt-L2 chamfer.

    NOT layout-independent by claim: the feature vector is the four-channel
    balanced readout (see :data:`FEATURE_CHANNELS`), so this is a bag-of-
    local-readouts distance.  It survives view-dependent anchor layout
    because local readouts match wherever they landed (global means scored
    only 11-23/32 on fit32).

    [Finding V ledger] the SYMMETRIC variant (mean of both directions) was
    measured on fit32 and REJECTED: candidate->query adds a layout-coverage
    term that is noise across viewpoint changes (recall 32 -> 23 with the
    3-channel features), so the cheap mutual form stays out.
    """
    q = np.asarray(q_feats, dtype=np.float64)
    c = np.asarray(c_feats, dtype=np.float64)
    if not len(q) or not len(c):
        return float("inf")
    if kernel_mode not in KERNEL_MODES:
        raise ValueError("unknown kernel_mode %r" % (kernel_mode,))
    if kq is not None and len(q) > int(kq):
        q = q[np.linspace(0, len(q) - 1, int(kq)).astype(int)]
    if kernel_mode == "legacy":
        _diff = q[:, None, :] - c[None, :, :]
        #: [Build F3 / #2] NaN (abstained COLOUR) dims are maximally far
        #: in the ablation kernel rather than poisoning the sum.
        _diff = np.where(np.isfinite(_diff), _diff, 1e6)
        # [Audit] v2 COLOUR metadata dims [6, 7] are not feature
        # distances in legacy either: zero those columns of the
        # COLOUR block before squaring (measured dims 0..5 keep
        # the NaN->1e6 abstained-row behaviour).
        _ver_l = _version_from_width(int(q.shape[1]))
        if _ver_l == "v2":
            _dims_l = CT.readout_dims_for("v2")
            _off_l = 0
            for _ch_l in FEATURE_CHANNELS:
                _dim_l = int(_dims_l[_ch_l])
                _fsl_l = CT.feature_dim_slice(_ch_l, "v2")
                if _fsl_l is not None:
                    _diff[:, :, _off_l + _fsl_l.stop:
                          _off_l + _dim_l] = 0.0
                _off_l += _dim_l
        d2 = (_diff ** 2).sum(-1)
        return float(np.sqrt(d2.min(axis=1)).mean())
    diff2 = (q[:, None, :] - c[None, :, :]) ** 2
    version = _version_from_width(int(q.shape[1]))
    if int(c.shape[1]) != int(q.shape[1]):
        raise ValueError("query/candidate descriptor version mismatch")
    dims = CT.readout_dims_for(version)
    slices: List[Tuple[int, int, int]] = []
    off = 0
    for ch in FEATURE_CHANNELS:
        dim = dims[ch]
        slices.append((off, off + dim, dim))
        off += dim
    sim = np.zeros(diff2.shape[:2], dtype=np.float64)
    chan_ok = np.zeros(diff2.shape[:2], dtype=np.float64)
    for (s, e, dim), ch in zip(slices, FEATURE_CHANNELS):
        #: stored v_d = z_d / sqrt(dim * T_ch) -> dz_d^2 / T_ch = dim * dv_d^2
        blk = np.exp(-diff2[:, :, s:e] * float(dim))
        if ch == "COLOUR" and version == "v2":
            #: [Build F3 / #2] pairs touching an abstained Place (NaN
            #: COLOUR block) are EXCLUDED from that channel's mean --
            #: the pair's similarity averages the remaining channels
            #: only (never 0.0/1.0 fabricated colour agreement).
            #: [Audit] slice to feature dims 0..5 BEFORE the
            #: finiteness/count mean: metadata dims neither dilute
            # the mean (2/8) nor count as measured evidence.
            blk = blk[:, :, CT.feature_dim_slice(ch, version)]
            fin = np.isfinite(blk)
            pair_ok = fin.any(axis=2)
            cnt = fin.sum(axis=2)
            # explicit masked mean (no nanmean empty-slice warning)
            m = np.where(cnt > 0,
                         np.where(fin, blk, 0.0).sum(axis=2)
                         / np.maximum(cnt, 1), 0.0)
            sim += np.where(pair_ok, m, 0.0)
            chan_ok += pair_ok.astype(np.float64)
        else:
            sim += blk.mean(axis=2)
            chan_ok += 1.0
    sim = np.where(chan_ok > 0, sim / np.maximum(chan_ok, 1e-12), 0.0)
    return float((1.0 - sim.max(axis=1)).mean())


def coarse_gate(query_pm: PlaceMap, cand_pms: Sequence[PlaceMap],
                top_m: int = PRE_GATE_TOP_M,
                kq: Optional[int] = PRE_GATE_KQ,
                cand_summaries: Optional[np.ndarray] = None,
                region: Optional[Sequence[float]] = None,
                kernel_mode: str = KERNEL_MODE
                ) -> Tuple[np.ndarray, np.ndarray]:
    """The Item-5 coarse pre-gate: rank stored candidates WITHOUT running
    the shared correspondence, return ``(top indices best-first, scores
    aligned to cand_pms)``.

    [audit 2B] scores ALWAYS have length ``len(cand_pms)``: stage-1
    gated-out entries are set cleanly below every survivor (``min -
    1``), so callers can align scores back to candidate IDs without an
    index shuffle.  ``cand_summaries`` accepts precomputed
    :func:`global_summary` rows so a multi-query sweep is not
    O(Q * C * summary).

    Stage 1 (only above STAGE1_CUTOFF candidates): global-summary ranking
    forwards the best STAGE1_KEEP to stage 2.  Stage 2: chamfer distance
    on place features (all query Places by default), divisively
    normalized (1/(1+d) / cohort mean) so scores are cohort-relative.
    """
    n_cand = len(cand_pms)
    if not n_cand:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=np.float64)
    keep = np.arange(n_cand)
    if n_cand > int(STAGE1_CUTOFF):
        q_sum = global_summary(query_pm, region=region)
        if cand_summaries is None:
            c_sum = np.vstack([global_summary(p) for p in cand_pms])
        else:
            c_sum = np.atleast_2d(np.asarray(cand_summaries,
                                             dtype=np.float64))
            if c_sum.shape[0] != n_cand:
                raise ValueError("cand_summaries rows %d != candidates %d"
                                 % (c_sum.shape[0], n_cand))
        stage1, _ = pre_gate(q_sum, c_sum, top_m=max(int(STAGE1_KEEP), 1))
        keep = np.sort(np.asarray(stage1, dtype=int))
    #: [v2 fovea] region restricts only the query Places (candidates are
    #: expected to be built with the same ROI when foveated).
    qf = place_features(query_pm, region=region, kernel_mode=kernel_mode)
    dists = np.array([chamfer_distance(
        qf, place_features(cand_pms[j], kernel_mode=kernel_mode), kq,
        kernel_mode=kernel_mode) for j in keep])
    #: [v2 determinism] explicit stable tie-break keyed on candidate index
    #: (after 1e-12 quantization of the distance) -- kills run-to-run tie
    #: flips from last-ULP summation differences on identical content.
    order = np.lexsort((keep, np.round(dists, 12)))
    top = keep[order[:max(int(top_m), 0)]]
    sims = 1.0 / (1.0 + dists)
    normed = divisive_normalize(sims)
    #: [audit 2B] align to ALL candidates; gated-out strictly below every
    #: survivor (finite sentinel, AUC-honest: dropped truths stay visible).
    scores = np.full(n_cand, float(np.min(normed) - 1.0))
    scores[keep] = normed
    return np.asarray(top, dtype=int), scores
