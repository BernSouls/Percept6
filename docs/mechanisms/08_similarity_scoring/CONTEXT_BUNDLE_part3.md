### `mechanisms/similarity_scoring/motifs.py:1-357`

```python
"""Build B2: 3-Place motifs (center + two neighbours) and recurrence weights.

A motif stores node types, the two typed edge kinds/channels, the relative
angle between the two neighbours and their distance ratio.  Matching uses
:mod:`matching.m70.variable_similarity` over those terms plus patch
appearance.  Recurrence weights are counted at most once per view and need
at least two fit views of the same label; single-view flukes get weight 0.
Motifs may join edges from different channels at one shared center Place.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import exp, isfinite, log, pi
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from mechanisms.contracts.contracts import CHANNELS
import mechanisms.contracts.contracts as C
import mechanisms.similarity_scoring.variable_similarity as VS

TWO_PI = 2.0 * pi
ANGLE_TOL = pi / 9.0
RATIO_TOL = 0.7
MOTIF_KEY_ANGLE_BINS = 12
MOTIF_KEY_RATIO_BINS = 4


def _wrap(x: float) -> float:
    return (x + pi) % TWO_PI - pi


def _canonical_pair(edge_a, edge_b):
    """Order two incident edges deterministically (never by Python id())."""
    def key(e):
        return (e["kind"], e["channel"], e["neighbor"], e["landmark"],
                round(e["bearing"], 9), round(e["distance"], 9))
    return (edge_a, edge_b) if key(edge_a) <= key(edge_b) else (edge_b, edge_a)


@dataclass(frozen=True)
class Motif:
    center_id: str
    center_landmark: str
    neighbor_landmarks: Tuple[str, str]
    kind_a: str
    kind_b: str
    channel_a: str
    channel_b: str
    angle: float
    distance_ratio: float
    channels: Tuple[str, ...]
    key: Tuple[Any, ...]
    center_readouts: Tuple[Tuple[float, ...], ...]

    def to_dict(self):
        return {
            "center_id": self.center_id, "center_landmark": self.center_landmark,
            "neighbor_landmarks": list(self.neighbor_landmarks),
            "kind_a": self.kind_a, "kind_b": self.kind_b,
            "channel_a": self.channel_a, "channel_b": self.channel_b,
            "angle": self.angle, "distance_ratio": self.distance_ratio,
            "channels": list(self.channels), "key": list(self.key),
        }


def _motif_key(center_landmark, landmarks, kind_a, kind_b, channels,
               angle, ratio):
    abin = int(round(angle / (pi / MOTIF_KEY_ANGLE_BINS))) % MOTIF_KEY_ANGLE_BINS
    rbin = int(round(float(np.clip(ratio, 0.0, 1.0)) *
                    MOTIF_KEY_RATIO_BINS))
    ch_pair = tuple(sorted(channels))
    kind_pair = tuple(sorted((kind_a, kind_b)))
    lm_pair = tuple(sorted(landmarks))
    return (center_landmark, lm_pair, kind_pair, ch_pair, abin, rbin)


def extract_motifs(pm: C.PlaceMap,
                   geoms: Optional[Mapping[str, C.ChannelGeometry]] = None,
                   *, max_edges_per_center: int = 8,
                   max_motifs_per_center: int = 24) -> Tuple[Motif, ...]:
    """Extract deterministic 3-Place motifs from shared channel geometries."""
    if max_edges_per_center < 2:
        raise ValueError("max_edges_per_center must be >= 2")
    if not geoms:
        return ()
    places = pm.by_id
    reads = pm.readout_by_id()
    incident = defaultdict(list)
    for ch in CHANNELS:
        g = geoms.get(ch)
        if g is None:
            continue
        for e in g.edges:
            if e.a not in places or e.b not in places:
                continue
            incident[e.a].append({
                "neighbor": e.b, "kind": str(e.kind), "channel": ch,
                "bearing": float(e.bearing) % TWO_PI,
                "distance": max(float(e.distance), 0.0),
                "landmark": places[e.b].landmark,
            })
            incident[e.b].append({
                "neighbor": e.a, "kind": str(e.kind), "channel": ch,
                #: [Audit] continuity stores bearing relative to the
                #: SOURCE place's frame (atan2 - framed[a]); expressing
                #: the reverse direction in e.b's frame needs the frame
                #: correction (world b->a = bearing + frame[a] + pi,
                #: minus frame[b]).  The forward entry above is already
                #: in e.a's frame and stays unchanged.
                "bearing": (float(e.bearing) + pi
                            + places[e.a].frame_angle
                            - places[e.b].frame_angle) % TWO_PI,
                "distance": max(float(e.distance), 0.0),
                "landmark": places[e.a].landmark,
            })
    out = []
    for cid in sorted(incident):
        p = places[cid]
        r = reads[cid]
        ro = tuple(tuple(float(v) for v in getattr(r, ch.lower()))
                   for ch in CHANNELS)
        items = sorted(incident[cid], key=lambda e: (
            e["kind"], e["channel"], e["neighbor"], e["landmark"],
            round(e["bearing"], 9), round(e["distance"], 9)))
        # keep the strongest first if a dense center has many edges: sort is
        # deterministic; prefer shorter distances for local structure.
        if len(items) > max_edges_per_center:
            items = sorted(items, key=lambda e: (
                round(e["distance"], 9), e["kind"], e["channel"],
                e["neighbor"]))[:max_edges_per_center]
            items = sorted(items, key=lambda e: (
                e["kind"], e["channel"], e["neighbor"], e["landmark"],
                round(e["bearing"], 9), round(e["distance"], 9)))
        motifs_here = []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                ea, eb = _canonical_pair(items[i], items[j])
                #: [Audit] both entries pointing at the SAME neighbor
                #: (multi-channel duplicates of one geometric spoke)
                #: cannot form a 3-Place motif -- skip the degenerate
                #: same-neighbor pair instead of emitting angle~0 motifs.
                if ea["neighbor"] == eb["neighbor"]:
                    continue
                ang = abs(_wrap(ea["bearing"] - eb["bearing"]))
                if ang > pi:
                    ang = TWO_PI - ang
                d1, d2 = ea["distance"], eb["distance"]
                if d1 <= 1e-12 and d2 <= 1e-12:
                    ratio = 1.0
                elif d1 <= 1e-12 or d2 <= 1e-12:
                    ratio = 0.0
                else:
                    ratio = min(d1, d2) / max(d1, d2)
                channels = tuple(sorted(set((ea["channel"], eb["channel"]))))
                key = _motif_key(p.landmark, (ea["landmark"], eb["landmark"]),
                                 ea["kind"], eb["kind"], channels, ang, ratio)
                motifs_here.append(Motif(
                    center_id=cid, center_landmark=p.landmark,
                    neighbor_landmarks=(ea["landmark"], eb["landmark"]),
                    kind_a=ea["kind"], kind_b=eb["kind"],
                    channel_a=ea["channel"], channel_b=eb["channel"],
                    angle=float(ang), distance_ratio=float(ratio),
                    channels=channels, key=key, center_readouts=ro))
                if len(motifs_here) >= max_motifs_per_center:
                    break
            if len(motifs_here) >= max_motifs_per_center:
                break
        out.extend(motifs_here)
    return tuple(out)


def motif_similarity(m1: Motif, m2: Motif,
                     vsim: Optional[VS.VariableSimilarity] = None) -> float:
    """Match two motifs with variable-similarity over structural terms.

    75% structural (node types, edge kinds, channels, relative angle,
    distance ratio through VS.edge_similarity) + 25% patch appearance
    (VS.channel_similarity).  Structural matching dominates so perturbed
    patch appearance cannot erase a real recurring constellation.
    """
    params = vsim if vsim is not None else VS.default_params()
    d_ang = abs(_wrap(m1.angle - m2.angle))
    if d_ang > pi:
        d_ang = TWO_PI - d_ang
    ang_sim = float(exp(-((d_ang / ANGLE_TOL) ** 2)))
    r1 = max(float(m1.distance_ratio), 1e-6)
    r2 = max(float(m2.distance_ratio), 1e-6)
    ratio_sim = float(exp(-((log(r1 / r2) / RATIO_TOL) ** 2)))
    center_ok = 1.0 if m1.center_landmark == m2.center_landmark else 0.25
    nb_ok = (1.0 if sorted(m1.neighbor_landmarks) ==
             sorted(m2.neighbor_landmarks) else 0.5)
    kinds = 1.0 if sorted((m1.kind_a, m1.kind_b)) == sorted(
        (m2.kind_a, m2.kind_b)) else (0.5 if (
            m1.kind_a in (m2.kind_a, m2.kind_b) or
            m1.kind_b in (m2.kind_a, m2.kind_b)) else 0.0)
    cset1, cset2 = set(m1.channels), set(m2.channels)
    chan_sim = (len(cset1 & cset2) / max(len(cset1 | cset2), 1))
    terms = {
        "bearing": ang_sim,
        "distance_ratio": ratio_sim,
        "co_present_frac": 1.0,
        "extra": float(center_ok * nb_ok * kinds * chan_sim),
    }
    structural = VS.edge_similarity(terms, params)
    #: [Build F3 / #12] appearance over the descriptors' OWN version: v2
    #: center readouts use the v2 scales/temps atomic kernel (the v1
    #: fitted-profile path raises ValueError for v2 dims).  The old code
    #: swallowed that into appearance = 0.0 for EVERY v2 motif pair --
    #: a silent total-appearance loss.  Mixed v1/v2 pairs fail LOUD.
    dims1 = {ch: len(m1.center_readouts[k]) for k, ch in enumerate(CHANNELS)}
    dims2 = {ch: len(m2.center_readouts[k]) for k, ch in enumerate(CHANNELS)}
    v1 = C.descriptor_version_for_dims(dims1)
    v2 = C.descriptor_version_for_dims(dims2)
    if v1 != v2:
        raise ValueError(
            "motif_similarity descriptor version mismatch: %s vs %s"
            % (v1, v2))
    #: [Part 3] v1-only: the v2 scales/temps + COLOUR-abstention-NaN
    #: appearance branch died with the v2 descriptor (mixed-version
    #: pairs already fail loud above; v2 dims raise in
    #: descriptor_version_for_dims).
    app_vals = []
    for k, ch in enumerate(CHANNELS):
        app_vals.append(VS.channel_similarity(
            m1.center_readouts[k], m2.center_readouts[k], params, ch))
    finite_vals = [v for v in app_vals if np.isfinite(v)]
    appearance = float(np.mean(finite_vals)) if finite_vals else 0.0
    return float(np.clip(0.75 * structural + 0.25 * appearance, 0.0, 1.0))


@dataclass(frozen=True)
class MotifModel:
    """Recurrence weights fitted on the FIT split only."""
    weights: Mapping[Tuple[Any, ...], float]
    min_views: int = 2
    label_view_counts: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "weights", MappingProxyType(dict(self.weights)))
        object.__setattr__(self, "label_view_counts",
                           MappingProxyType(dict(self.label_view_counts)))
        if self.min_views < 1:
            raise ValueError("min_views must be >= 1")
        for k, v in self.weights.items():
            if not isfinite(float(v)) or float(v) < 0.0 or float(v) > 1.0:
                raise ValueError("motif weight out of [0,1]")

    def to_dict(self):
        return {
            "schema": "m70-motif-model-v1",
            "min_views": int(self.min_views),
            "label_view_counts": dict(self.label_view_counts),
            "weights": {repr(k): float(v) for k, v in self.weights.items()},
        }

    @classmethod
    def fit(cls, views: Iterable[Any], *, min_views: int = 2,
            vsim: Optional[VS.VariableSimilarity] = None,
            max_edges_per_center: int = 8) -> "MotifModel":
        """Fit motif recurrence from fit-split labelled views.

        ``views`` yields ``(label, view_id, PlaceMap, geoms)`` or objects
        with attributes ``label, view_id, pm, geoms``.  A key counts at most
        once per view; a label needs >= min_views distinct fit views showing
        the key before it can get any boost.  Weight = label view rate minus
        other-label view rate (bounded [0,1]).
        """
        per_label_keys = defaultdict(lambda: defaultdict(set))
        label_counts = Counter()
        seen_view_labels = {}
        for item in views:
            if isinstance(item, Mapping):
                label = item["label"]
                view_id = item["view_id"]
                pm = item["pm"]
                geoms = item.get("geoms")
            elif isinstance(item, (tuple, list)):
                label, view_id, pm, geoms = item[0], item[1], item[2], item[3]
            else:
                label, view_id, pm, geoms = (item.label, item.view_id,
                                              item.pm, item.geoms)
            label, view_id = str(label), str(view_id)
            if (label, view_id) in seen_view_labels:
                raise ValueError("duplicate view in motif fit: %s/%s"
                                 % (label, view_id))
            seen_view_labels[(label, view_id)] = True
            label_counts[label] += 1
            motifs = extract_motifs(pm, geoms, max_edges_per_center=max_edges_per_center)
            for m in motifs:
                per_label_keys[label][m.key].add(view_id)
        total_views = sum(label_counts.values())
        weights = {}
        for label, keymap in per_label_keys.items():
            n_lab = label_counts[label]
            if n_lab <= 0:
                continue
            for key, vids in keymap.items():
                support = len(vids)
                if support < int(min_views):
                    continue
                other_support = sum(
                    len(per_label_keys[other].get(key, ()))
                    for other in per_label_keys if other != label)
                n_other = total_views - n_lab
                rate_lab = support / float(n_lab)
                rate_other = (other_support / float(n_other)
                              if n_other > 0 else 0.0)
                w = float(np.clip(rate_lab - rate_other, 0.0, 1.0))
                if w > 0.0:
                    weights[key] = max(weights.get(key, 0.0), w)
        return cls(weights=weights, min_views=int(min_views),
                   label_view_counts=label_counts)

    def match_score(self, query_motifs: Sequence[Motif],
                    candidate_motifs: Sequence[Motif], *,
                    threshold: float = 0.55,
                    vsim: Optional[VS.VariableSimilarity] = None,
                    pair_map: Optional[Mapping[str, str]] = None) -> float:
        """Mean best match across distinct query centers, including misses.

        When ``pair_map`` (query_place_id -> cand_place_id) is supplied, a
        query motif centered at ``q.center_id`` may only match a candidate
        motif centered at ``pair_map[q.center_id]`` (pose-consistent scoring).
        """
        if not self.weights or not query_motifs or not candidate_motifs:
            return 0.0
        if pair_map is not None and not pair_map:
            return 0.0
        weighted = []
        by_center = defaultdict(list)
        for c in candidate_motifs:
            w = float(self.weights.get(c.key, 0.0))
            if w > 0.0:
                weighted.append((c, w))
                by_center[c.center_id].append((c, w))
        if not weighted:
            return 0.0
        coverage = {}
        for q in query_motifs:
            best = 0.0
            if pair_map is not None:
                target_id = pair_map.get(q.center_id)
                cands = by_center.get(target_id, ()) if target_id is not None else ()
            else:
                cands = weighted
            for c, w in cands:
                sim = motif_similarity(q, c, vsim)
                if sim >= threshold:
                    best = max(best, w * sim)
            coverage[q.center_id] = max(coverage.get(q.center_id, 0.0), best)
        return float(np.clip(sum(coverage.values()) / len(coverage), 0.0, 1.0))

    def has_weight(self, motif: Motif) -> bool:
        return float(self.weights.get(motif.key, 0.0)) > 0.0

```

### `mechanisms/similarity_scoring/pipeline.py:1-574`

```python
"""Build B3: clean ordered wiring for the M70 retrieval/match pipeline.

Order is explicit and auditable:

1. ``retrieval``  -- coarse pre-gate / soft pooling selects candidate views.
2. ``query_weighting`` + ``bounded_knobs`` -- query-only self weights and a
   bounded, non-stacking knob decision.
3. ``bundle3d`` -- 3D Place bundles for stored multi-view objects; dorsal
   motion is gated to video/motion inputs only (skipped for still images).
4. ``salience`` + ``attention`` -- spatial salience map, attention circle,
   and optional ROI region passed to the shared correspondence.
5. ``matching`` -- ONE shared correspondence per view pair using fitted vsim,
   motifs, repetition sharing, and query-only weights.

No masks are read here.  Missing inputs abstain with an explicit reason.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np

import mechanisms.attention_memory.attention_wiring as AW
import mechanisms.similarity_scoring.bounded_knobs as BK
import mechanisms.contracts.contracts as CT
import mechanisms.similarity_scoring.query_weighting as QW
import mechanisms.similarity_scoring.retrieval as RT
import mechanisms.similarity_scoring.salience as SAL
import mechanisms.similarity_scoring.variable_similarity as VS
from mechanisms.similarity_scoring.correspondence import NoCorrespondence, match_pair
from mechanisms.similarity_scoring.correspondence_score import _unified_channel_sum
from mechanisms.similarity_scoring.recognition import ViewGraph


#: [Build J / L3] enrollment channel-weight bounds (same caps as the
#: query-weighting weights they replace in unified mode).
ENROLL_WEIGHT_MIN = 0.25
ENROLL_WEIGHT_MAX = 2.5


@dataclass(frozen=True)
class StoredObject:
    object_id: str
    views: Tuple[ViewGraph, ...]
    #: [Build J / L3] per-model channel weights, learned AT ENROLLMENT
    #: (see :func:`fit_stored_object_weights`); None = uniform 1.0
    #: (legacy behaviour).  Test-time scoring uses the CANDIDATE's own
    #: weights -- the query's identity/labels are never read.
    channel_weights: Optional[Mapping[str, float]] = None
    #: Optional enrollment-time category tag used ONLY as a shrinkage
    #: prior source at enrollment; never guessed at test time.
    category: Optional[str] = None

    def __post_init__(self) -> None:
        if self.channel_weights is not None:
            cw: dict = {}
            for k, v in dict(self.channel_weights).items():
                if str(k) not in QW.CHANNELS:
                    raise ValueError("unknown channel weight %r" % (k,))
                fv = float(v)
                if not np.isfinite(fv) or not (
                        ENROLL_WEIGHT_MIN <= fv <= ENROLL_WEIGHT_MAX):
                    raise ValueError(
                        "stored channel weight %s=%r out of bounds"
                        % (k, fv))
                cw[str(k)] = fv
            object.__setattr__(self, "channel_weights", cw)


@dataclass(frozen=True)
class PipelineConfig:
    vsim: Optional[VS.VariableSimilarity] = None
    motif_model: Optional[Any] = None
    motif_weight: float = 0.25
    motif_max_edges: int = 8
    query_weighting: bool = True
    repetition_weighting: bool = True
    top_m: int = RT.PRE_GATE_TOP_M
    region: Optional[Tuple[float, float, float]] = None
    circle: Optional[Any] = None
    salience_image: Optional[np.ndarray] = None
    video: bool = False
    motion_field: Optional[Any] = None
    eye: Optional[Any] = None
    #: [Build J / L2+L4] calibrated LLR profile (per-channel curves +
    #: combo weights) consumed ONLY by the unified fusion path.
    llr_profile: Optional[Any] = None
    #: [Build J / L4] opt-in unified single-multiplication fusion:
    #: score = sum_ch model_prior*condition_confidence*combo_weight*LLR_ch.
    #: Legacy weighting (vsim x query weights x knob) is NOT stacked on
    #: top when this is on.  Default False = pre-J behaviour exactly.
    unified_fusion: bool = False
    #: [Build K / L4-fix] condition-confidence mode for the unified
    #: path: "cohort" (Build J legacy), "reliability_only" (K3a) or
    #: "smoothed_agreement" (K3b) -- see
    #: query_weighting.condition_confidence.  Consumed ONLY when
    #: unified_fusion is on; validated in run_query.
    condition_mode: str = "cohort"


def _score_rows_to_matrix(rows) -> np.ndarray:
    """Per-pair channel agreements -> (n, 4) array in CHANNELS order."""
    out = []
    for r in rows:
        if isinstance(r, Mapping):
            out.append([float(r.get(ch, 0.0)) for ch in QW.CHANNELS])
        else:
            out.append([float(v) for v in r])
    return np.asarray(out, dtype=np.float64).reshape(len(out), 4)


def _normalize_mean_one(weights: Mapping[str, float]) -> dict:
    """[Build K / L3-fix] Rescale a weight dict to mean exactly ~1.0.

    [Build O] exact bounded projection via ``query_weighting._cap``
    (water-filling to sum == n_channels): the old 2-pass divide-and-
    clip only converged to mean 1.0 when no bound was active.  An
    all-equal
    vector (the Build J saturation case: every channel clipped at the
    same cap, blended to an identical constant) carries NO
    differentiation evidence, so it returns the exact uniform model
    instead of a fake ``c != 1`` constant shared by all objects.
    """
    vals = np.array([float(weights.get(ch, 1.0)) for ch in QW.CHANNELS],
                    dtype=np.float64)
    if not np.isfinite(vals).all() or float(vals.std()) < 1e-9:
        return {ch: 1.0 for ch in QW.CHANNELS}
    _m = float(vals.mean())
    if not (math.isfinite(_m) and _m > 0.0):
        return {ch: 1.0 for ch in QW.CHANNELS}
    vals = QW._cap(vals, ENROLL_WEIGHT_MIN, ENROLL_WEIGHT_MAX,
                   target_sum=float(len(vals)))
    return {ch: float(vals[j]) for j, ch in enumerate(QW.CHANNELS)}


def fit_channel_weights_from_scores(pos_scores, neg_scores, *,
                                    prior=None, shrink_k: float = 8.0,
                                    mean_normalize: bool = True,
                                    enroll_mode: str = "tanh"
                                    ) -> dict:
    """[Build J / L3] Shrunk per-model channel weights from agreements.

    ``pos_scores``: per-pair channel agreements for SAME-object enrolled
    view pairs (enrolled multi-view consistency).  ``neg_scores``: same
    for hard negatives (different-object enrolled views).  Per channel:
    smoothed Cohen's d (same > cross) shrunk by ``n/(n+shrink_k)`` toward
    0, mapped ``w = 1 + gain*tanh(d_shrunk/2)`` with asymmetric gains
    (MAX-1 above, 1-MIN below; [Build O] saturates at the bounds
    without hard-pinning the tail -- ``enroll_mode="clip"`` reproduces
    the legacy ``clip(1 + d)`` exactly), then blended toward
    ``prior`` (default uniform 1.0; a category prior learned from OTHER
    enrolled objects may be passed) with blend ``s = shrink_k /
    (min(n_pos, n_neg) + shrink_k)``.  Zero-signal (no pos or no neg)
    returns the prior unchanged.  Pure math on caller-supplied scores:
    no query, no test labels, nothing to leak.

    [Build K / L3-fix] ``mean_normalize=True`` rescales the blended
    weights to per-object mean 1.0 via :func:`_normalize_mean_one` so
    a model whose discriminative channels all saturate is no longer
    indistinguishable from one whose weights merely sit at a higher
    overall level.  [Build L / #6] it is now the DEFAULT (bounds
    [ENROLL_WEIGHT_MIN, ENROLL_WEIGHT_MAX] always applied): no caller
    can accidentally produce unnormalized per-candidate logit
    temperatures; pass ``mean_normalize=False`` only to reproduce the
    legacy raw-clip behaviour.
    """
    if enroll_mode not in ("tanh", "clip"):
        raise ValueError("enroll_mode must be 'tanh' or 'clip', got %r"
                         % (enroll_mode,))
    prior_d = {ch: 1.0 for ch in QW.CHANNELS}
    if prior:
        for ch, v in prior.items():
            if str(ch) in prior_d:
                prior_d[str(ch)] = float(np.clip(
                    float(v), ENROLL_WEIGHT_MIN, ENROLL_WEIGHT_MAX))
    P = _score_rows_to_matrix(pos_scores)
    N = _score_rows_to_matrix(neg_scores)
    if len(P) == 0 or len(N) == 0:
        return dict(prior_d)
    n_tot = float(len(P) + len(N))
    shrink = n_tot / (n_tot + float(shrink_k))
    n_eff = float(min(len(P), len(N)))
    blend = float(shrink_k) / (n_eff + float(shrink_k))
    out = {}
    for j, ch in enumerate(QW.CHANNELS):
        ms, mc = float(P[:, j].mean()), float(N[:, j].mean())
        pooled = math.sqrt(0.5 * (float(P[:, j].var())
                                  + float(N[:, j].var()))) + 1e-6
        d = (ms - mc) / pooled * shrink
        #: [Build O] asymmetric tanh replaces the hard pre-clip:
        #: clip(1+d) pinned every |d| beyond the bound at the cap, so
        #: after blending + mean-normalization whole objects collapsed
        #: to the exact uniform model (the Build J/L3 saturation
        #: uniforms).  Tanh preserves strict ordering in the tail
        #: while saturating at [MIN, MAX] (gains MAX-1 / 1-MIN).
        if enroll_mode == "tanh":
            if d >= 9.0:
                w_raw = float(ENROLL_WEIGHT_MAX)
            elif d <= -9.0:
                w_raw = float(ENROLL_WEIGHT_MIN)
            elif d >= 0.0:
                w_raw = 1.0 + (ENROLL_WEIGHT_MAX - 1.0) * math.tanh(d / 2.0)
            else:
                w_raw = 1.0 + (1.0 - ENROLL_WEIGHT_MIN) * math.tanh(d / 2.0)
        else:
            w_raw = float(np.clip(1.0 + d, ENROLL_WEIGHT_MIN,
                                  ENROLL_WEIGHT_MAX))
        w = (1.0 - blend) * w_raw + blend * prior_d[ch]
        out[ch] = float(np.clip(w, ENROLL_WEIGHT_MIN, ENROLL_WEIGHT_MAX))
    if mean_normalize:
        out = _normalize_mean_one(out)
    return out


def _by_channel_scorer(ga, gb):
    """Default enrollment scorer: match_pair raw by_channel agreements."""
    try:
        res = match_pair(ga.places, gb.places, geoms_a=ga.channels,
                         geoms_b=gb.channels)
    except (NoCorrespondence, ValueError):
        return None
    return {ch: float(res["scores"]["by_channel"][ch])
            for ch in QW.CHANNELS}


def _evenly_cap(rows, cap):
    if cap is None or len(rows) <= int(cap):
        return rows
    idx = np.linspace(0, len(rows) - 1, int(cap)).round().astype(int)
    return [rows[i] for i in sorted(set(idx.tolist()))]


def fit_stored_object_weights(obj: StoredObject,
                              hard_negative_objects: Sequence[StoredObject],
                              *, prior=None, shrink_k: float = 8.0,
                              scorer=None, max_neg_pairs: int = 30,
                              max_pos_pairs: int = 45,
                              mean_normalize: bool = True,
                              counts_out: Optional[dict] = None
                              ) -> StoredObject:
    """[Build J / L3] Learn ``obj``'s 4 channel weights AT ENROLLMENT.

    Positives: obj's own enrolled view pairs (multi-view consistency).
    Negatives: obj views vs hard-negative objects' enrolled views
    (other ENROLLED gallery objects -- enrollment-time data only).
    ``scorer(a, b) -> {channel: agreement}`` defaults to match_pair's
    raw by_channel.  Pair lists are capped deterministically (evenly
    spaced).  Returns a NEW StoredObject with channel_weights set; the
    input is untouched (frozen).  By construction this function cannot
    read any query or test label -- its inputs are gallery objects.

    [Build K / L3-fix] ``mean_normalize=True`` forwards to
    :func:`fit_channel_weights_from_scores` (per-object mean-1.0
    rescaling).  ``counts_out`` (an optional mutable dict) receives the
    ACTUAL scored counts ``n_pos``/``n_neg`` (after scorer abstentions)
    plus the enumerated ``n_pos_pairs``/``n_neg_pairs`` so callers can
    audit that no object was fitted on a tiny pair count -- e.g. build
    enrollment objects with more enrolled views (multi-view rings)
    instead of the 3-view minimum that saturated Build J's L3.
    """
    sc = scorer if scorer is not None else _by_channel_scorer
    views = list(obj.views)
    pos_pairs = [(views[i], views[j])
                 for i in range(len(views)) for j in range(i + 1, len(views))]
    pos_pairs = _evenly_cap(pos_pairs, max_pos_pairs)
    neg_pairs = [(a, b) for a in views
                 for other in hard_negative_objects for b in other.views]
    neg_pairs = _evenly_cap(neg_pairs, max_neg_pairs)
    pos = [s for s in (sc(a, b) for a, b in pos_pairs) if s is not None]
    neg = [s for s in (sc(a, b) for a, b in neg_pairs) if s is not None]
    if counts_out is not None:
        counts_out.update(n_pos=int(len(pos)), n_neg=int(len(neg)),
                          n_pos_pairs=int(len(pos_pairs)),
                          n_neg_pairs=int(len(neg_pairs)))
    weights = fit_channel_weights_from_scores(pos, neg, prior=prior,
                                              shrink_k=shrink_k,
                                              mean_normalize=mean_normalize)
    return replace(obj, channel_weights=weights)


def run_query(query: ViewGraph,
              stored: Sequence[StoredObject],
              config: PipelineConfig = PipelineConfig()) -> dict:
    """Run one query through retrieval -> weighting -> 3D -> attention -> match."""
    stages = []
    cand_refs = []
    cand_pms = []
    for obj in stored:
        for v in obj.views:
            cand_refs.append((obj, v))
            cand_pms.append(v.places)
    if not cand_pms:
        raise ValueError("stored gallery is empty")
    if config.unified_fusion and config.llr_profile is None:
        raise ValueError(
            "unified_fusion requires PipelineConfig.llr_profile with "
            "per-channel curves")
    if config.condition_mode not in ("cohort", "reliability_only",
                                     "smoothed_agreement"):
        raise ValueError("unknown condition_mode %r"
                         % (config.condition_mode,))

    # ---- 1. retrieval: coarse pre-gate (with circle if caller supplied one)
    top_idx, retrieval_scores = AW.coarse_gate_with_circle(
        query.places, cand_pms, circle=config.circle, region=config.region,
        top_m=config.top_m)
    stages.append({"stage": "retrieval", "top": [int(i) for i in top_idx],
                   "n_candidates": len(cand_pms)})

    # ---- 2. query-only weighting + bounded knob (never peeks at target)
    qweights = QW.query_self_weights(query.places, query.channels)
    rel = qweights.reliability
    order_ch = sorted(rel, key=lambda c: (-float(rel[c]), c))
    mod_ch = order_ch[0]
    sec_ch = order_ch[1] if len(order_ch) > 1 else None
    #: [Build O] the vsim=None fallback takes the QUERY's descriptor
    #: version (active_params() defaults to v1 -- wrong dims/gain on
    #: v2 queries).
    params = config.vsim if config.vsim is not None else VS.active_params(
        descriptor_version=CT.descriptor_version_of_readouts(
            query.places.readouts))
    already = (params.mode == "structure_modulated")
    confidence = float(np.mean(list(rel.values())))
    secondary = (BK.SecondaryEvidence(sec_ch, float(rel[sec_ch]), modulated=False)
                 if sec_ch is not None else None)
    knob = BK.decide_knob(confidence, modulated_channel=mod_ch,
                          secondary_cue_channel=sec_ch,
                          secondary_cue_score=secondary,
                          secondary_threshold=0.0,
                          params=params, already_modulated=already,
                          require_unmodulated=False)
    cond_conf = None
    _knob_scales = None
    _unified_stage = None
    if config.unified_fusion:
        #: [Build J / L4] NON-STACKING: the legacy knob mutation of
        #: qweights.channel_weights is BYPASSED.  Per-channel bounded
        #: scales (decide_channel_scales, anti-stacking guard intact)
        #: fold into condition_confidence instead -- the single place
        #: query-side confidence enters the unified sum.
        #: [Build O audit] STRUCTURE-only guard stands: vsim's
        #: structure_modulated tolerance scaling is driven by the
        #: geometry confidence (structural signal), so re-scaling
        #: STRUCTURE by its own reliability would double-count that
        #: signal; other channels' reliability is independent.
        _already = (frozenset({"STRUCTURE"})
                    if (already and config.vsim is not None)
                    else frozenset())
        _dec = BK.decide_channel_scales(
            dict(rel), params=params, already_modulated=_already)
        _knob_scales = {ch: float(d.scale) for ch, d in _dec.items()}
        #: [Build L / #7] condition_confidence is computed in the
        #: matching stage from a SINGLE pass-1 match_pair per
        #: candidate (cohort LLRs from pass-1 by_channel), then the
        #: unified sum is scored once from those stored terms — no
        #: second match_pair call, and config.condition_mode is
        #: forwarded faithfully (never silently cohort).  The stage
        #: dict is appended NOW (stage order preserved) and its
        #: confidence/cohort entries filled in during matching.
        _unified_stage = {"stage": "query_weighting_bounded_knobs",
                          "query_weights": qweights.to_dict(),
                          "knob_scale": float(knob.scale),
                          "knob_accepted": bool(knob.accepted),
                          "knob_reason": knob.reason,
                          "unified_fusion": True,
                          "condition_mode": config.condition_mode,
                          "knob_bypassed": True,
                          "channel_knob_scales": dict(_knob_scales),
                          "channel_knob_reasons": {
                              ch: d.reason for ch, d in _dec.items()}}
        stages.append(_unified_stage)
    else:
        if knob.accepted and knob.scale != 1.0:
            cw = dict(qweights.channel_weights)
            cw[mod_ch] = float(np.clip(cw[mod_ch] * knob.scale, 0.25, 2.5))
            qweights = replace(qweights, channel_weights=cw)
        stages.append({"stage": "query_weighting_bounded_knobs",
                       "query_weights": qweights.to_dict(),
                       "knob_scale": float(knob.scale),
                       "knob_accepted": bool(knob.accepted),
                       "knob_reason": knob.reason})

    # ---- 3. 3D bundle for stored multi-view objects; dorsal video-only
    top_objects = []
    seen_obj = set()
    for idx in top_idx:
        obj = cand_refs[int(idx)][0]
        if obj.object_id not in seen_obj:
            seen_obj.add(obj.object_id)
            top_objects.append(obj)
    bundles = []
    for obj in top_objects:
        if len(obj.views) < 2:
            continue
        src_views = tuple(v.places.view_id for v in obj.views)
        for v in obj.views:
            bundles.extend(AW.place_bundles(
                v.places, provenance=(f"object:{obj.object_id}",),
                source_views=src_views))
    dorsal_state = {"used": False, "reason": "still_image_no_dorsal"}
    if config.video and config.motion_field is not None:
        import mechanisms.motion_ego_rigidity.dorsal as dorsal
        scene = dorsal.analyze(query.places, config.motion_field)
        dorsal_state = {"used": True, "reason": "video_motion_path",
                        "scene": scene}
    elif config.video:
        dorsal_state = {"used": False, "reason": "video_without_motion_field"}
    stages.append({"stage": "bundle3d",
                   "n_bundles": len(bundles),
                   "multi_view_objects": [o.object_id for o in top_objects
                                          if len(o.views) >= 2],
                   "dorsal": {k: v for k, v in dorsal_state.items()
                              if k != "scene"}})

    # ---- 4. salience + attention
    circles = ()
    region = config.region
    if config.circle is not None:
        circles = (config.circle,)
        if region is None:
            region = AW.circle_region(config.circle)
    elif config.salience_image is not None:
        smap = SAL.build_salience_map(config.salience_image)
        circles = SAL.propose_circles(smap)
        if circles and region is None:
            region = AW.circle_region(circles[0])
    stages.append({"stage": "salience_attention",
                   "n_circles": len(circles),
                   "region": list(region) if region is not None else None})

    # ---- 5. ONE shared correspondence per surviving view pair
    per_view = []
    per_object = {}
    if config.unified_fusion:
        #: [Build L / #7] SINGLE pass-1 match_pair per candidate
        #: (llr_profile attached so pairs/by_channel are identical to
        #: the unified call; its legacy combined is DISCARDED),
        #: cohort LLRs from pass-1 by_channel, ONE condition_confidence
        #: (config.condition_mode forwarded — reliability_only /
        #: smoothed_agreement survive intact), then the unified sum
        #: scored once from the stored pass-1 terms.  Strict
        #: non-stacking: prior*conf*combo*LLR is the only weighting.
        _pass1 = []
        _cohort_rows = []
        for idx in top_idx:
            obj, v = cand_refs[int(idx)]
            try:
                res1 = match_pair(
                    query.places, v.places, geoms_a=query.channels,
                    geoms_b=v.channels, region_a=region, region_b=None,
                    vsim=config.vsim,
                    motif_model=config.motif_model,
                    motif_weight=config.motif_weight,
                    motif_max_edges=config.motif_max_edges,
                    query_weighting=config.query_weighting,
                    query_self=qweights if config.query_weighting else None,
                    repetition_weighting=config.repetition_weighting,
                    llr_profile=config.llr_profile,
                    unified_fusion=False)
            except NoCorrespondence:
                #: [Build P] abstained candidate (no correspondence
                #: family survived): missing evidence downstream,
                #: never a crash of run_query.
                res1 = None
            _pass1.append((obj, v, res1))
            if res1 is None:
                _cohort_rows.append({})
                continue
            _sc1 = res1["scores"]
            _bc1 = _sc1.get("by_channel") or {}
            #: [Build O] absent channels propagate as None (absent
            #: evidence), never a fabricated 0.0 agreement; the cohort
            #: matrix masks them per channel instead of dropping rows.
            _cohort_rows.append({
                ch: (float(config.llr_profile.channel_llr(
                        ch, float(_bc1[ch])))
                     if _bc1.get(ch) is not None else None)
                for ch in _sc1.get("fuse_channels", ())})
        cond_conf = QW.condition_confidence(
            dict(rel), cohort_llrs=_cohort_rows,
            knob_scales=_knob_scales, mode=config.condition_mode)
        if _unified_stage is not None:
            _unified_stage["condition_confidence"] = dict(cond_conf)
            _unified_stage["cohort_n"] = int(len(_cohort_rows))
        _curves = getattr(config.llr_profile, "channels", {}) or {}
        _combo = getattr(config.llr_profile, "combo_weights", {}) or {}
        for obj, v, res1 in _pass1:
            if res1 is None:
                #: [Build P] pass-1 abstention: combined evidence 0.0.
                per_view.append({"object_id": obj.object_id,
                                 "view_id": v.places.view_id,
                                 "combined": 0.0,
                                 "motif_score": 0.0,
                                 "query_weights": None,
                                 "no_correspondence": True})
                per_object.setdefault(obj.object_id, []).append(0.0)
                continue
            _sc1 = res1["scores"]
            if "by_channel" not in _sc1:
                #: degenerate/abstain scores without channel terms:
                #: keep the legacy combined verbatim (never fabricate).
                sc = float(_sc1.get("combined", 0.0))
                per_view.append({"object_id": obj.object_id,
                                 "view_id": v.places.view_id,
                                 "combined": sc,
                                 "motif_score": float(res1.get("motif_score", 0.0)),
                                 "query_weights": res1.get("query_weights")})
                per_object.setdefault(obj.object_id, []).append(sc)
                continue
            _sum = _unified_channel_sum(
                _sc1["by_channel"], _sc1.get("fuse_channels", ()),
                _curves, _combo, obj.channel_weights, cond_conf)
            sc = float(1.0 / (1.0 + math.exp(-max(min(_sum, 60.0), -60.0))))
            per_view.append({"object_id": obj.object_id,
                             "view_id": v.places.view_id,
                             "combined": sc,
                             "motif_score": float(res1.get("motif_score", 0.0)),
                             "query_weights": res1.get("query_weights")})
            per_object.setdefault(obj.object_id, []).append(sc)
    else:
        for idx in top_idx:
            obj, v = cand_refs[int(idx)]
            try:
                res = match_pair(
                    query.places, v.places, geoms_a=query.channels,
                    geoms_b=v.channels, region_a=region, region_b=None,
                    vsim=config.vsim,
                    motif_model=config.motif_model,
                    motif_weight=config.motif_weight,
                    motif_max_edges=config.motif_max_edges,
                    query_weighting=config.query_weighting,
                    query_self=qweights if config.query_weighting else None,
                    repetition_weighting=config.repetition_weighting,
                    unified_fusion=False, model_channel_weights=None,
                    condition_confidence=None)
            except NoCorrespondence:
                #: [Build P] abstained candidate: missing evidence,
                #: never a crash of run_query.
                res = None
            if res is None:
                per_view.append({"object_id": obj.object_id,
                                 "view_id": v.places.view_id,
                                 "combined": 0.0,
                                 "motif_score": 0.0,
                                 "query_weights": None,
                                 "no_correspondence": True})
                per_object.setdefault(obj.object_id, []).append(0.0)
                continue
            sc = float(res["scores"]["combined"])
            per_view.append({"object_id": obj.object_id,
                             "view_id": v.places.view_id,
                             "combined": sc,
                             "motif_score": float(res.get("motif_score", 0.0)),
                             "query_weights": res.get("query_weights")})
            per_object.setdefault(obj.object_id, []).append(sc)
    pooled = {oid: float(RT.soft_pool(vals)) for oid, vals in per_object.items()}
    ranking = sorted(pooled, key=lambda oid: (-round(pooled[oid], 12), oid))
    stages.append({"stage": "matching", "n_pairs": len(per_view)})
    return {
        "stages": stages,
        "stage_order": [s["stage"] for s in stages],
        "retrieval_scores": retrieval_scores,
        "query_weights": qweights,
        "bundles": tuple(bundles),
        "dorsal": dorsal_state,
        "attention_circles": circles,
        "region": region,
        "views": per_view,
        "object_scores": pooled,
        "ranking": ranking,
        "best_object_id": ranking[0] if ranking else None,
    }

```

### `mechanisms/similarity_scoring/query_weighting.py:1-707`

```python
"""Ranking only, after independent calibrated channel LLRs are available."""
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
import numpy as np

try:
    from mechanisms.contracts.contracts import CHANNELS
except ModuleNotFoundError as exc:
    if exc.name not in ('matching', 'matching.m70', 'matching.m70.contracts'):
        raise
    CHANNELS = ('BOUNDARY', 'COLOUR', 'SURFACE', 'STRUCTURE')


@dataclass(frozen=True)
class QueryWeights:
    weights: Mapping
    n_objects: int
    spread: Mapping
    reason: str
    abstained: bool
    schema = 'm70-query-weights-v1'

    def __post_init__(self):
        if set(self.weights) != set(CHANNELS) or (self.spread and set(self.spread) != set(CHANNELS)):
            raise ValueError('invalid channels')
        for key in ('weights', 'spread'):
            object.__setattr__(self, key, MappingProxyType(dict(getattr(self, key))))

    def to_dict(self):
        return dict(vars(self), weights=dict(self.weights), spread=dict(self.spread), schema=self.schema)

    @classmethod
    def from_dict(cls, data):
        d = dict(data)
        if d.pop('schema') != cls.schema:
            raise ValueError('wrong schema')
        return cls(**d)


#: [Pack 1] selectable reliability handling:
#:   "standard"          -- trust the supplied reliabilities as given
#:                          (shipped behaviour).
#:   "uniform"           -- force 1.0 for all four channels (same isolation
#:                          as reliabilities="uniform").
#:   "veto_below_chance" -- EXPERIMENTAL ONLY (never default): a channel
#:                          whose supplied reliability is at/below chance
#:                          (<= 0.5) is vetoed down to the weight floor
#:                          w_min.  Reliabilities are only used up to their
#:                          relative scale (common factors cancel), so for
#:                          the literal "OOF AUC at/below 0.5" semantic
#:                          pass the same-scheme 2-fold OOF AUCs THEMSELVES
#:                          as reliabilities.  Not the default because
#:                          STRUCTURE rescued the cow/4 & horse/9 hard
#:                          quadrupeds on fit32, so a global below-chance
#:                          veto can break real cases.
#:   "agreement_scaled" -- [Build I] corruption-aware (EXPERIMENTAL, never
#:                          default): after rel*spread, scale each channel
#:                          by its relative top-candidate LLR (max positive
#:                          cohort LLR, normalized to the best channel).  A
#:                          high-spread channel that never agrees with any
#:                          candidate (warm COLOUR under corruption) is
#:                          dispersion without signal and must not be
#:                          upweighted by spread alone.  If every channel
#:                          collapses (max LLR <= 0 cohort-wide) the result
#:                          is a clean abstention.
RELIABILITY_MODES = ('standard', 'uniform', 'veto_below_chance',
                     'agreement_scaled')


def _cap(x, lo, hi, target_sum=None):
    # Freeze only the side whose violations cannot be resolved by rescaling.
    target_sum = float(len(x) if target_sum is None else target_sum)
    out = np.full_like(x, target_sum / max(len(x), 1))
    free = np.ones(len(x), bool)
    while free.any():
        budget = target_sum - out[~free].sum()
        v = x[free]
        z = v / v.sum() * budget if v.sum() else np.full_like(v, budget/len(v))
        clipped = np.clip(z, lo, hi)
        out[free] = clipped
        diff = clipped.sum() - budget
        if abs(diff) < 1e-13:
            break
        lock = z < lo if diff > 0 else z > hi
        free[np.flatnonzero(free)[lock]] = False
    return out


def query_weights(candidates, reliabilities, *, N_min=10, alpha=.5,
                  w_min=.25, w_max=2.5, eps=1e-12, alpha_mode='fixed',
                  shrink_k=10.0, reliability_mode='standard'):
    """Input {object_id or (object_id, view_id): {channel: log_lr}},
    or rows with object_id, optional view_id and llrs. Repeated rows for
    one view are averaged before taking one mean per distinct object.

    ``alpha_mode='cohort_scaled'`` shrinks alpha_eff =
    alpha * (n - N_min) / (n - N_min + shrink_k), so small cohorts shrink
    harder than large ones.  At exact ``n == N_min`` this yields
    ``alpha_eff = 0.0`` (zero lean right at the floor).  Mixing named view
    IDs with view_id=None for one object is refused as ``invalid_cohort``.

    [Pack 1] reliability modes (see RELIABILITY_MODES):
      * ``reliabilities="uniform"`` -- the shorthand for (a): 1.0 for all
        four channels, isolating the pure per-query spread term.
      * ``reliabilities`` should come from SAME-SCHEME 2-fold OOF AUCs
        (``variable_similarity.reliability_from_auc`` fed with the fusion
        folds' OOF AUCs) -- NEVER stale LOO-21 AUCs (option b).
      * ``reliability_mode='veto_below_chance'`` -- option (c),
        experimental only: channels with reliability <= 0.5 are clamped to
        the weight floor ``w_min`` after weighting.  Not the default:
        STRUCTURE rescued cow/4 & horse/9 on hard fit32 quadrupeds.
    """
    if not (N_min >= 1 and 0 <= alpha <= 1 and 0 <= w_min <= 1 <= w_max
            and eps >= 0 and np.isfinite([eps, w_max]).all()
            and alpha_mode in ('fixed', 'cohort_scaled')
            and np.isfinite(shrink_k) and shrink_k >= 0
            and reliability_mode in RELIABILITY_MODES):
        raise ValueError('invalid controls')
    groups = {}
    rows = candidates.items() if isinstance(candidates, Mapping) else (
        ((r['object_id'], r.get('view_id')), r.get('llrs', r)) for r in candidates)
    for key, row in rows:
        obj, view = key if isinstance(key, tuple) else (key, None)
        groups.setdefault(obj, {}).setdefault(view, []).append(row)
    n = len(groups)
    spread = {}
    def abstain(reason):
        return QueryWeights(dict.fromkeys(CHANNELS, 1.), n, spread, reason, True)
    if n < N_min:
        return abstain('insufficient_cohort')
    if any(None in views and any(v is not None for v in views)
           for views in groups.values()):
        return abstain('invalid_cohort')
    def vector(row):
        return [float(row[ch]) for ch in CHANNELS]
    try:
        cohort = np.array([np.mean([np.mean([vector(row) for row in rows], axis=0)
                                    for rows in views.values()], axis=0)
                           for views in groups.values()])
    except (KeyError, TypeError, ValueError):
        return abstain('invalid_llr')
    if not np.isfinite(cohort).all():
        return abstain('invalid_llr')
    scale = np.max(np.abs(cohort), axis=0)
    sd = np.std(cohort/np.where(scale > 0, scale, 1.), axis=0)*scale
    spread = dict(zip(CHANNELS, map(float, sd)))
    if sd.max() <= eps:
        return abstain('zero_spread')
    if isinstance(reliabilities, str):
        # [Pack 1 option a] "uniform" shorthand: 1.0 for all four channels,
        # isolating the pure per-query spread term.
        if reliabilities != 'uniform':
            raise ValueError('unknown reliabilities shorthand %r'
                             % (reliabilities,))
        rel = np.ones(len(CHANNELS))
    elif reliability_mode == 'uniform':
        # Same isolation, selectable via the mode instead of the shorthand.
        rel = np.ones(len(CHANNELS))
    else:
        try:
            rel = np.maximum(0., vector(reliabilities))
        except (KeyError, TypeError, ValueError):
            return abstain('invalid_reliability')
    if not np.isfinite(rel).all() or not rel.max():
        return abstain('invalid_reliability')
    # Common factors cancel in mean normalization; avoid overflow.
    raw = (rel/rel.max()) * (sd/sd.max())
    if not raw.max():
        return abstain('no_reliable_spread')
    if reliability_mode == 'agreement_scaled':
        #: [Build I] scale rel*spread by relative top-candidate agreement
        #: (max positive LLR over the cohort rows).  Clean abstention when
        #: every channel has collapsed to non-positive LLRs.
        try:
            _all = np.array([vector(r) for _views in groups.values()
                             for _rows in _views.values() for r in _rows])
        except (KeyError, TypeError, ValueError):
            return abstain('invalid_llr')
        _pos = np.clip(_all.max(axis=0), 0.0, None)
        if not _pos.max():
            return abstain('all_channels_collapsed')
        raw = raw * (_pos/_pos.max())
        if not raw.max():
            return abstain('no_reliable_spread')
    normed = raw/raw.mean()
    alpha_eff = alpha
    if alpha_mode == 'cohort_scaled':
        excess = max(0, n - N_min)
        alpha_eff = alpha * excess / (excess + shrink_k) if excess + shrink_k > 0 else 0.0
    w = _cap((1-alpha_eff) + alpha_eff*normed, w_min, w_max)
    if reliability_mode == 'veto_below_chance':
        # [Pack 1 option c -- EXPERIMENTAL, never default] a channel at or
        # below chance is vetoed down to the weight floor after weighting.
        below = rel <= 0.5
        if bool(below.all()):
            return abstain('all_channels_below_chance')
        floor = min(float(w_min), float(w_max))
        active = ~below
        w[below] = floor
        # Preserve the mean-one contract while vetoed channels stay pinned
        # to the floor. Project active weights onto the remaining sum budget.
        budget = len(w) - float(w[below].sum())
        if budget < int(active.sum()) * float(w_min) - 1e-12 or \
                budget > int(active.sum()) * float(w_max) + 1e-12:
            return abstain('veto_budget_infeasible')
        if active.any():
            w[active] = _cap(w[active], float(w_min), float(w_max),
                             target_sum=budget)
        if abs(float(w.mean()) - 1.0) > 1e-9:
            return abstain('veto_budget_infeasible')
    return QueryWeights(dict(zip(CHANNELS, map(float, w))), n, spread, 'ok', False)


# ---------------------------------------------------------------------------
# Build B2: within-view repetition sharing and query-only weighting.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class QuerySelfWeights:
    """Per-query weights computed ONLY from the query view's own evidence.

    No target/gallery view, feature, or label is read by
    :func:`query_self_weights`.  Weights cover features (per-dimension),
    nodes (Place repetition), edges (per-channel query edge support) and
    placement (query figure-weight reliability).
    """
    channel_weights: Mapping
    feature_weights: Mapping
    node_weights: Mapping
    edge_weights: Mapping
    placement_weights: Mapping
    reliability: Mapping
    reason: str = "ok"
    abstained: bool = False
    #: [Build F] per-channel node repetition weights: a readout change in
    #: one channel can only move that channel's node weights, never another.
    node_weights_by_channel: Mapping = field(default_factory=dict)
    schema = "m70-query-self-v1"

    def __post_init__(self):
        if set(self.channel_weights) != set(CHANNELS) or set(self.edge_weights) != set(CHANNELS) or set(self.reliability) != set(CHANNELS):
            raise ValueError("invalid query self-weight channels")
        if set(self.feature_weights) != set(CHANNELS):
            raise ValueError("invalid feature_weights channels")
        if not self.node_weights_by_channel:
            object.__setattr__(self, "node_weights_by_channel",
                               {ch: dict(self.node_weights) for ch in CHANNELS})
        elif set(self.node_weights_by_channel) != set(CHANNELS):
            raise ValueError("invalid node_weights_by_channel channels")
        for key in ("channel_weights", "feature_weights", "node_weights",
                    "edge_weights", "placement_weights", "reliability"):
            object.__setattr__(self, key, MappingProxyType(dict(getattr(self, key))))
        object.__setattr__(
            self, "node_weights_by_channel",
            MappingProxyType({ch: MappingProxyType(dict(row))
                              for ch, row in self.node_weights_by_channel.items()}))

    def to_dict(self):
        return {
            "schema": self.schema,
            "channel_weights": dict(self.channel_weights),
            "feature_weights": {k: list(v) for k, v in self.feature_weights.items()},
            "node_weights": dict(self.node_weights),
            "edge_weights": dict(self.edge_weights),
            "placement_weights": dict(self.placement_weights),
            "reliability": dict(self.reliability),
            "node_weights_by_channel": {
                k: dict(v) for k, v in self.node_weights_by_channel.items()},
            "reason": self.reason,
            "abstained": bool(self.abstained),
        }


def _neutral_self_weights(pm, reason):
    ch = dict.fromkeys(CHANNELS, 1.0)
    return QuerySelfWeights(
        channel_weights=ch,
        feature_weights={c: tuple(1.0 for _ in range(len(getattr(pm.readouts[0], c.lower())))) for c in CHANNELS},
        node_weights={p.place_id: 1.0 for p in pm.places},
        edge_weights=dict(ch), placement_weights={p.place_id: 1.0 for p in pm.places},
        reliability=dict(ch), reason=reason, abstained=True,
        node_weights_by_channel={c: {p.place_id: 1.0 for p in pm.places}
                                 for c in CHANNELS})


def _bounded_mean_one(raw, lo, hi):
    a = np.asarray(raw, dtype=float)
    if not np.isfinite(a).all() or a.size == 0 or float(np.sum(np.abs(a))) <= 1e-12:
        return np.ones_like(a)
    a = np.clip(a, lo, hi)
    m = float(a.mean())
    if m <= 1e-12:
        return np.ones_like(a)
    a = a / m
    return np.clip(a, lo, hi)


def _repetition_channel(pm, channel, threshold, feature_scale=True):
    """Inverse near-identical density from ONE channel's own readouts only."""
    n = len(pm.places)
    if n <= 1:
        return {p.place_id: 1.0 for p in pm.places}
    if not (0.0 <= float(threshold) <= 1.0):
        raise ValueError("threshold must be in [0, 1]")
    mat = np.asarray([getattr(r, channel.lower()) for r in pm.readouts],
                     dtype=float)
    import mechanisms.contracts.contracts as CT
    if feature_scale:
        version = CT.descriptor_version_of_readouts(pm.readouts)
        mat = mat / np.asarray(CT.readout_scales_for(version)[channel],
                               dtype=float)
    #: [1B.1] repetition distances run over FEATURE dims only:
    #: metadata slots (strength gates, anchor Lab, coarse
    #: duplicates) never enter the density sim.
    if mat.ndim == 2 and mat.shape[1] == int(CT.READOUT_DIMS_V1[channel]):
        mat = mat[:, list(CT.feature_dims(channel))]
    #: [Part 3] v1-only: COLOUR never abstains (the v2 abstained-row
    #: exclusion died with v2), so `abst` is identically all-False and
    #: local_density sees every row.
    abst = np.zeros(n, dtype=bool)
    mat_ok = mat[~abst] if abst.any() else mat
    #: [Part 3] the v2 COLOUR feature_dim_slice (0..5) repetition
    #: path died with v2; v1 repetition distances always used the
    #: full schema width here.
    sq = np.sum(mat_ok * mat_ok, axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (mat_ok @ mat_ok.T)
    d2 = np.maximum(d2, 0.0) / max(mat_ok.shape[1], 1)
    sim = np.exp(-d2)
    close = sim >= float(threshold)
    np.fill_diagonal(close, False)
    density_ok = 1.0 + close.sum(axis=1).astype(float)
    raw_ok = 1.0 / density_ok
    mean = float(raw_ok.mean()) if raw_ok.size else 1.0
    w_ok = raw_ok / mean if mean > 1e-12 else np.ones_like(raw_ok)
    w = np.ones(n)
    w[~abst] = w_ok
    return {p.place_id: float(v) for p, v in zip(pm.places, w)}


def repetition_weights_by_channel(pm, *, threshold=0.90, feature_scale=True):
    """Per-channel repetition weights (strict channel independence).

    [Build F] Each channel's inverse-density weights come ONLY from that
    channel's normalized readouts.  Changing or shuffling COLOUR readouts
    therefore cannot reweight nodes in BOUNDARY / SURFACE / STRUCTURE.
    """
    return {ch: _repetition_channel(pm, ch, threshold, feature_scale)
            for ch in CHANNELS}


def repetition_weights(pm, *, threshold=0.90, feature_scale=True,
                       channel=None):
    """Within-view inverse near-identical-density weights (deterministic).

    With ``channel`` supplied, returns that channel's isolated weights.
    Without it, returns a legacy scalar summary = mean of the four isolated
    per-channel weight vectors (kept so old callers still get one dict;
    downstream scoring uses :func:`repetition_weights_by_channel`).
    All-unique or all-identical views return uniform 1.0 weights.
    """
    if channel is not None:
        if channel not in CHANNELS:
            raise ValueError("unknown channel %r" % (channel,))
        return _repetition_channel(pm, channel, threshold, feature_scale)
    by_ch = repetition_weights_by_channel(pm, threshold=threshold,
                                          feature_scale=feature_scale)
    ids = [p.place_id for p in pm.places]
    if not ids:
        return {}
    w = np.mean([np.asarray([by_ch[ch][pid] for pid in ids], dtype=float)
                 for ch in CHANNELS], axis=0)
    return {pid: float(v) for pid, v in zip(ids, w)}


def query_self_weights(pm, geoms=None, *, w_min=0.25, w_max=2.5, eps=1e-12):
    """Compute per-query weights using ONLY the query view's own evidence.

    - features: per-dimension query dispersion reliability (constant dim -> 1)
    - nodes: query repeated-Place sharing (inverse density)
    - edges: per-channel query typed-edge support (more own edges -> more say)
    - placement: query figure_weight reliability
    - channels: combined query readout dispersion reliability

    Target maps/features/labels are never arguments, so target changes cannot
    move these weights.  Small/empty queries abstain to neutral all-ones.
    """
    if not (0 <= w_min <= 1 <= w_max and eps >= 0):
        raise ValueError("invalid query weight bounds")
    n = len(pm.places)
    if n < 4:
        return _neutral_self_weights(pm, "insufficient_query")
    mats = {}
    stds = {}
    for ch in CHANNELS:
        mat = np.asarray([getattr(r, ch.lower()) for r in pm.readouts], dtype=float)
        if not np.isfinite(mat).all():
            return _neutral_self_weights(pm, "invalid_query")
        import mechanisms.contracts.contracts as CT
        version = CT.descriptor_version_of_readouts(pm.readouts)
        scaled = mat / np.asarray(CT.readout_scales_for(version)[ch],
                                  dtype=float)
        #: [1B.1] dispersion/reliability/feats over FEATURE dims
        #: only (feature_weights are feature-width tuples now;
        #: correspondence consumption already slices/accepts both).
        if scaled.ndim == 2 and scaled.shape[1] == int(
                CT.READOUT_DIMS_V1[ch]):
            scaled = scaled[:, list(CT.feature_dims(ch))]
        mats[ch] = scaled
        #: [Part 3] the v2-only measured-Places/chromatic-slots
        #: dispersion branch died with v2; v1 dispersion is the plain
        #: per-dim std over all Places (as historically).
        stds[ch] = np.std(scaled, axis=0)
    #: [Part 2C-SNR] SNR/coherence reliability, NOT raw variance:
    #: a channel whose dims vary hugely because of NOISE (blur, JPEG,
    #: flat-region jitter in the normalised space) currently earns
    #: the HIGHEST weight -- variance-as-reliability rewards noise.
    #: The query-only evidence available here: per-dim dispersion
    #: sd, mean |value| (signal level), and the dispersion of the
    #: PER-PLACE sum vector (coherence proxy: correlated dims move
    #: together).  rel = base * (0.5 + 0.5 * coherence_gate) where
    #: base is the old s/(s+1) dispersion term and the gate rescales
    #: std(sum_d v_d) / sum_d sd_d -- dims moving coherently (real
    #: texture/colour structure) give ~1, independent jitter across
    #: D dims gives ~1/sqrt(D).  Rel stays in [0,1], 0 exactly for a
    #: constant channel, and the gate is a floor of 0.5x so uniform
    #: behaviour is preserved.
    rel = {}
    for ch in CHANNELS:
        #: [Part 3] the v2 COLOUR chromatic-slots reliability branch
        #: died with v2 (never taken for v1).
        _cols = list(range(int(stds[ch].size)))
        s = float(np.mean(stds[ch]))
        _sub = mats[ch]
        if s <= float(eps):
            #: [Part 2C-SNR] exact zero for constant channels: float
            #: dust (~1e-17 from std of identical rows) must not
            #: masquerade as dispersion -- the documented contract
            #: is "zero stds -> rel exactly 0.0".
            rel[ch] = 0.0
            continue
        _base = float(np.clip(s / (s + 1.0), 0.0, 1.0))
        _den = float(np.sum(stds[ch][_cols])) if len(_cols) else 0.0
        if _den > 0.0 and _sub.shape[0] >= 2:
            _coh = float(np.std(np.sum(_sub, axis=1)) / _den)
        else:
            _coh = 1.0
        _coh = float(np.clip(_coh, 0.0, 1.0))
        _d = max(1, len(_cols))
        _gate = float(np.clip((_coh - 1.0 / math.sqrt(_d))
                              / max(1e-12, 1.0 - 1.0 / math.sqrt(_d)),
                              0.0, 1.0)) if _d > 1 else 1.0
        rel[ch] = float(np.clip(_base * (0.5 + 0.5 * _gate), 0.0, 1.0))
    rvals = np.asarray([rel[ch] for ch in CHANNELS])
    if float(rvals.max()) <= eps:
        ch_w = dict.fromkeys(CHANNELS, 1.0)
    else:
        ch_w_arr = _bounded_mean_one(0.5 + rvals, w_min, w_max)
        ch_w = {ch: float(v) for ch, v in zip(CHANNELS, ch_w_arr)}
    feat = {}
    for ch in CHANNELS:
        sd = stds[ch]
        if float(np.max(sd)) <= eps:
            feat[ch] = tuple(1.0 for _ in range(sd.size))
        else:
            #: [1C.3] coherence-gated per-dim dispersion.  The raw
            #: sd/(sd+1) bonus rewarded pure-jitter dims: independent
            #: noise has full marginal sd but only ~1/sqrt(D)
            #: correlation with the per-place dim sum (by
            #: construction).  Gate mirrors the channel-level
            #: Part 2C-SNR reliability: 0 at/below the independent
            #: baseline, 1 at |corr| = 1 -- incoherent dims earn no
            #: bonus (neutral 1.0 pre-normalization) instead of the
            #: highest weight.  Constant sum (anticorrelated real
            #: structure) falls back to dispersion-only.
            _sub = mats[ch]
            _d = int(sd.size)
            if _d > 1 and _sub.shape[0] >= 2:
                _s = np.sum(_sub, axis=1)
                _sd_s = float(np.std(_s))
                if _sd_s > float(eps):
                    _cen = _sub - np.mean(_sub, axis=0)
                    _cov = np.mean(_cen * (_s - float(np.mean(_s))
                                           )[:, None], axis=0)
                    _corr = np.abs(_cov) / np.maximum(sd * _sd_s, 1e-12)
                    _base_c = 1.0 / math.sqrt(_d)
                    gate = np.clip(
                        (_corr - _base_c) / max(1e-12, 1.0 - _base_c),
                        0.0, 1.0)
                    gate = np.where(sd > float(eps), gate, 0.0)
                else:
                    gate = np.ones(_d)
            else:
                gate = np.ones(_d)
            # normalize to mean 1 inside this feature group, bounded
            fw = _bounded_mean_one(
                1.0 + 0.5 * (sd / (sd + 1.0)) * gate, 0.5, 1.5)
            feat[ch] = tuple(float(v) for v in fw)
    node_by_ch = repetition_weights_by_channel(pm)
    node_w = repetition_weights(pm)
    fw_place = np.asarray([float(getattr(p, "figure_weight", 1.0))
                           for p in pm.places], dtype=float)
    if float(np.max(fw_place) - np.min(fw_place)) <= eps:
        place_arr = np.ones(n)
    else:
        place_arr = _bounded_mean_one(np.clip(fw_place, 0.05, 1.0), w_min, w_max)
    placement = {p.place_id: float(v) for p, v in zip(pm.places, place_arr)}
    edge_raw = {}
    if geoms is not None:
        for ch in CHANNELS:
            g = geoms.get(ch)
            edges = getattr(g, "edges", ()) if g is not None else ()
            #: [1C.3] breadth, not raw count.  ne/n saturates at 1.0
            #: once ne >= n, so hundreds of edges concentrated on
            #: two places tied with edges binding every place.
            #: Coverage = distinct incident places / n in [0, 1]
            #: measures how much of the query the channel asserts.
            ends = set()
            for _e in edges or ():
                _ea = getattr(_e, "a", None)
                _eb = getattr(_e, "b", None)
                if _ea is not None:
                    ends.add(_ea)
                if _eb is not None:
                    ends.add(_eb)
            if ends:
                edge_raw[ch] = float(min(1.0, len(ends) / max(n, 1)))
            elif edges:
                #: endpoint-less edge stubs: legacy count form
                edge_raw[ch] = float(min(1.0, len(edges) / max(n, 1)))
            else:
                edge_raw[ch] = 0.0
    else:
        for ch in CHANNELS:
            edge_raw[ch] = 0.0
    evals = np.asarray([0.25 + edge_raw[ch] for ch in CHANNELS])
    if float(evals.max() - evals.min()) <= eps:
        edge_w = dict.fromkeys(CHANNELS, 1.0)
    else:
        edge_w_arr = _bounded_mean_one(evals, w_min, w_max)
        edge_w = {ch: float(v) for ch, v in zip(CHANNELS, edge_w_arr)}
    return QuerySelfWeights(
        channel_weights=ch_w, feature_weights=feat, node_weights=node_w,
        edge_weights=edge_w, placement_weights=placement, reliability=rel,
        reason="ok", abstained=False, node_weights_by_channel=node_by_ch)


def _cohort_colmax(arr, *, fill: float = 0.0):
    """Per-channel cohort maximum ignoring absent (NaN) entries.

    [Build O] an all-NaN channel yields `fill` (0.0 in cohort mode --
    the channel was never evidenced; -inf in smoothed mode, which
    maps to the agreement floor).  Rows are NOT dropped for partial
    absence: evidence is masked per channel, per candidate.
    """
    out = np.full(arr.shape[1], float(fill), dtype=float)
    for j in range(arr.shape[1]):
        col = arr[:, j]
        fin = col[np.isfinite(col)]
        if fin.size:
            out[j] = float(fin.max())
    return out


def _cohort_matrix(cohort_llrs):
    rows = []
    #: [Audit] Mapping (not dict) so MappingProxyType / custom Mapping
    #: cohorts take the .values() path instead of iterating keys.
    items = cohort_llrs.values() if isinstance(cohort_llrs, Mapping) \
        else cohort_llrs
    for r in items:
        if not isinstance(r, Mapping):
            continue
        row = []
        for ch in CHANNELS:
            #: [Build O] missing/abstained channels are ABSENT evidence
            #: (NaN), never a fabricated 0.0 LLR (the old float(None)
            #: raised TypeError and the finite-row filter then dropped
            #: the ENTIRE candidate row for one abstained channel).
            v = r.get(ch, None)
            try:
                fv = float(v) if v is not None else math.nan
            except (TypeError, ValueError):
                fv = math.nan
            row.append(fv if math.isfinite(fv) else math.nan)
        rows.append(row)
    if not rows:
        return None
    arr = np.asarray(rows, dtype=float)
    return arr if arr.size else None


def condition_confidence(reliabilities, *, cohort_llrs=None,
                         visibility_fraction=None, knob_scales=None,
                         mode: str = "cohort",
                         agreement_floor: float = 0.15,
                         agreement_temp: float = 0.5):
    """[Build J / L4] Per-channel condition confidence in [0, 1] for the
    unified fusion (``model_prior * condition_confidence * combo * LLR``).

    Composition (in order):
    * SNR/abstention base: ``clip(reliability_ch, 0, 1)`` -- the
      dispersion reliability from :func:`query_self_weights` (a fully
      abstained v2 COLOUR reads ~0 dispersion on measured Places).
    * signed-LLR agreement: when ``cohort_llrs`` (per-candidate
      {channel: signed LLR} rows) is supplied, each channel is scaled by
      its best cohort LLR relative to the best channel -- the
      agreement_scaled mechanism on REAL LLRs instead of raw
      agreements.  A channel whose LLR never goes positive cohort-wide
      (warm COLOUR under corruption) is suppressed to 0; if EVERY
      channel collapses, all confidences are 0 (clean abstention).
    * bounded knob scales (``bounded_knobs.decide_channel_scales``),
      applied then re-clipped to [0, 1].
    * visibility: when ``visibility_fraction`` (fraction of candidate
      pins predicted visible, e.g. from 3D verification) is supplied,
      STRUCTURE confidence is scaled by it -- occlusion breaks
      geometric correspondence; the visible subset's appearance
      channels remain valid as measured.

    Returns a plain {channel: float} dict; channels missing from
    ``reliabilities`` default to 1.0 (no evidence either way).

    [Build K / L4-fix] ``mode`` selects the agreement composition
    (default "cohort" = the exact Build J behaviour above):
    * "reliability_only" (K3a): NO cohort agreement and NO knob
      scales -- confidence is the clipped reliability alone (the
      config that scored best on warm in Build J's ablation).
    * "smoothed_agreement" (K3b): soft sigmoid-mapped agreement,
      ``factor_ch = floor + (1-floor)*sigmoid(maxLLR_ch/temp)`` with
      ``floor=agreement_floor`` (default 0.15) and ``temp=0.5`` logit.
      A channel whose cohort max straddles zero is downweighted
      toward the floor but NEVER hard-zeroed by one boundary
      straddler; uniformly weak-but-separating channels (Build J's
      warm STRUCTURE case, max LLR -0.19) keep ~half weight instead
      of 0.003.  Knob scales still apply afterwards, as in "cohort".
    Visibility scaling applies in every mode.
    """
    if mode not in ("cohort", "reliability_only", "smoothed_agreement"):
        raise ValueError("unknown condition_confidence mode %r" % (mode,))
    if not (math.isfinite(float(agreement_floor))
            and 0.0 <= float(agreement_floor) <= 1.0):
        raise ValueError("agreement_floor must be in [0, 1], got %r"
                         % (agreement_floor,))
    if not (math.isfinite(float(agreement_temp))
            and float(agreement_temp) > 0.0):
        raise ValueError("agreement_temp must be finite > 0, got %r"
                         % (agreement_temp,))
    conf = {}
    for ch in CHANNELS:
        try:
            v = float(dict(reliabilities).get(ch, 1.0))
        except (TypeError, ValueError):
            v = 1.0
        conf[ch] = float(np.clip(v if math.isfinite(v) else 0.0, 0.0, 1.0))
    if mode != "reliability_only" and cohort_llrs is not None:
        arr = _cohort_matrix(cohort_llrs)
        if arr is not None and arr.size:
            if mode == "cohort":
                pos = np.clip(_cohort_colmax(arr, fill=0.0), 0.0, None)
                if not pos.max():
                    return {ch: 0.0 for ch in CHANNELS}
                fac = pos / pos.max()
                for j, ch in enumerate(CHANNELS):
                    conf[ch] *= float(fac[j])
            else:  # smoothed_agreement
                m = _cohort_colmax(arr, fill=-np.inf)
                z = np.clip(m / float(agreement_temp), -60.0, 60.0)
                sig = 1.0 / (1.0 + np.exp(-z))
                fl = float(agreement_floor)
                fac = fl + (1.0 - fl) * sig
                for j, ch in enumerate(CHANNELS):
                    conf[ch] *= float(fac[j])
    if knob_scales and mode != "reliability_only":
        for ch in CHANNELS:
            s = knob_scales.get(ch)
            #: [Build L / #10] a non-finite knob scale is IGNORED
            #: (treated as absent), never propagated into conf.
            if s is not None and math.isfinite(float(s)):
                conf[ch] = float(np.clip(conf[ch] * float(s), 0.0, 1.0))
    if visibility_fraction is not None:
        #: [Build Z8a.1 #4] SIGN-SPLIT visibility: the fraction is
        #: the GEOMETRIC visibility (predicted-visible pins /
        #: total cloud pins), NOT a match rate.  Asymmetric
        #: mu-scaling by visibility: the weight multiplies
        #: NEGATIVE structure LLRs only (missing pins under
        #: occlusion must soften the penalty), while POSITIVE LLRs
        #: keep the unscaled confidence (occlusion can never
        #: reduce positive evidence for the verified object).
        #: Implemented as the returned conf scaled by vis plus a
        #: floor sentinel: _unified_channel_sum reads the
        #: confidence; the positive protection lives there via
        #: the "_visibility" key below (consumed by the runner's
        #: score path, never fused as a channel).  Non-finite
        #: visibility clamps to 0.0 instead of NaN-poisoning.
        _vis_raw = float(visibility_fraction)
        vis = float(np.clip(_vis_raw, 0.0, 1.0)) \
            if math.isfinite(_vis_raw) else 0.0
        # [Build Z8d Part 1 #1] carry the UNSCALED STRUCTURE
        # confidence as a sibling sentinel so the positive-LLR
        # protection in _unified_channel_sum works at vis == 0.0
        # too (the old w/vis restore needed 0 < vis < 1 and left
        # vis == 0 positives scaled to zero).  Never fused as a
        # channel (sentinel key, like "_visibility").
        conf["_visibility_unscaled"] = float(conf["STRUCTURE"])
        conf["STRUCTURE"] *= vis
        conf["_visibility"] = vis
    return conf

```

### `mechanisms/similarity_scoring/recognition.py:1-83`

```python
"""Public single-view path into the graded structural matcher."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import mechanisms.contracts.contracts as CT
import mechanisms.fixed_features.frontend as frontend
from mechanisms.channels_placemap.continuity import build_channel_geometries
from mechanisms.contracts.contracts import COLOUR_CONSTANCY_MODES, ChannelGeometry, PlaceMap
from mechanisms.similarity_scoring.correspondence import match_pair
from mechanisms.channels_placemap.placemap import build_place_map


@dataclass(frozen=True)
class ViewConfig:
    """Settings for a view representation, not score or benchmark switches."""

    #: [Build F2] None resolves per descriptor version: v1 -> "none",
    #: v2 -> clutter-gated "border_illuminant".
    colour_constancy: Literal["none", "grey_world", "retinex",
                              "border_illuminant"] | None = None
    #: [Build B3] M70 active graph is hybrid local + sparse typed long-range.
    edge_graph_mode: Literal["all_pairs", "knn", "hybrid"] = "hybrid"
    #: [Build F] SURFACE luminance-only default; v2 descriptor opt-in.
    surface_lum_only: bool = True
    descriptor_version: str = CT.DEFAULT_DESCRIPTOR_VERSION

    def __post_init__(self) -> None:
        if self.descriptor_version not in CT.DESCRIPTOR_VERSIONS:
            raise ValueError(f"unknown descriptor_version {self.descriptor_version!r}")
        cc = self.colour_constancy
        if cc is None:
            #: [Part 3] v1-only: the v2 border_illuminant default died
            #: with the v2 descriptor (version validation above already
            #: restricts to "v1").
            cc = "none"
            object.__setattr__(self, "colour_constancy", cc)
        if cc not in COLOUR_CONSTANCY_MODES:
            raise ValueError(f"unknown colour_constancy {cc!r}")
        if self.edge_graph_mode not in ("all_pairs", "knn", "hybrid"):
            raise ValueError(f"unknown edge_graph_mode {self.edge_graph_mode!r}")


@dataclass(frozen=True)
class ViewGraph:
    places: PlaceMap
    channels: dict[str, ChannelGeometry]


def build_view(path: str, *, view_id: str, object_id: str,
               config: ViewConfig = ViewConfig()) -> ViewGraph:
    """Build shared Places and their four separate channel geometries."""
    view = frontend.load_view(path)
    places = build_place_map(path, view_id=view_id, object_id=object_id,
                             colour_constancy=config.colour_constancy,
                             surface_lum_only=config.surface_lum_only,
                             descriptor_version=config.descriptor_version,
                             view_input=view)
    channels = build_channel_geometries(places, path,
                                        edge_graph_mode=config.edge_graph_mode,
                                        view_fields=view.fields)
    return ViewGraph(places, channels)


def match_views(query: ViewGraph, candidate: ViewGraph, *, vsim=None,
                motif_model=None, motif_weight: float = 0.25,
                query_weighting: bool = False,
                query_self=None,
                repetition_weighting: bool = True, region=None,
                proposal_pool: str = "trimmed",
                coverage_mode: str = "multiply",
                vote_mode: str = "per_channel",
                c_out=None, llr_profile=None) -> dict:
    """Score ONE shared correspondence with optional fitted M70 modules."""
    return match_pair(
        query.places, candidate.places,
        geoms_a=query.channels, geoms_b=candidate.channels,
        vsim=vsim, motif_model=motif_model, motif_weight=motif_weight,
        query_weighting=query_weighting, query_self=query_self,
        repetition_weighting=repetition_weighting, region=region,
        proposal_pool=proposal_pool, coverage_mode=coverage_mode,
        vote_mode=vote_mode, c_out=c_out, llr_profile=llr_profile)

```

### `mechanisms/similarity_scoring/retrieval.py:1-463`

```python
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

import mechanisms.contracts.contracts as CT
from mechanisms.contracts.contracts import CHANNELS, KERNEL_MODE, KERNEL_MODES, READOUT_DIMS, READOUT_SCALES, READOUT_TEMPERATURE, PlaceMap

def _version_from_width(width: int) -> str:
    """Recover descriptor version from the concatenated feature width."""
    for ver in CT.DESCRIPTOR_VERSIONS:
        dims = CT.readout_dims_for(ver)
        if sum(dims[ch] for ch in FEATURE_CHANNELS) == int(width):
            return ver
    raise ValueError("unknown feature width %r" % (width,))
from mechanisms.channels_placemap.placemap_frame import _in_region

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
    #: 4/5. per-channel means and stds / version-specific scales
    #: [Part 3] v1-only: COLOUR pooling uses figure_weight alone (the
    #: v2 confidence/abstention pooling died with v2).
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
        means.append(mu / sd)
        stds.append(sdev / sd)
    blocks.append(np.concatenate(means))
    blocks.append(np.concatenate(stds))
    #: [Part 3] v1 SURFACE slots: 24 = roughness, 26 = mean activity.
    #: (The v2 log-DoG band histograms died with v2.)
    rh, _ = np.histogram(srf[:, 24], bins=6, range=(0.0, 50.0))
    ah, _ = np.histogram(srf[:, 26], bins=6, range=(0.0, 3.0))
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
    COLOUR (61 dims) drowned STRUCTURE (29 dims) and the high-dim blocks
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
        #: [Part 3] the v2 abstained-row NaN block died with v2
        #: (v1 COLOUR always measured).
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
        #: [Part 3] the v2 COLOUR metadata-column zeroing died with
        #: v2 (v1 legacy distances always used the full width).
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
        #: [Part 3] the v2 COLOUR abstention-excluded channel mean
        #: died with v2; every channel contributes its plain mean
        #: (v1 semantics, as historically).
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

```
