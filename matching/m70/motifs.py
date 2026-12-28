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

from matching.m70 import CHANNELS, contracts as C
from matching.m70 import variable_similarity as VS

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
    app_vals = []
    if v1 == "v2":
        scales = C.readout_scales_for("v2")
        temps = C.readout_temperature_for("v2")
        for k, ch in enumerate(CHANNELS):
            a = np.asarray(m1.center_readouts[k], dtype=np.float64) \
                / np.asarray(scales[ch], dtype=np.float64)
            b = np.asarray(m2.center_readouts[k], dtype=np.float64) \
                / np.asarray(scales[ch], dtype=np.float64)
            # [Audit] v2 COLOUR appearance over feature dims 0..5 only
            # (conf/abstain metadata excluded from the channel mean;
            # the abstention NaN below still keys off dim 7).
            _fsl = C.feature_dim_slice(ch, "v2")
            if _fsl is not None:
                a = a[_fsl]
                b = b[_fsl]
            app_vals.append(float(np.mean(np.exp(-((a - b) ** 2)
                                                 / float(temps[ch])))))
            #: [Build F3 / #2] COLOUR abstention (both rows colour[7]>0.5):
            #: no colour measurement -- that channel contributes NaN ->
            #: nanmean below (excluded), never a fabricated agreement.
        _ab1 = float(m1.center_readouts[1][7]) > 0.5 if len(
            m1.center_readouts) > 1 else False
        _ab2 = float(m2.center_readouts[1][7]) > 0.5 if len(
            m2.center_readouts) > 1 else False
        if _ab1 or _ab2:
            app_vals[1] = float("nan")
    else:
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
