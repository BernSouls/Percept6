"""M66 Stage 6 learned feature evidence primitives (OFF unless explicitly wired).

The module keeps measurements, tolerances and weights separate. Profiles are immutable JSON
records; all learned entries carry fit-only counts and provenance. It has no import-time I/O.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

SCHEMA = "m66-feature-evidence-v1"
W_FLOOR, W_MAX = 0.05, 3.0
TAU_MIN, TAU_MAX = 0.5, 3.0
FIT32_OBJECT_IDS = frozenset(
    f"{cls}/{n}" for cls, ids in {
        "apple": (3, 4, 7, 9), "car": (3, 4, 8, 9), "cow": (3, 4, 8, 9),
        "cup": (3, 4, 7, 9), "dog": (3, 4, 7, 8), "horse": (3, 4, 8, 9),
        "pear": (3, 4, 8, 9), "tomato": (3, 4, 8, 9),
    }.items() for n in ids)


def raw_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Euclidean distance over finite numeric feature vectors; dimension mismatch is refused."""
    if len(a) != len(b):
        raise ValueError("feature vector dimensions differ")
    if not a:
        return 0.0
    ds = []
    for x, y in zip(a, b):
        x, y = float(x), float(y)
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("feature vector contains a non-finite value")
        ds.append((x - y) ** 2)
    return math.sqrt(math.fsum(ds) / len(ds))


def pattern_key(signature: Any) -> str:
    """Stable key for a recurring canonical quantized node pattern."""
    import hashlib
    klass = str(getattr(signature, "class_", "") or "")
    quantized = tuple(getattr(signature, "quantized", ()) or ())
    return "pattern:" + hashlib.sha1(repr((klass, quantized)).encode()).hexdigest()[:16]


def similarity(distance: float, tau: float = 1.0) -> float:
    """Gaussian tolerance kernel with explicit raw-distance / tau separation."""
    d, t = float(distance), float(tau)
    if not (math.isfinite(d) and d >= 0 and math.isfinite(t) and t > 0):
        raise ValueError("distance must be finite >= 0 and tau finite > 0")
    return math.exp(-((d / t) ** 2))


def select_tau(positive_distances: Sequence[float], negative_distances: Sequence[float],
               *, base_tau: float = 1.0) -> dict[str, Any]:
    """Choose a strict-separation-improving tolerance; reject anti-discriminative widening.

    Candidate scales are bounded to [0.5, 3.0]. A scale above 1 is eligible only if the
    positive-minus-impostor mean similarity strictly increases. If impostor similarity rises,
    the selected tolerance is capped at 1.0 (strict features stay strict)."""
    pos = [float(x) for x in positive_distances]
    neg = [float(x) for x in negative_distances]
    if not pos or not neg or any(not math.isfinite(x) or x < 0 for x in pos + neg):
        return {"tau": float(base_tau), "accepted": False, "reason": "insufficient_or_invalid"}
    base = float(base_tau)
    if not math.isfinite(base) or base <= 0:
        raise ValueError("base_tau must be finite and positive")
    mean = lambda xs, t: math.fsum(similarity(x, t) for x in xs) / len(xs)
    pos0, neg0 = mean(pos, base), mean(neg, base)
    sep0 = pos0 - neg0
    candidates = sorted({max(TAU_MIN, min(TAU_MAX, base * k))
                         for k in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)})
    best = (sep0, base, pos0, neg0)
    for tau in candidates:
        p, n = mean(pos, tau), mean(neg, tau)
        sep = p - n
        if tau > base and n > neg0 + 1e-12 and tau > 1.0:
            continue
        if sep > best[0] + 1e-12:
            best = (sep, tau, p, n)
    accepted = best[1] != base
    return {"tau": float(best[1]), "accepted": accepted,
            "separation_base": float(sep0), "separation_selected": float(best[0]),
            "positive_mean": float(best[2]), "impostor_mean": float(best[3]),
            "reason": "strict_separation_gain" if accepted else "no_strict_gain"}


def estimate_weight(pos_count: int, neg_count: int, n_pos: int, n_neg: int,
                    *, w_floor: float = W_FLOOR, w_max: float = W_MAX) -> dict[str, Any]:
    """Jeffreys LLR + Wilson LCB gate; absent significant evidence gets the floor."""
    from memory.distributions import _llr_from_counts, _lcb_beats_chance
    vals = (int(pos_count), int(neg_count), int(n_pos), int(n_neg))
    if any(x < 0 for x in vals) or vals[0] > vals[2] or vals[1] > vals[3]:
        raise ValueError("invalid positive/negative feature counts")
    lo, hi = float(w_floor), float(w_max)
    if not (0 < lo <= hi and math.isfinite(hi)):
        raise ValueError("invalid weight clamps")
    llr = float(_llr_from_counts(*vals))
    beats = bool(_lcb_beats_chance(*vals))
    # Monotone, bounded transform: neutral LLR maps to 1; evidence is capped by w_max.
    raw = math.exp(max(-20.0, min(math.log(hi), llr)))
    weight = min(hi, max(lo, raw)) if beats else lo
    return {"weight": float(weight), "llr": llr, "wilson_lcb_beats_chance": beats,
            "pos_count": vals[0], "neg_count": vals[1], "n_pos": vals[2], "n_neg": vals[3],
            "w_floor": lo, "w_max": hi}


@dataclass(frozen=True)
class FeatureEvidenceProfile:
    """Validated mapping-backed Stage 6 profile, with explicit broad and motif key levels."""
    data: Mapping[str, Any]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FeatureEvidenceProfile":
        if data.get("schema") != SCHEMA:
            raise ValueError("unsupported feature evidence schema")
        if data.get("learned_on") != "fit32":
            raise ValueError("feature evidence must be learned on fit32")
        manifest = data.get("fit_manifest") or {}
        if manifest.get("res16_used_for_fit") is not False or manifest.get("conf16_used_for_fit") is not False:
            raise ValueError("fit manifest violates res16/conf16 isolation")
        fit_ids = set(data.get("fit_object_ids", []))
        if not fit_ids or fit_ids - FIT32_OBJECT_IDS:
            raise ValueError("fit object ids must be a non-empty subset of the declared fit32 pool")
        if set(manifest.get("query_objects", [])) - fit_ids:
            raise ValueError("non-FIT query id in fit manifest")
        if set(manifest.get("cand_objects", [])) - fit_ids:
            raise ValueError("non-FIT candidate id in fit manifest")
        # Refuse profiles whose learned entries escape the declared clamps. Both levels may
        # store a scalar or a provenance object carrying the scalar under `tau` / `weight`.
        for levels in (data.get("similarity", {}).get("broad", {}),
                       data.get("similarity", {}).get("patterns", {})):
            for by_key in levels.values():
                for entry in by_key.values():
                    val = entry.get("tau") if isinstance(entry, Mapping) else entry
                    if val is not None and not TAU_MIN <= float(val) <= TAU_MAX:
                        raise ValueError("profile tau outside declared clamps")
        for by_channel in data.get("weights", {}).values():
            for by_key in by_channel.values():
                for entry in by_key.values():
                    val = entry.get("weight") if isinstance(entry, Mapping) else entry
                    if val is not None and not W_FLOOR <= float(val) <= W_MAX:
                        raise ValueError("profile weight outside declared clamps")
        return cls(dict(data))

    @classmethod
    def load(cls, path: Optional[str | os.PathLike[str]] = None) -> "FeatureEvidenceProfile":
        import parameters as P
        target = path or getattr(P, "MATCH_S6_FEATURE_PROFILE", "")
        if not target:
            target = Path(__file__).with_name("feature_evidence_s6.json")
        try:
            with open(target, encoding="utf-8") as f:
                data = json.load(f)
        except OSError as exc:
            raise FileNotFoundError("Stage 6 feature profile missing: %s" % target) from exc
        return cls.from_dict(data)

    def has_tau(self, channel: str, key: str) -> bool:
        sim = self.data.get("similarity", {})
        return key in sim.get("patterns", {}).get(channel, {})

    def tau(self, channel: str, key: str, *, default: float = 1.0) -> float:
        sim = self.data.get("similarity", {})
        # Pattern-specific entries precede broad signature/slot defaults.
        entry = sim.get("patterns", {}).get(channel, {}).get(key)
        if entry is not None:
            return float(entry.get("tau", default) if isinstance(entry, Mapping) else entry)
        broad = sim.get("broad", {}).get(channel, {}).get(key, {})
        return float(broad.get("tau", default) if isinstance(broad, Mapping) else broad)

    def tau_for_pair(self, channel: str, pattern_a: str, pattern_b: str,
                     broad_key: str, *, default: float = 1.0) -> float:
        """Use a learned pattern entry from either endpoint, then fall back to broad class."""
        patterns = self.data.get("similarity", {}).get("patterns", {}).get(channel, {})
        for key in (pattern_a, pattern_b):
            if key in patterns:
                entry = patterns[key]
                return float(entry.get("tau", default) if isinstance(entry, Mapping) else entry)
        return self.tau(channel, broad_key, default=default)

    def has_weight(self, family: str, channel: str, key: str) -> bool:
        return key in self.data.get("weights", {}).get(family, {}).get(channel, {})

    def weight(self, family: str, channel: str, key: str, *, default: float = 1.0) -> float:
        weights = self.data.get("weights", {})
        entry = weights.get(family, {}).get(channel, {}).get(key, default)
        return float(entry.get("weight", default) if isinstance(entry, Mapping) else entry)

    def node_weight(self, channel: str, signature: Any, *, broad_key: str = "",
                    default: float = 1.0) -> float:
        if signature is not None:
            pkey = pattern_key(signature)
            if self.has_weight("w_node", channel, pkey):
                return self.weight("w_node", channel, pkey, default=default)
        klass = str(getattr(signature, "class_", "") or broad_key)
        return self.weight("w_node", channel, klass, default=default)

    def edge_weight(self, channel: str, edge_type: Any, edge_params: Any = None,
                    motif_key: str | Sequence[str] = "") -> float:
        """Combine learned edge/place/motif/continuity terms as a bounded geometric mean."""
        et = str(getattr(edge_type, "name", edge_type))
        rel = str(getattr(edge_params, "class_", "") or et)
        quantized = tuple(getattr(edge_params, "quantized", ()) or ())
        geom = "geometry:" + rel + ":" + repr(quantized)
        vals = []
        motif_keys = ((motif_key,) if isinstance(motif_key, str) else tuple(motif_key))
        candidates = (("w_edge", et), ("w_edge", rel), ("w_edge", geom),
                      ("w_place", rel), ("w_place", geom)) + tuple(
                          ("w_motif", key) for key in motif_keys)
        if "CONTINUITY" in et.upper() or "CONTINUITY" in rel.upper():
            candidates += (("w_continuity", et), ("w_continuity", rel))
        for family, key in candidates:
            if key and self.has_weight(family, channel, key):
                vals.append(self.weight(family, channel, key))
        if not vals:
            return 1.0
        # Geometric composition prevents multiplying several bounded factors into an
        # unbounded objective scale; alignment's weighted relation average stays in [0,1].
        return float(math.exp(math.fsum(math.log(max(W_FLOOR, x)) for x in vals) / len(vals)))


_PROFILE_CACHE: dict[tuple[str, int], FeatureEvidenceProfile] = {}


def load_feature_evidence_profile(path: Optional[str | os.PathLike[str]] = None) -> FeatureEvidenceProfile:
    import parameters as P
    target = path or getattr(P, "MATCH_S6_FEATURE_PROFILE", "")
    if not target:
        target = Path(__file__).with_name("feature_evidence_s6.json")
    p = Path(target)
    try:
        stamp = (str(p.resolve()), p.stat().st_mtime_ns)
    except OSError as exc:
        raise FileNotFoundError("Stage 6 feature profile missing: %s" % p) from exc
    cached = _PROFILE_CACHE.get(stamp)
    if cached is None:
        cached = FeatureEvidenceProfile.load(p)
        _PROFILE_CACHE.clear()
        _PROFILE_CACHE[stamp] = cached
    return cached


class FeatureWeightScorer:
    """Thin hot-path facade; distance, tolerance, and learned weight remain independently read."""
    def __init__(self, profile: FeatureEvidenceProfile):
        self.profile = profile

    def score(self, channel: str, key: str, distance: float, *, family: str = "w_node") -> dict:
        tau = self.profile.tau(channel, key)
        weight = self.profile.weight(family, channel, key)
        return {"raw_distance": float(distance), "tau": tau,
                "similarity": similarity(distance, tau), "weight": weight,
                "weighted_similarity": similarity(distance, tau) * weight}
