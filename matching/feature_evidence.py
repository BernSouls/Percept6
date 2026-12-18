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
#: [M66 / A9] FIT32 objects that appear as SHORTLIST IMPOSTORS in the DEV plan
#: (computed from `Topology/m54_k1_door_shortlists.json`): apple/7; car/3,4,8,9;
#: cow/3,4,9; cup/4,7; dog/4,7; horse/4,9; pear/3,8.  Any DEV pair whose candidate is
#: in this set must be evaluated Leave-One-Out against a profile fit on FIT32.
DEV_IMPOSTOR_OVERLAP = frozenset(
    f"{cls}/{n}" for cls, ids in {
        "apple": (7,), "car": (3, 4, 8, 9), "cow": (3, 4, 9), "cup": (4, 7),
        "dog": (4, 7), "horse": (4, 9), "pear": (3, 8),
    }.items() for n in ids)


def raw_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Euclidean distance over finite numeric feature vectors; dimension mismatch is refused.

    [M66 / A1] THIS IS A MEASUREMENT, NOT THE TOLERANCE SCALE.  `select_tau` and
    :func:`similarity` operate on the SCORING-SCALE deviance (see :func:`cell_deviance`)
    when a tau is applied to `_node_grid` cells; `raw_distance` stays available as the
    raw measurement primitive and is never fed to `select_tau` by the grid path.
    """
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


def _canonical_value(v: Any) -> Any:
    """Canonical JSON-able form of one quantized slot value (B10).

    NumPy scalars become Python numbers, every number becomes a float rounded to 9
    decimals (so ``1`` / ``1.0`` / ``np.float64(1.0)`` hash identically across
    environments), ``-0.0`` normalises to ``0.0``, and anything else is its ``str``.
    """
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        try:
            v = v.item()
        except Exception:                                      # pragma: no cover - defensive
            pass
    if isinstance(v, bool):
        return "bool:%d" % int(v)
    if isinstance(v, (int, float)):
        f = float(v)
        if not math.isfinite(f):
            return "num:" + repr(f)
        f = round(f, 9)
        return 0.0 if f == 0.0 else f
    return str(v)


def cell_deviance(cell: float) -> float:
    """The scoring-scale deviance ``sqrt(-log(clamped cell))`` of a similarity cell.

    [M66 / A1] This is the quantity `select_tau` and :func:`similarity` are fitted on
    when a tau is applied in `_node_grid`: a pure Gaussian cell ``exp(-d^2)`` maps to
    ``d`` exactly, and applying ``similarity(deviance, tau)`` returns ``cell^(1/tau^2)``.
    Fit time and score time therefore read the SAME blended cell value (mixture cells
    included) and convert it with this one function, so tau lives on one scale.
    """
    c = float(cell)
    if not math.isfinite(c) or c < 0.0:
        raise ValueError("cell must be finite >= 0, got %r" % (cell,))
    c = min(1.0, max(1e-300, c))
    return math.sqrt(-math.log(c))


def pattern_key(signature: Any) -> str:
    """Stable key for a recurring canonical quantized node pattern.

    [M66 / B10] The hash is taken over a CANONICAL form (numpy scalars -> Python
    numbers, numbers rounded, ``-0.0`` normalised), so the same physical pattern
    produces the same key across environments and storage paths.
    """
    import hashlib
    import json
    klass = str(getattr(signature, "class_", "") or "")
    quantized = list(getattr(signature, "quantized", ()) or ())
    payload = json.dumps([klass, [_canonical_value(v) for v in quantized]],
                         separators=(",", ":"), ensure_ascii=True)
    return "pattern:" + hashlib.sha1(payload.encode()).hexdigest()[:16]


def similarity(distance: float, tau: float = 1.0) -> float:
    """Gaussian tolerance kernel with explicit raw-distance / tau separation.

    [M66 / A1] When the tau is applied to a `_node_grid` cell, ``distance`` is the
    SCORING-SCALE deviance from :func:`cell_deviance` (fit time feeds the same
    deviance into :func:`select_tau`), so score and fit operate on one quantity.
    """
    d, t = float(distance), float(tau)
    if not (math.isfinite(d) and d >= 0 and math.isfinite(t) and t > 0):
        raise ValueError("distance must be finite >= 0 and tau finite > 0")
    return math.exp(-((d / t) ** 2))


#: [M66 Step 0] files whose bytes key every cached fit fragment and every DEV row.
_CODE_DIGEST_FILES = ("alignment.py", "channel_graphs.py",
                      "channel_fusion.py", "feature_evidence.py")
#: The ACTIVE profile + null; both are deliberately ABSENT during Step 3's fit
#: (renamed `*.STALE_pre_fix` in Step 0), and that absence is part of the key.
_CODE_DIGEST_STATE = ("feature_evidence_s6.json", "channel_null_profile_s6.json")
_code_digest_cache: Optional[str] = None


def code_digest(base: Optional[Path] = None, *, refresh: bool = False) -> str:
    """[M66 Step 0] sha256 over scorer code bytes + active profile/null content.

    Fit fragments and DEV rows are keyed by this digest so `--resume` and the
    aggregate REFUSE anything computed under different code or a different
    profile/null -- stale is never reusable, never silently merged.

    Cached per process (workers and the parent each pin one digest for a run).
    ``base`` (tests) points at a directory holding the same file names and
    bypasses the cache; ``refresh=True`` recomputes the default.  Missing state
    files hash as ``b"<absent>"``; a missing CODE file raises (fail loud).
    """
    global _code_digest_cache
    if base is None and _code_digest_cache is not None and not refresh:
        return _code_digest_cache
    import hashlib
    root = Path(base) if base is not None else Path(__file__).resolve().parent
    h = hashlib.sha256()
    for name in _CODE_DIGEST_FILES:
        h.update(name.encode())
        h.update((root / name).read_bytes())
    for name in _CODE_DIGEST_STATE:
        p = root / name
        h.update(name.encode())
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode()
                 if p.is_file() else b"<absent>")
    dig = h.hexdigest()
    if base is None:
        _code_digest_cache = dig
    return dig


#: [M66 tau-collapse fix] gate constants for :func:`select_tau` -- see its docstring.
TAU_MIN_SEP = 0.04           #: a tightened feature must separate by a real absolute margin
TAU_CHANCE_MARGIN = 0.05     #: ... and its positives must stay above the impostor mean
TAU_POS_KEEP = 0.5           #: ... keeping at least half their base mean (rotated-view
#:                              non-collapse: fit positives already average M/F views)
TAU_IMPOSTOR_CEILING = 0.90  #: a widened feature must leave impostors below this
TAU_WIDEN_MIN_GAIN = 0.01    #: ... and the gap must grow by at least this (or 10% of
#:                              the base gap, whichever is larger)


def select_tau(positive_distances: Sequence[float], negative_distances: Sequence[float],
               *, base_tau: float = 1.0) -> dict[str, Any]:
    """Choose a tolerance by GATED margin separation; never a trivial ``cell^4`` win.

    Candidate scales are bounded to [0.5, 3.0].  Distances must be on the SAME scale
    the score reads (cell deviances for `_node_grid` taus, see :func:`cell_deviance`).

    [M66 tau-collapse fix] The old selector maximised the raw margin alone, and
    ``cell^4`` (tau 0.5) MECHANICALLY widens ``pos_mean - neg_mean`` whenever both
    means sit in roughly [0.63, 1.0] (the derivative of ``c^4`` exceeds 1 there) --
    so 23/25 broad classes and 67% of patterns slammed to 0.5 and rotated-view true
    matches were crushed below `node_chance`.  Rank/ROC scores cannot discriminate
    candidates either (any tau is a monotone map of the deviance, so AUC is tau-
    invariant); the selector therefore keeps the raw margin as its score but makes
    every candidate EARN the move through the gates below:

    * tightening ``tau < base`` needs a real absolute margin (``TAU_MIN_SEP``) AND
      non-collapse: positives must stay above ``neg_mean + TAU_CHANCE_MARGIN`` and
      keep at least ``TAU_POS_KEEP`` of their base mean (fit positives already
      average over the rotated M/F views, so this pins rotated-view survival);
    * widening ``tau > base`` is refused from a base below 1 (``[M66 / A6]`` a
      tightened base must not widen back into the hole), and from ``base >= 1``
      only with impostors under ``TAU_IMPOSTOR_CEILING`` and a gap gain of at least
      ``max(TAU_WIDEN_MIN_GAIN, 0.10 * sep0)`` -- pos improving substantially
      faster than neg;
    * exact ties keep the incumbent, so the base wins unless a candidate strictly
      beats it.
    """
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
    best_tau, best_sep = base, sep0
    for tau in candidates:
        if tau == base:
            continue
        p, n = mean(pos, tau), mean(neg, tau)
        sep = p - n
        if tau < base:
            if sep < sep0 + 1e-12 or sep < TAU_MIN_SEP:
                continue
            if p < max(neg0 + TAU_CHANCE_MARGIN, TAU_POS_KEEP * pos0):
                continue
        else:
            if base < 1.0:
                continue
            if n > TAU_IMPOSTOR_CEILING:
                continue
            if sep < sep0 + max(TAU_WIDEN_MIN_GAIN, 0.10 * sep0):
                continue
        if sep > best_sep + 1e-12:
            best_tau, best_sep = tau, sep
    accepted = best_tau != base
    p_best, n_best = mean(pos, best_tau), mean(neg, best_tau)
    return {"tau": float(best_tau), "accepted": accepted,
            "separation_base": float(sep0), "separation_selected": float(best_sep),
            "positive_mean": float(p_best), "impostor_mean": float(n_best),
            "reason": "strict_separation_gain" if accepted else "no_strict_gain"}


def _ucb_below_chance(pos_count: int, neg_count: int, n_pos: int, n_neg: int,
                      z: Optional[float] = None) -> bool:
    """RULE K2-LCB mirror: Wilson-UPPER(p_pos) - Wilson-LOWER(p_neg) < 0.

    [M66 audit fix 2] The negative gate of the weight test: with enough support on
    both sides, the feature occurs significantly MORE among impostors than among
    truth -- the only situation in which a learned weight may drop below 1.0.
    """
    from memory.distributions import _wilson_bound, _LCB_Z
    if z is None:
        z = _LCB_Z
    up = _wilson_bound(pos_count / float(max(1, n_pos)), max(1, n_pos), z, upper=True)
    ln = _wilson_bound(neg_count / float(max(1, n_neg)), max(1, n_neg), z, upper=False)
    return (up - ln) < 0.0


def estimate_weight(pos_count: int, neg_count: int, n_pos: int, n_neg: int,
                    *, w_floor: float = W_FLOOR, w_max: float = W_MAX) -> dict[str, Any]:
    """Jeffreys LLR with a THREE-way Wilson gate: positive -> exp(LLR), significantly
    impostor-skewed -> exp(LLR) below 1.0 (floored), otherwise NEUTRAL 1.0.

    [M66 audit fix 2] The old two-way rule clamped every non-significant key to the
    floor.  That collapsed two very different populations into 0.05: (a) ubiquitous
    broad classes whose truth and impostor rates are BOTH ~1.0 (e.g. a single-class
    channel) -- non-discriminative, hence neutral; (b) sparse keys whose counts are
    too small to say anything -- absence of evidence, also neutral.  A floor now
    requires evidence of harm: Wilson-UPPER(p_pos) < Wilson-LOWER(p_neg) with the
    support that implies.  Only genuinely impostor-skewed learned entries sit below
    1.0, so `edge_weight`'s geometric mean can no longer be dragged to ~0.06 by
    neutral or unseen motif factors.
    """
    from memory.distributions import _llr_from_counts, _lcb_beats_chance
    vals = (int(pos_count), int(neg_count), int(n_pos), int(n_neg))
    if any(x < 0 for x in vals) or vals[0] > vals[2] or vals[1] > vals[3]:
        raise ValueError("invalid positive/negative feature counts")
    lo, hi = float(w_floor), float(w_max)
    if not (0 < lo <= hi and math.isfinite(hi)):
        raise ValueError("invalid weight clamps")
    llr = float(_llr_from_counts(*vals))
    beats = bool(_lcb_beats_chance(*vals))
    harms = bool(_ucb_below_chance(*vals))
    if beats:
        # Monotone, bounded transform: neutral LLR maps to 1; evidence is capped by w_max.
        raw = math.exp(max(-20.0, min(math.log(hi), llr)))
        weight, regime = min(hi, max(lo, raw)), "positive"
    elif harms:
        #: significantly impostor-skewed: exp(LLR) < 1, clamped to the floor
        raw = math.exp(max(-20.0, llr))
        weight, regime = min(hi, max(lo, raw)), "negative"
    else:
        weight, regime = 1.0, "neutral"
    return {"weight": float(weight), "llr": llr, "wilson_lcb_beats_chance": beats,
            "wilson_ucb_below_chance": harms, "regime": regime,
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
        #: [M66 / A9 + D9] THE DEV IMPOSTOR OVERLAP MUST BE DECLARED.  16 FIT32 objects
        #: appear as shortlist impostors in the DEV plan; a profile fit on them is
        #: transductive for those DEV pairs unless evaluation runs Leave-One-Out.  The
        #: fit tool must record the overlap and declare LOO; a manifest that omits the
        #: overlap key, lists an id outside fit_ids, or claims a non-empty overlap
        #: without LOO is refused here (the plan's own audit list, kept in sync by
        #: `DEV_IMPOSTOR_OVERLAP` below).
        if "dev_impostor_overlap" not in manifest:
            raise ValueError("fit manifest must declare dev_impostor_overlap "
                             "(may be an empty list)")
        overlap = set(manifest.get("dev_impostor_overlap") or ())
        if overlap - fit_ids:
            raise ValueError("dev_impostor_overlap ids outside the fit32 pool")
        if overlap and manifest.get("loo") is not True:
            raise ValueError("non-empty dev_impostor_overlap requires loo: true")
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
        """COMMUTATIVE pair tolerance: the stricter of the two learned pattern taus.

        [M66 / A4] ``tau_for_pair(a, b) == tau_for_pair(b, a)`` always: when both
        endpoints carry a learned pattern entry the STRICTER (smaller) tau wins, when
        only one does that entry applies, and with neither the broad class entry is the
        fallback (symmetric because `_node_grid` only reads same-class cells).  Under
        `align_channel_symmetric` (``max(fwd, rev)``) an order-dependent lookup let the
        looser direction win and defeated a learned strict tolerance.
        """
        patterns = self.data.get("similarity", {}).get("patterns", {}).get(channel, {})
        found = []
        for key in (pattern_a, pattern_b):
            if key in patterns:
                entry = patterns[key]
                found.append(float(entry.get("tau", default) if isinstance(entry, Mapping)
                                   else entry))
        if found:
            return min(found)
        return self.tau(channel, broad_key, default=default)

    def has_weight(self, family: str, channel: str, key: str) -> bool:
        return key in self.data.get("weights", {}).get(family, {}).get(channel, {})

    def missing_weight_default(self, family: str, channel: str) -> float:
        """Neutral 1.0 for a key the profile NEVER saw, per (family, channel).

        [M66 audit fix 2 -- supersedes the B4 floor default] An unseen key is a key
        the fixture never measured: absence of evidence, not evidence of harm.  The
        old floor default sent every unseen motif through `edge_weight`'s geometric
        mean at 0.05 and dragged almost every edge to ~0.06.  Only LEARNED entries
        with significant impostor skew (see `estimate_weight`) may sit below 1.0.
        """
        return 1.0

    def weight(self, family: str, channel: str, key: str, *, default: float = 1.0) -> float:
        weights = self.data.get("weights", {})
        entry = weights.get(family, {}).get(channel, {}).get(key, default)
        return float(entry.get("weight", default) if isinstance(entry, Mapping) else entry)

    def node_weight(self, channel: str, signature: Any, *, broad_key: str = "",
                    default: Optional[float] = None) -> float:
        dflt = (self.missing_weight_default("w_node", channel)
                if default is None else float(default))
        if signature is not None:
            pkey = pattern_key(signature)
            if self.has_weight("w_node", channel, pkey):
                return self.weight("w_node", channel, pkey, default=dflt)
        klass = str(getattr(signature, "class_", "") or broad_key)
        return self.weight("w_node", channel, klass, default=dflt)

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
        #: [M66 / A7] DEDUP (family, key): when the edge params carry no class of their
        #: own, `rel == et` and the SAME w_edge entry used to be appended twice into the
        #: geometric mean -- silently squaring one learned weight against the others.
        seen = set()
        families_seen = set()
        for family, key in candidates:
            if not key:
                continue
            families_seen.add(family)
            if (family, key) in seen:
                continue
            seen.add((family, key))
            if self.has_weight(family, channel, key):
                vals.append(self.weight(family, channel, key))
        if not vals:
            #: [M66 audit fix 2] an edge whose whole key set is unseen is NEUTRAL (1.0)
            #: -- the old B4 floor default here was what dragged the geometric mean
            #: down on unseen motifs.
            return min(self.missing_weight_default(f, channel)
                       for f in families_seen) if families_seen else 1.0
        # Geometric composition prevents multiplying several bounded factors into an
        # unbounded objective scale; alignment's weighted relation average stays in [0,1].
        return float(math.exp(math.fsum(math.log(max(W_FLOOR, x)) for x in vals) / len(vals)))


#: [M66 profile-cache fix] a MULTI-ENTRY LRU: `route_profile` alternates the full
#: profile and 16 strict-LOO profiles row by row, and the old `.clear()`-on-miss
#: re-parsed a ~15 MB JSON on EVERY switch (per-worker RAM churn and the slow
#: full<->LOO ping-pong).  The harness can only ever hold full + 16 LOO = 17 paths,
#: so a 32-entry LRU keeps them all resident; the (path, mtime) stamp still
#: invalidates a re-learned file.
from collections import OrderedDict as _OrderedDict
_PROFILE_CACHE: "OrderedDict[tuple[str, int], FeatureEvidenceProfile]" = _OrderedDict()
_PROFILE_CACHE_MAX = 32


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
    if cached is not None:
        _PROFILE_CACHE.move_to_end(stamp)
        return cached
    cached = FeatureEvidenceProfile.load(p)
    _PROFILE_CACHE[stamp] = cached
    while len(_PROFILE_CACHE) > _PROFILE_CACHE_MAX:
        _PROFILE_CACHE.popitem(last=False)
    return cached


class FeatureWeightScorer:
    """Thin hot-path facade; deviance, tolerance, and learned weight remain independently read.

    [M66 / A1] ``distance`` is the SCORING-SCALE deviance (:func:`cell_deviance`), the
    exact quantity `_node_grid` derives from a base cell and `select_tau` is fitted on
    -- not an unrelated raw Euclidean distance.  :meth:`score_from_cell` converts a
    similarity cell with the same function the grid uses, so the units can never drift
    apart between fit time and score time.
    """
    def __init__(self, profile: FeatureEvidenceProfile):
        self.profile = profile

    def score(self, channel: str, key: str, deviance: float, *, family: str = "w_node") -> dict:
        tau = self.profile.tau(channel, key)
        weight = self.profile.weight(family, channel, key, default=1.0)
        return {"deviance": float(deviance), "tau": tau,
                "similarity": similarity(deviance, tau), "weight": weight,
                "weighted_similarity": similarity(deviance, tau) * weight}

    def score_from_cell(self, channel: str, key: str, cell: float,
                        *, family: str = "w_node") -> dict:
        """Score a raw similarity CELL through the grid's own deviance conversion."""
        return self.score(channel, key, cell_deviance(cell), family=family)
