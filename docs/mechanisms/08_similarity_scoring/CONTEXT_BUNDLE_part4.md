### `matching/m70/query_weighting.py:1-707`

```python
"""Ranking only, after independent calibrated channel LLRs are available."""
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
import numpy as np

try:
    from matching.m70.contracts import CHANNELS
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
    from matching.m70 import contracts as CT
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
        from matching.m70 import contracts as CT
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

### `matching/m70/recognition.py:1-83`

```python
"""Public single-view path into the graded structural matcher."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from matching.m70 import contracts as CT
from matching.m70 import frontend
from matching.m70.continuity import build_channel_geometries
from matching.m70.contracts import COLOUR_CONSTANCY_MODES, ChannelGeometry, PlaceMap
from matching.m70.correspondence import match_pair
from matching.m70.placemap import build_place_map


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

### `matching/m70/retrieval.py:1-465`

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

### `matching/m70/salience.py:1-293`

```python
"""Spatial scheduling only. Accepts duck-typed PlaceMap and dorsal.Scene."""
from dataclasses import dataclass, replace
from math import hypot, isfinite
from types import MappingProxyType
from typing import Mapping
import numpy as np


def _layer(values, shape):
    a = np.array(values, float, copy=True)
    if a.shape != shape or not np.all((a >= 0) & (a <= 1)):
        raise ValueError('expected H x W values in [0,1]')
    a.flags.writeable = False
    return a


@dataclass(frozen=True)
class SoftSalienceMap:
    height: int
    width: int
    values: np.ndarray
    cue_layers: Mapping
    version: int = 1

    def __post_init__(self):
        shape = self.height, self.width
        if min(shape) < 1:
            raise ValueError('empty frame')
        object.__setattr__(self, 'values', _layer(self.values, shape))
        cues = {k: _layer(v, shape) for k, v in self.cue_layers.items()}
        object.__setattr__(self, 'cue_layers', MappingProxyType(cues))


def _blur(a, r):
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        s = np.pad(a, pad, mode='edge').cumsum(axis)
        pad[axis] = (1, 0)
        s = np.moveaxis(np.pad(s, pad), axis, 0)
        k = 2*r + 1
        a = np.moveaxis((s[k:] - s[:-k])/k, 0, axis)
    return a


def build_salience_map(image=None, *, cue_layers=None):
    """RGB or gray in [0,1] or [0,255]; alternatively normalized cues."""
    if (image is None) == (cue_layers is None):
        raise ValueError('provide either an image or contrast and contour maps')
    if image is not None:
        raw = np.asarray(image)
        if not np.issubdtype(raw.dtype, np.number):
            raise ValueError('invalid image')
        a = raw.astype(float)
        if not np.all((a >= 0) & (a <= 255)) or not a.size:
            raise ValueError('invalid image')
        # Integer images are always 0..255, even when max == 1 (dark uint8).
        if np.issubdtype(raw.dtype, np.integer) or a.max() > 1:
            a = a/255
        rgb = a.ndim == 3 and a.shape[-1] == 3
        if rgb:
            lin = np.where(a <= .04045, a/12.92, ((a+.055)/1.055)**2.4)
            lum = lin @ [.2126, .7152, .0722]
            rg = lin[..., 0] - lin[..., 1]
            by = .5*(lin[..., 0] + lin[..., 1]) - lin[..., 2]
        elif a.ndim == 2:
            lum = a
        else:
            raise ValueError('expected gray or RGB')
        a = lum
        r = max(2, min(a.shape)//32)
        contrast = np.abs(a - _blur(a, 2*r))
        # Local edge density, biased toward the more conspicuous side.
        edge = np.hypot(np.diff(a, axis=0, prepend=a[:1]),
                        np.diff(a, axis=1, prepend=a[:, :1]))
        extra_cues = {}
        if rgb:
            rg_c = np.abs(rg - _blur(rg, 2*r))
            by_c = np.abs(by - _blur(by, 2*r))
            opp = np.hypot(rg_c, by_c)
            contrast = .5*contrast + .75*opp
            edge_opp = np.hypot(
                np.hypot(np.diff(rg, axis=0, prepend=rg[:1]),
                         np.diff(rg, axis=1, prepend=rg[:, :1])),
                np.hypot(np.diff(by, axis=0, prepend=by[:1]),
                         np.diff(by, axis=1, prepend=by[:, :1])))
            edge = np.hypot(edge, .75*edge_opp)
            extra_cues = dict(red_green=rg_c, blue_yellow=by_c)
        contour = _blur(edge, r) * (.5 + contrast)
        def unit(v):
            return np.clip(v/max(float(v.max()), .05), 0, 1)
        cue_layers = dict(contrast=unit(contrast), contour=unit(contour))
        for key, value in extra_cues.items():
            cue_layers[key] = unit(value)
    c, e = (np.asarray(cue_layers[k], float) for k in ('contrast', 'contour'))
    if c.ndim != 2 or c.shape != e.shape:
        raise ValueError('mismatched cues')
    return SoftSalienceMap(*c.shape, .4*c + .6*e, cue_layers)


@dataclass(frozen=True)
class AttentionCircle:
    circle_id: int
    center: tuple
    radius: float
    extent: float
    score: float
    cues: Mapping
    region: tuple
    fallback: bool


def _groups(mask):
    # Eight-connected support seeds; no image data are cropped.
    h, w = mask.shape
    flat = np.asarray(mask, bool).ravel().copy()
    for start in np.flatnonzero(flat):
        if not flat[start]:
            continue
        flat[start] = False
        stack = [int(start)]
        group = []
        while stack:
            k = stack.pop()
            group.append(k)
            y, x = divmod(k, w)
            for v in range(max(0, y-1), min(h, y+2)):
                base = v*w
                for u in range(max(0, x-1), min(w, x+2)):
                    idx = base + u
                    if flat[idx]:
                        flat[idx] = False
                        stack.append(idx)
        g = np.asarray(group, int)
        yield np.stack((g // w, g % w))


def propose_circles(smap, *, ior=None, max_circles=3, radius_scale=1.3,
                    min_sep_frac=.6, threshold=.2, min_area=5,
                    max_radius_frac=.5):
    """Extent is diameter. Radius is the weighted 95th-percentile support
    radius (matching ``circle_geometry``) times ``radius_scale``, with the
    final radius capped at ``max_radius_frac`` of ``hypot(H, W) / 2`` so one
    merged clutter blob cannot suppress others.

    Components smaller than ``min_area`` pixels are ignored (isolated speckle
    rejection; pass 0 to disable).  Optional ``ior`` reorders proposals by
    scoring on the damped map, while threshold/support stay on the undamped
    map so inhibited candidates are not erased.
    """
    if not (isinstance(max_circles, int) and 2 <= max_circles <= 5 and
            isfinite(radius_scale) and radius_scale > 0 and
            0 <= min_sep_frac <= 1 and 0 <= threshold <= 1 and
            isinstance(min_area, int) and min_area >= 0 and
            isfinite(max_radius_frac) and max_radius_frac > 0):
        raise ValueError('invalid circle settings')
    a = smap.values
    score_values = ior.apply(smap).values if ior is not None else a
    cap = max_radius_frac * hypot(smap.height, smap.width) / 2
    proposals = []
    for y, x in _groups((a >= threshold) & (a > 0)):
        if x.size < min_area:
            continue
        w = a[y, x]
        cx, cy = (float(np.average(t, weights=w)) for t in (x, y))
        d = np.hypot(x - cx, y - cy)
        order = d.argsort(kind='stable')
        sums = np.cumsum(w[order])
        idx = min(int(np.searchsorted(sums, .95*sums[-1])), len(order)-1)
        r = float(d[order[idx]])
        radius = min(radius_scale * r, float(cap))
        cues = {k: float(np.average(v[y, x], weights=w)) for k, v in smap.cue_layers.items()}
        cues['estimated_object_radius'] = r
        sw = score_values[y, x]
        score = float(.6*sw.max() + .4*np.average(sw, weights=w))
        proposals.append((-score, cy, cx, radius, cues))
    out = []
    for neg, y, x, r, cues in sorted(proposals, key=lambda t: t[:4]):
        if any(hypot(x-p.center[0], y-p.center[1]) < min_sep_frac*(r+p.radius)
               for p in out):
            continue
        out.append(AttentionCircle(len(out), (x, y), r, 2*r, -neg, cues, (x, y, 2*r), False))
        if len(out) == max_circles:
            break
    if not out:
        center = ((smap.width-1)/2, (smap.height-1)/2)
        d = hypot(smap.width, smap.height)
        out.append(AttentionCircle(0, center, d/2, d, float(a.max()), {}, (*center, d), True))
    return tuple(out)


@dataclass(frozen=True)
class IORState:
    """Explicit immutable cooldown. state = state.damp(smap, circle)."""
    factors: object = None

    def __post_init__(self):
        if self.factors is not None:
            a = np.asarray(self.factors)
            if a.ndim != 2 or np.any(a <= 0):
                raise ValueError('invalid cooldown')
            object.__setattr__(self, 'factors', _layer(a, a.shape))

    def _map(self, smap):
        if self.factors is None:
            return np.ones_like(smap.values)
        if self.factors.shape != smap.values.shape:
            raise ValueError('frame shape changed')
        return self.factors

    def damp(self, smap, circle, factor=.25):
        if not 0 < factor <= 1:
            raise ValueError('invalid inhibition')
        y, x = np.ogrid[:smap.height, :smap.width]
        cx, cy = circle.center
        mask = (x-cx)**2 + (y-cy)**2 <= circle.radius**2
        return IORState(np.maximum(np.finfo(float).tiny, self._map(smap)*np.where(mask, factor, 1.)))

    def recover(self, rate=.2):
        if not 0 < rate <= 1:
            raise ValueError('invalid recovery')
        return self if self.factors is None else IORState(self.factors + rate*(1-self.factors))

    def apply(self, smap):
        return replace(smap, values=smap.values*self._map(smap))


@dataclass(frozen=True)
class CircleGeometry:
    centroid: object
    extent: object
    support_radius: object
    member_place_ids: tuple
    observable: bool
    reason: str


def circle_geometry(pm, circle, smap=None):
    """Gaussian spatial taper, RMS support, weighted 95th-percentile diameter."""
    rows = []
    for p in pm.places:
        x, y = p.anchor
        d = hypot(x-circle.center[0], y-circle.center[1])
        if d > circle.radius:
            continue
        w = np.exp(-2*(d/circle.radius)**2)
        if smap is not None and not circle.fallback:
            i, j = round(y), round(x)
            if not (0 <= i < smap.height and 0 <= j < smap.width):
                continue
            w *= smap.values[i, j]
        if w > 0:
            rows.append((p.place_id, (x, y), w))
    if not rows:
        return CircleGeometry(None, None, None, (), False, 'no_support')
    ids, points, w = zip(*rows)
    center = np.average(points, axis=0, weights=w)
    d = np.linalg.norm(points-center, axis=1)
    order = d.argsort(kind='stable')
    sums = np.cumsum(np.asarray(w)[order])
    radius = d[order[np.searchsorted(sums, .95*sums[-1])]]
    if radius <= 0:
        return CircleGeometry(tuple(center), None, None, ids, False, 'degenerate_support')
    return CircleGeometry(tuple(center), float(2*radius), float(np.sqrt(np.average(d*d, weights=w))),
                          ids, True, 'ok')


def should_stop_early(verified_score, margin, *, pass_threshold, min_margin):
    return (all(v is not None and isfinite(v) for v in
                (verified_score, margin, pass_threshold, min_margin)) and
            verified_score >= pass_threshold and margin >= min_margin and margin > 0)


@dataclass(frozen=True)
class CommonFateSocket:
    place_ids: tuple
    flow_observable: bool
    coherence_by_id: Mapping
    hinge_place_ids: tuple
    reason: str

    @classmethod
    def from_scene(cls, scene=None):
        if scene is None:
            return cls((), False, MappingProxyType({}), (), 'static_no_motion')
        flows = scene.field.samples
        valid = {f.place_id: f.coherence for f in flows if f.state == 'measured'
                 and f.confidence > 0 and isfinite(f.coherence)}
        # Opposition endpoints are hinge candidates, not inferred joints.
        hinges = {i for e in scene.geometry.edges if e.kind == 'motion_opposition'
                  and e.a in valid and e.b in valid for i in (e.a, e.b)}
        return cls(tuple(f.place_id for f in flows), bool(valid), MappingProxyType(valid),
                   tuple(sorted(hinges)), 'ok' if valid else 'unobservable_flow')

```

### `matching/m70/variable_similarity.py:1-855`

```python
"""[M70 v2 / Requirements 5 & 6] Per-feature variable similarity.

Replaces the single fixed READOUT_SCALES / READOUT_TEMPERATURE pair and the
four crude raw-mean channel weights with a transparent, bounded, pure-NumPy
model:

* per-readout-dimension WEIGHT (non-negative, bounded) and TOLERANCE
  (positive, bounded) for all four channels (BOUNDARY 58, COLOUR 61,
  SURFACE 33, STRUCTURE 29; 181 total) and for the edge-geometry terms
  (``bearing``, ``distance_ratio``, ``co_present_frac``, ``extra``);
* regularized, dispersion-aware fitting (smoothed Cohen's d, shrunk toward
  uniform when support is low) -- fit ONLY on fit32 labelled pairs, with an
  object-level LOO-21 helper;
* zero-signal neutrality: too few objects, no same pairs, or no cross pairs
  returns the exact UNIFORM model;
* an explicit opt-in GLOBAL-STRUCTURE MODULATION whose scale is strictly
  bounded to ``[min_scale, max_scale]`` (default mode ``fixed`` leaves
  similarities untouched);
* reliability-aware, outlier-resistant channel fusion derived from fit32
  calibration statistics (never a hardcoded channel exemption).

This module is pure math + data: no images, no ETH-80 reads, no learning of
edge-kind classifiers, no per-view centering.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import CHANNELS
from matching.m70 import contracts as CT
from matching.m70.contracts import READOUT_DIMS, READOUT_TEMPERATURE

#: [Build F2] Fitted vsim profiles are versioned: a profile fitted on v1
#: dims must never silently read across versions.
#: [Build J / L1] validation is descriptor-version-aware: dims must match
#: the model's declared version EXACTLY (v1 58/60/33/29; the v2
#: descriptor is deleted); a bad length raises ValueError.
def _check_dims(channel: str, length: int, version: str) -> None:
    dims = CT.readout_dims_for(version)          # raises on unknown version
    if length == dims[channel]:
        return
    #: [1B.1] a feature-sliced vector (contracts.feature_dims) is
    #: also a valid input: metadata dims are excluded before the
    #: distance, never leaked into it.
    if version == "v1" and length == len(CT.feature_dims(channel)):
        return
    #: [1B.3] the cross-version ("v2") branch is deleted: only v1
    #: exists, and CT.readout_dims_for("v2") itself raises -- the old
    #: friendly message could never fire.  One mismatch error now.
    raise ValueError(
        "vsim %s length mismatch: got %d, expected %s (full) or %d "
        "(feature-sliced)" % (channel, length, dims[channel],
                              len(CT.feature_dims(channel))))


def _check_v1_dims(channel: str, length: int) -> None:
    _check_dims(channel, length, "v1")

__all__ = [
    "EDGE_TERMS", "FEATURE_LAYOUT", "VariableSimilarity", "default_params",
    "fit_variable_similarity", "fit_loo_variable_similarity",
    "channel_similarity", "similarity_from_mse", "edge_similarity",
    "modulation_scale",
    "modulate_similarity", "reliability_from_auc", "robust_fuse_channels",
    "fit_edge_kind_parameters", "fit_m70_similarity", "active_params",
    "EDGE_KINDS", "VSIM_MODES", "ACTIVE_VSIM_MODE", "VALID",
]

#: Edge-geometry terms with learned weight + tolerance.
EDGE_TERMS: Tuple[str, ...] = ("bearing", "distance_ratio", "co_present_frac",
                               "extra")
#: Canonical typed edge kinds from all four channel graphs.  A fitted model
#: may carry per-kind weights/tolerances; unknown kinds remain neutral 1.0.
EDGE_KINDS: Tuple[str, ...] = (
    "contour_collinear", "contour_cocircular", "parallel_edge",
    "corner_turn", "junction_link", "termination", "amodal_link",
    "border_ownership", "surface_fold", "adjacency", "containment",
    "part_offset", "bilateral_symmetry", "colour_smooth",
    "texture_consistent", "radial_layout",
)
#: Flat feature layout: stable names per dimension across all channels.
FEATURE_LAYOUT: Tuple[str, ...] = tuple(
    "%s:%d" % (ch, k) for ch in CHANNELS for k in range(READOUT_DIMS[ch])
)


def feature_layout_for(version: str = "v1") -> Tuple[str, ...]:
    """Flat per-dimension layout for one descriptor version [Build J/L1]."""
    dims = CT.readout_dims_for(version)
    return tuple("%s:%d" % (ch, k) for ch in CHANNELS
                 for k in range(dims[ch]))

#: Selectable similarity modes.  ``fixed`` is the shipped uniform/default
#: model; ``learned_static`` uses fitted weights/tolerances; ``structure_modulated``
#: multiplies by a bounded global-structure confidence scale.
VSIM_MODES: Tuple[str, ...] = ("fixed", "learned_static", "structure_modulated")
#: Active M70 path when a fitted profile is supplied: tolerance modulation
#: uses the independent geometry-only structural confidence.
ACTIVE_VSIM_MODE = "structure_modulated"
#: Support pseudo-count for smooth shrinkage of modulation toward scale 1.0.
MOD_SUPPORT_K: float = 8.0

#: Bounds that keep every learned quantity finite and interpretable.
WEIGHT_MIN = 0.0
WEIGHT_MAX = 4.0
TOL_MIN = 0.25
TOL_MAX = 4.0
CHANNEL_WEIGHT_MIN = 0.0
CHANNEL_WEIGHT_MAX = 4.0
#: Additive pseudo-count shrinkage of Cohen's d toward 0 (uniform prior).
SHRINK: float = 8.0
MIN_SUPPORT: int = 8
#: Bounded global-structure modulation window.
MOD_MIN_SCALE = 0.75
MOD_MAX_SCALE = 1.25


@dataclass(frozen=True)
class VariableSimilarity:
    """Bounded per-feature weights/tolerances + fusion + modulation knobs."""
    weights: Dict[str, Tuple[float, ...]]
    tolerances: Dict[str, Tuple[float, ...]]
    edge_weights: Tuple[float, ...]
    edge_tolerances: Tuple[float, ...]
    channel_weights: Dict[str, float]
    mode: str = "fixed"
    structure_gain: float = 0.0
    min_scale: float = MOD_MIN_SCALE
    max_scale: float = MOD_MAX_SCALE
    edge_kind_weights: Dict[str, float] = field(default_factory=dict)
    edge_kind_tolerances: Dict[str, float] = field(default_factory=dict)
    modulation_support_k: float = MOD_SUPPORT_K
    #: [Build J / L1] descriptor version this profile was fitted for.
    #: Default "v1" keeps every pre-J profile bit-identical.
    descriptor_version: str = "v1"

    def __post_init__(self) -> None:
        if self.mode not in VSIM_MODES:
            raise ValueError("vsim mode %r not in %r" % (self.mode, VSIM_MODES))
        object.__setattr__(self, "descriptor_version",
                           str(self.descriptor_version))
        CT.readout_dims_for(self.descriptor_version)   # fail loud if unknown
        for ch in CHANNELS:
            w = tuple(float(x) for x in self.weights[ch])
            t = tuple(float(x) for x in self.tolerances[ch])
            _check_dims(ch, len(w), self.descriptor_version)
            _check_dims(ch, len(t), self.descriptor_version)
            if any((not math.isfinite(x)) or x < WEIGHT_MIN or x > WEIGHT_MAX
                   for x in w) or any(
                       (not math.isfinite(x)) or x < TOL_MIN or x > TOL_MAX
                       for x in t):
                raise ValueError("vsim %s weights/tolerances out of bounds" % ch)
            object.__setattr__(self, "weights",
                               {**self.weights, ch: w})
            object.__setattr__(self, "tolerances",
                               {**self.tolerances, ch: t})
        ew = tuple(float(x) for x in self.edge_weights)
        et = tuple(float(x) for x in self.edge_tolerances)
        if len(ew) != len(EDGE_TERMS) or len(et) != len(EDGE_TERMS):
            raise ValueError("vsim edge vectors need %d terms"
                             % len(EDGE_TERMS))
        if any((not math.isfinite(x)) or x < WEIGHT_MIN or x > WEIGHT_MAX
               for x in ew) or any(
                   (not math.isfinite(x)) or x < TOL_MIN or x > TOL_MAX
                   for x in et):
            raise ValueError("vsim edge weights/tolerances out of bounds")
        object.__setattr__(self, "edge_weights", ew)
        object.__setattr__(self, "edge_tolerances", et)
        for ch in CHANNELS:
            v = float(self.channel_weights.get(ch, 1.0))
            if not math.isfinite(v) or not (
                    CHANNEL_WEIGHT_MIN <= v <= CHANNEL_WEIGHT_MAX):
                raise ValueError("vsim channel weight %s out of bounds" % ch)
        if not (0.0 < self.min_scale <= 1.0 <= self.max_scale):
            raise ValueError("vsim modulation bounds must bracket 1.0")
        ew_k = {str(k): float(v) for k, v in self.edge_kind_weights.items()}
        et_k = {str(k): float(v) for k, v in self.edge_kind_tolerances.items()}
        for name, table, lo, hi in (
                ("edge kind weight", ew_k, WEIGHT_MIN, WEIGHT_MAX),
                ("edge kind tolerance", et_k, TOL_MIN, TOL_MAX)):
            for k, v in table.items():
                if not k or (not math.isfinite(v)) or v < lo or v > hi:
                    raise ValueError("vsim %s %s out of bounds" % (name, k))
        if not math.isfinite(float(self.modulation_support_k)) or self.modulation_support_k < 0.0:
            raise ValueError("vsim modulation_support_k must be finite >= 0")
        object.__setattr__(self, "edge_kind_weights", ew_k)
        object.__setattr__(self, "edge_kind_tolerances", et_k)
        object.__setattr__(self, "modulation_support_k", float(self.modulation_support_k))

    def as_dict(self) -> Dict[str, object]:
        return {
            "mode": self.mode,
            "weights": {ch: list(self.weights[ch]) for ch in CHANNELS},
            "tolerances": {ch: list(self.tolerances[ch]) for ch in CHANNELS},
            "edge_weights": list(self.edge_weights),
            "edge_tolerances": list(self.edge_tolerances),
            "channel_weights": {ch: float(self.channel_weights[ch])
                                for ch in CHANNELS},
            "structure_gain": float(self.structure_gain),
            "min_scale": float(self.min_scale),
            "max_scale": float(self.max_scale),
            "edge_kind_weights": {str(k): float(v)
                                  for k, v in self.edge_kind_weights.items()},
            "edge_kind_tolerances": {str(k): float(v)
                                     for k, v in self.edge_kind_tolerances.items()},
            "modulation_support_k": float(self.modulation_support_k),
            "descriptor_version": str(self.descriptor_version),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> "VariableSimilarity":
        return cls(
            weights={ch: tuple(float(x) for x in d["weights"][ch])
                     for ch in CHANNELS},           # type: ignore[index]
            tolerances={ch: tuple(float(x) for x in d["tolerances"][ch])
                        for ch in CHANNELS},        # type: ignore[index]
            edge_weights=tuple(float(x) for x in d["edge_weights"]),  # type: ignore[arg-type]
            edge_tolerances=tuple(float(x) for x in d["edge_tolerances"]),  # type: ignore[arg-type]
            channel_weights={ch: float(d["channel_weights"][ch])  # type: ignore[index]
                             for ch in CHANNELS},
            mode=str(d.get("mode", "fixed")),
            structure_gain=float(d.get("structure_gain", 0.0)),
            min_scale=float(d.get("min_scale", MOD_MIN_SCALE)),
            max_scale=float(d.get("max_scale", MOD_MAX_SCALE)),
            edge_kind_weights={str(k): float(v)
                               for k, v in dict(d.get("edge_kind_weights", {})).items()},
            edge_kind_tolerances={str(k): float(v)
                                  for k, v in dict(d.get("edge_kind_tolerances", {})).items()},
            modulation_support_k=float(d.get("modulation_support_k", MOD_SUPPORT_K)),
            descriptor_version=str(d.get("descriptor_version", "v1")),
        )


def default_params(descriptor_version: str = "v1") -> VariableSimilarity:
    """The uniform, neutral baseline (every weight 1, tolerance 1).

    [Build J / L1] version-parameterised (v1 dims since [Part 3];
    the v2 dims died with the v2 descriptor)."""
    dims = CT.readout_dims_for(descriptor_version)
    return VariableSimilarity(
        weights={ch: (1.0,) * dims[ch] for ch in CHANNELS},
        tolerances={ch: (1.0,) * dims[ch] for ch in CHANNELS},
        edge_weights=(1.0,) * len(EDGE_TERMS),
        edge_tolerances=(1.0,) * len(EDGE_TERMS),
        channel_weights={ch: 1.0 for ch in CHANNELS},
        descriptor_version=str(descriptor_version),
    )


def validity_mask(*, same: int, cross: int, n_objects: int,
                  min_support: int = MIN_SUPPORT) -> bool:
    """Zero-signal contract: both classes present + enough distinct objects."""
    return same > 0 and cross > 0 and n_objects >= int(min_support)


def _fit_block(x: np.ndarray, labels: np.ndarray, shrink: float,
               *, higher_is_more_similar: bool = True,
               ) -> Tuple[np.ndarray, np.ndarray]:
    """Smoothed Cohen's d per column -> bounded weights & tolerances.

    SIGN CONTRACT (asserted): the default input must be HIGHER-IS-MORE-
    SIMILAR (readout values / similarity scores).  A distance matrix such as
    ``feature_mse`` (LOWER same-pair value is more similar) MUST be passed
    with ``higher_is_more_similar=False``; otherwise informative distance
    columns would get low weights (silently inverted).  This is enforced
    explicitly, never guessed from values.

    d_j = (mean_same - mean_cross) / (pooled_std + eps), then shrunk by
    n_total / (n_total + shrink) so low-support columns stay near uniform.
    Weight = clip(1 + d_shrunk, WEIGHT_MIN, WEIGHT_MAX) (zero when a feature
    separates the WRONG way); tolerance = clip(1 / (1 + max(d,0)), TOL_MIN,
    TOL_MAX): more discriminative features become less tolerant, never sharp
    beyond TOL_MIN.  Weights are normalised to mean 1 (uniform when all 0).
    """
    if not isinstance(higher_is_more_similar, bool):
        raise TypeError("higher_is_more_similar must be an explicit bool")
    s = x[labels]
    c = x[~labels]
    ms = s.mean(axis=0)
    mc = c.mean(axis=0)
    vs = s.var(axis=0)
    vc = c.var(axis=0)
    pooled = np.sqrt(0.5 * (vs + vc)) + 1e-6
    #: same pairs must score HIGHER on a similarity feature; for a distance
    #: matrix the sign is reversed explicitly by the caller.
    d = ((ms - mc) if higher_is_more_similar else (mc - ms)) / pooled
    n_tot = float(len(labels))
    d_shrunk = d * (n_tot / (n_tot + float(shrink)))
    w = np.clip(1.0 + d_shrunk, WEIGHT_MIN, WEIGHT_MAX)
    tot = float(w.sum())
    if tot <= 1e-12:
        w = np.ones_like(w)
    else:
        #: [v2 fix] renormalize AFTER clipping, then rescale downward if the
        #: normalized vector exceeds WEIGHT_MAX -- relative weights survive
        #: and every entry stays inside [WEIGHT_MIN, WEIGHT_MAX].
        w = w * (w.size / tot)
        hi = float(w.max())
        if hi > WEIGHT_MAX:
            w = w * (WEIGHT_MAX / hi)
        w = np.clip(w, WEIGHT_MIN, WEIGHT_MAX)
    tol = np.clip(1.0 / (1.0 + np.maximum(d_shrunk, 0.0)),
                  TOL_MIN, TOL_MAX)
    return w, tol


def _infer_version_from_width(width: int,
                              descriptor_version: Optional[str]) -> str:
    """[Build J / L1] resolve the descriptor version for a feature matrix.

    Explicit version wins (and is validated against the width); otherwise
    the width must match exactly one version's total dim (v1: 134,
    v2: 59) -- ambiguous/bad widths raise ValueError, never guessed."""
    totals = {v: sum(CT.readout_dims_for(v).values())
              for v in CT.DESCRIPTOR_VERSIONS}
    if descriptor_version is not None:
        v = str(descriptor_version)
        if v not in totals:
            raise ValueError("unknown descriptor_version %r" % (v,))
        if int(width) != totals[v]:
            raise ValueError(
                "feature_matrix width %d != %s total %d"
                % (int(width), v, totals[v]))
        return v
    hits = [v for v, tot in totals.items() if int(width) == tot]
    if len(hits) != 1:
        raise ValueError(
            "feature_matrix width %d matches no descriptor version %r; "
            "pass descriptor_version explicitly" % (int(width), totals))
    return hits[0]


def fit_variable_similarity(
        feature_matrix: np.ndarray,
        labels: Sequence[bool],
        objects: Sequence[str],
        *,
        shrink: float = SHRINK,
        min_support: int = MIN_SUPPORT,
        mode: str = "learned_static",
        channel_weights: Mapping[str, float] | None = None,
        structure_gain: float = 0.0,
        higher_is_more_similar: bool = True,
        descriptor_version: Optional[str] = None,
) -> VariableSimilarity:
    """Fit bounded per-feature weights/tolerances on labelled pairs.

    ``feature_matrix`` is (n_pairs, len(feature_layout_for(version))) and
    must follow the HIGHER-IS-MORE-SIMILAR sign contract; for a distance
    matrix like ``feature_mse`` pass ``higher_is_more_similar=False``
    explicitly.  Zero-signal / low-support input returns the exact
    default model FOR THAT VERSION.

    [Build J / L1] v1 input (136) fits by width inference or explicit
    ``descriptor_version="v1"`` ([Part 3]: the v2 width-59 path was
    deleted with v2).  The fit uses smoothed Cohen's d shrunk toward
    uniform.
    Callers fitting on FIT must supply same-instance positives and
    same-category-different-object (+ cross-category) negatives.
    """
    X = np.atleast_2d(np.asarray(feature_matrix, dtype=np.float64))
    y = np.asarray(labels, dtype=bool)
    if X.ndim != 2 or X.shape[0] != y.size:
        raise ValueError("feature_matrix shape %r incompatible with %d labels"
                         % (X.shape, y.size))
    version = _infer_version_from_width(int(X.shape[1]), descriptor_version)
    dims = CT.readout_dims_for(version)
    if y.size == 0 or not np.isfinite(X).all():
        return default_params(version)
    n_obj = len(set(objects))
    if not validity_mask(same=int(y.sum()), cross=int((~y).sum()),
                         n_objects=n_obj, min_support=min_support):
        return default_params(version)
    weights: Dict[str, Tuple[float, ...]] = {}
    tol: Dict[str, Tuple[float, ...]] = {}
    off = 0
    for ch in CHANNELS:
        dim = dims[ch]
        w, t = _fit_block(X[:, off:off + dim], y, shrink,
                          higher_is_more_similar=higher_is_more_similar)
        #: [Part 3] the v2 COLOUR [6, 7] metadata zeroing died with
        #: the v2 descriptor (v1 fits all dims; profiles validate the
        #: version fail-closed, so no v2 profile can exist).
        weights[ch] = tuple(float(v) for v in w)
        tol[ch] = tuple(float(v) for v in t)
        off += dim
    if channel_weights is None:
        chw = {ch: 1.0 for ch in CHANNELS}
    else:
        chw = {ch: float(channel_weights.get(ch, 1.0)) for ch in CHANNELS}
    gain = float(np.clip(structure_gain, 0.0, 0.5))
    return VariableSimilarity(
        weights=weights, tolerances=tol,
        edge_weights=(1.0,) * len(EDGE_TERMS),
        edge_tolerances=(1.0,) * len(EDGE_TERMS),
        channel_weights=chw, mode=mode, structure_gain=gain,
        descriptor_version=version)


def fit_edge_parameters(
        edge_matrix: np.ndarray,
        labels: Sequence[bool],
        objects: Sequence[str],
        *,
        shrink: float = SHRINK,
        min_support: int = MIN_SUPPORT,
) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Fit bounded edge-term weights & tolerances from per-pair edge terms.

    ``edge_matrix`` is ``(n_pairs, len(CHANNELS), len(EDGE_TERMS))`` with
    each term a similarity in [0, 1] (a 2-D ``(n_pairs, len(EDGE_TERMS))``
    input is accepted as one pooled channel).  Same rule as the node fitter:
    smoothed Cohen's d shrunk by ``n/(n+shrink)``, bounded weights/tolerances,
    and the EXACT uniform ``(1.0, ...)`` when there are no positives, no
    negatives, or fewer than ``min_support`` distinct objects.

    Missing-edge handling (explicit): a pair-channel row with
    ``co_present_frac == 0`` has no evaluated A-edge (the geometric terms are
    placeholder zeros).  Geometric terms (``bearing``, ``distance_ratio``,
    ``extra``) are therefore fitted ONLY on rows with ``co_present_frac > 0``
    so absent edges never bias them.  ``co_present_frac`` itself is fitted on
    ALL rows because 0 is its real missing-edge value.  A term with no
    usable same/cross observations gets d = 0 (uniform 1.0).
    """
    E = np.asarray(edge_matrix, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    T = len(EDGE_TERMS)
    if E.ndim == 2:
        E = E[:, None, :]
    if E.ndim != 3 or E.shape[2] != T or E.shape[0] != y.size:
        raise ValueError("edge_matrix shape %r incompatible with %d labels "
                         "/ %d edge terms" % (E.shape, y.size, T))
    ones = (1.0,) * T
    if y.size == 0 or not np.isfinite(E).all():
        return ones, ones
    if not validity_mask(same=int(y.sum()), cross=int((~y).sum()),
                         n_objects=len(set(objects)), min_support=min_support):
        return ones, ones
    E = np.clip(E, 0.0, 1.0)
    d = np.zeros(T, dtype=np.float64)
    for t, name in enumerate(EDGE_TERMS):
        vals = E[:, :, t]
        if name == "co_present_frac":
            mask = np.ones_like(vals, dtype=bool)
        else:
            mask = E[:, :, EDGE_TERMS.index("co_present_frac")] > 0.0
        #: need at least one same and one cross observation for this term
        ms_mask = mask & y[:, None]
        mc_mask = mask & (~y)[:, None]
        if not ms_mask.any() or not mc_mask.any():
            d[t] = 0.0
            continue
        s = vals[ms_mask]
        c = vals[mc_mask]
        pooled = math.sqrt(0.5 * (float(s.var()) + float(c.var()))) + 1e-6
        d[t] = (float(s.mean()) - float(c.mean())) / pooled
    n_obs = max(float(E.shape[0] * E.shape[1]), 1.0)
    d_shrunk = d * (n_obs / (n_obs + float(shrink)))
    w = np.clip(1.0 + d_shrunk, WEIGHT_MIN, WEIGHT_MAX)
    tot = float(w.sum())
    if tot <= 1e-12:
        w = np.ones(T, dtype=np.float64)
    else:
        w = w * (T / tot)
        hi = float(w.max())
        if hi > WEIGHT_MAX:
            w = w * (WEIGHT_MAX / hi)
        w = np.clip(w, WEIGHT_MIN, WEIGHT_MAX)
    tol = np.clip(1.0 / (1.0 + np.maximum(d_shrunk, 0.0)),
                  TOL_MIN, TOL_MAX)
    return (tuple(float(v) for v in w),
            tuple(float(v) for v in tol))


def fit_edge_kind_parameters(
        kind_matrix: np.ndarray,
        kinds: Sequence[str],
        labels: Sequence[bool],
        objects: Sequence[str],
        *,
        shrink: float = SHRINK,
        min_support: int = MIN_SUPPORT,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Fit bounded per-edge-kind weight and tolerance from fit-split pairs.

    ``kind_matrix`` is ``(n_pairs, len(kinds))`` with each column a
    same-is-higher similarity in [0, 1] (e.g. per-pair compatibility of a
    typed edge kind).  Missing/constant columns get neutral weight 1.0 and
    tolerance 1.0.  Zero-signal or low-support input returns all ones.
    """
    K = tuple(str(k) for k in kinds)
    if not K or len(set(K)) != len(K):
        raise ValueError("kinds must be non-empty and unique")
    A = np.asarray(kind_matrix, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    if A.ndim != 2 or A.shape[1] != len(K) or A.shape[0] != y.size:
        raise ValueError("kind_matrix shape %r incompatible with %d kinds / %d labels"
                         % (A.shape, len(K), y.size))
    neutral_w = {k: 1.0 for k in K}
    neutral_t = {k: 1.0 for k in K}
    if y.size == 0 or not np.isfinite(A).all():
        return neutral_w, neutral_t
    if not validity_mask(same=int(y.sum()), cross=int((~y).sum()),
                         n_objects=len(set(objects)), min_support=min_support):
        return neutral_w, neutral_t
    A = np.clip(A, 0.0, 1.0)
    n_tot = float(len(y))
    sh = n_tot / (n_tot + float(shrink))
    weights: Dict[str, float] = {}
    tol: Dict[str, float] = {}
    for j, name in enumerate(K):
        col = A[:, j]
        s, c = col[y], col[~y]
        if s.size == 0 or c.size == 0:
            weights[name], tol[name] = 1.0, 1.0
            continue
        pooled = math.sqrt(0.5 * (float(s.var()) + float(c.var()))) + 1e-6
        d = (float(s.mean()) - float(c.mean())) / pooled
        d_shrunk = d * sh
        weights[name] = float(np.clip(1.0 + d_shrunk, WEIGHT_MIN, WEIGHT_MAX))
        tol[name] = float(np.clip(1.0 / (1.0 + max(d_shrunk, 0.0)),
                                  TOL_MIN, TOL_MAX))
    return weights, tol


def fit_m70_similarity(
        feature_matrix: np.ndarray,
        labels: Sequence[bool],
        objects: Sequence[str],
        *,
        edge_matrix: Optional[np.ndarray] = None,
        edge_kind_matrix: Optional[np.ndarray] = None,
        edge_kinds: Optional[Sequence[str]] = None,
        channel_weights: Optional[Mapping[str, float]] = None,
        structure_gain: float = 0.25,
        mode: str = ACTIVE_VSIM_MODE,
        shrink: float = SHRINK,
        min_support: int = MIN_SUPPORT,
        higher_is_more_similar: bool = True,
        descriptor_version: Optional[str] = None,
) -> VariableSimilarity:
    """The active fitted M70 profile: node + edge + edge-kind parameters.

    Fits on the fit split only (caller supplies fit-split pairs).  The
    returned profile defaults to ``structure_modulated`` so a fitted model
    can be passed directly to ``match_pair(..., vsim=profile)``.  Object
    splitting and the untouched confirm split are the caller's contract; no
    object ids are accepted from or leaked to candidates here.
    [Build J / L1] ``descriptor_version`` forwards to the node fitter
    (default: inferred from the matrix width, v1 or v2).
    """
    base = fit_variable_similarity(
        feature_matrix, labels, objects, shrink=shrink,
        min_support=min_support, mode=mode,
        channel_weights=channel_weights, structure_gain=structure_gain,
        higher_is_more_similar=higher_is_more_similar,
        descriptor_version=descriptor_version)
    ew, et = base.edge_weights, base.edge_tolerances
    if edge_matrix is not None:
        ew, et = fit_edge_parameters(edge_matrix, labels, objects,
                                     shrink=shrink, min_support=min_support)
    kw, kt = {}, {}
    if edge_kind_matrix is not None:
        if edge_kinds is None:
            K = EDGE_KINDS
        else:
            K = tuple(str(k) for k in edge_kinds)
        kw, kt = fit_edge_kind_parameters(edge_kind_matrix, K, labels, objects,
                                          shrink=shrink, min_support=min_support)
    return VariableSimilarity(
        weights=base.weights, tolerances=base.tolerances,
        edge_weights=ew, edge_tolerances=et,
        channel_weights=base.channel_weights, mode=mode,
        structure_gain=base.structure_gain, min_scale=base.min_scale,
        max_scale=base.max_scale, edge_kind_weights=kw,
        edge_kind_tolerances=kt, modulation_support_k=base.modulation_support_k,
        descriptor_version=base.descriptor_version)


def active_params(descriptor_version: str = "v1") -> VariableSimilarity:
    """Neutral but ACTIVE M70 path (structure_modulated, bounded gain).

    ``default_params()`` stays ``fixed`` for old callers; this helper lets a
    new M70 caller opt into the active tolerance-modulation path before a
    fitted profile is available (gain 0.25 with uniform tolerances).
    [Build J / L1] version-parameterised (v1 since [Part 3]).
    """
    p = default_params(descriptor_version)
    return VariableSimilarity(
        weights=p.weights, tolerances=p.tolerances,
        edge_weights=p.edge_weights, edge_tolerances=p.edge_tolerances,
        channel_weights=p.channel_weights, mode=ACTIVE_VSIM_MODE,
        structure_gain=0.25, min_scale=MOD_MIN_SCALE, max_scale=MOD_MAX_SCALE,
        descriptor_version=p.descriptor_version)


def fit_loo_variable_similarity(
        feature_matrix: np.ndarray,
        labels: Sequence[bool],
        objects_a: Sequence[str],
        objects_b: Sequence[str],
        held_out: str,
        **kwargs: object,
) -> VariableSimilarity:
    """Object-level LOO: refit with every pair touching ``held_out`` removed."""
    keep = [i for i, (a, b) in enumerate(zip(objects_a, objects_b))
            if held_out not in (a, b)]
    X = np.atleast_2d(np.asarray(feature_matrix, dtype=np.float64))[keep]
    y = [labels[i] for i in keep]
    objs = [objects_a[i] for i in keep] + [objects_b[i] for i in keep]
    return fit_variable_similarity(X, y, objs, **kwargs)  # type: ignore[arg-type]


def _dim_scale(params: VariableSimilarity, channel: str,
               confidence: Optional[float] = None,
               support: Optional[float] = None
               ) -> Tuple[np.ndarray, np.ndarray]:
    """(weights, effective tolerances) for one feature-group channel.

    Effective scale per dim = READOUT_TEMPERATURE[ch] * tol**2, so the
    uniform/default model (w=1, tol=1) reproduces the shipped fixed kernel
    exp(-mean(mse) / T_ch) EXACTLY.  In ``structure_modulated`` mode an
    optional independent confidence multiplies the TOLERANCE by the bounded
    modulation scale (inside [min_scale, max_scale]) for the whole feature
    group; ``support`` shrinks that change smoothly toward 1.0 when low.
    Similarity is never multiplied directly, so high matches are never
    clipped to 1.0.
    """
    w = np.asarray(params.weights[channel], dtype=np.float64)
    t = np.asarray(params.tolerances[channel], dtype=np.float64)
    if confidence is not None and params.mode == "structure_modulated":
        s = modulation_scale(confidence, params, support=support)
        #: B1 contract: high structural agreement returns s > 1 and NARROWS
        #: (sharpens) tolerance by dividing; low agreement returns s < 1 and
        #: WIDENS tolerance.  Neutral s == 1 leaves tolerances unchanged.
        t = np.clip(t / max(s, 1e-6), TOL_MIN, TOL_MAX)
    return w, t


def _eval_mse(mse: np.ndarray, params: VariableSimilarity, channel: str,
              confidence: Optional[float] = None,
              support: Optional[float] = None) -> float:
    """Weighted mean of exp(-mse_d / (T_ch * t_eff_d^2)) in [0, 1].

    [Build J / L1] the temperature is the PROFILE's descriptor version
    (``readout_temperature_for`` returns the v1 dict itself for v1
    profiles, so the v1 kernel stays bit-identical).

    [Part 3] the v2 COLOUR [6, 7] metadata mask died with the v2
    descriptor (no v2 profile can be constructed any more).

    [1B.1] FEATURE_META_DIMS slicing at the VS choke point: a
    full-width mse (and full-width stored weights/tolerances) is
    restricted to contracts.feature_dims(channel) HERE, so metadata
    slots can never enter any VS distance (correspondence vnode /
    structure-modulated means, motifs, the fitter objective) and
    FEATURE_META_DIMS_V1 ablation is honoured by construction."""
    w, t = _dim_scale(params, channel, confidence, support=support)
    _full = int(CT.READOUT_DIMS_V1[channel])
    _fd = CT.feature_dims(channel)
    if len(_fd) != _full:
        if mse.shape[0] == _full:
            mse = mse[list(_fd)]
        if w.shape[0] == _full:
            w = w[list(_fd)]
            t = t[list(_fd)]
    scale = float(CT.readout_temperature_for(
        params.descriptor_version)[channel]) * (t ** 2)
    sub = np.exp(-np.maximum(mse, 0.0) / scale)
    tot = float(w.sum())
    if tot <= 1e-12:
        return float(np.mean(sub))
    return float(np.clip(np.dot(w, sub) / tot, 0.0, 1.0))


def channel_similarity(x_a: Sequence[float], x_b: Sequence[float],
                       params: VariableSimilarity, channel: str,
                       confidence: Optional[float] = None,
                       support: Optional[float] = None) -> float:
    """Weighted, tolerance-scaled readout agreement in [0, 1].

    Per dimension: exp(-(x_a - x_b)^2 / (T_ch * tol_eff^2)), weighted mean
    by bounded non-negative per-dim weights (uniform mean when all 0).
    With default params this equals the fixed temperature kernel.  All dims
    in one channel are one feature group and share the same modulation
    tolerance; ``support`` shrinks modulation toward neutral 1.0.
    """
    a = np.asarray(x_a, dtype=np.float64)
    b = np.asarray(x_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("vsim %s vector shape mismatch" % channel)
    _check_dims(channel, int(a.shape[0]), params.descriptor_version)
    return _eval_mse((a - b) ** 2, params, channel, confidence,
                     support=support)


def similarity_from_mse(mse: Sequence[float], params: VariableSimilarity,
                        channel: str,
                        confidence: Optional[float] = None,
                        support: Optional[float] = None) -> float:
    """Same kernel applied to a per-dimension mean squared difference
    vector (the fitter's ``feature_mse``).  Shared by the fitter and any
    evaluation so both use ONE formula and ONE temperature convention."""
    m = np.asarray(mse, dtype=np.float64)
    _check_dims(channel, int(m.shape[0]), params.descriptor_version)
    return _eval_mse(m, params, channel, confidence, support=support)


def edge_similarity(terms: Mapping[str, float],
                    params: VariableSimilarity,
                    *, kind: Optional[str] = None) -> float:
    """Weighted agreement of the edge-geometry terms (ONE dict input).

    Each term is a normalized similarity in [0, 1] supplied by the caller:
    ``bearing`` (wrapped angular agreement), ``distance_ratio`` (ratio
    agreement), ``co_present_frac`` (explicit missing-edge relation signal)
    and ``extra`` (extra-structure agreement).  Tolerance is applied as a
    sharpening exponent: sim ** (1 / tolerance), clipped to [0, 1].  When
    ``kind`` is supplied and the profile has fitted kind parameters, the
    kind tolerance sharpens and its bounded weight multiplies confidence.
    """
    vals: list[float] = []
    wts: list[float] = []
    for k, name in enumerate(EDGE_TERMS):
        if name not in terms:
            continue
        s = min(1.0, max(0.0, float(terms[name])))
        t = float(params.edge_tolerances[k])
        vals.append(s ** (1.0 / max(t, 1e-6)))
        wts.append(float(params.edge_weights[k]))
    if not vals:
        return 0.0
    tot = float(sum(wts))
    base = (float(np.mean(vals)) if tot <= 1e-12
            else float(sum(w * v for w, v in zip(wts, vals)) / tot))
    if kind is not None and kind in params.edge_kind_tolerances:
        kt = max(float(params.edge_kind_tolerances[kind]), 1e-6)
        kw = max(0.0, float(params.edge_kind_weights.get(kind, 1.0)))
        base = (max(0.0, min(1.0, base)) ** (1.0 / kt)) * kw
    return float(np.clip(base, 0.0, 1.0))


def modulation_scale(confidence: float, params: VariableSimilarity,
                     *, support: Optional[float] = None) -> float:
    """Bounded global-structure tightening factor, always inside [min, max].

    confidence in [0, 1] (e.g. independent geometry-only structural
    agreement).  Values > 1 mean higher agreement and tighten (narrow)
    tolerance; values < 1 mean lower agreement and widen tolerance.  With
    gain 0, or mode != structure_modulated, it is exactly 1.0.  When
    ``support`` is given, the departure from 1.0 shrinks smoothly by
    support/(support+k) so under-supported feature groups stay near neutral
    1.0.
    """
    if params.mode != "structure_modulated" or params.structure_gain <= 0.0:
        return 1.0
    c = float(confidence)
    if not math.isfinite(c):
        raise ValueError("confidence must be finite")
    c = float(np.clip(c, 0.0, 1.0))
    #: sign is intentional: keep 2*c - 1 (do NOT flip it)
    raw = 1.0 + float(params.structure_gain) * (2.0 * c - 1.0)
    raw = float(np.clip(raw, params.min_scale, params.max_scale))
    if support is not None:
        sup = float(support)
        if not math.isfinite(sup) or sup < 0.0:
            raise ValueError("support must be finite and >= 0")
        k = float(params.modulation_support_k)
        w_sup = 1.0 if k <= 1e-12 else sup / (sup + k)
        raw = 1.0 + (raw - 1.0) * w_sup
    return float(np.clip(raw, params.min_scale, params.max_scale))


def modulate_similarity(similarity: float, confidence: float,
                        params: VariableSimilarity) -> float:
    """Legacy helper: scale a similarity by the bounded modulation scale.

    Kept for bound tests only.  ``correspondence._score`` does NOT use it:
    structure modulation now widens/narrows the TOLERANCE (see
    ``channel_similarity(..., confidence=...)``), so high similarities are
    never clipped at 1.0 and raw node scores stay untouched for LLR.
    """
    s = float(np.clip(similarity, 0.0, 1.0))
    return float(np.clip(s * modulation_scale(confidence, params), 0.0, 1.0))


def reliability_from_auc(loo_aucs: Mapping[str, float], *,
                         floor: float = 0.05) -> Dict[str, float]:
    """Fit32-derived channel reliabilities from LOO AUCs (bounded).

    reliability_ch = clip(2 * (auc_ch - 0.5), floor, 1.0), normalised to
    mean 1.  A channel at chance (AUC 0.5) gets the floor, not a veto; a
    strongly calibrated channel gets more say.  Pure function of measured
    fit32 statistics -- no hardcoded channel exemption.
    """
    missing = set(CHANNELS) - set(loo_aucs)
    if missing:
        raise ValueError("missing AUC channels: %s" % sorted(missing))
    r = {}
    for ch in CHANNELS:
        a = float(loo_aucs[ch])
        if not math.isfinite(a):
            raise ValueError("AUC for %s must be finite" % ch)
        r[ch] = max(floor, min(1.0, 2.0 * (a - 0.5)))
    mean = sum(r.values()) / max(len(r), 1)
    if mean <= 1e-12:
        return {ch: 1.0 for ch in CHANNELS}
    return {ch: float(min(CHANNEL_WEIGHT_MAX, max(CHANNEL_WEIGHT_MIN,
                                                   r[ch] / mean)))
            for ch in CHANNELS}


def robust_fuse_channels(scores: Mapping[str, float],
                         reliabilities: Mapping[str, float],
                         *, c: float = 2.0,
                         channel_fuse_mode: str = "linear") -> float:
    """Reliability-weighted fusion of channel scores.

    [Build F] Default is ``"linear"``: the plain reliability-weighted
    arithmetic mean.  The old default ``"tukey"`` silently discarded a single
    dissenting channel (e.g. [.70,.20,.71,.69] -> ~.698 instead of .575),
    which is channel contamination of the fused evidence.  ``"tukey"`` stays
    only as an explicit opt-in ablation; it is no longer used by default.
    """
    if channel_fuse_mode not in ("tukey", "linear"):
        raise ValueError("unknown channel_fuse_mode %r" % (channel_fuse_mode,))
    channels = tuple(ch for ch in CHANNELS if ch in scores)
    if not channels:
        raise ValueError("at least one channel score is required")
    vals = np.asarray([float(scores[ch]) for ch in channels], dtype=np.float64)
    rel = np.asarray([max(0.0, float(reliabilities.get(ch, 1.0)))
                      for ch in channels], dtype=np.float64)
    if float(rel.sum()) <= 1e-12:
        rel = np.ones_like(rel)
    if channel_fuse_mode == "linear":
        return float(np.clip(np.dot(rel, vals) / float(rel.sum()), 0.0, 1.0))
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    scale = 1.4826 * mad
    if scale <= 1e-9:
        w = rel
    else:
        u = (vals - med) / (float(c) * scale)
        tukey = np.where(np.abs(u) < 1.0, (1.0 - u ** 2) ** 2, 0.0)
        w = rel * tukey
        if float(w.sum()) <= 1e-12:          # every channel far out: no trim
            w = rel
    return float(np.clip(np.dot(w, vals) / float(w.sum()), 0.0, 1.0))


VALID = validity_mask

```

### `matching/m70/__init__.py:3-3` — const `CHANNELS`

```python
CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")
```

### `matching/m70/continuity.py:94-107` — const `KIND_FAMILY`

```python
KIND_FAMILY: Dict[str, str] = {
    "contour_collinear": "contour", "contour_cocircular": "contour",
    "parallel_edge": "contour", "termination": "contour",
    "amodal_link": "occlusion", "border_ownership": "ownership",
    "corner_turn": "vertex", "junction_link": "vertex",
    "colour_smooth": "uniform", "colour_continues": "uniform",
    "contrast_step": "step",
    "texture_consistent": "planar", "shading_continuity": "planar",
    "fold_step": "discontinuity", "texture_boundary": "discontinuity",
    "surface_fold": "discontinuity",
    "radial_layout": "layout", "part_offset": "layout",
    "adjacency": "layout", "containment": "layout",
    "bilateral_symmetry": "mirror",
}
```

### `matching/m70/continuity.py:139-139` — const `W_MIN`

```python
W_MIN: float = 0.05
```

### `matching/m70/continuity.py:213-235` — def `_normed`

```python
def _normed(readouts: Sequence[PlaceReadouts], channel: str,
            descriptor_version: Optional[str] = None) -> np.ndarray:
    """[AUDIT 2] FIXED physical-scale normalization: division by
    contracts.READOUT_SCALES only.  NO per-view mean/std subtraction -- each
    view's own centering erases absolute colour/texture identity across
    images (red vs green becomes "both average") and would make cross-image
    readout vectors incomparable.  The same units apply to every view/object,
    so absolute L*, a*, b*, roughness, contrast and curvature survive.

    [Build F] descriptor version is detected from the readout dims; v1 and
    v2 have separate FIT-only scale tables (never shared across versions).
    """
    from matching.m70 import contracts as CT
    version = (descriptor_version if descriptor_version is not None
               else CT.descriptor_version_of_readouts(readouts))
    mat = np.asarray([getattr(r, channel.lower()) for r in readouts],
                     dtype=np.float64)
    #: [Part 2C-IND] _normed keeps the FULL schema width (downstream
    #: vsim/profile validation needs the schema dims); feature
    #: slicing happens at the DISTANCE consumers, which must run
    #: over contracts.feature_dims(channel, version) only.
    return mat / np.asarray(CT.readout_scales_for(version)[channel],
                            dtype=np.float64)
```

### `matching/m70/continuity.py:153-154` — def `_wrap`

```python
def _wrap(a: float) -> float:
    return a % TWO_PI
```
