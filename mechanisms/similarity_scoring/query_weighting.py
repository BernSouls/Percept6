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
