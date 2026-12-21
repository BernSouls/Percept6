"""Ranking only, after independent calibrated channel LLRs are available."""
from collections.abc import Mapping
from dataclasses import dataclass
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
RELIABILITY_MODES = ('standard', 'uniform', 'veto_below_chance')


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
