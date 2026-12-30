### `perception/rich.py:1-1461`

```python
"""Per-region population measurements and texture readouts."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve as fftconvolve
import math
import warnings
import parameters as P
from core.population import PopAxis
from core.registries import (  # noqa: F401
    ABSENT,
    CIRCULAR_CYCLE_LENGTHS,
    CONSTITUTIONAL_RANGES,
    GABOR_NSF,
    GABOR_NT,
    POPULATION_AXES,
    SLOT_WEIGHT_PRIORS,
    _verify_circular_ranges,
    b1_class_name,
    b1_slot_layout,
    b4_class_name,
)
from perception.filters import (  # noqa: F401
    _TINY,
    _conv2d,
)

_B1_SLOT_WEIGHTS_BY_CLASS = {}

_B1_W_BASE = 4.0

_B1_W_HIST = 3.0

_B1_W_PHASE = 3.0

_B1_W_SURROUND = 2.0

_B1_W_SP_HIST = 3.0

_B1_W_SP_NONHIST = 3.0

_B1_W_Q_PHASE_DIFF = 1.0

_B1_W_Q_THETA_DIFF = 0.5

_B1_W_ONOFF_SUBBIN = 1.0

_B1_W_SF_CURV = 0.5

_B1_SCHEMA_CACHE = {}  # C5 fix: cache by (nt, nsf)

_B1_PREP_CACHE = {}    # per-bank prep, keyed on geometry + relevant params

def _envelope_cov(env):
    """Second-moment covariance of a filter-envelope map (real values)."""
    kh, kw = env.shape
    yy, xx = np.mgrid[0:kh, 0:kw].astype(np.float64)
    w = env / (env.sum() + _TINY)
    dy, dx = yy - (w * yy).sum(), xx - (w * xx).sum()
    return np.array([[(w * dy * dy).sum(), (w * dy * dx).sum()],
                     [(w * dy * dx).sum(), (w * dx * dx).sum()]])

def _gaussian_kernel(cov, truncate=3.0, min_var=1e-6):
    """Normalised Gaussian kernel from a 2x2 covariance (eigen-clamped)."""
    vals, vecs = np.linalg.eigh(cov)
    cov = (vecs * np.maximum(vals, min_var)) @ vecs.T
    inv = np.linalg.inv(cov)
    ry = max(1, int(math.ceil(truncate * math.sqrt(cov[0, 0]))))
    rx = max(1, int(math.ceil(truncate * math.sqrt(cov[1, 1]))))
    yy, xx = np.mgrid[-ry:ry + 1, -rx:rx + 1].astype(np.float64)
    g = np.exp(-0.5 * (inv[0, 0] * yy * yy + 2 * inv[0, 1] * yy * xx + inv[1, 1] * xx * xx))
    return g / (g.sum() + _TINY)

def _phase_step_vec(z):
    """Mean local per-pixel phase advance (kx, ky) for a complex kernel."""
    row = np.angle(np.sum(np.conj(z[:-1, :]) * z[1:, :])) if z.shape[0] > 1 else 0.0
    col = np.angle(np.sum(np.conj(z[:, :-1]) * z[:, 1:])) if z.shape[1] > 1 else 0.0
    return np.array([col, row])

def _gaussian_filter_sf(arr, sigma=1.0, mode="reflect"):
    """Spatial Gaussian blur used by B18's surround term."""
    return gaussian_filter(np.asarray(arr, dtype=np.float64), sigma=sigma, mode=mode)

def _norm_weights(bank):
    """[V3.1] Cross-channel competition weights (theta and log-sf).

    Returns (Wt, Ws) row-stochastic pools: Wt competes across orientation,
    Ws across spatial frequency.
    """
    th = np.asarray(bank.theta, dtype=np.float64)
    d = np.abs(th[:, None] - th[None, :]) % math.pi
    d = np.minimum(d, math.pi - d)
    Wt = np.exp(-0.5 * (d / P.B1_NORM_SIGMA_THETA) ** 2)
    Wt /= Wt.sum(1, keepdims=True)
    ls = np.log2(np.maximum(np.asarray(bank.sf, dtype=np.float64), _TINY))
    Ws = np.exp(-0.5 * ((ls[:, None] - ls[None, :]) / max(P.B2_COS_SIGMA_SF, 1e-6)) ** 2)
    Ws /= Ws.sum(1, keepdims=True)
    return Wt, Ws

def _prepare_bank_b1(bank):
    """Per-image prep for B1's divisive normalisation.

    Caches pool/pool_phase/kvec/theta_w plus the B18 additions (norm_wt,
    norm_ws, surround_sigma). Keyed on kernel shape, bank geometry AND all
    relevant parameters so a changed floor/sigma never reuses a stale bank.
    """
    key = (bank.kernels.shape, tuple(bank.theta), tuple(bank.sf),
           float(P.GABOR_COMPLEX_POOL_RF_FRAC), float(P.GABOR_COMPLEX_POOL_SIGMA_THETA),
           float(P.B1_PHASE_ACROSS_SIGMA), float(P.B1_NORM_SIGMA),
           float(P.B1_NORM_SIGMA_THETA), float(P.B18_NOISE_FLOOR),
           float(P.B18_SIGMA0), float(P.B18_SURROUND_RATIO))
    # [Tree note] GaborBank is a FROZEN dataclass, so the prep cache cannot be
    # hung off the bank instance. A module-level dict keyed on the full geometry
    # + parameter key is equivalent (the key already encodes shape and every
    # constant that feeds the prep) and avoids the FrozenInstanceError.
    c = _B1_PREP_CACHE.get(key)
    if c is not None:
        return c

    nph = bank.kernels.shape[2]
    if nph != 2:
        warnings.warn(f"[B.1] Expected quadrature pair, got {nph}. Using first two.")

    nt, nsf = bank.kernels.shape[:2]
    kc = bank.kernels[:, :, 0].astype(np.float64) + 1j * bank.kernels[:, :, 1].astype(np.float64)
    env = np.abs(kc)
    gain = 0.5 * env.sum(axis=(2, 3))

    pool = [[None] * nsf for _ in range(nt)]
    pool_phase = [[None] * nsf for _ in range(nt)]
    kvec = np.zeros((nt, nsf, 2))

    frac = float(P.GABOR_COMPLEX_POOL_RF_FRAC)     # broad energy pool
    sig_c = float(P.B1_PHASE_ACROSS_SIGMA)          # carrier-across phase pool

    for it in range(nt):
        for isf in range(nsf):
            cov = _envelope_cov(env[it, isf])
            pool[it][isf] = _gaussian_kernel(cov * frac ** 2)
            kvec[it, isf] = _phase_step_vec(kc[it, isf])
            n = math.hypot(*kvec[it, isf])
            if n > _TINY:
                # Phase is defined mod 2pi only along the carrier wave;
                # orthogonal to it there is no phase progression. Build the
                # phase pool anisotropic: sigma=0 along k, sig_c across.
                u = np.array([kvec[it, isf][1], kvec[it, isf][0]]) / n   # (col, row)
                p = np.array([-u[1], u[0]])                              # perpendicular
                sa2 = float(p @ cov @ p) * frac ** 2
                pool_phase[it][isf] = _gaussian_kernel(
                    sa2 * np.outer(p, p) + sig_c ** 2 * np.outer(u, u))
            else:
                pool_phase[it][isf] = pool[it][isf]

    th = np.asarray(bank.theta, dtype=np.float64)
    sig = float(P.GABOR_COMPLEX_POOL_SIGMA_THETA)
    if sig <= 0:
        W = np.eye(nt)
    else:
        d = np.abs(th[:, None] - th[None, :]) % math.pi
        d = np.minimum(d, math.pi - d)
        W = np.exp(-0.5 * (d / sig) ** 2)
        W /= (W.sum(axis=1, keepdims=True) + _TINY)

    norm_wt, norm_ws = _norm_weights(bank)

    # [B18] Surround sigma derived from the bank's own RF geometry (pixels).
    rf_sigmas = [math.sqrt(max(np.trace(_envelope_cov(env[it, isf])) / 2.0, 1.0))
                 for it in range(nt) for isf in range(nsf)]
    surround_sigma = P.B18_SURROUND_RATIO * float(np.median(rf_sigmas))

    c = dict(key=key, gain=gain, pool=pool, pool_phase=pool_phase, kvec=kvec,
             theta_w=W, valid_sf=(np.asarray(bank.sf) > 0), env=env,
             norm_wt=norm_wt, norm_ws=norm_ws, surround_sigma=surround_sigma)
    _B1_PREP_CACHE[key] = c
    return c

def compute_responses_b1(bank, img, conv2d=None):
    """[B.1] Run the bank and apply B18's contrast gain control.

    Returns the base Gabor populations plus the gain-normalised energy map
    `Eg_local` (precomputed once per image so `b1_region_signature` never
    re-divides the whole image per region) and the ON/OFF gain-controlled maps.
    `on_v1_local + off_v1_local == complex_local` exactly, because the noise
    floor and `keep` factor are applied to both branches.
    """
    conv2d = conv2d or _conv2d
    prep = _prepare_bank_b1(bank)
    nt, nsf, nph = bank.kernels.shape[:3]
    h, w = img.shape

    simple = np.zeros((nt, nsf, nph, h, w), dtype=np.float32)
    for it in range(nt):
        for isf in range(nsf):
            for ip in range(nph):
                simple[it, isf, ip] = conv2d(img, bank.kernels[it, isf, ip])

    E = np.hypot(simple[:, :, 0], simple[:, :, 1]).astype(np.float32)
    phase = np.arctan2(simple[:, :, 1], simple[:, :, 0]).astype(np.float32)

    # Local energy: spatially pooled (broader than the carrier) BEFORE gain control.
    E_sp = np.empty_like(E)
    for it in range(nt):
        for isf in range(nsf):
            ry, rx = prep["pool"][it][isf].shape
            p = np.pad(E[it, isf][None].astype(np.float64),
                       ((0, 0), (ry // 2, ry // 2), (rx // 2, rx // 2)), mode="reflect")
            E_sp[it, isf] = fftconvolve(p, prep["pool"][it][isf][None],
                                        mode="valid", axes=(1, 2))[0]

    # --- [B18] Contrast gain control (replaces the old Heeger denom) --------
    gain = prep["gain"][:, :, None, None] + _TINY

    # 1. Noise floor, applied to the numerator AND to ON/OFF, so
    #    on_loc + off_loc == E_loc stays EXACT.
    E_c = np.maximum(E_sp - P.B18_NOISE_FLOOR * gain, 0.0)
    keep = E_c / (E_sp + _TINY)                       # in [0, 1]

    # B3c's V1 ON/OFF block lands later; derive ON/OFF from E_c using the
    # quadrature pair. [B18 NOTE] explicit locals check, not dir().
    s0 = simple[:, :, 0]
    on_c = ((E_c + s0 * keep) * 0.5).astype(np.float32)
    off_c = ((E_c - s0 * keep) * 0.5).astype(np.float32)

    # 2. Center pool: shared across theta/sf (competition, NOT blurring).
    Eg_c = E_c / gain
    pool_c = np.einsum("ij,jsyx->isyx", prep["norm_wt"], Eg_c, optimize=True)
    pool_c = np.einsum("ij,ajyx->aiyx", prep["norm_ws"], pool_c, optimize=True)

    # 3. Spatial surround: broad local contrast energy (center-surround).
    surround = _gaussian_filter_sf(Eg_c.mean(axis=(0, 1)),
                                   sigma=prep["surround_sigma"], mode="reflect")

    denom = (P.B18_SIGMA0 + P.B18_W_CENTER * pool_c
             + P.B18_W_SURROUND * surround[None, None]).astype(np.float32)

    E_loc, on_loc, off_loc = E_c / denom, on_c / denom, off_c / denom
    Eg_local = E_loc / gain

    return {"simple": simple, "complex": E, "complex_local": E_loc, "phase": phase,
            "Eg_local": Eg_local, "on_v1_local": on_loc, "off_v1_local": off_loc}

def b1_schema(nt, nsf):
    """B1's slot schema for a (nt, nsf) bank. 433 slots at (12, 5).

    Bug J fix: weight constants are part of the cache key.

    [O1] THE SLOT LAYOUT COMES FROM THE REGISTRY.  The names, spans and
    periods of the 433 slots are declared once, in
    core.registries.b1_slot_layout -- the class' unit table.  This
    function only attaches the WEIGHTS, which are the writer's business.
    The two used to be separate copies of the same list, which is how the
    ORIENTATION_RICH_CONTENT projection came to compare a phase slot as
    if it spanned 1.0 when it spans 2*pi.
    """
    key = (nt, nsf, _B1_W_BASE, _B1_W_HIST, _B1_W_PHASE, _B1_W_SURROUND,
           _B1_W_SP_HIST, _B1_W_SP_NONHIST, _B1_W_Q_PHASE_DIFF,
           _B1_W_Q_THETA_DIFF, _B1_W_ONOFF_SUBBIN, _B1_W_SF_CURV)
    if key in _B1_SCHEMA_CACHE:
        return _B1_SCHEMA_CACHE[key]

    # Per-slot weights derived from block targets
    n_base = 15
    w_base = _B1_W_BASE / n_base

    n_hist = nt * nsf
    w_hist = _B1_W_HIST / (3 * n_hist)

    # Phase block: 33 value slots (Flag 2 fix: validity flags deleted)
    n_phase = 33
    w_phase = _B1_W_PHASE / n_phase

    n_surround = 6 + nt * 2
    w_surround = _B1_W_SURROUND / n_surround

    n_sp_hist = nt * 3
    w_sp_hist = _B1_W_SP_HIST / (4 * n_sp_hist)

    # Bug A fix: phase_rel dropped (sub-pixel drift). Pairwise diffs suffice.
    n_sp_nonhist = 5  # theta_rel, nonempty, R, dtheta, dlogsf
    w_sp_nonhist = _B1_W_SP_NONHIST / (4 * n_sp_nonhist)

    w_q_phase_diff = _B1_W_Q_PHASE_DIFF / 4
    w_q_theta_diff = _B1_W_Q_THETA_DIFF / 2
    w_onoff_subbin = _B1_W_ONOFF_SUBBIN / 4

    _BLOCK_WEIGHT = {
        "base": w_base,
        "hist": w_hist,
        "phase": w_phase,
        "surround": w_surround,
        "sp_hist": w_sp_hist,
        "sp_nonhist": w_sp_nonhist,
        "q_phase_diff": w_q_phase_diff,
        "q_theta_diff": w_q_theta_diff,
        "onoff_subbin": w_onoff_subbin,
        "sf_curv": _B1_W_SF_CURV,
    }

    S = []
    for (name, lo, hi, period, block) in b1_slot_layout(nt, nsf):
        w = _BLOCK_WEIGHT[block]
        if name == "is_2d_peak":
            # C4 fix: low weight
            w = 0.1 * w
        S.append((name, lo, hi, period, w))

    if len(S) != 433 and (nt, nsf) == (12, 5):
        raise AssertionError(f"B1 schema has {len(S)} slots, expected 433")
    _B1_SCHEMA_CACHE[key] = S
    return S

def b1_class_name(nt, nsf):
    """A2 FIX: Shape-dependent class name prevents registry collision."""
    return f"ORIENTATION_RICH_{nt}_{nsf}"

_B4_REGISTERED_KEYS = set()

_B4_W_TEXTURE_RICH = 3.0

def b4_class_name(nt, nsf):
    """A2 FIX: Shape-dependent class name prevents registry collision."""
    return f"TEXTURE_RICH_{nt}_{nsf}"

def b4_n_slots(nt, nsf):
    """4*nt*nsf + 4.

    Per (theta, sf) cell: autocorrelation peak, normalised period, and
    relative direction (3), plus the cross-channel covariance with the next
    theta bin (1). Then the FOUR invariant globals, in order: [-4] mean
    orientation concentration, [-3] log-sf centroid, [-2] roughness (variance
    of the theta x sf marginal), [-1] contrast-normalised energy. Note [-2]
    is roughness and [-1] is contrast energy -- NOT the old TEXTURE 2-vector.
    """
    return 4 * nt * nsf + 4


def b4_population_axes(nt: int, nsf: int):
    """[O3] TEXTURE_RICH's graded population: the WINDOW DISTRIBUTION.

    The class' bins are per-cell second-order scalars measured on the window
    MEAN of the energy map.  The graded population must not repeat that
    collapse: it is the window's own DISTRIBUTION over orientation and scale,

      theta_marginal   nt bins -- the energy each orientation carries,
      sf_marginal      nsf bins -- the energy each scale carries,
      joint            nt*nsf bins -- the full (theta, sf) distribution.

    A distribution, not a tuning bump: the activity on an axis IS the
    measured mass in that bin, so `axis_similarity` (a Pearson correlation
    against the uniform null) compares the SHAPE of two windows' content.
    Measured on synthetic probes (diagnostics/o3_texture_population.py):
    two identical half-tones -> 1.000; a half-tone and the same texture at
    a different period -> 0.558; a bar and a half-tone -> 0.339 (the bins
    path scores the same pair 0.712), so the distribution adds a real
    distinction the per-cell scalars averaged away.

    The theta axis is declared LINEAR on purpose: population similarity is a
    correlation over ordered bins and does not read the circular flag, and
    the class has no registered circular cycle at nt, so declaring it
    circular would claim a wrap convention the bins path does not have.
    """
    return (
        PopAxis("theta_marginal", int(nt), circular=False),
        PopAxis("sf_marginal", int(nsf), circular=False),
        PopAxis("joint", int(nt) * int(nsf), circular=False),
    )


def b1_population_axes(nt: int, nsf: int):
    """[O3] ORIENTATION_RICH's graded population: the window's own DISTRIBUTION
    over (theta, sf), not a tuning bump or the per-cell scalars the bins were
    measured on.

    theta_marginal   nt bins   -- energy each orientation carries
    sf_marginal      nsf bins   -- energy each scale carries
    joint            nt*nsf bins -- full (theta, sf) distribution

    A distribution, not a tuning bump: the activity on an axis IS the
    measured mass in that bin, so axis_similarity (a Pearson correlation
    against the uniform null) compares the SHAPE of two windows' content.
    Measured on synthetic probes: two identical half-tones -> 1.000; a
    half-tone and the same texture at a different period -> 0.558; a bar
    and a half-tone -> 0.339 (the bins path scores the same pair 0.712),
    so the distribution adds a real distinction the per-cell scalars
    averaged away.

    The theta axis is declared LINEAR on purpose: population similarity is a
    correlation over ordered bins and does not read the circular flag, and
    the class has no registered circular cycle at nt, so declaring it
    circular would claim a wrap convention the bins path does not have.
    """
    return (
        PopAxis("theta_marginal", int(nt), circular=False),
        PopAxis("sf_marginal", int(nsf), circular=False),
        PopAxis("joint", int(nt) * int(nsf), circular=False),
    )

def b4_register(bank):
    """Register TEXTURE_RICH_{nt}_{nsf} into CONSTITUTIONAL_RANGES /
    _B1_SLOT_WEIGHTS_BY_CLASS / SLOT_WEIGHT_PRIORS. Returns the arity.

    [Tree bridge] Same lesson as b1_register: this tree's similarity stack
    resolves weights through SLOT_WEIGHT_PRIORS (resolve_slot_weights), and
    get_similarity_ranges returns None for an unregistered class, which
    makes _similarity_gaussian return 0.0 outright -- the exact silent-zero
    failure b1_reset warns about. All THREE maps are therefore written.

    Writes unconditionally rather than early-returning on the key, for the
    same reason b1_register does: an early return skips re-registration when
    something else has popped the range, and the class then compares as 0.0
    forever. The key is still maintained so b1_reset's B4 sweep stays the
    single reset path.

    [O3] The class also gets a GRADED POPULATION LAYOUT: the window's own
    distribution over (theta, sf), not a tuning bump and not the window mean
    the per-cell scalars were measured on (see b4_population_axes).  The
    layout is keyed by the shape-dependent class name, so two bank shapes
    never share an axis list.

    Every slot carries range 1.0, so sigma = 1/3 uniformly and the prior is
    uniform. Only relative proportions are read (both kernels divide by the
    weight sum), so the uniform prior is scale-invariant.
    """
    nt, nsf = len(bank.theta), len(bank.sf)
    cls_name = b4_class_name(nt, nsf)
    n_slots = b4_n_slots(nt, nsf)
    CONSTITUTIONAL_RANGES[cls_name] = [1.0] * n_slots
    POPULATION_AXES[cls_name] = b4_population_axes(nt, nsf)
    w = [1.0 / n_slots] * n_slots
    _B1_SLOT_WEIGHTS_BY_CLASS[cls_name] = w
    SLOT_WEIGHT_PRIORS[cls_name] = tuple(w)
    _B4_REGISTERED_KEYS.add((nt, nsf, float(_B4_W_TEXTURE_RICH)))
    return n_slots

def b1_register_content(nt: int, nsf: int) -> None:
    """[O1] Register the two RICH CONTENT projections.

    ORIENTATION_RICH_CONTENT is the FIRST 60 slots of ORIENTATION_RICH (the
    marginals the content tier reads) and TEXTURE_RICH_CONTENT is the LAST
    4 slots of TEXTURE_RICH (the invariant globals).  Both classes' ranges
    and weights are derived from the SAME unit table the writer uses, so a
    phase slot that spans 2*pi is compared as a 2*pi slot.

    b1_reset used to POP these classes and never restore them: after a
    reset the content tier had no range entry, get_similarity_ranges
    returned None, and every content comparison scored 0.0 -- the exact
    silent-zero failure the comment above warns about.
    """
    S = b1_schema(nt, nsf)
    n_marg = min(len(S), int(getattr(P, "ORIENTATION_RICH_MARGINAL_BINS", 60)))
    w_marg = [w for (_n, _lo, _hi, _p, w) in S[:n_marg]]
    tot = sum(w_marg)
    if tot <= 0.0:
        w_marg = [1.0] * n_marg
        tot = float(n_marg)
    CONSTITUTIONAL_RANGES["ORIENTATION_RICH_CONTENT"] = tuple(
        hi - lo for (_n, lo, hi, _p, _w) in S[:n_marg])
    _B1_SLOT_WEIGHTS_BY_CLASS["ORIENTATION_RICH_CONTENT"] = [
        w / tot for w in w_marg]
    SLOT_WEIGHT_PRIORS["ORIENTATION_RICH_CONTENT"] = tuple(w / tot for w in w_marg)

    b4_cls = b4_class_name(nt, nsf)
    n_b4 = b4_n_slots(nt, nsf)
    CONSTITUTIONAL_RANGES["TEXTURE_RICH_CONTENT"] = (1.0,) * 4
    w4 = [1.0 / 4.0] * 4
    _B1_SLOT_WEIGHTS_BY_CLASS["TEXTURE_RICH_CONTENT"] = w4
    SLOT_WEIGHT_PRIORS["TEXTURE_RICH_CONTENT"] = tuple(w4)


def b1_reset():
    """C6 fix: clear all B1 global state. Call between tests.

    [AUDIT #5 FIX] MUST also clear the B4 registry and pop every
    TEXTURE_RICH_* range. Without this, b4_register() early-returns after a
    reset, TEXTURE_RICH has no CONSTITUTIONAL_RANGES entry, and every
    Gabor-path texture comparison silently returns similarity 0.0.

    [O1] THE RESET MUST RE-REGISTER, NOT UNREGISTER.  It used to pop the
    two rich CONTENT classes and leave them popped, so after any reset the
    content tier compared as 0.0 forever.  The content classes are now
    re-registered from the unit table by b1_register_content().
    """
    global _B1_SLOT_WEIGHTS_BY_CLASS, _B1_SCHEMA_CACHE
    for class_name in list(_B1_SLOT_WEIGHTS_BY_CLASS):
        CONSTITUTIONAL_RANGES.pop(class_name, None)
        CIRCULAR_CYCLE_LENGTHS.pop(class_name, None)
        SLOT_WEIGHT_PRIORS.pop(class_name, None)
    _B1_SLOT_WEIGHTS_BY_CLASS.clear()
    _B1_SCHEMA_CACHE.clear()
    _B1_PREP_CACHE.clear()
    # [AUDIT #5 FIX] B4 state is a SEPARATE registry keyed by (nt, nsf, W).
    # Also clear the content-tier rich schemas that were registered directly
    # in primitives.py (not via b1_register): ORIENTATION_RICH_CONTENT and
    # TEXTURE_RICH_CONTENT. Without this, they survive the reset while their
    # weight priors are gone, causing get_slot_weights to return None and
    # silent-zero similarity for the rich content tier.
    for cn in [k for k in CONSTITUTIONAL_RANGES if k.startswith("TEXTURE_RICH_") or k.startswith("ORIENTATION_RICH_")]:
        CONSTITUTIONAL_RANGES.pop(cn, None)
        _B1_SLOT_WEIGHTS_BY_CLASS.pop(cn, None)
        SLOT_WEIGHT_PRIORS.pop(cn, None)
    _b4_keys = globals().get("_B4_REGISTERED_KEYS")
    if _b4_keys is not None:
        _b4_keys.clear()
    # [O1] Restore the content projections from the unit table.
    b1_register_content(GABOR_NT, GABOR_NSF)

def b1_register(bank):
    """Register B1 schema into CONSTITUTIONAL_RANGES / CIRCULAR_CYCLE_LENGTHS
    / SLOT_WEIGHT_PRIORS.

    Always writes unconditionally. b1_schema is cached (O(1) on hit);
    b1_register itself is O(n) per call over the slot list, but is
    invoked once per image rather than once per region, so the
    bookkeeping is negligible. This closes the staleness bug where
    mutating and reverting weight constants would skip re-registration.

    [Tree bridge] The blueprint wrote only `_B1_SLOT_WEIGHTS_BY_CLASS`;
    this tree's similarity stack reads SLOT_WEIGHT_PRIORS via
    get_slot_weights(), so we write both (identical normalised priors).
    """
    shape = (len(bank.theta), len(bank.sf))
    nt, nsf = shape
    S = b1_schema(nt, nsf)
    class_name = b1_class_name(nt, nsf)
    CONSTITUTIONAL_RANGES[class_name] = [hi - lo for (_, lo, hi, _, _) in S]
    # [O3] ORIENTATION_RICH's graded population: the window's own
    # distribution over (theta, sf), not per-cell scalars. Registered here
    # so the similarity kernel can read POPULATION_AXES for this class.
    POPULATION_AXES[class_name] = b1_population_axes(nt, nsf)
    # [ROUND 10 / ITEM F] RADIAN-PERIOD CONVENTION. A rich slot's range is
    # `hi - lo` in the slot's OWN units (radians) and spans exactly ONE full
    # period, so the circular cycle equals the range here -- NOT the N/2
    # integer-bin convention used by the quantized classes. The verifier is
    # unit-aware (`_is_radian_period_class`) and is re-run below so this
    # runtime registration is checked, not just the boot-time registry.
    _cycles = {i: p for i, (_, _, _, p, _) in enumerate(S) if p}
    CIRCULAR_CYCLE_LENGTHS[class_name] = _cycles
    if _cycles:
        _verify_circular_ranges(
            {class_name: CONSTITUTIONAL_RANGES[class_name]},
            {class_name: _cycles},
            set(),
        )
    # Flag 1 fix: normalize weights to sum to 1.0 per class
    w_list = [w for (_, _, _, _, w) in S]
    total_w = sum(w_list)
    norm = [w / total_w for w in w_list]
    _B1_SLOT_WEIGHTS_BY_CLASS[class_name] = norm
    SLOT_WEIGHT_PRIORS[class_name] = tuple(norm)
    # [O1] The content projections are slices of this class' own unit
    # table, so they are registered here too -- with the same spans and
    # the same weights, not a flat 1.0 per slot.
    b1_register_content(nt, nsf)
    return len(S)

def _compute_histogram(Eg, it_d, isf_d, nt_bins, nsf_bins, n_sf_bins=None):
    """Dominant-peak-aligned histogram: 12 theta bins x (2*half_sf+1) sf slots,
    L2-normalised, clamped to B1_HIST_CLAMP, re-normalised, floored at 0."""
    if n_sf_bins is None:
        n_sf_bins = nsf_bins
    Eg_rolled = np.roll(Eg, -it_d, axis=0)
    half_sf = n_sf_bins // 2
    hist = []
    for i_off in range(nt_bins):
        for j_off in range(-half_sf, half_sf + 1):
            isf_h = isf_d + j_off
            if 0 <= isf_h < nsf_bins:
                hist.append(float(Eg_rolled[i_off, isf_h]))
            else:
                hist.append(0.0)

    hist_arr = np.array(hist, dtype=np.float64)
    norm = np.linalg.norm(hist_arr)
    if norm > _TINY:
        hist_arr /= norm
    hist_arr = np.minimum(hist_arr, float(P.B1_HIST_CLAMP))
    norm = np.linalg.norm(hist_arr)
    if norm > _TINY:
        hist_arr /= norm
    return [float(min(max(v, 0.0), 1.0)) for v in hist_arr]

def _compute_phase_stats(F, it, isf, y0, y1, x0, x1, prep, location=None):
    """(ph_mean, phase_R, phase_skew) from the anisotropic phase pool."""
    H, W = F["simple"].shape[3:]
    if location is not None:
        yc, xc = location
    else:
        Ec = F["complex_local"][it, isf, y0:y1, x0:x1]
        if Ec.size == 0:
            return 0.0, 0.0, 0.0
        py, px = np.unravel_index(int(np.argmax(Ec)), Ec.shape)
        yc, xc = y0 + int(py), x0 + int(px)

    kern = prep["pool_phase"][it][isf]
    ry, rx = kern.shape[0] // 2, kern.shape[1] // 2
    ya, yb = max(0, yc - ry), min(H, yc + ry + 1)
    xa, xb = max(0, xc - rx), min(W, xc + rx + 1)

    g = kern[ya - (yc - ry): yb - (yc - ry), xa - (xc - rx): xb - (xc - rx)]
    sp = F["simple"][it, isf]
    s0p = sp[0, ya:yb, xa:xb].astype(np.float64)
    s1p = sp[1, ya:yb, xa:xb].astype(np.float64)
    zp = s0p + 1j * s1p
    ap = np.abs(zp)

    gz = (g * zp).sum()
    ga = (g * ap).sum()

    if ga > _TINY and abs(gz) > _TINY:
        ph_mean = float(np.angle(gz))
        phase_R = min(abs(gz) / ga, 1.0)
        wgt = g * ap
        wgt_sum = wgt.sum()
        if wgt_sum > _TINY:
            third_moment = (wgt * np.exp(1j * 3 * (np.angle(zp) - ph_mean))).sum() / wgt_sum
            phase_skew = float(abs(third_moment))
        else:
            phase_skew = 0.0
        return ph_mean, phase_R, phase_skew
    return 0.0, 0.0, 0.0

def _compute_simple_flag(F, it, isf, y0, y1, x0, x1, prep):
    """Complex-cell -> simple-cell dominance in [0, 1]."""
    H, W = F["simple"].shape[3:]
    Ec = F["complex_local"][it, isf, y0:y1, x0:x1]
    if Ec.size == 0:
        return 0.0
    py, px = np.unravel_index(int(np.argmax(Ec)), Ec.shape)
    yc, xc = y0 + int(py), x0 + int(px)

    kern = prep["pool_phase"][it][isf]
    ry, rx = kern.shape[0] // 2, kern.shape[1] // 2
    ya, yb = max(0, yc - ry), min(H, yc + ry + 1)
    xa, xb = max(0, xc - rx), min(W, xc + rx + 1)

    g = kern[ya - (yc - ry): yb - (yc - ry), xa - (xc - rx): xb - (xc - rx)]
    sp = F["simple"][it, isf]
    s0p = sp[0, ya:yb, xa:xb].astype(np.float64)
    ap = np.abs(s0p + 1j * sp[1, ya:yb, xa:xb].astype(np.float64))
    ga = (g * ap).sum()
    if ga > _TINY:
        return min(float((g * np.abs(s0p)).sum() / ga), 1.0)
    return 0.0

def _compute_subbin(F, it, isf, y0, y1, x0, x1, yc, xc, prep, sf_arr):
    """A1 FIX: uses sf_arr[isf] instead of gain. Computes dtheta/dlogsf."""
    # Self-audit fix: clamp yc, xc to image bounds
    H, W = F["simple"].shape[3:]
    yc = max(0, min(H - 1, yc))
    xc = max(0, min(W - 1, xc))

    sx_px = P.GABOR_SIGMA_X_FRAC / max(float(sf_arr[isf]), _TINY)
    sy_px = sx_px / P.GABOR_ASPECT
    ry = int(round(1.5 * sy_px))
    rx = int(round(1.5 * sx_px))
    ya, yb = max(0, yc - ry), min(H, yc + ry + 1)
    xa, xb = max(0, xc - rx), min(W, xc + rx + 1)

    if yb - ya < 2 or xb - xa < 2:
        return 0.0, 0.0

    zw = (F["simple"][it, isf, 0, ya:yb, xa:xb].astype(np.float64) +
          1j * F["simple"][it, isf, 1, ya:yb, xa:xb].astype(np.float64))
    qr = np.sum(np.conj(zw[:-1, :]) * zw[1:, :])
    qc = np.sum(np.conj(zw[:, :-1]) * zw[:, 1:])
    if abs(qr) > _TINY and abs(qc) > _TINY:
        q = np.array([np.angle(qc), np.angle(qr)])
        k = prep["kvec"][it, isf]
        nq, nk = np.hypot(*q), np.hypot(*k)
        if nq > _TINY and nk > _TINY:
            uq, uk = complex(*q) / nq, complex(*k) / nk
            dtheta = 0.5 * float(np.angle(uq * uq * np.conj(uk * uk)))
            dlogsf = float(np.clip(np.log2(nq / nk), -1.0, 1.0))
            return dtheta, dlogsf
    return 0.0, 0.0

def _wrap_pi(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi

def _wrap_half_pi(angle):
    return (angle + math.pi / 2) % math.pi - math.pi / 2

def b1_region_signature(bank, F_lum, F_on, F_off, y0, y1, x0, x1,
                        lum_full, on_img, off_img, cy, cx, radius_px):
    """433-slot orientation-rich signature for one region window.

    All histograms are rolled to the luminance dominant peak (it_d, isf_d)
    so lum/ON/OFF/quadrant histograms share one cross-comparable frame.
    Returns (quantized_tuple, raw_stats_dict).
    """
    prep = _prepare_bank_b1(bank)
    th = np.asarray(bank.theta, dtype=np.float64)
    sf = np.asarray(bank.sf, dtype=np.float64)
    valid = prep["valid_sf"]
    nt_bins, nsf_bins = len(th), len(sf)
    H, W = F_lum["simple"].shape[3:]

    S = b1_schema(nt_bins, nsf_bins)
    # C2 fix: initialize to NaN so "never set" is distinguishable from
    # "measured zero." The quantization step maps NaN -> lo.
    st = dict.fromkeys([s[0] for s in S], float("nan"))

    # --- Luminance channel ---
    # [B18] Eg_local is precomputed once per image by compute_responses_b1.
    Eg_map_full = F_lum["Eg_local"]
    Eg = Eg_map_full[:, :, y0:y1, x0:x1].mean(axis=(2, 3)).astype(np.float64)

    masked_Eg = np.where(valid[None, :], Eg, -np.inf)
    it_d, isf_d = np.unravel_index(int(np.argmax(masked_Eg)), Eg.shape)

    st["E_peak"] = min(max(float(Eg[it_d, isf_d]), 0.0), 1.0)

    tot = Eg.sum()
    if tot > _TINY:
        raw = Eg.max() / (Eg.mean() + _TINY)
        st["energy_conc"] = max(0.0, min(1.0, float(
            (raw - 1.0) / (nt_bins * nsf_bins - 1.0 + _TINY))))

        sf_marg = Eg[it_d, :]
        if 0 < isf_d < nsf_bins - 1:
            neighbors = (sf_marg[isf_d - 1] + sf_marg[isf_d + 1]) / 2.0
            st["sf_peak_ratio"] = float(min(sf_marg[isf_d] / (neighbors + _TINY), 2.0))
            curvature = sf_marg[isf_d - 1] - 2 * sf_marg[isf_d] + sf_marg[isf_d + 1]
            st["sf_curvature"] = float(np.clip(curvature, -1.0, 1.0))
        else:
            st["sf_peak_ratio"] = 1.0

        # A7 FIX: 8-neighbor 2D peak test.
        # A2 NOTE: theta wraps (circular), sf clamps (not circular).
        # This asymmetry is intentional: sf has no bins beyond the bank's range.
        is_2d_peak = True
        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:
                if di == 0 and dj == 0:
                    continue
                it_nb = (it_d + di) % nt_bins
                isf_nb = isf_d + dj
                if 0 <= isf_nb < nsf_bins:
                    if Eg[it_nb, isf_nb] > Eg[it_d, isf_d]:
                        is_2d_peak = False
                        break
            if not is_2d_peak:
                break
        st["is_2d_peak"] = 1.0 if is_2d_peak else 0.0

    # Dominant peak spatial location
    Ec_d = F_lum["complex_local"][it_d, isf_d, y0:y1, x0:x1]
    py_d, px_d = np.unravel_index(int(np.argmax(Ec_d)), Ec_d.shape)
    yc_d, xc_d = y0 + int(py_d), x0 + int(px_d)

    # Main histograms (A12: ON/OFF rolled to it_d)
    hist_lum = _compute_histogram(Eg, it_d, isf_d, nt_bins, nsf_bins)
    for k, v in enumerate(hist_lum):
        st[f"hist_{k}"] = v

    Eg_on = F_on["Eg_local"][:, :, y0:y1, x0:x1].mean(axis=(2, 3)).astype(np.float64)
    it_on, isf_on = np.unravel_index(
        int(np.argmax(np.where(valid[None, :], Eg_on, -np.inf))), Eg_on.shape)
    # A1 FIX: Cross-comparable reference frame. All histograms roll to (it_d, isf_d).
    # ON/OFF/quadrant histograms describe energy distribution around the lum peak.
    # If ON energy is not at the lum peak, it appears in off-center bins.
    hist_on = _compute_histogram(Eg_on, it_d, isf_d, nt_bins, nsf_bins)
    for k, v in enumerate(hist_on):
        st[f"on_hist_{k}"] = v

    Eg_off = F_off["Eg_local"][:, :, y0:y1, x0:x1].mean(axis=(2, 3)).astype(np.float64)
    it_off, isf_off = np.unravel_index(
        int(np.argmax(np.where(valid[None, :], Eg_off, -np.inf))), Eg_off.shape)
    hist_off = _compute_histogram(Eg_off, it_d, isf_d, nt_bins, nsf_bins)  # A1 FIX
    for k, v in enumerate(hist_off):
        st[f"off_hist_{k}"] = v


    # --- Phase block (A8: no phase_mean emitted, used only as internal ref) ---
    ph_mean, ph_R, ph_skew = _compute_phase_stats(
        F_lum, it_d, isf_d, y0, y1, x0, x1, prep, location=(yc_d, xc_d))
    st["phase_R"] = ph_R
    st["phase_skew"] = ph_skew
    # NOTE: ph_mean is NOT stored. It is the internal reference for all diffs.

    # Marginal theta phase diffs + R (C2)
    # A5 NOTE: For nt <= 4, theta+2 and theta-2 alias. Not a bug for nt=12.
    for offset, name in [(1, "plus"), (-1, "minus"), (2, "plus2"), (-2, "minus2")]:
        it_nb = (it_d + offset) % nt_bins
        ph_nb, R_nb, _ = _compute_phase_stats(
            F_lum, it_nb, isf_d, y0, y1, x0, x1, prep, location=(yc_d, xc_d))
        st[f"phase_diff_theta_{name}"] = _wrap_pi(ph_nb - ph_mean)
        st[f"phase_R_theta_{name}"] = R_nb

    # Marginal sf phase diffs + R. Out-of-range sf neighbors -> NaN,
    # which quantizes to `lo`. See known-limitation note in the schema.
    for offset, name in [(1, "plus"), (-1, "minus"), (2, "plus2"), (-2, "minus2")]:
        isf_nb = isf_d + offset
        if 0 <= isf_nb < nsf_bins:
            ph_nb, R_nb, _ = _compute_phase_stats(
                F_lum, it_d, isf_nb, y0, y1, x0, x1, prep, location=(yc_d, xc_d))
            st[f"phase_diff_sf_{name}"] = _wrap_pi(ph_nb - ph_mean)
            st[f"phase_R_sf_{name}"] = R_nb
        else:
            st[f"phase_diff_sf_{name}"] = float("nan")
            st[f"phase_R_sf_{name}"] = float("nan")

    # C1: Diagonal joint phase diffs
    for dtheta_off, dsf, name in [
        (1, 1, "tp_sp"), (1, -1, "tp_sm"), (-1, 1, "tm_sp"), (-1, -1, "tm_sm")
    ]:
        it_nb = (it_d + dtheta_off) % nt_bins
        isf_nb = isf_d + dsf
        if 0 <= isf_nb < nsf_bins:
            ph_nb, _, _ = _compute_phase_stats(
                F_lum, it_nb, isf_nb, y0, y1, x0, x1, prep, location=(yc_d, xc_d))
            st[f"phase_diff_{name}"] = _wrap_pi(ph_nb - ph_mean)
        else:
            st[f"phase_diff_{name}"] = float("nan")

    # Phase gradients (differences, position-invariant)
    amp_win = F_lum["complex"][:, :, y0:y1, x0:x1]
    ph_win = F_lum["phase"][:, :, y0:y1, x0:x1]
    cos_pm = (amp_win * np.cos(ph_win)).mean(axis=(2, 3))
    sin_pm = (amp_win * np.sin(ph_win)).mean(axis=(2, 3))
    phase_map = np.arctan2(sin_pm, cos_pm)

    dph_th = np.diff(phase_map[:, isf_d])
    wgt_th = Eg[:, isf_d]
    if wgt_th[:-1].sum() > _TINY:
        st["phase_grad_theta"] = float(math.atan2(
            (wgt_th[:-1] * np.sin(dph_th)).sum(),
            (wgt_th[:-1] * np.cos(dph_th)).sum()))

    dph_sf = np.diff(phase_map[it_d, :])
    wgt_sf = Eg[it_d, :]
    if wgt_sf[:-1].sum() > _TINY:
        st["phase_grad_sf"] = float(math.atan2(
            (wgt_sf[:-1] * np.sin(dph_sf)).sum(),
            (wgt_sf[:-1] * np.cos(dph_sf)).sum()))

    # --- ON/OFF phase (A10 FIX: reference own peak) ---
    ph_on_peak, on_ph_R, on_ph_skew = _compute_phase_stats(
        F_on, it_on, isf_on, y0, y1, x0, x1, prep)
    st["on_phase_R"], st["on_phase_skew"] = on_ph_R, on_ph_skew

    ph_off_peak, off_ph_R, off_ph_skew = _compute_phase_stats(
        F_off, it_off, isf_off, y0, y1, x0, x1, prep)
    st["off_phase_R"], st["off_phase_skew"] = off_ph_R, off_ph_skew

    for offset, name in [(1, "plus"), (-1, "minus")]:
        it_nb_on = (it_on + offset) % nt_bins
        ph_nb_on, _, _ = _compute_phase_stats(F_on, it_nb_on, isf_on, y0, y1, x0, x1, prep)
        st[f"on_phase_diff_theta_{name}"] = _wrap_pi(ph_nb_on - ph_on_peak)

        it_nb_off = (it_off + offset) % nt_bins
        ph_nb_off, _, _ = _compute_phase_stats(F_off, it_nb_off, isf_off, y0, y1, x0, x1, prep)
        st[f"off_phase_diff_theta_{name}"] = _wrap_pi(ph_nb_off - ph_off_peak)

    # A6 FIX: use B1_PHASE_R_MIN from parameters
    ph_on_at_lum, on_R_at_lum, _ = _compute_phase_stats(
        F_on, it_d, isf_d, y0, y1, x0, x1, prep, location=(yc_d, xc_d))
    ph_off_at_lum, off_R_at_lum, _ = _compute_phase_stats(
        F_off, it_d, isf_d, y0, y1, x0, x1, prep, location=(yc_d, xc_d))
    if on_R_at_lum > P.B1_PHASE_R_MIN and off_R_at_lum > P.B1_PHASE_R_MIN:
        st["on_off_phase_diff"] = _wrap_pi(ph_on_at_lum - ph_off_at_lum)

    # Simple flags
    st["simple_flag"] = _compute_simple_flag(F_lum, it_d, isf_d, y0, y1, x0, x1, prep)
    st["on_simple_flag"] = _compute_simple_flag(F_on, it_on, isf_on, y0, y1, x0, x1, prep)
    st["off_simple_flag"] = _compute_simple_flag(F_off, it_off, isf_off, y0, y1, x0, x1, prep)


    # Sub-bin (A1 FIX: pass sf array)
    st["dtheta"], st["dlogsf"] = _compute_subbin(
        F_lum, it_d, isf_d, y0, y1, x0, x1, yc_d, xc_d, prep, sf)

    # Bug 1 fix: Compute ON/OFF sub-bin at their OWN spatial peaks,
    # not the luminance peak. Measuring at the lum peak yields noise
    # if the ON/OFF response is weak there.
    Ec_on = F_on["complex_local"][it_on, isf_on, y0:y1, x0:x1]
    py_on, px_on = np.unravel_index(int(np.argmax(Ec_on)), Ec_on.shape)
    yc_on, xc_on = y0 + int(py_on), x0 + int(px_on)
    st["on_dtheta"], st["on_dlogsf"] = _compute_subbin(
        F_on, it_on, isf_on, y0, y1, x0, x1, yc_on, xc_on, prep, sf)

    Ec_off = F_off["complex_local"][it_off, isf_off, y0:y1, x0:x1]
    py_off, px_off = np.unravel_index(int(np.argmax(Ec_off)), Ec_off.shape)
    yc_off, xc_off = y0 + int(py_off), x0 + int(px_off)
    st["off_dtheta"], st["off_dlogsf"] = _compute_subbin(
        F_off, it_off, isf_off, y0, y1, x0, x1, yc_off, xc_off, prep, sf)

    # Cross-scale phase
    valid_sf_indices = np.where(valid)[0]
    if len(valid_sf_indices) > 1:
        lowest_isf = valid_sf_indices[0]
        sp_low = F_lum["simple"][it_d, lowest_isf]
        sp_high = F_lum["simple"][it_d, isf_d]
        kern_d = prep["pool_phase"][it_d][isf_d]
        ry_dk, rx_dk = kern_d.shape[0] // 2, kern_d.shape[1] // 2
        ya_dk, yb_dk = max(0, yc_d - ry_dk), min(H, yc_d + ry_dk + 1)
        xa_dk, xb_dk = max(0, xc_d - rx_dk), min(W, xc_d + rx_dk + 1)
        g_d = kern_d[ya_dk - (yc_d - ry_dk): yb_dk - (yc_d - ry_dk),
                      xa_dk - (xc_d - rx_dk): xb_dk - (xc_d - rx_dk)]
        zp_low = (sp_low[0, ya_dk:yb_dk, xa_dk:xb_dk].astype(np.float64) +
                  1j * sp_low[1, ya_dk:yb_dk, xa_dk:xb_dk].astype(np.float64))
        zp_high = (sp_high[0, ya_dk:yb_dk, xa_dk:xb_dk].astype(np.float64) +
                   1j * sp_high[1, ya_dk:yb_dk, xa_dk:xb_dk].astype(np.float64))
        amp_low = np.abs(zp_low)
        ph_diff = np.angle(zp_low) - np.angle(zp_high)
        wgt_cs = g_d * amp_low
        wgt_cs_sum = wgt_cs.sum()
        if wgt_cs_sum > _TINY:
            st["cross_scale_phase"] = float(math.atan2(
                (wgt_cs * np.sin(ph_diff)).sum(),
                (wgt_cs * np.cos(ph_diff)).sum()))

    # --- Spatial sub-blocks ---
    ym = (y0 + y1) // 2
    xm = (x0 + x1) // 2
    quadrants = [(y0, ym, x0, xm), (y0, ym, xm, x1),
                 (ym, y1, x0, xm), (ym, y1, xm, x1)]
    sp_peaks_rel = []
    sp_phases_rel = []
    for q_idx, (qy0, qy1, qx0, qx1) in enumerate(quadrants):
        is_nonempty = (qy1 > qy0 and qx1 > qx0)
        st[f"sp_nonempty_{q_idx}"] = 1.0 if is_nonempty else 0.0

        if is_nonempty:
            Eg_q = Eg_map_full[:, :, qy0:qy1, qx0:qx1].mean(axis=(2, 3)).astype(np.float64)
            masked_q = np.where(valid[None, :], Eg_q, -np.inf)
            it_q, isf_q = np.unravel_index(int(np.argmax(masked_q)), Eg_q.shape)

            # A4 FIX: signed relative theta in [-pi/2, pi/2)
            sp_theta_rel = _wrap_half_pi(float(th[it_q]) - float(th[it_d]))
            sp_peaks_rel.append(sp_theta_rel)
            st[f"sp_theta_rel_{q_idx}"] = sp_theta_rel

            hist_q = _compute_histogram(Eg_q, it_d, isf_d, nt_bins, nsf_bins, n_sf_bins=3)  # A1 FIX
            for k, v in enumerate(hist_q):
                st[f"sp_hist_{q_idx}_{k}"] = v

            # Bug A fix: sp_phase_rel_q slot dropped to avoid emitting sub-pixel drift.
            # However, we MUST compute the carrier-advance-corrected relative phase
            # internally for the pairwise diffs, otherwise sp_phase_diff_* loses
            # structural stability and becomes sensitive to exact quadrant peak offsets.
            sp_ph, sp_R, _ = _compute_phase_stats(F_lum, it_q, isf_q, qy0, qy1, qx0, qx1, prep)
            Ec_q = F_lum["complex_local"][it_q, isf_q, qy0:qy1, qx0:qx1]
            py_q, px_q = np.unravel_index(int(np.argmax(Ec_q)), Ec_q.shape)
            yc_q, xc_q = qy0 + int(py_q), qx0 + int(px_q)
            kv = prep["kvec"][it_q, isf_q]  # (col, row)
            carrier_advance = kv[0] * (xc_q - xc_d) + kv[1] * (yc_q - yc_d)
            sp_phase_rel = _wrap_pi(sp_ph - ph_mean - carrier_advance)
            sp_phases_rel.append(sp_phase_rel)
            st[f"sp_R_{q_idx}"] = sp_R

            # Sub-bin at quadrant peak.
            st[f"sp_dtheta_{q_idx}"], st[f"sp_dlogsf_{q_idx}"] = _compute_subbin(
                F_lum, it_q, isf_q, qy0, qy1, qx0, qx1, yc_q, xc_q, prep, sf)
        else:
            sp_peaks_rel.append(float("nan"))
            sp_phases_rel.append(float("nan"))


    # C3: Quadrant phase differences
    if len(sp_phases_rel) >= 4:
        pairs = [(0, 1, "01"), (2, 3, "23"), (0, 2, "02"), (1, 3, "13")]
        for a, b, name in pairs:
            if np.isfinite(sp_phases_rel[a]) and np.isfinite(sp_phases_rel[b]):
                st[f"sp_phase_diff_{name}"] = _wrap_pi(sp_phases_rel[a] - sp_phases_rel[b])
            else:
                st[f"sp_phase_diff_{name}"] = float("nan")

    # Cross-quadrant theta diffs (A4/B6 FIX: signed, proper wrap)
    if len(sp_peaks_rel) >= 4:
        for a, b, name in [(0, 1, "01"), (2, 3, "23")]:
            if np.isfinite(sp_peaks_rel[a]) and np.isfinite(sp_peaks_rel[b]):
                st[f"sp_theta_diff_{name}"] = _wrap_half_pi(sp_peaks_rel[a] - sp_peaks_rel[b])
            else:
                st[f"sp_theta_diff_{name}"] = float("nan")

    # --- Luminance & Surround ---
    lum_win = lum_full[y0:y1, x0:x1]
    mean_lum = float(lum_win.mean())
    std_lum = float(lum_win.std())
    st["region_lum_mean"] = mean_lum
    st["region_lum_rms"] = float(std_lum / math.sqrt(mean_lum**2 + std_lum**2 + _TINY))

    yy_img, xx_img = np.ogrid[0:H, 0:W]
    dist_img = np.sqrt((xx_img - cx)**2 + (yy_img - cy)**2)
    surround_mask = (dist_img >= 1.5 * radius_px) & (dist_img <= 2.5 * radius_px)
    if surround_mask.any():
        Eg_sur = (Eg_map_full * surround_mask[None, None, :, :]).sum(axis=(2, 3))
        tot_sur = Eg_sur.sum()
        if tot_sur > _TINY:
            Ev_sur = Eg_sur * valid[None, :]
            c_th = (Ev_sur.sum(axis=1) * np.cos(2 * th)).sum()
            s_th = (Ev_sur.sum(axis=1) * np.sin(2 * th)).sum()
            st["surround_theta"] = (0.5 * math.atan2(s_th, c_th)) % math.pi
            st["surround_theta_conc"] = min(math.hypot(c_th, s_th) / tot_sur, 1.0)
            msf = Ev_sur.sum(axis=0)[valid]
            lsf = np.log2(sf[valid])
            mu = float((msf * lsf).sum() / (msf.sum() + _TINY))
            st["surround_logsf_mean"] = mu
            st["surround_logsf_std"] = float(math.sqrt(
                (msf * (lsf - mu)**2).sum() / (msf.sum() + _TINY)))

            sur_hist_2d = np.zeros((nt_bins, 2))
            lsf_all = np.log2(sf)
            sf_mid = float(np.median(lsf_all[valid]))
            for it_i in range(nt_bins):
                for isf_i in range(nsf_bins):
                    if valid[isf_i]:
                        sf_bin = 0 if lsf_all[isf_i] < sf_mid else 1
                        sur_hist_2d[it_i, sf_bin] += Ev_sur[it_i, isf_i]
            sur_hist_flat = sur_hist_2d.flatten()
            norm = np.linalg.norm(sur_hist_flat)
            if norm > _TINY:
                sur_hist_flat /= norm
            sur_hist_flat = np.minimum(sur_hist_flat, float(P.B1_HIST_CLAMP))
            norm = np.linalg.norm(sur_hist_flat)
            if norm > _TINY:
                sur_hist_flat /= norm
            for k in range(nt_bins * 2):
                st[f"surround_hist_{k}"] = float(min(max(sur_hist_flat[k], 0.0), 1.0))

        st["surround_lum_mean"] = float(lum_full[surround_mask].mean())
        st["lum_mean_diff"] = float(st["region_lum_mean"] - st["surround_lum_mean"])
        st["surround_on_mean"] = float(on_img[surround_mask].mean())
        st["surround_off_mean"] = float(off_img[surround_mask].mean())

    # Boundary-interior ratio
    h_win = y1 - y0
    w_win = x1 - x0
    if h_win > 4 and w_win > 4:
        ring = max(1, int(0.1 * min(h_win, w_win)))
        boundary_mask = np.zeros((h_win, w_win), dtype=bool)
        boundary_mask[:ring, :] = True
        boundary_mask[-ring:, :] = True
        boundary_mask[:, :ring] = True
        boundary_mask[:, -ring:] = True
        interior_mask = ~boundary_mask
        E_win = Eg_map_full[:, :, y0:y1, x0:x1].sum(axis=(0, 1))
        boundary_energy = float(E_win[boundary_mask].sum())
        interior_energy = float(E_win[interior_mask].sum())
        if interior_energy > _TINY:
            st["boundary_interior_ratio"] = float(
                min(boundary_energy / (interior_energy + _TINY), 1.0))

    # Quantize and clamp
    vals = [st[s[0]] for s in S]
    out = []
    for v, (_, lo, hi, per, _) in zip(vals, S):
        if not np.isfinite(v):
            # [O1] ABSENT, NOT THE MINIMUM.  The slot was never measured
            # (an out-of-range spatial-frequency neighbour, an empty
            # quadrant, a phase reference that does not exist).  Writing
            # the slot's minimum asserts a measurement that was not made,
            # and the reader then compares two unrelated regions as if
            # they had both been measured at the bottom of the axis.
            # The ABSENT marker is skipped by the similarity kernel
            # (core/types.py): no information, no distance, no weight.
            out.append(ABSENT)
            continue
        if per:
            v = min(lo + ((v - lo) % per), hi)
        out.append(float(min(max(v, lo), hi)))

    # [O3] ORIENTATION_RICH graded population: the window's own DISTRIBUTION
    # over (theta, sf), not a tuning bump or the per-cell scalars the bins
    # were measured on.  Computed from the complex Gabor responses in the
    # window; the axis_similarity kernel compares the SHAPE of two windows'
    # content.  Empty (zero energy) -> () so the signature keeps its bins
    # fallback rather than claiming a uniform distribution it did not see.
    win_energy = np.abs(F_lum["complex_local"][:, :, y0:y1, x0:x1]).astype(np.float64)
    raw_energy = float(win_energy.sum())
    if raw_energy <= _TINY:
        population = ()
    else:
        total_energy = raw_energy
        theta_marginal = win_energy.sum(axis=(1, 2, 3)) / total_energy   # (nt,)
        sf_marginal  = win_energy.sum(axis=(0, 2, 3)) / total_energy       # (nsf,)
        joint        = win_energy.sum(axis=(2, 3)) / total_energy           # (nt, nsf)
        population = (
            tuple(float(v) for v in theta_marginal),
            tuple(float(v) for v in sf_marginal),
            tuple(float(v) for v in joint.reshape(-1)),
        )

    return tuple(out), population, st



# [ITEM 4] Moved verbatim from perception/contours.py (thin-shim split; nothing deleted).
from scipy.ndimage import maximum_filter  # noqa: E402
from typing import Any, List, Tuple  # noqa: E402
from core.hashing import clamp  # noqa: E402,F401

def _region_energy_extent(total: np.ndarray) -> float:
    """The radius that holds HALF of a 2-D energy map's MASS, in pixels.

    The structure's own scale: the half-mass radius of the region's energy.
    It is what a spatial statistic should be normalised BY, because it is a
    property of the structure rather than of the frame it was measured in.

    The map is SIGNED (a Gabor complex response can be negative), so the
    mass is computed on the MAGNITUDE.
    """
    mag = np.abs(total)
    s = float(mag.sum())
    if s <= 0.0:
        return 0.0
    w = mag / s
    yy, xx = np.mgrid[0:total.shape[0], 0:total.shape[1]]
    my = float((w * yy).sum())
    mx = float((w * xx).sum())
    d = np.hypot(yy - my, xx - mx)
    flat_d = d.ravel()
    order = np.argsort(flat_d, axis=None)
    cum = np.cumsum(w.ravel()[order])
    i = int(np.searchsorted(cum, 0.5))
    i = min(max(i, 0), len(cum) - 1)
    return float(flat_d[order][i])


def _compute_coarseness(window):
    """The dominant spatial period of a region's texture, relative to the
    region's OWN extent.

    [O1] NORMALISED BY THE STRUCTURE'S SCALE.  The old normalisation
    divided the spectral peak's index radius by the PADDED plane's
    half-diagonal.  The padding is the next power of two of the window, so
    that divisor is a STEP FUNCTION of the window size: the same texture
    scored differently on either side of a power-of-two boundary, and the
    value was a property of the frame rather than of the structure.

    What it measures now: the dominant spatial PERIOD of the region's
    energy (the SPECTRAL CENTROID's period, in pixels) over the region's
    own half-extent (the radius holding half its energy mass).  A texture
    whose period is half the region's radius scores 1.0; a fine texture
    scores near 0.  Scale-free, padding-free, and it says what it is.

    The centroid is used rather than the spectral PEAK because the peak of
    a flat (noise-like) spectrum is a random frequency, which made the old
    statistic unstable exactly where it mattered most.
    """
    if window.size == 0:
        return 0.0
    agg = window.sum(axis=0)
    total = agg.sum(axis=0)
    h, w = total.shape
    hp = 1 << (h - 1).bit_length()
    wp = 1 << (w - 1).bit_length()
    padded = np.zeros((hp, wp), dtype=np.float32)
    padded[:h, :w] = total
    spec = np.abs(np.fft.fft2(padded))
    spec = np.fft.fftshift(spec)
    cy, cx = hp // 2, wp // 2
    yy, xx = np.mgrid[0:hp, 0:wp]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    spec[r < 2.0] = 0.0
    # The dominant frequency in CYCLES PER SAMPLE: the sample spacing is
    # unchanged by the padding, so this is exact.  The centroid is the
    # energy-weighted mean frequency.
    fy = np.abs(yy - cy) / float(hp)
    fx = np.abs(xx - cx) / float(wp)
    f = np.hypot(fy, fx)
    tot = float(spec.sum())
    if tot <= 1e-12:
        return 0.0
    f_centroid = float((spec * f).sum() / tot)
    if f_centroid <= 1e-9:
        return 0.0
    period_px = 1.0 / f_centroid
    extent = _region_energy_extent(total)
    if extent <= 1e-9:
        return 0.0
    return float(min(1.0, max(0.0, period_px / extent)))

#: [Part 4] _regularity_periodicity DELETED (L5c: rated tabby
#: fur 0.99 periodic; sole production consumer was the deleted
#: runner._freeze_median_reg guard). _REG_TROUGH/_REG_PEAK_MIN
#: constants went with it.
def _compute_regularity(window):
    """How PERIODIC a region's response is: the peak of its NORMALISED
    autocorrelation.

    [O1] NORMALISED BY THE STRUCTURE'S SCALE.  The old statistic was the
    peak-to-mean ratio of an UNNORMALISED autocorrelation divided by a
    bare 10.0.  The autocorrelation's scale depends on the window's sample
    count, so the same texture scored differently in a bigger window, and
    the 10.0 said nothing about why.

    What it measures now: the autocorrelation divided by its own DC term
    (so it is a CORRELATION, in [-1, 1], independent of the window's size
    and of the response's amplitude), and its peak outside the DC
    neighbourhood.  A periodic texture drives the correlation towards 1 at
    its period; white noise leaves it at the noise floor (a few 1/sqrt(N));
    a smooth blob leaves it near 0.  Scale-free, and it says what it is.
    """
    if window.size == 0:
        return 0.0
    agg = window.sum(axis=(0, 1))
    h, w = agg.shape
    hp = 1 << (h - 1).bit_length()
    wp = 1 << (w - 1).bit_length()
    padded = np.zeros((hp, wp), dtype=np.float32)
    padded[:h, :w] = agg
    f = np.fft.fft2(padded)
    ac = np.abs(np.fft.ifft2(f * np.conj(f)))
    ac = np.fft.fftshift(ac)
    cy, cx = hp // 2, wp // 2
    dc = float(ac[cy, cx])
    if dc <= 1e-12:
        return 0.0
    ac_wo = ac.copy()
    ac_wo[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3] = 0.0
    peak = float(ac_wo.max()) / dc
    return float(min(1.0, max(0.0, peak)))

def _autocorr_peak(energy: np.ndarray, carrier_theta: float) -> Tuple[float, float, float]:
    """(peak, period_norm, rel_dir) of the first non-DC autocorrelation peak.
    rel_dir is measured from the BAR's long axis (carrier_theta IS the bar
    axis per filters._gabor_kernel): 1.0 = lag ALONG the bars, 0.0 = lag
    ACROSS the bars.
    """
    H, W = energy.shape
    e = energy - energy.mean()
    var = float((e * e).sum())
    if var < 1e-12:
        return 0.0, 0.0, 0.0
    F = np.fft.rfft2(e, s=(2 * H, 2 * W))
    ac = np.fft.fftshift(np.fft.irfft2(F * np.conj(F), s=(2 * H, 2 * W)))
    cy, cx = H, W
    ac = ac[cy - H // 2:cy + H // 2 + 1, cx - W // 2:cx + W // 2 + 1]
    yy, xx = np.mgrid[-(H // 2):H // 2 + 1, -(W // 2):W // 2 + 1]
    overlap = (H - np.abs(yy)) * (W - np.abs(xx))
    ac = ac * (H * W) / np.maximum(overlap, 1) / var
    c = (H // 2, W // 2)
    r_dist = np.hypot(yy, xx)
    dc_mask = r_dist <= 2.5
    cand = (ac == maximum_filter(ac, size=3)) & (~dc_mask) & (ac > 0.2)
    if not cand.any():
        return 0.0, 0.0, 0.0
    py, px = np.unravel_index(
        int(np.argmax(np.where(cand, ac, -np.inf))), ac.shape
    )
    dy, dx = py - c[0], px - c[1]
    max_dist = math.hypot(*c) + 1e-9
    mag = math.hypot(dy, dx) / max_dist
    bar_theta = carrier_theta
    rel = abs(math.cos(math.atan2(dy, dx) - bar_theta))
    return (
        clamp(float(ac[py, px]), 0.0, 1.0),
        clamp(mag, 0.0, 1.0),
        clamp(rel, 0.0, 1.0),
    )

def _window_distributions(gabor_window: np.ndarray):
    """The window's DISTRIBUTION over orientation and scale.

    [O3] The per-cell scalars are measured on `complex_local`; the class'
    graded population must carry the window's CONTENT, not a second copy of
    the same scalar.  These are the theta marginal, the sf marginal and the
    joint (theta, sf) distribution, all normalised by the window's total
    energy (the same normaliser the globals below use, so the population and
    the global slots describe the same measurement).
    """
    tot_energy = float(gabor_window.sum()) + 1e-9
    p_theta = gabor_window.sum(axis=(1, 2, 3)) / tot_energy
    p_sf = gabor_window.sum(axis=(0, 2, 3)) / tot_energy
    joint_p = gabor_window.sum(axis=(2, 3)) / tot_energy
    return p_theta, p_sf, joint_p


def texture_rich_population(
    complex_local: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    centre: Optional[Tuple[float, float]] = None,
) -> Tuple[Tuple[float, ...], ...]:
    """[O3] TEXTURE_RICH's graded population, from the window's distribution.

    Returns (theta marginal, sf marginal, joint theta x sf), or () when the
    window carries no energy at all: a zero total is NO MEASUREMENT, so the
    signature keeps its bins fallback rather than claiming a uniform
    distribution it did not observe.  The axis layout is
    `b4_population_axes(nt, nsf)` / POPULATION_AXES[TEXTURE_RICH_{nt}_{nsf}].

    [M57 / 3.10] `centre=(cx, cy)` weights the window by a GAUSSIAN centred on the node's own
    sub-pixel position, with the window's own half width as its sigma.  Without it the
    distribution is the window's flat mean, and a window that spans a boundary reports the mean
    of two materials as one material.  With it the distribution is the material AT the node: the
    centre pixel counts ~4x the corner of the box.  `centre=None` is the old flat mean.
    """
    win = complex_local[:, :, y0:y1, x0:x1].astype(np.float64)
    if win.size == 0 or float(win.sum()) <= 1e-12:
        return ()
    if centre is not None:
        hh, ww = win.shape[2], win.shape[3]
        cy = float(centre[1]) - float(y0)
        cx = float(centre[0]) - float(x0)
        if 0.0 <= cy <= hh - 1 or 0.0 <= cx <= ww - 1:
            sig = max(1.0, 0.5 * min(hh, ww))
            yy, xx = np.mgrid[0:hh, 0:ww]
            g = np.exp(-0.5 * (((yy - cy) / sig) ** 2 + ((xx - cx) / sig) ** 2))
            if float(g.sum()) > 1e-12:
                win = win * g[None, None, :, :]
                if float(win.sum()) <= 1e-12:
                    return ()
    p_theta, p_sf, joint_p = _window_distributions(win)
    return (
        tuple(float(v) for v in p_theta),
        tuple(float(v) for v in p_sf),
        tuple(float(v) for v in joint_p.reshape(-1)),
    )


def compute_texture_rich(
    complex_local: np.ndarray,
    bank_theta: np.ndarray,
    bank_sf: np.ndarray,
    lum_mean: float,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
) -> Tuple[float, ...]:
    """Compute second-order texture statistics from V1 pooled complex energy."""
    nt, nsf, H_full, W_full = complex_local.shape
    H = y1 - y0
    W = x1 - x0

    gabor_window = complex_local[:, :, y0:y1, x0:x1].astype(np.float64)
    slots: List[float] = []

    log_sf = np.log2(bank_sf + 1e-9)
    log_sf_norm = (log_sf - log_sf.min()) / (log_sf.max() - log_sf.min() + 1e-9)

    n_significant_cells = 0  # [O3] gate on more than one statistic
    for it in range(nt):
        carrier_theta = float(bank_theta[it])
        for isf in range(nsf):
            energy = gabor_window[it, isf]
            if float(energy.sum()) < 1e-9:
                # [O1] ABSENT, NOT ZERO.  The cell carries no energy at
                # all, so the autocorrelation was never computed: writing
                # 0.0 asserts "the autocorrelation peak is at zero".
                slots.extend([ABSENT, ABSENT, ABSENT])
                continue
            pk, period_norm, rel_dir = _autocorr_peak(energy, carrier_theta)
            slots.extend([pk, period_norm, rel_dir])
            if pk > 0.15:
                # A cell contributes to texture only if it carries a real
                # periodic peak (pk > 0.15).  A single spurious cell must
                # not be able to manufacture "texture" on its own.
                n_significant_cells += 1

    for it in range(nt):
        it_next = (it + 1) % nt
        for isf in range(nsf):
            e1 = gabor_window[it, isf]
            e2 = gabor_window[it_next, isf]
            s1 = float(e1.sum())
            s2 = float(e2.sum())
            if s1 < 1e-9 or s2 < 1e-9:
                # [O1] ABSENT, NOT ZERO -- the covariance was never computed.
                slots.append(ABSENT)
                continue
            e1_n = e1 / (s1 + 1e-9)
            e2_n = e2 / (s2 + 1e-9)
            raw_overlap = float(np.sum(e1_n * e2_n))
            hhi_e1 = float((e1_n ** 2).sum())
            hhi_e2 = float((e2_n ** 2).sum())
            max_overlap = math.sqrt(hhi_e1 * hhi_e2)
            cross_corr = raw_overlap / (max_overlap + 1e-9) if max_overlap > 1e-9 else 0.0
            slots.append(clamp(cross_corr, 0.0, 1.0))

    tot_energy = float(gabor_window.sum()) + 1e-9

    p_theta, p_sf, joint_p = _window_distributions(gabor_window)
    orient_conc = float((p_theta ** 2).sum())

    sf_centroid = float(np.sum(p_sf * log_sf_norm))

    # [M36/AUDIT-A4] ROUGHNESS IS THE NORMALISED ENTROPY of the joint
    # (theta, sf) distribution, H(p)/log N in [0, 1]: 1.0 = the energy
    # is spread over every orientation and scale, 0.0 = one cell holds
    # it all.  (The shipped var(p)*100 had no reference: a uniform
    # distribution over a 40-cell grid already scored 2.4 and clipped,
    # pinning 17.2% of the shipped cell at exactly 1.0.)
    _jp = np.asarray(joint_p, dtype=np.float64).ravel()
    _n_cells = int(_jp.size)
    _jp = _jp[_jp > 0.0]
    if _n_cells <= 1 or _jp.size <= 1:
        roughness_slot = 0.0
    else:
        _tot = float(_jp.sum())
        if _tot > 0.0:
            _jp = _jp / _tot
        roughness_slot = clamp(
            float(-(_jp * np.log(_jp)).sum()) / math.log(float(_n_cells)),
            0.0, 1.0)

    # [M36/AUDIT-A5] CONTRAST IS AN ENERGY DENSITY, NOT AN ENERGY TOTAL.
    # `tot_energy / (tot_energy + lum_mean)` compares a SUM over the window's
    # cells with a per-pixel luminance, so once the Gabor energy passes a few
    # hundred the ratio pins at 1.  Measured on the shipped cell: of the 256
    # windows, 202 scored exactly ABSENT and the other 54 all fell in
    # [0.99894, 0.99999] -- the slot had TWO values.  ON, the energy is
    # normalised by the window's pixel count first, so the ratio compares
    # like with like and keeps its range.
    # [Audit] energy DENSITY: tot_energy sums the whole
    # (nt, nsf, H_win, W_win) bank, so divide by the window's pixel
    # count (NOT by nt*nsf -- this is a summed-across-channels density).
    _e_dens = tot_energy / max(1, (y1 - y0) * (x1 - x0))
    contrast_energy = _e_dens / (_e_dens + max(0.0, float(lum_mean)) + 1e-6)
    # [O3] GATE ON MORE THAN ONE STATISTIC.  Texture is only emitted when
    # at least two cells show a significant periodic peak; a single cell
    # (noise, one edge, one bar) must not manufacture "texture" on its own.
    contrast_slot = (ABSENT if n_significant_cells < 2
                     else clamp(contrast_energy, 0.0, 1.0))
    slots.extend([
        clamp(orient_conc, 0.0, 1.0),
        clamp(sf_centroid, 0.0, 1.0),
        roughness_slot,
        contrast_slot,
    ])
    return tuple(slots)

def texture_richness(det: Any) -> float:
    """Texture richness accessor for figure-ground and surface grouping."""
    if det is None:
        return 0.0
    sig = getattr(det, "sigma", None)
    if sig is None:
        return 0.0
    q, c = sig.quantized, sig.class_

    def _measured(v: Any) -> Optional[float]:
        # [Audit] ABSENT (<= -1e8) and non-finite slots are NOT
        # measurements: the arithmetic below would turn ABSENT into a
        # large-|richness| fabrication.  Unmeasured reads 0.0.
        try:
            _f = float(v)
        except (TypeError, ValueError):
            return None
        return _f if (math.isfinite(_f) and _f > -1e8) else None

    if c.startswith("TEXTURE_RICH_") and len(q) >= 4:
        _rough = _measured(q[-2])
        _conc = _measured(q[-4])
        _contrast = _measured(q[-1])
        if _rough is None or _conc is None or _contrast is None:
            return 0.0
        return float(_rough) * (1.0 - float(_conc))
    if len(q) >= 2:
        _a = _measured(q[0])
        _b = _measured(q[1])
        if _a is None or _b is None:
            return 0.0
        return (_a / 7.0) * (1.0 - _b / 7.0)
    return 0.0

```

### `concept_graph.py:39-269` — class `ConceptGraph`

```python
class ConceptGraph:
    """Store image pattern nodes, first-written geometry, and Binder edges."""

    def __init__(self) -> None:
        self._pattern_node_id_by_key: dict[tuple[str, bytes], int] = {}
        self._pattern_node_key_by_id: dict[int, tuple[str, bytes]] = {}
        self._pattern_node_signature: dict[int, TypedSignature] = {}
        self._pattern_node_population_count: dict[int, int] = {}
        self._pattern_node_anchor: dict[int, Any] = {}
        self._pattern_node_position: dict[int, tuple[float, float]] = {}

        self.edges: dict[tuple[int, int, EdgeType], Edge] = {}
        self._outgoing: dict[int, set[tuple[int, EdgeType]]] = defaultdict(set)
        self._incoming: dict[int, set[tuple[int, EdgeType]]] = defaultdict(set)
        # Canonical adjacency order is independent of weights and parameters.
        self._topo_version = 0
        self._out_cache: dict[int, tuple[int, list[Edge]]] = {}
        self._in_cache: dict[int, tuple[int, list[Edge]]] = {}

    def get_or_create_pattern_node(
        self,
        lens_type: str,
        signature_hash: bytes,
        signature: TypedSignature | None = None,
    ) -> int:
        key = (lens_type, signature_hash)
        nid = self._pattern_node_id_by_key.get(key)
        if nid is not None:
            if signature is not None:
                self._accumulate_pattern_population(nid, signature)
            return nid
        nid = len(self._pattern_node_id_by_key)
        self._pattern_node_id_by_key[key] = nid
        self._pattern_node_key_by_id[nid] = key
        if signature is not None:
            self._pattern_node_signature[nid] = signature
        return nid

    def _accumulate_pattern_population(self, nid: int, signature: TypedSignature) -> None:
        """Fold one writer's graded population into the node's posterior.

        The node's BINS are first-write-wins (the identity); the population
        is the running mean over the writers, so a pattern that many
        observations agree on reads differently from one a single writer
        asserted. Deterministic and order-independent in the limit: the mean
        of the same set of writers is the same vector whatever order they
        arrive in.
        """
        prev = self._pattern_node_signature.get(nid)
        if prev is None:
            self._pattern_node_signature[nid] = signature
            self._pattern_node_population_count[nid] = 1
            return
        pop = getattr(signature, "population", None)
        if not pop:
            return
        axes = get_population_axes(getattr(prev, "class_", "") or "")
        if axes is None:
            return
        n_prev = float(self._pattern_node_population_count.get(nid, 1))
        merged = merge_populations(getattr(prev, "population", ()) or (),
                                   n_prev, pop, 1.0, axes)
        if not merged:
            return
        self._pattern_node_signature[nid] = replace(
            prev, population=merged)
        self._pattern_node_population_count[nid] = int(n_prev) + 1

    def get_pattern_node_signature(self, nid: int) -> tuple[str, bytes] | None:
        return self._pattern_node_key_by_id.get(nid)

    def get_pattern_node_full_signature(self, nid: int) -> TypedSignature | None:
        return self._pattern_node_signature.get(nid)

    def note_pattern_node_anchor(self, nid: int, anchor: Any) -> None:
        """Record the anchor that first wrote this node."""
        self._pattern_node_anchor.setdefault(nid, anchor)

    def pattern_node_anchor_map(self) -> dict[int, Any]:
        return dict(self._pattern_node_anchor)

    def note_pattern_node_position(self, nid: int, position: Any) -> None:
        """Keep the first available image position for the node."""
        if nid not in self._pattern_node_position and position is not None and len(position) >= 2:
            self._pattern_node_position[nid] = (float(position[0]), float(position[1]))

    def pattern_node_position_map(self) -> dict[int, tuple[float, float]]:
        return dict(self._pattern_node_position)

    def pattern_node_position(self, nid: int) -> tuple[float, float] | None:
        return self._pattern_node_position.get(nid)

    def upsert_edge(
        self,
        src: int,
        dst: int,
        edge_type: EdgeType,
        signal: float,
        t: int,
        params: EdgeParams | EdgeParamsMixture | None = None,
    ) -> None:
        """Binder write path. Records the raw signal for this step; the
        weight EMA is applied by step_28_update_edges.

        Self-loop guard (§3.4): only SELF_BINDER_TYPES may have src == dst.
        """
        if src == dst and edge_type not in SELF_BINDER_TYPES:
            return
        key = (src, dst, edge_type)
        edge = self.edges.get(key)
        if edge is None:
            self.edges[key] = Edge(
                parent=src,
                child=dst,
                weight=0.0,
                edge_type=edge_type,
                pending_signal=signal,
                observed_at=t,
                initialized=False,
                params=params,
            )
            self._outgoing[src].add((dst, edge_type))
            self._incoming[dst].add((src, edge_type))
            self._topo_version += 1
        else:
            prev_t = edge.observed_at  # Capture previous observation step before update
            if edge.observed_at == t:
                edge.pending_signal = max(edge.pending_signal, signal)
            else:
                edge.pending_signal = signal
            edge.observed_at = t

            # [S3] Accumulate multimodal parameter distributions decaying strictly by time
            if params is not None:
                cur = edge.params
                if cur is None:
                    edge.params = params
                elif isinstance(cur, EdgeParamsMixture):
                    if isinstance(params, EdgeParamsMixture):
                        for p, m in zip(params.protos, params.mass):
                            cur.observe(p, t, weight=m * signal)
                    else:
                        cur.observe(params, t, weight=signal)
                elif isinstance(cur, EdgeParams):
                    mix = EdgeParamsMixture.from_point(cur, prev_t)
                    if isinstance(params, EdgeParamsMixture):
                        for p, m in zip(params.protos, params.mass):
                            mix.observe(p, t, weight=m * signal)
                    else:
                        mix.observe(params, t, weight=signal)
                    edge.params = mix

    def get_outgoing_edges(
        self, src: int, edge_type: EdgeType | None = None
    ) -> list[Edge]:
        cached = self._out_cache.get(src)
        if cached is None or cached[0] != self._topo_version:
            out = []
            for dst, et in self._outgoing.get(src, set()):
                e = self.edges.get((src, dst, et))
                if e is not None:
                    out.append(e)
            # [DETERMINISM §9] canonical order (see _topo_version note):
            # EdgeType hashes by Enum _name_ (a str), so raw set iteration
            # is PYTHONHASHSEED-randomized; every consumer must see ONE
            # order. Cached; rebuilt only on topology change.
            out.sort(key=lambda e: (e.child, e.edge_type.value))
            self._out_cache[src] = (self._topo_version, out)
        else:
            out = cached[1]
        if edge_type is None:
            return list(out)
        return [e for e in out if e.edge_type == edge_type]

    def get_incoming_edges(
        self, dst: int, edge_type: EdgeType | None = None
    ) -> list[Edge]:
        cached = self._in_cache.get(dst)
        if cached is None or cached[0] != self._topo_version:
            out = []
            for src, et in self._incoming.get(dst, set()):
                e = self.edges.get((src, dst, et))
                if e is not None:
                    out.append(e)
            # [DETERMINISM §9] canonical order; cached (see _topo_version).
            out.sort(key=lambda e: (e.parent, e.edge_type.value))
            self._in_cache[dst] = (self._topo_version, out)
        else:
            out = cached[1]
        if edge_type is None:
            return list(out)
        return [e for e in out if e.edge_type == edge_type]

    def _remove_edge(self, key: tuple[int, int, EdgeType]) -> None:
        e = self.edges.pop(key, None)
        if e is None:
            return
        self._topo_version += 1
        s = self._outgoing.get(e.parent)
        if s is not None:
            s.discard((e.child, e.edge_type))
            if not s:
                self._outgoing.pop(e.parent, None)
        s = self._incoming.get(e.child)
        if s is not None:
            s.discard((e.parent, e.edge_type))
            if not s:
                self._incoming.pop(e.child, None)

    def step_28_update_edges(self, t: int) -> None:
        """Commit Binder observations for t and age unobserved edges."""
        beta_edge = P.BETA_W
        to_remove = []
        for key, edge in self.edges.items():
            observed = edge.observed_at == t
            edge.inactive_time = 0 if observed else edge.inactive_time + 1
            signal = edge.pending_signal if observed else 0.0
            if signal < 0.0:
                signal = 0.0
            elif signal > 1.0:
                signal = 1.0
            if not edge.initialized:
                edge.weight = signal
                edge.initialized = True
            else:
                edge.weight = beta_edge * edge.weight + (1.0 - beta_edge) * signal
            if edge.inactive_time >= P.TAU_EDGE_INACTIVE:
                to_remove.append(key)

        for key in to_remove:
            self._remove_edge(key)
```

### `core/digests.py:20-27` — def `settings_digest`

```python
def settings_digest() -> str:
    """Hash the current values of the declared live production parameters."""
    import parameters as P
    from parameters import _text

    names = sorted(name for name in vars(_text) if name.isupper() and not name.startswith("_"))
    values = tuple((name, getattr(P, name)) for name in names)
    return hashlib.sha256(repr(values).encode()).hexdigest()
```

### `core/digests.py:9-17` — def `source_digest`

```python
def source_digest(root: Path, names: Iterable[str]) -> str:
    """Hash relative paths and normalized file contents in a stable order."""
    h = hashlib.sha256()
    for name in sorted(names):
        path = root / name
        data = path.read_bytes() if path.is_file() else b"<missing>"
        h.update(name.encode() + b"\0")
        h.update(hashlib.sha256(data.replace(b"\r\n", b"\n")).digest())
    return h.hexdigest()
```

### `core/graph_types.py:18-77` — class `Subgraph`

```python
class Subgraph:
    """Minimal structural representation for prediction scoping and
    containment. Kept in this module so prediction does not depend on
    mapper/consolidator structures before they exist."""

    nodes: FrozenSet[int] = field(default_factory=frozenset)
    edges: FrozenSet[Tuple[int, int, EdgeType]] = field(default_factory=frozenset)

    # [C1] Optional per-edge structural arrangement parameters.
    # Excluded from __eq__ so Subgraph equality still compares only
    # structural content.
    edge_params: Dict[Tuple[int, int, EdgeType], EdgeParams] = field(
        default_factory=dict, compare=False
    )

    # [v32 CONTENT TIER] Optional edge weights for content-tier pooling:
    # records how many instance edges collapsed into each content edge.
    # Excluded from __eq__ so Subgraph equality still compares only
    # structural content. NOTE: Subgraph is a non-frozen @dataclass, so
    # __hash__ is already None and Subgraph is unhashable; this field
    # changes nothing about that. Do not make Subgraph frozen to "fix"
    # the field — that would change behavior for no consumer's benefit.
    weights: Dict[Tuple[int, int, EdgeType], float] = field(
        default_factory=dict, compare=False
    )
    # [v32.2 GRADED] Per-node weight / mass. Semantic shift mid-pipeline:
    #   - At materialization: intersection consistency prior ∈ [0, 1].
    #   - After _content_discriminative_filter: final mass.
    # Fallback contract for readers:
    #   - Empty dict → treat every element as mass 1.0.
    #   - Non-empty dict, missing key → treat the element as mass 0.0.
    node_weights: Dict[int, float] = field(
        default_factory=dict, compare=False
    )

    # [V9 Track 2 — B.26 / B.11] Occupancy metadata: which 2D anchor each
    # pattern node was built from, and the scene's T-junctions.
    #
    # compare=False is REQUIRED on both. Without it, Subgraph equality
    # starts comparing occupancy, which silently invalidates every cached
    # structural comparison downstream (mcs_score's memo, the
    # consolidation buffer, map_all's _match_cache). The existing
    # `weights` / `node_weights` fields set the precedent.
    #
    # Empty means "unknown", not "no anchors": consumers must treat an
    # absent entry as missing data (the same fallback contract the
    # node_weights docstring states) rather than as position (0, 0).
    # Populated by B.26's registry; until then both stay at the default.
    anchor_of_node: Dict[int, Tuple[float, float]] = field(
        default_factory=dict, compare=False
    )
    t_junctions: FrozenSet = field(default=frozenset(), compare=False)

    # Per-window graded signature overlay, excluded from graph identity. This
    # never mutates the graph registry's coarse pattern-node signature.
    signature_overrides: Dict[int, Any] = field(default_factory=dict, compare=False)
    perceptual_prepared: bool = field(default=False, compare=False)

    def is_empty(self) -> bool:
        return not self.nodes and not self.edges
```

### `core/graph_types.py:113-141` — def `anchor_positions_for`

```python
def anchor_positions_for(
    nodes,
    *sources,
) -> Dict[int, Tuple[float, float]]:
    """[V9 Track 2 - B.26] node -> (x, y), from the first source that knows
    the node.

    Sources are either mappings (a parent Subgraph's `anchor_of_node`) or
    single-node lookups (`ConceptGraph.pattern_node_position`). The lookup
    form exists so the consolidation hot paths do not materialize a full
    copy of the registry per candidate subgraph: `_minimize_core` rebuilds
    a Subgraph for every node and edge it tries to remove.

    Only nodes with known geometry appear in the result. A Subgraph over
    nodes minted outside the Binder carries occupancy for the resolvable
    subset and nothing else -- never a placeholder, and never (0, 0), which
    would be indistinguishable from a real anchor at the origin.
    """
    out: Dict[int, Tuple[float, float]] = {}
    for nid in nodes:
        for src in sources:
            if not src:
                continue
            getter = getattr(src, "get", None)
            p = getter(nid) if getter is not None else src(nid)
            if p is not None:
                out[nid] = p
                break
    return out
```

### `core/graph_types.py:79-111` — def `edge_params_for`

```python
def edge_params_for(cg, edges) -> Dict[Tuple[int, int, Any], Any]:
    """[Pass 24] Look up EdgeParams for `edges` in a ConceptGraph edge store.

    Every Subgraph construction site must call this. `Subgraph.edge_params`
    defaults to an empty dict, and `_mcs_accumulate` falls back to an
    ungraded `param_sim` whenever BOTH query and core params are missing --
    so an unpopulated Subgraph silently disables graded edge matching for
    the whole classification path rather than raising.

    DETERMINISM: `edges` is a frozenset whose members embed EdgeType enum
    members, whose default hash is identity-based and therefore varies with
    memory addresses between runs. Keys are therefore visited in a canonical
    sorted order (by int endpoints then et.value), so that an undirected edge
    present under both orientations always resolves the same way.
    """
    store = getattr(cg, "edges", None)
    if not store:
        return {}
    ordered = sorted(
        edges,
        key=lambda e: (min(e[0], e[1]), max(e[0], e[1]),
                       getattr(e[2], "value", 0)),
    )
    out: Dict[Tuple[int, int, Any], Any] = {}
    for src, dst, et in ordered:
        key = _canonical_edge_key(src, dst, et)
        edge_obj = store.get(key) or store.get((src, dst, et))
        if edge_obj is None:
            continue
        params = getattr(edge_obj, "params", None)
        if params is not None:
            out.setdefault(key, params)
    return out
```

### `core/hashing.py:166-172` — def `_detection_sort_key`

```python
def _detection_sort_key(d: Detection) -> Tuple[Any, ...]:
    return (
        d.k,
        _node_signature_hash(d.sigma),
        serialize_value(d.alpha),
        d.t,
    )
```

### `core/hashing.py:174-180` — def `_node_signature_hash`

```python
def _node_signature_hash(sigma: TypedSignature) -> bytes:
    """§4.13: OPAQUE → serialize_int(hash_value); CANONICAL → hash_128."""
    if sigma.kind == "OPAQUE":
        return serialize_int(sigma.hash_value)
    if sigma.kind == "CANONICAL":
        return hash_128(sigma.serialize())
    raise ValueError(f"Unknown sigma kind: {sigma.kind}")
```

### `core/hashing.py:157-158` — def `clamp`

```python
def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))
```

### `core/hashing.py:112-123` — def `hash_64`

```python
def hash_64(data: bytes) -> int:
    """Canonical 64-bit unsigned little-endian SHA-256 slice.

    Return range is [0, 2^64 - 1]. Note that Python's `hash()` builtin
    operates on signed Py_hash_t (= signed 64-bit on all mainstream
    platforms), so any cached value intended to be returned from
    `__hash__` must be masked via `hash_64_signed` to fit [0, 2^63 - 1].

    Used for: OPAQUE TypedSignature hash_value (§4.13), tie-breaker
    hashes in the current architecture, and all legacy v30 callers.
    """
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "little", signed=False)
```

### `core/hashing.py:125-133` — def `hash_64_signed`

```python
def hash_64_signed(data: bytes) -> int:
    """64-bit hash masked to fit in Py_ssize_t (positive signed 64-bit).

    Use this for any value that will be returned from `__hash__`. Using
    the raw `hash_64` for that purpose causes silent truncation by
    CPython's `PyLong_AsSsize_t`, breaking the contract
    `hash(obj) == obj._hash_cache`.
    """
    return hash_64(data) & 0x7FFFFFFFFFFFFFFF
```

### `core/hashing.py:54-62` — def `serialize_bytes`

```python
def serialize_bytes(b: bytes) -> bytes:
    """Length-prefixed byte-string serialization.

    Note: serialize_bytes(b"") and serialize_int(0) produce identical bytes
    (both are 8 zero bytes). Callers know which type they are passing; the
    collision is theoretical. A future revision that requires type-tagged
    serialization would need to add a tag to both functions consistently.
    """
    return serialize_int(len(b)) + b
```

### `core/hashing.py:34-52` — def `serialize_float`

```python
def serialize_float(x: float) -> bytes:
    """Fixed-point float serialization at 1e-6 resolution.

    Non-finite floats are rejected. The system's values are bounded, but
    a defensive guard catches upstream NaN/inf at the boundary rather than
    letting it propagate into a confusing failure inside math.floor.

    Note: serialize_float(0.0) and serialize_int(0) produce identical bytes.
    Callers know which type they are passing; the collision is theoretical.
    A future revision that requires type-tagged serialization would need
    to add a tag to both functions consistently.
    """
    if math.isnan(x) or math.isinf(x):
        raise ValueError(f"Cannot serialize non-finite float: {x}")
    if x >= 0:
        scaled = math.floor(x * 1_000_000 + 0.5)
    else:
        scaled = math.ceil(x * 1_000_000 - 0.5)
    return serialize_int(int(scaled))
```

### `core/hashing.py:18-32` — def `serialize_int`

```python
def serialize_int(x: int) -> bytes:
    x = int(x)
    cached = _SERIALIZE_INT_CACHE.get(x)
    if cached is not None:
        return cached
    if -(2**63) <= x < 2**63:
        data = struct.pack("<q", x)
    elif 0 <= x < 2**64:
        data = struct.pack("<Q", x)
    else:
        raise ValueError(f"Integer out of range for 64-bit serialization: {x}")
    if len(_SERIALIZE_INT_CACHE) >= _SERIALIZE_INT_CACHE_MAX:
        _SERIALIZE_INT_CACHE.clear()
    _SERIALIZE_INT_CACHE[x] = data
    return data
```

### `core/hashing.py:78-85` — def `serialize_set`

```python
def serialize_set(elems: List[bytes]) -> bytes:
    """Length-prefixed, order-independent set serialization.

    Elements are sorted lexicographically before joining, so set iteration
    order does not affect the output. Length-prefixed for the same
    ambiguity-elimination reason as serialize_tuple.
    """
    return serialize_int(len(elems)) + b"".join(sorted(elems))
```

### `core/hashing.py:64-76` — def `serialize_tuple`

```python
def serialize_tuple(elems: List[bytes]) -> bytes:
    """Length-prefixed tuple serialization.

    Output = serialize_int(len(elems)) + b"".join(elems). Unambiguous:
    no two distinct lists of bytes can produce the same output. This
    replaces the v30 scheme (empty -> b'\\x00', otherwise join), which had
    a theoretical collision between the empty tuple and a singleton tuple
    containing b'\\x00'.

    Every tuple-derived hash in v31 uses this encoding. Do not change it
    after v31 hashing is in production.
    """
    return serialize_int(len(elems)) + b"".join(elems)
```

### `core/hashing.py:87-110` — def `serialize_value`

```python
def serialize_value(value: Any) -> bytes:
    """Universal deterministic serialization for heterogeneous role values."""
    if isinstance(value, bool):
        return serialize_int(1 if value else 0)
    elif isinstance(value, int):
        return serialize_int(value)
    elif isinstance(value, float):
        return serialize_float(value)
    elif isinstance(value, str):
        return serialize_bytes(value.encode("utf-8"))
    elif isinstance(value, bytes):
        return serialize_bytes(value)
    elif hasattr(value, "serialize") and callable(value.serialize):
        return value.serialize()
    elif isinstance(value, tuple):
        return serialize_tuple([serialize_value(v) for v in value])
    elif isinstance(value, (set, frozenset)):
        return serialize_set([serialize_value(v) for v in value])
    elif isinstance(value, list):
        return serialize_tuple([serialize_value(v) for v in value])
    elif value is None:
        return b"\x00"
    else:
        return serialize_bytes(f"{type(value).__name__}:{value}".encode("utf-8"))
```

### `core/junction_families.py:2-2` — const `JUNCTION_FAMILY_EXTENSIONS`

```python
JUNCTION_FAMILY_EXTENSIONS = ("L", "Arrow")
```

### `core/place_key.py:66-67` — def `is_place_lens`

```python
def is_place_lens(lens: str) -> bool:
    return str(lens) in place_lenses()
```

### `core/place_key.py:57-63` — def `place_layer_on`

```python
def place_layer_on() -> bool:
    """The dark flag."""
    try:
        import parameters as P
    except ImportError:
        return False
    return bool(getattr(P, "FE_PLACE_LAYER", False))
```

### `core/place_key.py:94-107` — def `salted_sig_hash`

```python
def salted_sig_hash(lens: str, sig_hash: bytes, anchor: Any) -> bytes:
    """The node key's second element, salted with the place's anchor.

    Flag off, or a non-place lens, returns `sig_hash` UNCHANGED, so the default
    graph cannot move.
    """
    if not place_layer_on() or not is_place_lens(lens):
        return sig_hash
    h = hashlib.sha256()
    h.update(b"place|")
    h.update(bytes(sig_hash))
    h.update(b"|")
    h.update(_anchor_bytes(anchor))
    return h.digest()[:16]
```

### `core/place_key.py:115-127` — def `sig_hash_of`

```python
def sig_hash_of(det: Any) -> bytes:
    """The salted signature hash for a DETECTION (the one call sites should use).

    Every place that builds a `(lens, hash)` pair -- a mint, a lookup, a
    presence set, an onset table -- must agree, or a salted node gets an
    unsalted twin that nothing can find.  Measured: salting only the mint sites
    made the graph LOSE its Orientation/Texture/Color/Boundary nodes entirely
    (657 -> 496), because every downstream lookup was still unsalted.
    """
    from core.hashing import _node_signature_hash
    lens = getattr(det, "k", "")
    return salted_sig_hash(lens, _node_signature_hash(getattr(det, "sigma", None)),
                           getattr(det, "alpha", None))
```

### `core/population.py:46-67` — class `PopAxis`

```python
class PopAxis:
    """One tuning-curve axis of a population code.

    name      : stable identifier (documentation + diagnostics)
    n_bins    : number of tuning curves on the axis
    circular  : True if the axis wraps (last bin adjacent to first)
    sigma_bins: tuning width, in bins
    weight    : contribution to the combined similarity (>= 0)
    """
    name: str
    n_bins: int
    circular: bool = False
    sigma_bins: float = DEFAULT_SIGMA_BINS
    weight: float = 1.0

    def __post_init__(self):
        if self.n_bins <= 0:
            raise ValueError(f"PopAxis {self.name!r}: n_bins must be > 0")
        if self.sigma_bins <= 0.0:
            raise ValueError(f"PopAxis {self.name!r}: sigma_bins must be > 0")
        if self.weight < 0.0:
            raise ValueError(f"PopAxis {self.name!r}: weight must be >= 0")
```

### `core/population.py:195-215` — def `mixture_bins`

```python
def mixture_bins(center_bins_list: Sequence[float], axis: PopAxis,
                 weights: Optional[Sequence[float]] = None) -> Tuple[float, ...]:
    """A break-stable distribution: the normalised sum of member bumps.

    Used for ensembles (a chain has a DISTRIBUTION of member orientations, not a
    single mean). Weights default to uniform.
    """
    n = axis.n_bins
    acc = [0.0] * n
    if not center_bins_list:
        return tuple(1.0 / n for _ in range(n))
    if weights is None:
        weights = [1.0] * len(center_bins_list)
    for c, w in zip(center_bins_list, weights):
        bump = soft_bump_bins(c, axis)
        for j in range(n):
            acc[j] += float(w) * bump[j]
    total = sum(acc)
    if total <= 0.0:
        return tuple(1.0 / n for _ in range(n))
    return tuple(a / total for a in acc)
```

### `core/population.py:122-157` — def `population_centre_bins`

```python
def population_centre_bins(vec: Sequence[float], axis: PopAxis) -> float:
    """The CONTINUOUS bin position a tuning bump is centred at, recovered
    from its activity vector.

    The inverse of `soft_bump_bins`: a bump centred at a fractional bin
    position has its activity distribution's centre at that same
    fractional position.  This is what lets a reader address a population
    WITHOUT going through the quantiser -- and therefore without the
    quantiser's bin-edge jumps.

    For a circular axis the centre is the CIRCULAR mean of the activity
    weighted by the angle, so a bump straddling the wrap point still
    reports its true centre.
    """
    n = axis.n_bins
    if len(vec) != n or n == 0:
        return 0.0
    if axis.circular:
        s = 0.0
        c = 0.0
        for j, a in enumerate(vec):
            ang = 2.0 * math.pi * j / n
            s += a * math.sin(ang)
            c += a * math.cos(ang)
        if abs(s) < 1e-15 and abs(c) < 1e-15:
            return 0.0
        frac = (math.atan2(s, c) / (2.0 * math.pi)) % 1.0
        return frac * n
    total = 0.0
    acc = 0.0
    for j, a in enumerate(vec):
        acc += j * a
        total += a
    if total <= 0.0:
        return 0.0
    return acc / total
```

### `core/population.py:78-93` — def `soft_bump_bins`

```python
def soft_bump_bins(center_bins: float, axis: PopAxis) -> Tuple[float, ...]:
    """A normalised tuning bump centred at `center_bins` (a continuous bin index).

    Deterministic Gaussian profile; circular axes wrap. Returns an L1-normalised
    tuple of length `axis.n_bins`.
    """
    n = axis.n_bins
    s = axis.sigma_bins
    act = []
    for j in range(n):
        d = _wrapped_bin_distance(j - center_bins, n, axis.circular)
        act.append(math.exp(-0.5 * (d / s) ** 2))
    total = sum(act)
    if total <= 0.0:
        return tuple(1.0 / n for _ in range(n))
    return tuple(a / total for a in act)
```

### `core/population.py:96-119` — def `soft_bump_from_value`

```python
def soft_bump_from_value(value: float, lo: float, hi: float,
                         axis: PopAxis) -> Tuple[float, ...]:
    """A normalised tuning bump for a CONTINUOUS value in [lo, hi], centred at
    the sub-bin position (value - lo) / (hi - lo) * n_bins.

    This is the graded companion of `population_for_bins`: the same axis, but
    centred on the pre-quantization value so the activity vector carries the
    sub-bin information the coarse bin throws away (the representation thesis:
    keep the full vector on the detection, bins as index only).
    """
    span = hi - lo
    if span <= 0.0:
        center = 0.0
    else:
        if not axis.circular:
            value = min(max(float(value), float(lo)), float(hi))
        # [M38 / F7] THE BUMP LANDS ON A NEURON, NEVER PAST THE LAST ONE.  A linear axis maps its
        # span onto its n neurons (`t * (n - 1)`), so `hi` centres on neuron n-1 exactly and no
        # value can centre past it; the old `t * n` put `hi` a whole neuron outside the axis and
        # collapsed the top interval onto the last neuron.  A circular axis has no last neuron and
        # keeps `t * n`.
        n = float(axis.n_bins if axis.circular else max(0, axis.n_bins - 1))
        center = (float(value) - float(lo)) / span * n
    return soft_bump_bins(center, axis)
```

### `core/quantize.py:13-13` — const `_MAX_BINS`

```python
_MAX_BINS = 20  # Generic cap for signature quantization
```

### `core/quantize.py:93-96` — def `_aang`

```python
def _aang(a: float, b: float) -> float:
    """Undirected angle difference in [0, pi/2] (orientations are axial)."""
    d = abs(a - b) % math.pi
    return min(d, math.pi - d)
```

### `core/quantize.py:113-133` — def `_opens_toward`

```python
def _opens_toward(det, vec, n_theta: int) -> bool:
    """Does this EndStopped terminator face along `vec`?

    [AUDIT #7 FIX] `ends` (D1 slot 2): 0 = both flanks empty (short bar/dot,
    directionless -> accept), 1 = open toward -a, 2 = open toward +a, where
    a = the bar's long axis = (-sin th, cos th) in (x, y).
    """
    if len(det.sigma.quantized) < 3:
        return True
    # [O2] The ENDSTOPPED OPEN SIDE, by name.
    ends = int(slot_value(det.sigma, "ENDSTOPPED", "ends",
                           default=0.0))
    if ends == 0:
        return True
    # [O2] The terminator THETA, by name.
    # ENDSTOPPED uses a round quantizer with bin q at q * pi / n_theta and
    # the bar axis is (cos(th), sin(th)) (no half-bin shift, no +pi/2).
    th = slot_value(det.sigma, "ENDSTOPPED", "theta",
                    default=0.0) * math.pi / n_theta
    a = (math.cos(th), math.sin(th))  # +a in (x, y)
    return (ends == 2) == ((a[0] * vec[0] + a[1] * vec[1]) > 0)
```

### `core/quantize.py:87-90` — def `_q_linear_safe`

```python
def _q_linear_safe(v: float, n_bins: int, lo: float, hi: float) -> int:
    """Wrapper for q_linear that enforces half-open [lo, hi) contract."""
    v = max(lo, min(hi, float(v)))
    return int(min(n_bins - 1, max(0, q_linear(v, n_bins, lo, hi))))
```

### `core/quantize.py:69-84` — def `_q_signed`

```python
def _q_signed(value: float, max_bins: int = 8) -> int:
    """Quantize a signed value in [-1, 1] into [0, max_bins - 1].

    Values outside [-1, 1] are clamped. The mapping is (v + 1) / 2 * max_bins,
    floored, and capped at max_bins - 1. Deterministic.
    """
    if not math.isfinite(value):
        raise ValueError(f"cannot quantize non-finite value: {value}")
    if max_bins <= 0:
        raise ValueError(f"max_bins must be positive, got {max_bins}")
    v = max(-1.0, min(1.0, value))
    norm = (v + 1.0) * 0.5
    q = int(math.floor(norm * max_bins))
    if q >= max_bins:
        return max_bins - 1
    return q
```

### `core/quantize.py:52-66` — def `_q_unsigned`

```python
def _q_unsigned(value: float, step: float, max_bins: int = _MAX_BINS) -> int:
    """Quantize a non-negative scalar into [0, max_bins].

    Deterministic: floor of value / step, clamped to [0, max_bins].
    Raises on non-finite input. Raises on non-positive step.
    """
    if step <= 0.0:
        raise ValueError(f"quantize step must be positive, got {step}")
    if not math.isfinite(value):
        raise ValueError(f"cannot quantize non-finite value: {value}")
    v = max(0.0, value)
    q = int(math.floor(v / step))
    if q > max_bins:
        return max_bins
    return q
```

### `core/quantize.py:102-110` — def `carrier_to_tangent`

```python
def carrier_to_tangent(theta_rad: float) -> float:
    """Return the bar tangent for an orientation theta.

    Verified against perception/filters.py:_gabor_kernel: channel `it` responds
    to a bar at exactly `it * pi / n_theta` in image coordinates, so the bank
    theta IS the bar tangent. The old +pi/2 rotation was a 90-degree error;
    this identity alias is kept for callers that still import the name.
    """
    return float(theta_rad) % math.pi
```

### `core/quantize.py:16-49` — def `q_linear`

```python
def q_linear(value: float, n_bins: int, lo: float = 0.0, hi: float = 1.0) -> int:
    """[C-ARITY.1 / C1] Canonical quantizer. Quantize value into
    [0, n_bins-1] over [lo, hi].

    Deterministic: floor of normalized value, clamped to [0, n_bins-1].
    Bin k means value in [lo + k*(hi-lo)/n_bins, lo + (k+1)*(hi-lo)/n_bins).

    [V9 Track 2] Prerequisite for the arity work: C-ARITY.2 (Contour
    curvature-profile slots) and C-ARITY.3 (ObjectShape symmetry/aspect/
    identity histogram) both quantize through this function.

    Scope note on the other two wrappers, so nobody "unifies" them by
    mistake:
      * `_q_unsigned` / `_q_signed` below already reproduce the drafts'
        bodies line-for-line (verified), so they are NOT rewritten here --
        rewriting them is a no-op with a fingerprint risk and zero gain.
      * `_q_arc_len` already derives its step from
        P.ORIENTATION_SEGMENT_ARC_MAX / P.ORIENTATION_SEGMENT_N_ARC
        (:325-327). The draft's B.26a calls that rewrite a behaviour
        change and gates it; measured, it is arithmetically identical on
        every input domain (only the exception type on +/-inf differs).
        Left alone -- it is already canonical and the arity work does not
        need it.
    """
    if n_bins <= 0:
        raise ValueError(f"n_bins must be positive, got {n_bins}")
    if not math.isfinite(value):
        raise ValueError(f"cannot quantize non-finite value: {value}")
    if hi <= lo:
        raise ValueError(f"hi must be > lo, got lo={lo}, hi={hi}")
    v = max(lo, min(hi, value))
    norm = (v - lo) / (hi - lo)
    q = int(math.floor(norm * n_bins))
    return min(n_bins - 1, max(0, q))
```

### `core/registries.py:35-35` — const `ABSENT`

```python
ABSENT: float = -1.0e9
```

### `core/registries.py:294-344` — const `CIRCULAR_CYCLE_LENGTHS`

```python
CIRCULAR_CYCLE_LENGTHS: Dict[str, Dict[int, int]] = {
    "ORIENTATION": {0: 24},
    "ORIENTATION_SEGMENT": {0: 24},
    # [v32 CONTENT TIER] theta slot of the anchor-stripped Orientation.
    "ORIENTATION_CONTENT": {0: 24},
    # [PHASE B] futurework3.md B.5–B.7. CONTOUR/JUNCTION cycle is
    # ORIENTATION_N_THETA (24); mirrored here for the same layering
    # reason as the ORIENTATION entry above.
    "CONTOUR": {1: 24},
    # [Stage 3] ContourFragment slot 1 is the polar angle (24-cycle -> range 12).
    "CONTOUR_FRAGMENT": {1: 24},
    # [Stage A2 / A5c] CONTOUR_PEAK: slot 0 runs 0..11 (contour_peak.py
    # theta_idx %12) -> cycle 12, range 6; slot 4 runs 0..3 (phase_bin %4)
    # -> cycle 4, range 2. Cycle must equal the emitted bin count, or the
    # wrap never fires and adjacent bins score maximally far apart.
    "CONTOUR_PEAK": {0: 12, 4: 4},
    # [A5] PEAK_CHAIN: slot 1 is the circular-mean member-theta bin. 12
    # bins over a 24-cycle odometer: the range is 6.0 per the N/2
    # convention, and the emitted bin index is taken mod 12.
    "PEAK_CHAIN": {1: 12},
    "JUNCTION": {1: 24},
    "ENDSTOPPED": {0: 24},
    "ENDSTOPPED_CONTENT": {0: 24},
    # [singular points] CORNER slot 1 is the corner-bisector orientation over a
    # 12-cycle (range 6.0 under the N/2 convention).
    "CORNER": {1: 12},
    "CORNER_CONTENT": {1: 12},
    "ORIENTATION_GABOR": {0: 12, 2: 24},
    "ORIENTATION_GABOR_CONTENT": {0: 12},
    "MOTION_POPULATION": {11: 8, 12: 8},
    "MOTION_CONTENT": {0: 8, 1: 8},
    "TEXTURE_BOUNDARY": {1: 24},
    "TEXTURE_BOUNDARY_CONTENT": {0: 24},
    "COLOR_BOUNDARY": {1: 24},
    "COLOR_BOUNDARY_CONTENT": {0: 24},
    "COLOR": {4: 16},
    "COLOR_CONTENT": {0: 16},
    "COLOR_LEGACY_CONTENT": {0: 16},
    "SURFACE_PATCH": {2: 16},
    "SURFACE_PATCH_CONTENT": {2: 16},
    "REGION_SHAPE": {19: 12},
    "ILLUSORY_CONTOUR": {0: 24},
    "ILLUSORY_CONTOUR_CONTENT": {0: 24},
    # [U30] The 8 canonical physical edge-categories: bearing (axial over pi),
    # gap-angle (axial) and polar_angle (24 over 2pi) define 12-/12-/24-cycles.
    "EDGE_PROXIMITY": {1: 12},
    "EDGE_CONTINUITY": {1: 12},
    "EDGE_CONTAINMENT": {1: 24},
    # [aIT Holistic Shape] slot 3 sym_axis is a 12-cycle (12 = undefined),
    # same convention as REGION_SHAPE slot 19.
}
```
