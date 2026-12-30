import numpy as np
from mechanisms.motion_ego_rigidity.projectors import fit_pose


def two_predictions(X_ref, uv, ortho, persp, R0, t0_ortho, t0_persp, sigma=1.0):
    """Fit both models identically. X_ref: metric reference-camera points, independent of uv."""
    cov = np.zeros((len(X_ref), 3, 3))
    out = []
    for proj, t0 in ((ortho, t0_ortho), (persp, t0_persp)):
        R, t = fit_pose(X_ref, cov, uv, proj, sigma, R0, t0)[:2]
        out.append(proj.project(X_ref @ R.T + t))
    return out


def projection_test(cluster, pair, center, obs, ortho, persp, x_sigma=None,
                    n_boot=2000, seed=0, max_ci_width=1.0):
    rad = ortho - center
    r = np.linalg.norm(rad, axis=1)
    u = rad / np.maximum(r, 1e-9)[:, None]
    y = ((obs - ortho) * u).sum(1)
    x = ((persp - ortho) * u).sum(1)
    xs = np.zeros_like(x) if x_sigma is None else x_sigma
    stats, raw = {}, 0.0
    for p in np.unique(pair):
        m = pair == p
        if m.sum() < 4:
            continue
        A = np.stack([np.ones(m.sum()), r[m]], 1)
        xr, yr = (v[m] - A @ np.linalg.lstsq(A, v[m], rcond=None)[0] for v in (x, y))
        noise = (xs[m] ** 2).sum() * (m.sum() - 2) / m.sum()
        s = stats.setdefault(cluster[m][0], np.zeros(4))
        s += [xr @ yr, xr @ xr, noise, ((yr - xr) ** 2).sum() - yr @ yr]
        raw += ((x[m] - x[m].mean()) ** 2).sum()
    T = np.array(list(stats.values()))
    if len(T) < 5:
        return dict(verdict="inconclusive", reason="fewer than 5 clusters")
    sxy, sxx, noise, _ = T.sum(0)
    if sxx <= 1e-12 or sxx - noise <= 0.1 * sxx:
        return dict(verdict="inconclusive", reason="regressor is mostly noise or collinear")
    rng = np.random.default_rng(seed)
    boot = T[rng.integers(len(T), size=(n_boot, len(T)))].sum(1)
    den = boot[:, 1] - boot[:, 2]
    drop = float((den <= 0).mean())
    if drop > 0.05:
        return dict(verdict="inconclusive", reason="unstable denominator", boot_drop=drop)
    lo, hi = np.quantile(boot[den > 0, 0] / den[den > 0], [0.025, 0.975])
    if hi - lo > max_ci_width:
        verdict = "inconclusive"
    elif lo > 0:
        verdict = "projection" if lo <= 1 <= hi else "partial_or_confounded"
    else:
        verdict = "not_projection" if hi < 1 else "inconclusive"
    return dict(verdict=verdict, slope=sxy / (sxx - noise), ci=(lo, hi), boot_drop=drop,
                identifiable_fraction=sxx / raw, sse_change=T[:, 3].sum())