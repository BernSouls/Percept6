"""L0: camera-free background motion. Never fits a transform to noise."""
import numpy as np
from .deform import fit_similarity_2d


def _spread(p, wh, grid=3, cells=4):
    c = np.clip((p / np.asarray(wh) * grid).astype(int), 0, grid - 1)
    return len({tuple(x) for x in c}) >= cells


def estimate_ego(prev, cur, background, image_wh, noise=0.35, min_n=12,
                 min_frac=0.3, iters=100, seed=0):
    """Returns ('static'|'moving'|'unobservable', (s,R,t) or None)."""
    ok = background & np.isfinite(prev).all(1) & np.isfinite(cur).all(1)
    p, c = prev[ok], cur[ok]
    none = ("unobservable", None)
    if len(p) < min_n or not _spread(p, image_wh):
        return none

    def good(m):
        return m.sum() >= min_n and m.mean() >= min_frac and _spread(p[m], image_wh)

    mag = np.linalg.norm(c - p, axis=1)
    if np.median(mag) < noise:
        return ("static", (1.0, np.eye(2), np.zeros(2))) if good(mag <= 3 * noise) else none

    def inliers(T):
        s, R, t = T
        return np.linalg.norm(s * p @ R.T + t - c, axis=1) <= 3 * noise

    rng, best = np.random.default_rng(seed), np.zeros(len(p), bool)
    for _ in range(iters):
        i = rng.choice(len(p), 2, replace=False)
        T = fit_similarity_2d(p[i], c[i])
        if T is not None and 0.5 < T[0] < 2 and inliers(T).sum() > best.sum():
            best = inliers(T)
    if not good(best):
        return none
    T = fit_similarity_2d(p[best], c[best])
    if T is None or not good(inliers(T)):
        return none
    s, R, t = T
    q = p[inliers(T)]
    if np.median(np.linalg.norm(s * q @ R.T + t - q, axis=1)) < noise:
        return none
    return "moving", T