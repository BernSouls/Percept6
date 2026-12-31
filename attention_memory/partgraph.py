from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp

NODE_TAU = np.array([0.15, 0.15, 0.4])
EDGE_TAU = np.array([0.2, 0.5, 0.5])        # |axis dot|, offset, polarity


@dataclass
class Graph:
    nodes: np.ndarray      # (n,3)
    edges: np.ndarray      # (n,n,3), NaN = abstain


def build(clouds, top=None, plane_ratio=0.2, side_eps=0.05):
    """top: index of an identified parent top, else None."""
    c = np.stack([p.mean(0) for p in clouds])
    eig = [np.linalg.eigh(np.cov((p - p.mean(0)).T)) for p in clouds]
    ev = np.stack([np.maximum(e[0][::-1], 1e-12) for e in eig])
    L = float(np.median(np.sqrt(ev[:, 0])))
    n = len(clouds)
    axis = np.full((n, 3), np.nan)
    for i, (_, V) in enumerate(eig):
        if ev[i, 1] / ev[i, 0] < 0.3:
            axis[i] = V[:, 2]
        elif ev[i, 2] / ev[i, 1] < plane_ratio:
            axis[i] = V[:, 0]
    nodes = np.stack([ev[:, 1] / ev[:, 0], ev[:, 2] / ev[:, 0],
                      np.log(np.sqrt(ev[:, 0]) / L)], 1)
    E = np.full((n, n, 3), np.nan)
    E[..., 0] = np.abs(axis @ axis.T)
    E[..., 1] = np.linalg.norm(c[:, None] - c[None], axis=2) / L
    if top is not None and ev[top, 2] / ev[top, 1] < plane_ratio:
        side = np.tanh((c - c[top]) @ eig[top][1][:, 0] / (side_eps * L))
        E[..., 2] = np.outer(side, side)
        E[top, :, 2] = E[:, top, 2] = np.nan
    return Graph(nodes, E)


def _compat(a, b, tau):
    d = (a - b) / tau
    ok = np.isfinite(d)
    k = np.where(ok, np.clip(1 - np.where(ok, d, 0) ** 2, -1, 1), 0)
    return k.sum(-1) / np.maximum(ok.sum(-1), 1)


def _sinkhorn(S, z, eps, iters=100):
    M, N = S.shape
    K = np.full((M + 1, N + 1), z, float)
    K[:M, :N] = S
    K /= eps
    la = np.log(np.r_[np.ones(M), N])
    lb = np.log(np.r_[np.ones(N), M])
    v = np.zeros(N + 1)
    for _ in range(iters):
        u = la - logsumexp(K + v, axis=1)
        v = lb - logsumexp(K + u[:, None], axis=0)
    return np.exp(K + u[:, None] + v)


def _solve(U, C, z, gamma):
    M, N = U.shape
    P = np.zeros((M, N))
    for eps in np.geomspace(0.5, 0.05, 8):
        for _ in range(3):
            S = U + gamma * np.einsum("ikjl,kl->ij", C, P) / max(min(M, N) - 1, 1)
            full = _sinkhorn(S, z, eps)
            P = full[:M, :N]
    return full


def match(A, B, z, gamma=1.0):
    """Returns (score of the decoded assignment, [(i, j)])."""
    M, N = len(A.nodes), len(B.nodes)
    U = _compat(A.nodes[:, None], B.nodes[None], NODE_TAU)
    C = _compat(A.edges[:, :, None, None], B.edges[None, None], EDGE_TAU)
    # self terms (i==k in A, j==l in B) carry no compat evidence
    C[np.arange(M), np.arange(M)] = 0
    C[:, :, np.arange(N), np.arange(N)] = 0
    bonus, pairs = np.zeros((M, N)), []
    while len(pairs) < min(M, N):               # fix one pair, re-solve (breaks symmetry)
        full = _solve(U + bonus, C, z, gamma)
        P = full[:M, :N].copy()
        P[P.sum(1) <= full[:M, N]] = -1
        P[:, full[:M, :N].sum(0) <= full[M, :N]] = -1
        for i, j in pairs:
            P[i], P[:, j] = -1, -1
        i, j = np.unravel_index(P.argmax(), P.shape)
        if P[i, j] <= 1e-6:
            break
        pairs.append((int(i), int(j)))
        bonus[i], bonus[:, j] = -10, -10
        bonus[i, j] = 10
    score = sum(U[i, j] - z for i, j in pairs)
    # [Build S] edge-term denominator harmonised with _solve
    # (min(M, N) - 1): the decoded-pairs denominator made the greedy
    # decode optimise a different objective than the reported
    # score.  calibrate() stays self-consistent (pos and null both
    # go through match()).
    score += gamma * sum(C[i, k, j, l] for i, j in pairs for k, l in pairs) / max(min(M, N) - 1, 1)
    return float(score / max(M, N)), sorted(pairs)


def _scramble(E, rng):
    """Permutation null: each edge channel permuted independently
    over the upper triangle.

    [Build S honesty note] independent per-channel permutation
    destroys cross-channel structure, so the null is EASIER to beat
    than a structure-preserving graph null (thresholds optimistic).
    On symmetric graphs (equal leg offsets) this channel is
    invariant under permutation, so null ~= positive there and
    calibrate abstains (None) -- conservative, correct, but driven
    by isomorphism of the scrambled channel, not by evidence."""
    out = E.copy()
    i, j = np.triu_indices(len(E), 1)
    for c in range(E.shape[2]):
        v = rng.permutation(E[i, j, c])
        out[i, j, c] = out[j, i, c] = v
    return out


def calibrate(fit_pairs, z_grid, seed=0, n_perm=20, q=0.95):
    """FIT positive pairs only. Returns (z, accept_at) or None."""
    best = None
    for z in z_grid:
        rng = np.random.default_rng(seed)
        pos = [match(A, B, z)[0] for A, B in fit_pairs]
        null = [match(A, Graph(B.nodes, _scramble(B.edges, rng)), z)[0]
                for A, B in fit_pairs for _ in range(n_perm)]
        thr = float(np.quantile(null, q))
        margin = float(np.median(pos)) - thr
        if margin > 0 and (best is None or margin > best[0]):
            best = (margin, float(z), thr)
    return None if best is None else best[1:]
# ---- Pose-less 2D part graph ----
# [Build Z] appended from the cue-code draft (unchanged).


def build_2d(clouds_2d, plane_ratio=0.2) -> Graph:
    """Pose-less graph. plane_ratio is the elongation limit for defining an axis.
    Match only against other 2D graphs: projected shape is not 3D shape."""
    clouds = [np.asarray(p, float) for p in clouds_2d]
    if not clouds or any(len(p) < 3 or not np.isfinite(p).all() for p in clouds):
        raise ValueError("each part needs >= 3 finite 2D points")
    c = np.stack([p.mean(0) for p in clouds])
    eig = [np.linalg.eigh(np.cov((p - p.mean(0)).T)) for p in clouds]
    ev = np.stack([np.maximum(e[0][::-1], 1e-12) for e in eig])
    L = float(np.median(np.sqrt(ev[:, 0])))
    n = len(clouds)
    axis = np.full((n, 2), np.nan)
    for i, (_, V) in enumerate(eig):
        if ev[i, 1] / ev[i, 0] < plane_ratio:
            axis[i] = V[:, 1]
    nodes = np.stack([ev[:, 1] / ev[:, 0], np.full(n, np.nan),
                      np.log(np.sqrt(ev[:, 0]) / L)], 1)
    E = np.full((n, n, 3), np.nan)
    E[..., 0] = np.abs(axis @ axis.T)
    E[..., 1] = np.linalg.norm(c[:, None] - c[None], axis=2) / L
    return Graph(nodes, E)
