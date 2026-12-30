### `p6ext/deform.py:108-397` — class `DeformGraph`

```python
class DeformGraph:
    def __init__(self, projector, sigma_px=1.0, spacing_frac=0.4, k_skin=3, knn=4,
                 sigma_edge=0.05, sigma_rot=0.1, sigma_move=0.2,
                 cut=0.25, join=0.08, k_frames=5):
        self.proj, self.sigma_px = projector, sigma_px
        self.frac, self.k_skin, self.knn = spacing_frac, k_skin, knn
        self.se, self.sr, self.sm = sigma_edge, sigma_rot, sigma_move
        self.cut, self.join, self.k_frames = cut, join, k_frames
        self.G = None

    def build(self, points):
        """Start an anchor epoch. Node layout and scales are frozen until the next build."""
        ids = sorted(points, key=str)
        X = np.array([points[i] for i in ids], float)
        if len(X) < 2 or not np.isfinite(X).all():
            raise ValueError("need >=2 points with real 3D positions")
        r = np.linalg.norm(X - X.mean(0), axis=1)
        self.spacing = self.frac * max(r.max(), 1e-9)
        sel = [int(r.argmax())]
        d = np.linalg.norm(X - X[sel[0]], axis=1)
        while d.max() > self.spacing:                 # farthest point sampling
            sel.append(int(d.argmax()))
            d = np.minimum(d, np.linalg.norm(X - X[sel[-1]], axis=1))
        self.G, self.Q = X[sel].copy(), X[sel].copy()
        self.R = np.tile(np.eye(3), (len(sel), 1, 1))
        self.rest = dict(zip(ids, X))
        self.cut_set, self.count = set(), {}
        self._reskin()

    def add(self, pid, X_cam):
        """Newborn attaches by CURRENT-frame (Q) distance -- see
        [Build Q] note: nearest control node a = argmin ||Q - X_cam||
        in the CURRENT deformed frame; rest position is
        G[a] + R[a]^T (X - Q[a]).  A new control node is born only
        if that rest position is > spacing from every existing
        node.  After a hinge tear (cut_set), a newborn near the
        tear therefore attaches to whichever side is currently
        nearest in the camera frame, which need not be its
        rest-space neighbour; add() before tearing (or accept the
        camera-frame semantics).  Edge cases verified in
        tests/test_build_q.py: M == 1 (single control node, no
        edges) steps/predicts cleanly; len(E) == 0 (all edges cut)
        degrades to prior-only motion for unsupported nodes.
        """
        X = np.asarray(X_cam, float)
        if self.G is None or not np.isfinite(X).all():
            raise ValueError("build first; newborns need a real 3D position")
        a = int(np.linalg.norm(self.Q - X, axis=1).argmin())
        rest = self.G[a] + self.R[a].T @ (X - self.Q[a])
        self.rest[pid] = rest
        if np.linalg.norm(self.G - rest, axis=1).min() > self.spacing:
            self.G = np.vstack([self.G, rest])
            self.Q = np.vstack([self.Q, X])
            self.R = np.concatenate([self.R, self.R[a:a + 1]])
        self._reskin()

    def remove(self, ids):
        for p in ids:
            self.rest.pop(p, None)
        self._reskin()

    def predict(self, R, t):
        self.Q = self.Q @ R.T + t
        self.R = R @ self.R

    def cut_by_labels(self, labels):
        """[L15a] Instant, label-driven cuts.  ``labels`` maps track
        id -> split label (e.g. 0/1 from a confirmed rigidity split).
        Each labeled track votes for its primary control node
        ``I[n, 0]`` (fallback: its highest-W skin entry when that
        weight is zero).  [L15a audit fix] a node that received
        ZERO primary votes additionally collects fallback votes
        from labeled tracks whose skin weight ``W[n, k] > 0.1`` at
        that node -- primary voters are never diluted.  A node's
        label is the STRICT majority of its votes; a 50/50 node
        (or a still-voteless node) abstains.
        Every candidate edge whose endpoints carry differing strict
        labels joins ``cut_set`` immediately (counters reset to 0)
        and ``_reskin()`` runs once if anything was added.  The
        strain-hysteresis join path in :meth:`step` is untouched:
        a cut added here rejoins only through that same hysteresis.

        Returns the number of edges NEWLY added to ``cut_set``
        (0 when the graph is unbuilt/degenerate or labels empty).
        """
        if self.G is None or len(self.G) <= 1 or not labels:
            return 0
        ids = getattr(self, "ids", None)
        if not ids:
            return 0
        votes = {}
        for n, pid in enumerate(ids):
            if pid not in labels:
                continue
            wrow = self.W[n]
            if float(wrow[0]) > 0.0:
                node = int(self.I[n, 0])
            else:
                # Highest-W fallback among this track's skin entries.
                if not np.isfinite(wrow).any() or float(wrow.max()) <= 0.0:
                    continue
                node = int(self.I[n, int(np.argmax(wrow))])
            if not (0 <= node < len(self.G)):
                continue
            votes.setdefault(node, {}).setdefault(
                labels[pid], 0)
            votes[node][labels[pid]] += 1
        # [L15a audit fix] fallback votes for voteless nodes only:
        # strong skin entries (W > 0.1) of labeled tracks whose
        # primary node is elsewhere still evidence this node's
        # allegiance, without diluting nodes that have primaries.
        # (The primary-voted set is snapshotted first: fallback
        # votes accumulate into `votes` itself.)
        _primary_nodes = set(votes)
        for n, pid in enumerate(ids):
            if pid not in labels:
                continue
            wrow = self.W[n]
            for k in range(wrow.shape[0]):
                if float(wrow[k]) <= 0.1:
                    continue
                node = int(self.I[n, k])
                if not (0 <= node < len(self.G)) \
                        or node in _primary_nodes:
                    continue
                votes.setdefault(node, {}).setdefault(
                    labels[pid], 0)
                votes[node][labels[pid]] += 1
        node_label = {}
        for node, counts in votes.items():
            total = sum(counts.values())
            lab, cnt = max(counts.items(), key=lambda kv: kv[1])
            if cnt * 2 > total:      # strict majority; 50/50 abstains
                node_label[node] = lab
        added = 0
        for e in self._pairs():
            i, j = e
            if i not in node_label or j not in node_label:
                continue
            if node_label[i] == node_label[j]:
                continue
            self.count[e] = 0
            if e not in self.cut_set:
                self.cut_set.add(e)
                added += 1
        if added:
            self._reskin()
        return added

    def _pairs(self):
        """Candidate edges: kNN in REST space."""
        M = len(self.G)
        d = np.linalg.norm(self.G[:, None] - self.G[None], axis=2)
        nb = np.argsort(d, axis=1)[:, 1:self.knn + 1]
        return sorted({tuple(sorted((a, int(b)))) for a in range(M) for b in nb[a]})

    def _edges(self):
        return np.array([e for e in self._pairs() if e not in self.cut_set], int).reshape(-1, 2)

    def _reskin(self):
        M, E = len(self.G), self._edges()
        A = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(M, M))
        label = connected_components(A, directed=False)[1]
        self.ids = list(self.rest)
        K = min(self.k_skin, M)
        self.I = np.zeros((len(self.ids), K), int)
        self.W = np.zeros((len(self.ids), K))
        for n, pid in enumerate(self.ids):
            d = np.linalg.norm(self.G - self.rest[pid], axis=1)
            comp = np.flatnonzero(label == label[d.argmin()])
            near = comp[np.argsort(d[comp])][:K]
            w = np.exp(-(d[near] / self.spacing) ** 2) + 1e-12
            self.I[n, :len(near)] = near
            self.W[n, :len(near)] = w / w.sum()

    def _points(self, R, Q, rows):
        X = np.array([self.rest[self.ids[n]] for n in rows]).reshape(-1, 3)
        I = self.I[rows]
        Y = np.einsum("nkij,nkj->nki", R[I], X[:, None] - self.G[I]) + Q[I]
        return (Y * self.W[rows][..., None]).sum(1)

    def positions(self):
        rows = np.arange(len(self.ids))
        return dict(zip(self.ids, self._points(self.R, self.Q, rows)))

    def step(self, obs, aniso_meta=None):
        """obs: {id: (uv, weight)}. Returns (positions, info).

        [L11; Part 4 sole path] ``aniso_meta`` maps track id ->
        ``(theta, var_across, var_along, dim)`` (see
        :func:`_aniso_params`).  When metadata is supplied the
        per-observation data residual is projected onto the
        keypoint's (normal, tangent) axes and scaled by
        ``(sigma_n, sigma_t)`` -- still exactly 2 residual rows per
        observation, so the sparsity pattern ``S`` below is unchanged.
        Missing/invalid metadata falls back to the isotropic row for
        that observation.  (The ``enable_anisotropic_kp`` flag is
        deleted; meta presence is the switch.)"""
        # [p6ext audit] the weight must be finite too: an inf/nan
        # weight passed `> 0` and poisoned the sqrt-weighted solve.
        o = np.array([n for n, p in enumerate(self.ids) if p in obs and obs[p][1] > 0
                      and np.isfinite(obs[p][1])
                      and np.isfinite(obs[p][0]).all()], int)
        if len(o) == 0:
            return self.positions(), dict(n_obs=0, prior_driven_frac=1.0)
        uv = np.array([obs[self.ids[n]][0] for n in o], float)
        sw = np.sqrt([obs[self.ids[n]][1] for n in o])[:, None]
        M, G, Q0, R0 = len(self.G), self.G, self.Q.copy(), self.R.copy()
        E = self._edges()
        a, b = E[:, 0], E[:, 1]
        length = np.maximum(np.linalg.norm(G[a] - G[b], axis=1), 1e-9)

        def unpack(x):
            x = x.reshape(M, 6)
            return Rotation.from_rotvec(x[:, :3]).as_matrix() @ R0, Q0 + x[:, 3:], x

        def arap(R, Q, i, j):
            return np.einsum("eij,ej->ei", R[i], G[j] - G[i]) - (Q[j] - Q[i])

        # [L11] per-observation anisotropy params (None = isotropic row).
        _aniso = [None] * len(o)
        if aniso_meta:  # [Part 4] meta presence is the switch
            for r, n in enumerate(o):
                _aniso[r] = _aniso_params(aniso_meta.get(self.ids[n]),
                                          self.sigma_px)
        _use_aniso = any(p is not None for p in _aniso)

        def residual(x):
            R, Q, d = unpack(x)
            _res = self.proj.project(self._points(R, Q, o)) - uv
            if _use_aniso:
                _data = np.empty_like(_res)
                for r, _p in enumerate(_aniso):
                    _w = float(sw[r, 0])
                    if _p is None:
                        _data[r] = _res[r] * _w / self.sigma_px
                    else:
                        (_nx, _ny), (_tx, _ty), _sn, _st = _p
                        _data[r, 0] = (_res[r, 0] * _nx
                                       + _res[r, 1] * _ny) * _w / _sn
                        _data[r, 1] = (_res[r, 0] * _tx
                                       + _res[r, 1] * _ty) * _w / _st
                out = [_data.ravel()]
            else:
                out = [(_res * sw / self.sigma_px).ravel()]
            if len(E):
                s = (self.se * length)[:, None]
                rot = Rotation.from_matrix(R[a].transpose(0, 2, 1) @ R[b]).as_rotvec()
                out.append(np.hstack([arap(R, Q, a, b) / s, arap(R, Q, b, a) / s,
                                      rot / self.sr]).ravel())
            out.append(np.hstack([d[:, :3] / self.sr, d[:, 3:] / (self.sm * self.spacing)]).ravel())
            return np.concatenate(out)

        S = lil_matrix((2 * len(o) + 9 * len(E) + 6 * M, 6 * M), dtype=int)
        for r, n in enumerate(o):
            for q in self.I[n][self.W[n] > 0]:
                S[2 * r:2 * r + 2, 6 * q:6 * q + 6] = 1
        base = 2 * len(o)
        for r, e in enumerate(E):
            for q in e:
                S[base + 9 * r:base + 9 * r + 9, 6 * q:6 * q + 6] = 1
        base += 9 * len(E)
        for q in range(M):
            S[base + 6 * q:base + 6 * q + 6, 6 * q:6 * q + 6] = 1

        sol = least_squares(residual, np.zeros(6 * M), jac_sparsity=S, loss="huber",
                            f_scale=1.5, max_nfev=25)
        self.R, self.Q, _ = unpack(sol.x)

        support = np.zeros(M, int)
        for n in o:
            support[self.I[n][self.W[n] > 0.1]] += 1
        changed = False
        for e in self._pairs():
            i, j = e
            if not (support[i] and support[j]):
                continue                                  # unobserved: counter frozen
            ln = max(np.linalg.norm(G[i] - G[j]), 1e-9)
            strain = max(np.linalg.norm(arap(self.R, self.Q, [i], [j])),
                         np.linalg.norm(arap(self.R, self.Q, [j], [i]))) / ln
            flip = strain < self.join if e in self.cut_set else strain > self.cut
            self.count[e] = self.count.get(e, 0) + 1 if flip else 0
            if self.count[e] >= self.k_frames:
                self.cut_set ^= {e}
                self.count[e] = 0
                changed = True
        if changed:
            self._reskin()
        return self.positions(), dict(n_obs=len(o),
                                      prior_driven_frac=float((support < 3).mean()))
```

### `p6ext/deform.py:82-105` — def `fit_similarity_2d`

```python
def fit_similarity_2d(src, dst, w=None):
    """dst ~ s R src + t, or None if degenerate."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    w = np.ones(len(src)) if w is None else np.asarray(w, float)
    if len(src) < 2 or w.sum() <= 0:
        return None
    w = w / w.sum()
    a, b = w @ src, w @ dst
    X, Y = src - a, dst - b
    var = w @ (X ** 2).sum(1)
    if var < 1e-12:
        return None
    # [Build Z9.5 F19] degenerate collapsed dst (all points equal)
    # carries no similarity: s would be 0 and every prediction
    # collapses onto the dst centroid, poisoning pred_xy.
    if float((Y ** 2).sum()) < 1e-12:
        return None
    U, S, Vt = np.linalg.svd((Y * w[:, None]).T @ X)
    D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / var
    if not np.isfinite(s) or float(s) <= 1e-6:
        return None
    return s, R, b - s * R @ a
```

### `p6ext/ego.py:56-60` — class `EgoRegime`

```python
class EgoRegime(Enum):
    STATIC = 1
    PLANAR_2D = 2
    TRANSLATION_PARALLAX = 3
    UNOBSERVABLE = 4
```

### `p6ext/ego.py:6-8` — def `_spread`

```python
def _spread(p, wh, grid=3, cells=4):
    c = np.clip((p / np.asarray(wh) * grid).astype(int), 0, grid - 1)
    return len({tuple(x) for x in c}) >= cells
```

### `p6ext/ego.py:153-223` — def `classify_ego_regime`

```python
def classify_ego_regime(prev, cur, background, image_wh, *, noise_px=0.35, min_n=12,
                        min_frac=0.3, min_cells=4, iters=100, seed=0,
                        parallax_norm_px=8.0, gyro_omega=None) -> EgoObs:
    """gyro_omega is reserved: derotation needs a focal length, which is not an input."""
    prev, cur = np.asarray(prev, float), np.asarray(cur, float)
    ok = np.asarray(background, bool) & np.isfinite(prev).all(1) & np.isfinite(cur).all(1)
    p, c = prev[ok], cur[ok]
    if len(p) < max(min_n, 8):
        return _ego_abstain("insufficient_background_tracks")
    if not _spread(p, image_wh, cells=min_cells):
        return _ego_abstain("insufficient_spread")

    state, T = estimate_ego(prev, cur, background, image_wh, noise=noise_px, min_n=min_n,
                            min_frac=min_frac, iters=iters, seed=seed)
    thr = 3 * noise_px
    # [Build Z8a L1] a successful similarity fit no longer
    # short-circuits unconditionally: a two-depth scene under a
    # lateral pan fits ONE similarity to the dominant plane with
    # frac well below 0.9, and the old code stamped PLANAR_2D and
    # never reached the H/F parallax test.  Short-circuit only on
    # a near-perfect fit (frac >= 0.9 AND median residual below
    # 2*noise); otherwise fall through to H/F and the STATIC/PLANAR
    # observation below survives as the fallback when F cannot
    # prove structured parallax (e.g. a tilted planar wall, whose
    # off-similarity residuals H absorbs -- never abstain there).
    fallback = None
    if state != "unobservable":
        s, R, t = T
        resid = np.linalg.norm(s * p @ R.T + t - c, axis=1)
        frac = float((resid <= thr).mean())
        regime = EgoRegime.STATIC if state == "static" else EgoRegime.PLANAR_2D
        # [Build Z9.5 F6] drift_valid only under the near-perfect
        # criterion: the fallback below survives as a REGIME LABEL
        # when H/F are inconclusive (Z8a L1), but stamping
        # drift_valid=True on a frac<<0.9 similarity made the
        # runner adopt it as THE ego transform (drift compensation
        # + dorsal drift residuals) -- a poor fit trusted as drift.
        _sim_trusted = bool(frac >= 0.9
                            and float(np.median(resid)) < 2 * noise_px)
        fallback = EgoObs(regime, True, T, drift_valid=_sim_trusted,
                          confidence=frac)
        if _sim_trusted:
            return fallback

    rng = np.random.default_rng(seed)
    n_iter = max(iters, 300)
    H, h_in = _ransac(_fit_h, _err_h, p, c, 4, thr, n_iter, rng)
    if H is None:
        return fallback if fallback is not None else _ego_abstain(
            "no_consistent_motion_model")
    if h_in.mean() >= 0.9:          # plane or pure rotation: depth is not observable
        return fallback if fallback is not None else _ego_abstain(
            "planar_or_rotation_degenerate")
    F, f_in = _ransac(_fit_f, _err_f, p, c, 8, thr, n_iter, rng)
    off = f_in & (_err_h(H, p, c) > thr)
    # A degenerate F (plane + a few outliers) cannot collect this many off-plane inliers.
    if F is None or f_in.mean() < 0.7 or off.sum() < max(8, int(0.15 * len(p))):
        return fallback if fallback is not None else _ego_abstain(
            "no_structured_parallax")

    score = float(min(1.0, np.median(_err_h(H, p[off], c[off])) / parallax_norm_px))
    e = np.linalg.svd(F.T)[2][-1]
    foe = (float(e[0] / e[2]), float(e[1] / e[2])) if abs(e[2]) > 1e-6 else None
    # [Build Z9.5 F6] coarse similarity from the F-INLIER set, not
    # all background points: under parallax the LSQ fit over both
    # planes is a mush intermediate; consumers (common-fate ego
    # compensation) need the dominant-plane motion.
    return EgoObs(EgoRegime.TRANSLATION_PARALLAX, True,
                  fit_similarity_2d(p[f_in], c[f_in]),
                  drift_valid=False, parallax_observable=True, parallax_score=score,
                  confidence=float(f_in.mean() * score), foe_xy=foe)
```

### `p6ext/ego.py:11-46` — def `estimate_ego`

```python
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
```

### `p6ext/figure.py:124-229` — class `FigureConfig`

```python
class FigureConfig:
    """All thresholds of F.

    ``colour_gate``: Lab distance from the running region prototype a
    frontier pixel may have and still join (22 Lab units ~ a clearly
    different surface; measured fur-vs-seed spreads are <10).
    ``texture_gate``: allowance, in L* units, on |local-std(pixel) -
    local region mean local-std| (default 3.0; measured: within-fur
    deviation from local mean p90 ≈ 2, flat-vs-noisy material step
    ≈ 8 — see growth comment).
    ``close_radius``: morphological closing radius (px) bridging
    narrow rejected channels in the surround before hole-filling
    (interior stripe completion).
    ``texture_window``: neighbourhood size (px) of the local texture
    reference.
    ``parallax_hard``: parallax evidence at/above which a pixel is a
    hard depth edge that growth never crosses.
    ``strength_norm``: B.strength value treated as full weight in
    the REPORTING barrier map.
    ``ownership_weights``: per-cue weights of the border-ownership
    gain fusion (enclosure / consistency / parallax depth order).
    ``step_l_gate`` / ``shade_l_gate`` [Build Z7f audit revision]:
    the shading admission pair.  ``step_l_gate`` bounds the L* step
    between the candidate and the MEAN of its admitted 3x3
    neighbours [Build Z7g: the Z7f all-neighbours ``&=`` test let
    one speckle fur pixel veto every valid neighbour; the mean
    keeps the step seal while diluting single-pixel outliers]
    (~15 L*; chroma neighbours are bounded by ``colour_gate``)
    -- a sharp material step seals at the first pixel while a
    gradual ramp walks.  ``shade_l_gate`` bounds cumulative
    |L* - L*_seed| (~35; never > 100), and [Build Z7g] cumulative
    chroma drift from the seed prototype is bounded by the same
    ``colour_gate``: a shading walk may traverse L* but never
    walks hue onto another material.  There is deliberately NO
    global luminance down-weight: the audit showed loosening all
    L* steps everywhere also loosens them at object boundaries.
    ``texture_coh_hi`` / ``texture_coh_min`` [Build Z7f audit
    revision]: the energy-gated ridge block.  A frontier pixel with
    coherence > ``texture_coh_hi`` AND trace above the interior
    noise floor is blocked when its orientation is incoherent with
    the admitted interior neighbourhood (double-angle resultant <
    ``texture_coh_min``).  Dominant-angle matching is absent by
    design.  ``texture_window`` neighbourhoods are read at TWO
    scales for local std (3x3 fine, 9x9 coarse), both gated by
    ``texture_gate``.
    """
    colour_gate: float = 22.0
    texture_gate: float = 3.0
    # [Phase B/Addendum-4] disputed-admission third witness: when
    # the colour claim and the texture claim DISAGREE on a frontier
    # pixel (exactly one passes), the pixel is admitted only if
    # the enclosure wall measurement at the pixel says it sits on
    # the same side as the agreed core (enclosure >= this gate).
    # Both-pass admits as before; both-fail rejects.  texture_gate
    # itself is NOT loosened (measured cat3 floor flood at wider
    # gates).
    dispute_enc_min: float = 0.65
    # [Phase B/Addendum-4 fix] disputed chains are depth-capped:
    # a disputed pixel's chain depth (disputed-only rings from the
    # nearest both-claims-pass pixel) must stay <= this many px.
    # Measured necessities on cat1: the enclosure field saturates
    # (frac>=0.5 almost everywhere) and typed walls also line the
    # object's own outline, so neither alone arbitrates -- but
    # paw/head recoveries sit within a few px of the agreed core
    # while the t40 sofa flood chained tens of px of disputed-only
    # admissions.  Depth bounds the chain; hole-fill still closes
    # interiors beyond the admitted rim.  Calibrated on traces:
    # offline sweep favoured depth5+enc0.8 but that starved the
    # persist chain at t51; shipped depth7 + enc>=0.65 (cat1 mean
    # IoU 0.474->0.541, t40 FN 2715->1021; cat3 t50 IoU 0.233->0.448
    # with FP DOWN 8119->6082, hind leg recovered).
    dispute_max_depth: float = 7.0
    step_l_gate: float = 15.0
    shade_l_gate: float = 35.0
    texture_coh_hi: float = 0.75
    texture_coh_min: float = 0.35
    texture_window: int = 7
    close_radius: int = 2
    parallax_hard: float = 0.8
    parallax_report_weight: float = 0.5
    min_seed_pixels: int = 5
    soft_sigma: float = 1.0         # prob-edge softening (px)
    strength_norm: float = 2.0
    # [Build Z8b Phase 2A] specialist gates (measure-first; see
    # docs/verification/xray_z8b/findings.md probe tables).
    # [Part 4] L5a DELETED: the 3-band DoG spectrum gate (parked
    # since the Step-1 unwind, then verified negative -- step bleed
    # collapsed cat3 recall to 0.000) plus its stacked abstention
    # heuristics are gone, not parked.
    # [Build Z9.5 F9] floor 0.8 -> 0.5: on TEXTURED subjects the
    # consensus likelihood at the crossing pixel measures 0.5-0.7
    # (its Part-2 uniformity term is depressed by texture
    # variance), so the 0.8 floor sealed every textured cast
    # shadow while clean flat scenes read 0.985+.  The allowance
    # stays layered: |du| stability + chroma ratio bounds +
    # seed drift still gate every crossing pixel, and material
    # steps (shadow ~0, chromaticity fails consensus Part 1)
    # stay sealed -- pinned by test.
    shadow_step_shadow_min: float = 0.5   # L4: cast-shadow step allowance, shadow-likelihood floor
    shadow_step_du_max: float = 0.12      # L4: unit-chroma-direction stability for the step allowance
    shade_dir_du_max: float = 0.25        # L4: hue-direction match to seed for drift widening
    shade_dir_cmin: float = 5.0           # L4: chroma-magnitude floor for direction witnesses
    # [Part 4] enc_texture_ridge removed: texture-ridge augmentation
    # is the sole enclosure path (was runner opt-in True).
    ownership_weights: Tuple[Tuple[str, float], ...] = (
        ("enclosure", 1.0), ("consistency", 1.0), ("parallax", 0.7))
```

### `p6ext/figure.py:295-352` — class `SeedFilterConfig`

```python
class SeedFilterConfig:
    """Knobs of the verified-seed core filter (see
    :func:`filter_seed_points`).  ``app_cos_min``: minimum per-pair
    multi-cue descriptor cosine vs the matched bank anchor.
    ``lab_gate``: Lab distance to the belief prototype a candidate
    may have (same units family as FigureConfig.colour_gate, wider
    because a single place sample is noisier than the region median
    it is compared against).  ``link_radius``: single-linkage
    clustering radius (px) for spatial coherence — callers pass the
    place web's support radius (the same scale memory matching
    uses for pairing; adjacent places sit ~one support radius
    apart).  ``core_frac_min``: fraction of a cluster's points that
    must fall inside the warped belief mask for the cluster to count
    as core.  ``dominance_min``: cold-start (no belief)
    largest-cluster share of survivors (strict).  ``border_frac``:
    frame-border strip (fraction of W/H) rejected when enough
    interior candidates remain (runner Z5 precedent).
    ``min_cluster_points``/``min_kept_points``: abstention floors —
    3 points ≈ 39 seed pixels at the default disc radius, above
    build_figure's own 5-pixel floor with margin for one bad point.
    ``enc_min``: minimum enclosure value at a seed point
    (enclosure-supported interior evidence; calibrated on cat1/cat5
    candidate distributions — legitimate kept points measure
    >= 0.33, border/background junk <= 0.12 — cat3 was NOT used).
    ``cold_reacq_cos`` / ``cold_reacq_frac`` [Build Z7g]: a cluster
    OUTSIDE the warped belief mask may still re-acquire when it is
    a verified COLD foreground cluster (see
    :func:`filter_seed_points` step 5)."""
    app_cos_min: float = 0.45
    enc_min: float = 0.30
    lab_gate: float = 34.0
    link_radius: float = 28.0
    core_frac_min: float = 0.5
    dominance_min: float = 0.5
    border_frac: float = 0.02
    min_cluster_points: int = 3
    min_kept_points: int = 3
    cold_reacq_cos: float = 0.65
    cold_reacq_frac: float = 0.80
    # [Build Z8a.1 #6] frame-border "not figure" APPEARANCE witness:
    # the caller summarises the frame-border strip as dominant
    # appearance MODES (greedy cover, each >= border_mode_min_share
    # of strip pixels, medians in Lab).  Candidates within
    # ``border_app_gate`` of any mode match the border background.
    # A single median + dispersion was measured WRONG for this
    # (cat1/cat5 borders are multi-surface: dispersion 17-30 yet
    # uniformly background except a small subject touch), hence
    # modes.  Abstentions: no modes -> absent; one mode covering
    # >= border_fill_share (0.75: dominance, not plurality) of the
    # strip AND matching >= that share of survivors -> the subject
    # likely fills the frame, abstain.  [Measured on cat1 t53: top
    # share 0.51 with a background-majority candidate pool tripped
    # a 0.5 threshold and blocked a correct application; true
    # fills-frame borders are >=0.75 one appearance, and the
    # min_cluster_points fallback below is the second guard.]
    border_app_gate: float = 18.0
    border_mode_min_share: float = 0.15
    border_fill_share: float = 0.75
```

### `p6ext/figure.py:1850-2006` — class `TemporalFigurePersistence`

```python
class TemporalFigurePersistence:
    """Verified-F temporal seed persistence (second seed source).

    Holds the last VERIFIED F mask plus its interior Lab prototype.
    Per frame the caller warps the mask forward with backward-map
    flow (cur->prev) and samples interior core points; those points
    enter :func:`filter_seed_points` gated by the CURRENT frame's
    enclosure and by Lab consistency to the stored prototype, so
    drift onto blanket/blinds/shelf self-terminates.  ``ttl`` bounds
    consecutive unpopped frames: exceeding it drops the state and
    the caller abstains (no coordinate coasting, no Z4-style
    hacks).  Refresh happens ONLY through :meth:`store` on a
    verified pop.  Cold start (no state): no temporal candidates --
    the caller seeds from matched anchors only.
    """
    mask: Optional[np.ndarray] = None
    lab: Optional[np.ndarray] = None
    age: int = 0
    ttl: int = 5

    @property
    def active(self) -> bool:
        return self.mask is not None and bool(np.asarray(self.mask).any())

    def clear(self) -> None:
        self.mask = None
        self.lab = None
        self.age = 0

    def store(self, mask: np.ndarray, image: np.ndarray,
              lab_points: Optional[np.ndarray] = None,
              preserve_lab: bool = False) -> bool:
        """Record a verified F mask + interior Lab prototype.
        Returns False (state untouched) if the mask has no interior
        to prototype from.

        Prototype purity [Build Z7e]: when ``lab_points`` (the
        cold-verified kept seed points of this frame) are given,
        the prototype is the median Lab AT THOSE POINTS -- never
        over the grown mask, whose frontier may have leaked onto
        blanket/blinds (a contaminated prototype would then gate
        temporal points IN instead of out, self-sustaining the
        leak).  Temporal-only pops pass ``preserve_lab=True`` to
        refresh the mask geometry while keeping the pure
        prototype; drifted points then fail the Lab gate and the
        track self-terminates."""
        m = np.asarray(mask, bool)
        if m.ndim != 2 or not m.any():
            return False
        if np.ndim(image) == 3 and np.shape(image)[2] == 3:
            # [Build Z7f audit fix] raw input to _rgb_to_lab
            # (uint8 preserved; _rgb01 owns scale normalisation).
            lab = np.stack(_rgb_to_lab(np.asarray(image)), axis=-1)
        elif np.ndim(image) == 2:
            # [p6ext audit] greyscale: CIE L* prototype (a/b = 0)
            # via the same _rgb_to_lab path -- raw grey medians are
            # NOT L* and gated every temporal point out.
            lab = np.stack(_rgb_to_lab(np.repeat(
                np.asarray(image)[..., None], 3, axis=-1)), axis=-1)
        else:
            lab = None
        proto = None
        if preserve_lab and self.lab is not None:
            proto = self.lab
        elif lab_points is not None and len(lab_points) and lab is not None:
            h, w = m.shape
            pts = np.asarray(lab_points, float)
            xs = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
            ys = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
            proto = np.median(lab[ys, xs], axis=0)
        if proto is None:
            core = binary_erosion(m, structure=np.ones((3, 3), bool),
                                  iterations=2)
            src = core if core.any() else m
            if lab is not None:
                proto = np.median(lab[src], axis=0)
            else:
                proto = np.array(
                    [float(np.median(np.asarray(image, float)[src])),
                     0.0, 0.0])
        # [Build Z7e prototype freeze] a later cold refresh may
        # only move the prototype when the new seed Lab agrees
        # with the stored reference (within the seed filter's Lab
        # gate); a far-off candidate (drifted surface) preserves
        # the verified reference instead of re-anchoring onto it.
        if (lab_points is not None and len(lab_points)
                and self.lab is not None and not preserve_lab):
            if float(np.linalg.norm(
                    np.asarray(proto, float) - self.lab)) \
                    > float(SeedFilterConfig().lab_gate):
                proto = self.lab
        self.mask = m.copy()
        self.lab = np.asarray(proto, float)
        # NOTE: age is NOT reset here -- the caller reports the
        # outcome via note_outcome (cold-corroborated pops reset;
        # temporal-only pops age toward TTL expiry).
        return True

    def warp_forward(self, flow_cur_to_prev: np.ndarray) \
            -> Optional[np.ndarray]:
        """Warp the stored mask onto the current grid.  ``flow`` is
        dense backward-map flow (H, W, 2): the prev-frame location
        of current pixel (x, y) is (x + fx, y + fy)."""
        if not self.active:
            return None
        fl = np.asarray(flow_cur_to_prev, float)
        h, w = self.mask.shape
        if fl.shape != (h, w, 2):
            raise ValueError(f"flow shape {fl.shape} != mask {(h, w, 2)}")
        yy, xx = np.mgrid[0:h, 0:w]
        sampled = _sample_bilinear(self.mask.astype(float),
                                   xx + fl[..., 0], yy + fl[..., 1])
        return sampled > 0.5

    def core_points(self, warped: np.ndarray,
                    max_points: int = 48) -> np.ndarray:
        """Interior core candidate points (x, y) from a warped mask:
        eroded-region samples (distance-peak fallback for thin
        masks), stride-capped deterministically."""
        m = np.asarray(warped, bool)
        if m.ndim != 2 or not m.any():
            return np.zeros((0, 2), float)
        core = binary_erosion(m, structure=np.ones((3, 3), bool),
                              iterations=2)
        if not core.any():
            dist = distance_transform_edt(m)
            core = dist >= max(1.0, 0.7 * float(dist.max()))
        ys, xs = np.nonzero(core)
        n = len(xs)
        if n > int(max_points):
            sel = np.linspace(0, n - 1, int(max_points)).round().astype(int)
            xs, ys = xs[sel], ys[sel]
        return np.column_stack([xs.astype(float), ys.astype(float)])

    def note_outcome(self, popped: bool,
                     corroborated: bool = False) -> bool:
        """Age the state by one frame; returns True while it
        survives.

        [Build Z7e decay] only a COLD-CORROBORATED pop (the frame
        contributed bank-matched kept seeds) resets the TTL clock.
        A temporal-only pop -- the stored mask carrying itself --
        ages the state exactly like a failure: after ``ttl``
        consecutive uncorroborated frames the state is dropped and
        the caller abstains, instead of coasting a drifted mask
        forever (measured on cat3: a 29-frame temporal-only carry
        onto the white blanket)."""
        if not self.active:
            return False
        if popped and corroborated:
            self.age = 0
            return True
        self.age += 1
        if self.age > int(self.ttl):
            self.clear()
            return False
        return True
```

### `p6ext/figure.py:779-831` — def `_fuse_gain`

```python
def _fuse_gain(enclosure: np.ndarray, growth: np.ndarray,
               depth_order: Optional[np.ndarray],
               weights: Tuple[Tuple[str, float], ...]) -> np.ndarray:
    """Per-pixel border-ownership gain fusion (read-only layer).

    ``enclosure`` in [0, 1] (dense interior field), ``growth`` in
    [0, 1] (soft F-consistency region, 1 inside the grown mask),
    ``depth_order`` signed [-1, 1] or None.  Output prob in [0, 1].

    [Build Z7f audit fix] the previous symmetric log-odds fusion
    let a saturated enclosure (``enc=1.0`` -> +7.60) exactly cancel
    an absent figure (``cons=-1`` -> -7.60), painting the whole
    enclosed background at prob 0.50 (the orange glow), and let
    ``enc=0.0`` (-7.60) punch holes through grown interior.  The
    corrected fusion treats the three cues by their actual type:

    - ``consistency`` (from ``growth``) is the bipolar backbone,
      clipped to [-0.95, +0.95] before logit -- bounded evidence,
      so no single cue can veto the grown region;
    - ``enclosure`` is UNIPOLAR positive support: clipped to
      [0, 0.85] and scaled by 2 (max +1.7 logit at weight 1), never
      negative -- an unenclosed interior pixel loses nothing, and
      an enclosed exterior gains nothing once the growth gate
      (``growth > 0.01``) is off;
    - ``depth_order`` modulates only where growth already exists
      (``growth > 0.05``), preserving ``near != figure``.

    Exterior plateau (growth 0, enclosure 1) now reads
    sigmoid(-2.94) ~= 0.05; grown interior at enclosure 0 reads
    sigmoid(+2.94) ~= 0.95.  Unknown weight names are skipped;
    ``None`` depth order abstains on that cue.  Vectorised;
    scalar-reference parity is unit-tested (< 1e-6)."""
    wmap = dict(weights)
    enc = np.clip(np.asarray(enclosure, np.float64), 0.0, 1.0)
    gro = np.clip(np.asarray(growth, np.float64), 0.0, 1.0)
    cons = np.clip(2.0 * gro - 1.0, -0.95, 0.95)
    lo = np.zeros(enc.shape, np.float64)
    if "consistency" in wmap:
        lo = lo + float(wmap["consistency"]) \
            * np.log((1.0 + cons) / (1.0 - cons))
    if "enclosure" in wmap:
        lo = lo + np.where(
            gro > 0.01,
            float(wmap["enclosure"]) * np.clip(enc, 0.0, 0.85) * 2.0,
            0.0)
    if depth_order is not None and "parallax" in wmap:
        lo = lo + np.where(
            gro > 0.05,
            float(wmap["parallax"])
            * np.clip(np.asarray(depth_order, np.float64), -1.0, 1.0),
            0.0)
    lo = np.clip(lo, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-lo))).astype(np.float32)
```

### `p6ext/figure.py:355-400` — def `border_appearance_modes`

```python
def border_appearance_modes(lab_img, shape, cfg=None):
    """[Build Z8a.1 #6] dominant frame-border appearance modes.

    Greedy cover of the border-strip Lab pixels of ``lab_img``
    (HxWx3): repeatedly take the median of the remainder, keep its
    inliers within ``border_app_gate``; a mode is recorded when its
    share of the whole strip reaches ``border_mode_min_share``.
    Returns a list of (median Lab (3,), share) or None when the
    strip is degenerate.  Shared by the production runner and the
    IoU evaluator so the witness sees identical inputs."""
    cfg = cfg or SeedFilterConfig()
    arr = np.asarray(lab_img, float)
    if arr.ndim != 3 or arr.shape[2] != 3:
        return None
    h, w = int(shape[0]), int(shape[1])
    if arr.shape[:2] != (h, w):
        return None
    sw = max(1, int(round(float(cfg.border_frac) * w)))
    sh = max(1, int(round(float(cfg.border_frac) * h)))
    # [Build Z8d Part 1 #3a] mask assembly (corners counted once;
    # the old concatenation double-counted the four corners across
    # the top/bottom and left/right strips, biasing mode shares).
    _smask = np.zeros((h, w), bool)
    _smask[:sh] = True
    _smask[-sh:] = True
    _smask[:, :sw] = True
    _smask[:, -sw:] = True
    strip = arr[_smask]
    total = len(strip)
    if total < 8:
        return None
    modes = []
    rem = strip
    for _ in range(4):
        if len(rem) < max(8, 0.05 * total):
            break
        med = np.median(rem, axis=0)
        d = np.sqrt(((rem - med[None, :]) ** 2).sum(axis=1))
        inl = d <= float(cfg.border_app_gate)
        if float(inl.mean()) < 0.05:
            break
        share = float(inl.mean()) * (len(rem) / max(total, 1))
        if share >= float(cfg.border_mode_min_share):
            modes.append((np.median(rem[inl], axis=0), share))
        rem = rem[~inl]
    return modes or None
```

### `p6ext/figure.py:871-1751` — def `build_figure`

```python
def build_figure(image, layers: BoundaryLayers, seeds,
                 parallax: Optional[np.ndarray] = None,
                 depth_order: Optional[np.ndarray] = None, *,
                 cfg: Optional[FigureConfig] = None,
                 seed_source: str = "cold_anchors",
                 seed_info: Optional[Dict[str, object]] = None,
                 enclosure: Optional[np.ndarray] = None,
                 parallax_eroded_mask: Optional[np.ndarray] = None,
                 parallax_corroborated: Optional[np.ndarray] = None
                 ) -> FigureRegion:
    """Grow the figure region F from verified seeds.

    ``image``: (H,W,3) RGB or (H,W) grey (same conventions as B).
    ``layers``: BoundaryLayers for the same frame.
    ``seeds``: bool HxW verified-seed mask (see module contract).
    ``parallax``: optional [0,1] depth-separation evidence map with
    the same shape; None abstains on that cue.
    ``depth_order``: optional signed [-1,1] depth-ORDER map (+1 =
    same order as the seeded surface); consumed only by the
    ownership gain fusion — never as a figure label.  None abstains.
    ``enclosure``: optional precomputed [0,1] dense enclosure map
    (see :func:`_enclosure_map`); when given it is used verbatim
    (after validation) instead of recomputing -- the runner passes
    the map it already diffused this frame [Build Z7h].  None
    computes it internally.
    """
    cfg = cfg or FigureConfig()
    if layers is None:
        raise TypeError("layers is None")
    arr = np.asarray(image)
    is_colour = False
    if arr.ndim == 2:
        shape = arr.shape
        # [Build Z7f audit fix] greyscale enters in CIE L* [0,100]
        # through the SAME _rgb_to_lab normalisation as colour
        # frames (grey read as R=G=B): uint8 [0,255] and float
        # [0,1] inputs now agree, and a max=1 uint8 frame reads
        # near-black (L* < 1) instead of L=1.0 on a 0-255 scale
        # that silently loosened every L* gate by 2.55x.
        _grey3 = np.stack([arr, arr, arr], axis=-1)
        lab_l = np.asarray(_rgb_to_lab(_grey3)[0], float)
        lab_a = np.zeros(shape)
        lab_b = np.zeros(shape)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        is_colour = True
        shape = arr.shape[:2]
        # raw input (uint8 preserved where given): _rgb01 inside
        # _rgb_to_lab owns the single scale normalisation.
        lab_l, lab_a, lab_b = (np.asarray(c, float)
                               for c in _rgb_to_lab(arr))
    else:
        raise ValueError(f"expected (H,W) grey or (H,W,3) RGB, got {arr.shape}")
    if layers.cause.shape != shape:
        raise ValueError(
            f"layers shape {layers.cause.shape} != image shape {shape}")
    seed_mask = _validate_seeds(seeds, shape)
    par: Optional[np.ndarray] = None
    if parallax is not None:
        par = np.asarray(parallax, float)
        if par.shape != shape:
            raise ValueError(f"parallax shape {par.shape} != {shape}")
        if not np.isfinite(par).all():
            raise ValueError("parallax contains non-finite values")
        par = np.clip(par, 0.0, 1.0)
    dord: Optional[np.ndarray] = None
    if depth_order is not None:
        dord = np.asarray(depth_order, float)
        if dord.shape != shape:
            raise ValueError(f"depth_order shape {dord.shape} != {shape}")
        if not np.isfinite(dord).all():
            raise ValueError("depth_order contains non-finite values")
        dord = np.clip(dord, -1.0, 1.0)
    if enclosure is not None:
        # [Build Z7h] caller-precomputed enclosure (the runner
        # already diffused this exact map for its temporal
        # publish; recomputing it here ran the enclosure twice
        # per frame).  Validated like parallax/depth_order and
        # normalised to the production float32 dtype, so a passed
        # map is bit-identical to the internally computed one.
        enclosure = np.asarray(enclosure)
        if enclosure.shape != shape:
            raise ValueError(
                f"enclosure shape {enclosure.shape} != {shape}")
        if not np.isfinite(enclosure).all():
            raise ValueError("enclosure contains non-finite values")
        enclosure = np.clip(enclosure, 0.0, 1.0).astype(np.float32,
                                                         copy=False)

    # [Build Z7c] dense enclosure first: it is a frame-level reused
    # measurement (available even when F abstains on seeds).
    if enclosure is None:
        enclosure, _enc_signed = _enclosure_map(
            arr, is_colour, layers,
            texture_ridge=True)  # [Part 4] sole path

    n_seed = int(seed_mask.sum())
    available = {"consistency": True, "enclosure": True,
                 "parallax": (par is not None or dord is not None),
                 "shadow": bool((layers.available or {}).get("shadow",
                                                             False))}

    def _abstain(reason: str) -> FigureRegion:
        z = np.zeros(shape, bool)
        return FigureRegion(mask=z, prob=z.astype(np.float32),
                            contour=z.copy(), abstain_reason=reason,
                            available=available, contributions={},
                            seed_pixels=n_seed, mask_pixels=0,
                            enclosure=enclosure, ownership=None,
                            seed_source=seed_source,
                            seed_info=dict(seed_info or {}))

    if n_seed < int(cfg.min_seed_pixels):
        return _abstain("insufficient_seeds")

    tex = np.asarray(layers.texture, float)
    # Material-value field for the consistency test: local L* std in
    # a 5x5 window.  B.texture itself cannot serve (it is a two-sided
    # boundary-DIFFERENCE field: it ramps across a material step, so
    # a local test on it walks across; measured leak 0.99).  Local std
    # is ~constant within a material and steps at its edge.
    # [Build Z7f audit revision] EDGE-AWARE (bilateral) local std
    # for the fine scale: window weights fall off with Lab distance
    # to the centre pixel (sigma 20 -- plain-like within a material
    # and across same-material seams where dE <= ~20, excluding
    # other-material neighbours at dE >= ~40; a smaller sigma was
    # measured to let the window follow a creeping candidate's own
    # side and reopen the iso|stripe seam), so a window straddling a
    # material edge reads the CENTRE side's variance instead of a
    # straddle spike.  The plain windowed std spiked within 2 px
    # of every strong edge and vetoed own-side candidates there
    # (measured stall: 61% of the stalled frontier on a shaded-
    # brown scene failed dt3 at the disk arc; coverage capped
    # ~0.58-0.75 despite colour gates passing).  Creep protection
    # is preserved: a candidate across a seam gets its own side's
    # std (bilateral window follows the centre pixel), which still
    # mismatches the interior reference when the materials'
    # textures differ; same-colour texture seams keep weight ~1
    # (dE~0) and behave exactly as the plain window did.
    # [Build Z9.5 F9b] windowed luminance-step map for the shadow
    # lstd bypass (see _shadow_bypass in the growth loop).  The
    # +-4px opposite difference matches the lstd9 window radius:
    # approach candidates up to 4px before the step already carry
    # straddle-inflated readings (measured flat-scene stall at
    # x=43 with a +-2px witness, edge at 48).
    _Ls9 = gaussian_filter(lab_l, 1.0, mode="nearest")
    _Lp = np.pad(_Ls9, 4, mode="edge")
    _lstep2 = np.maximum(
        np.abs(_Lp[4:-4, 8:] - _Lp[4:-4, :-8]),
        np.abs(_Lp[8:, 4:-4] - _Lp[:-8, 4:-4]))
    lstd = _bilateral_lstd(lab_l, lab_a, lab_b)
    proto = np.array([np.median(lab_l[seed_mask]),
                      np.median(lab_a[seed_mask]),
                      np.median(lab_b[seed_mask])])
    d_glob = np.sqrt((lab_l - proto[0]) ** 2 + (lab_a - proto[1]) ** 2
                     + (lab_b - proto[2]) ** 2)
    global_ok = d_glob <= (2.0 * float(cfg.colour_gate))
    par_hard = (par >= float(cfg.parallax_hard)) if par is not None else None
    # [Build Z8b L4] shadow/shading witnesses (measure-first):
    # the unit chroma direction u=(a,b)/||(a,b)|| is stable under
    # multiplicative shading (synthetic linear-multiply cast shadow
    # |du|=0.008-0.018, smooth ramp |du|~0.018) while a/L*
    # normalised chromaticity is not (|du| 0.38-0.42 on the ramp);
    # a material change moves u by 0.205 and a neutral step has no
    # measurable direction at all.  Direction witnesses therefore
    # require chroma magnitude >= shade_dir_cmin on BOTH sides.
    _Cmag = np.hypot(lab_a, lab_b)
    _Ua = np.where(_Cmag > 1e-9, lab_a / np.maximum(_Cmag, 1e-9), 0.0)
    _Ub = np.where(_Cmag > 1e-9, lab_b / np.maximum(_Cmag, 1e-9), 0.0)
    _seed_dir = None
    _sd_ok = seed_mask & (_Cmag >= float(cfg.shade_dir_cmin))
    if _sd_ok.any():
        _seed_dir = np.array([np.median(_Ua[_sd_ok]),
                              np.median(_Ub[_sd_ok])])
    _shade_dir_ok = np.zeros(shape, bool)
    if _seed_dir is not None:
        _shade_dir_ok = (_Cmag >= float(cfg.shade_dir_cmin)) & (
            np.hypot(_Ua - _seed_dir[0], _Ub - _seed_dir[1])
            <= float(cfg.shade_dir_du_max))
    # [Build Z9.5 F9] the shadow likelihood is an EDGE property
    # ridge-assigned by consensus; on textured subjects it is
    # spotty exactly at the frontier pixel (measured row profile
    # 0.008/0.234 at the crossing columns vs 0.965 two px on).
    # Pool 5x5 so a candidate within 2px of shadow-consistent
    # edge pixels can use the witness (same 5x5 pooling consensus
    # applies to its own activity maps).
    if layers.shadow is None:
        _shadow_map = np.zeros(shape, float)
    else:
        from scipy.ndimage import maximum_filter as _mf5
        _shadow_map = _mf5(np.asarray(layers.shadow, float),
                           size=5, mode="nearest")
    _dc_seed = np.hypot(lab_a - proto[1], lab_b - proto[2])
    _shade_l_wide = min(100.0, 2.0 * float(cfg.shade_l_gate))
    # Shading-walk widening on global_ok: hue-direction-matched,
    # chroma-seed-strict pixels may traverse L* up to the wide bound.
    # [Build Z9.5 F9] under a linear multiply, Lab chroma scales
    # ~s^(1/3) together with L*: an absolute |dc| bound rejects a
    # strong cast shadow on a chromatic material even when the hue
    # direction is perfectly preserved.  Accept the scale-aware
    # alternative (direction-stable + magnitude ratio in bounds);
    # the absolute bound stays for the non-directional path.
    _C_seed = float(np.hypot(proto[1], proto[2]))
    _Cr_seed = _Cmag / max(_C_seed, 1e-9)
    _dc_ok_seed = (_dc_seed <= float(cfg.colour_gate)) | (
        (_Cr_seed >= 0.2) & (_Cr_seed <= 5.0))
    global_ok = global_ok | (_shade_dir_ok
                             & _dc_ok_seed
                             & (np.abs(lab_l - proto[0]) <= _shade_l_wide))
    # [Build Z8b L2b] parallax arbitration maps: None eroded-mask
    # keeps the legacy unconditional par_hard behaviour.
    _par_eroded = None
    _par_corr = None
    if par_hard is not None and parallax_eroded_mask is not None:
        _par_eroded = np.asarray(parallax_eroded_mask, bool)
        if _par_eroded.shape != shape:
            raise ValueError(
                f"parallax_eroded_mask shape {_par_eroded.shape} != {shape}")
        _par_corr = (np.zeros(shape, bool)
                     if parallax_corroborated is None
                     else np.asarray(parallax_corroborated, bool))
        if _par_corr.shape != shape:
            raise ValueError(
                f"parallax_corroborated shape {_par_corr.shape} != {shape}")

    # [Build Z7f audit revision] shading gate: NO global luminance
    # down-weight anywhere.  Admission requires ALL of:
    #   (a) STRICT ADJACENT step [Build Z7g: vs the MEAN of admitted
    #       3x3 neighbours]: the mean admitted neighbour agrees
    #       with the candidate in BOTH L* (|dL*| <= step_l_gate, ~15)
    #       AND chroma (hypot(da*, db*) <= chroma_gate); a step edge can
    #       only be admitted one pixel past the line and then the
    #       next frontier row always has the far side as a neighbour,
    #       so a black-on-grey boundary seals at the first pixel --
    #       while a gradual shading ramp (adjacent steps ~2-3 L*,
    #       chroma ~0) walks freely;
    #   (b) BOUNDED CUMULATIVE drift from the SEED prototype
    #       |L* - L*_seed| <= shade_l_gate (~35, half the legacy
    #       global 2*colour_gate, never > 100) plus the unchanged
    #       global colour gate: a ramp can cross a wide shaded
    #       cosphere but cannot wander into a different material.
    # This is the audit's calibrated replacement for the v1 global
    # lum_weight (which loosened every L* step everywhere, including
    # at sharp object boundaries).
    _seed_proto = np.array([float(np.median(lab_l[seed_mask])),
                            float(np.median(lab_a[seed_mask])),
                            float(np.median(lab_b[seed_mask]))])
    _step_l = float(cfg.step_l_gate)
    _step_c = float(cfg.colour_gate)
    _shade_l = float(cfg.shade_l_gate)

    # [Build Z7f audit revision] texture consistency vs the eroded
    # interior (excluding the 2px frontier band):
    #   (a) multi-scale local std of L*: 3x3 (fine grain) AND 9x9
    #       (coarse grain) both compared to the interior reference
    #       at cfg.texture_gate -- two materials matched at one
    #       window size rarely match at both, and fine-scale-only
    #       tests creep across fur/blinds grain changes;
    #   (b) energy-gated high-coherence ridge block: a candidate
    #       whose ENTERED material is a strongly oriented
    #       (coh > texture_coh_hi) energetic ridge (trace above the
    #       interior noise floor) incoherent with the admitted
    #       interior neighbourhood is blocked -- a linear ridge
    #       (blinds slat, carpet stripe) cannot creep into
    #       isotropic fur, while a smooth shading ramp (high coh,
    #       ~zero energy) is never blocked.  Dominant-angle
    #       MATCHING (candidate angle vs seed angle) is deliberately
    #       absent: seed-side orientation is unstable on sub-pixel
    #       seeds and fur orientation varies within one subject
    #       (audit B.3).  Orientation ahead of the candidate is
    #       read by an outward probe (see the block below) because
    #       the candidate pixel's own tensor straddles the seam.
    # Structure tensor on CIE L*, no new feature bank.
    _gx = sobel(lab_l, axis=1, mode="nearest")
    _gy = sobel(lab_l, axis=0, mode="nearest")
    # 9x9 integration support: a 5x5 tensor is incoherent within
    # +-2 px of a material boundary (the frontier band itself), so
    # a ridge candidate there reads coh~0.5 and slips the block;
    # at 9x9 the stripe side reads coh=1.0 from its core to a few
    # px of its edge while isotropic fur stays ~0.29.
    _jxx = uniform_filter(_gx * _gx, size=9, mode="nearest")
    _jyy = uniform_filter(_gy * _gy, size=9, mode="nearest")
    _jxy = uniform_filter(_gx * _gy, size=9, mode="nearest")
    _ori_energy = _jxx + _jyy
    _den = _ori_energy + 1e-12
    _ori_ux = (_jxx - _jyy) / _den
    _ori_uy = (2.0 * _jxy) / _den
    _ori_coh = np.sqrt(_ori_ux ** 2 + _ori_uy ** 2)
    _lstd3 = lstd
    # [Build Z7g] coarse scale is BILATERAL too (9x9, sigma 20):
    # the plain window spiked within 4 px of every edge.  The
    # bilateral window reads the centre pixel's own side at BOTH
    # scales ([Part 4] the old dilated typed-edge abstention band
    # that used to mask this term is deleted); cross-material
    # candidates still mismatch because their own-side std is the
    # new material's.
    lstd9 = _bilateral_lstd(lab_l, lab_a, lab_b, size=9, sigma=20.0)

    # Frontier growth with a running region prototype (median Lab +
    # median texture over the current region) for the legacy local
    # colour term, plus the audit's LOCAL ADJACENT terms above.  A
    # gradual shading drift is tracked by the updating prototype; an
    # abrupt step cannot be crossed because every frontier pixel at
    # the step is far from the current prototype AND fails the
    # adjacent-step test against its admitted neighbours.  Per-pixel
    # rejection does not stop growth around the pixel (the frontier
    # is a ring), so isolated interior outliers become fillable
    # holes, not walls.
    region = seed_mask.copy()
    # [Phase B/Addendum-4] disputed chain depth per pixel (0 at
    # seeds and both-claims-pass admissions; +1 per disputed ring).
    _disp_depth = np.full(shape, -1, np.int16)
    _disp_depth[seed_mask] = 0
    # [Phase B/Addendum-4 fix] disputed-admitted pixels never enter
    # the texture/orientation references: admitted into a leaked
    # surround they would recolour the local reference sofa-like
    # within 2 rings and turn the flood both-claims-pass
    # (measured cat1 t40: FP 11845 with pollution, depth cap alone
    # powerless because depth resets at polluted both-pass px).
    _disp_mask = np.zeros(shape, bool)
    # [Build Z8a.1 #5] par_hard reporting counters (read-only;
    # surfaced via seed_info for stats/x-ray provenance).
    _par_frontier_vetoes = 0
    _dispute_admitted_px = 0
    # [Build Z9.5 F17] 4-connected (cross) morphology for the
    # growth frontier + closing: the old 3x3 ones kernel let the
    # frontier leak diagonally through corner-touching 1px
    # barriers (diagonal seam pixels touch only at corners; an
    # 8-connected dilation steps across the corner onto
    # same-material pixels beyond, and square closing bridges
    # the same gap at mask stage).  The interior-reference
    # erosion keeps the legacy 3x3 square: applying the cross
    # there was measured to break the ridge-block seal on
    # iso->stripes scenes (seal 0.00 -> creep 0.98) -- the
    # diamond erosion admits seam-straddling rind pixels into
    # ref_src, poisoning the orientation resultant.
    kernel = np.ones((3, 3), bool)
    _kernel_x = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
    win = int(cfg.texture_window)
    # [Build Z7g perf] coordinate grids hoisted out of the ring
    # loop (Z7f rebuilt two full-frame mgrid arrays per ring).
    _yy_g, _xx_g = np.mgrid[0:shape[0], 0:shape[1]]
    # Scale-normalized outward probe distances [Build Z7g]: the
    # Z7f literals (6 / 16 px) were tuned at one resolution.
    # The fractions scale the probes with frame size; the floors
    # are the calibrated literals themselves -- measured on the
    # Z7f synthetics, a near probe below 6 px lands inside the
    # 9x9 tensor straddle band (coh 0.5-0.7 vs 1.0 at +6 px) and
    # a far probe below 16 px stays on a shading slope (blocking
    # legitimate ramps), so at/below the reference scale the
    # probes are exactly the Z7f distances and grow only on
    # larger frames.
    _p_near = max(6.0, 0.04 * float(min(shape)))
    _p_far = max(16.0, 0.08 * float(min(shape)))
    # [Build Z7g] iteration cap H*W (a frontier ring can need at
    # most one step per mask pixel -- e.g. a long thin winding
    # limb); the loop still breaks the moment the frontier is
    # empty or admits nothing.
    for _ in range(shape[0] * shape[1]):
        frontier = binary_dilation(region, structure=_kernel_x) & ~region
        if not frontier.any():
            break
        ys, xs = np.nonzero(frontier)
        pl = float(np.median(lab_l[region]))
        pa = float(np.median(lab_a[region]))
        pb = float(np.median(lab_b[region]))
        dloc = np.sqrt((lab_l[ys, xs] - pl) ** 2
                       + (lab_a[ys, xs] - pa) ** 2
                       + (lab_b[ys, xs] - pb) ** 2)
        # (a) adjacent-step test vs the MEAN of admitted 3x3
        # neighbours [Build Z7g]: the Z7f &= over every neighbour
        # let a single admitted speckle fur pixel (one outlier
        # inside `region`) veto all valid neighbours of a frontier
        # pixel.  The mean keeps the sharp-step seal (a candidate
        # just past a material step differs from its admitted
        # neighbours' mean by the step) while one outlier among
        # several admitted neighbours dilutes instead of vetoing.
        _ys0 = np.clip(ys, 0, shape[0] - 1)
        _xs0 = np.clip(xs, 0, shape[1] - 1)
        _n_cnt = np.zeros(len(ys), np.float64)
        _sum_l = np.zeros(len(ys), np.float64)
        _sum_a = np.zeros(len(ys), np.float64)
        _sum_b = np.zeros(len(ys), np.float64)
        for _dy in (-1, 0, 1):
            for _dx in (-1, 0, 1):
                if _dy == 0 and _dx == 0:
                    continue
                _qy = np.clip(ys + _dy, 0, shape[0] - 1)
                _qx = np.clip(xs + _dx, 0, shape[1] - 1)
                _in = region[_qy, _qx]
                _n_cnt += _in
                _sum_l += np.where(_in, lab_l[_qy, _qx], 0.0)
                _sum_a += np.where(_in, lab_a[_qy, _qx], 0.0)
                _sum_b += np.where(_in, lab_b[_qy, _qx], 0.0)
        _den_nn = np.maximum(_n_cnt, 1e-9)
        _near_ok = (_n_cnt > 0) \
            & (np.abs(lab_l[_ys0, _xs0] - _sum_l / _den_nn) <= _step_l) \
            & (np.hypot(lab_a[_ys0, _xs0] - _sum_a / _den_nn,
                        lab_b[_ys0, _xs0] - _sum_b / _den_nn) <= _step_c)
        # [Build Z8b L4] cast-shadow step allowance: a SHARP luminance
        # step may be crossed only when the shadow specialist flags
        # the candidate (shadow >= 0.8; synthetic linear-multiply
        # shadow reads 0.985-0.990 at the edge, real strong steps
        # read ~0), the unit chroma direction is stable vs the
        # admitted-neighbour mean (|du| <= 0.12; cast shadow
        # 0.008-0.018 vs material change 0.205), BOTH chromas are
        # measurable (>= 5), and the adjacent chroma step stays
        # within colour_gate.  Neutral steps never qualify
        # (C < 5 and shadow == 0); cat1 fur->blanket stays sealed
        # (blanket chroma ~1.8, shadow ~0 at the seam).
        _mCa = _sum_a / _den_nn
        _mCb = _sum_b / _den_nn
        _mC = np.hypot(_mCa, _mCb)
        _mUa = np.where(_mC > 1e-9, _mCa / np.maximum(_mC, 1e-9), 0.0)
        _mUb = np.where(_mC > 1e-9, _mCb / np.maximum(_mC, 1e-9), 0.0)
        # [Build Z9.5 F9] scale-aware chroma: Lab chroma scales
        # with the shadow multiply, so the old absolute step bound
        # rejected strong shadows on chromatic materials.  Ratio
        # bound + |du| + consensus shadow>=0.8 (which itself
        # verifies chromaticity preservation) layer instead.
        _shadow_step = (_n_cnt > 0) \
            & (_shadow_map[_ys0, _xs0]
               >= float(cfg.shadow_step_shadow_min)) \
            & (_Cmag[_ys0, _xs0] >= float(cfg.shade_dir_cmin)) \
            & (_mC >= float(cfg.shade_dir_cmin)) \
            & (_Cmag[_ys0, _xs0] / np.maximum(_mC, 1e-9) >= 0.2) \
            & (_Cmag[_ys0, _xs0] / np.maximum(_mC, 1e-9) <= 5.0) \
            & (np.hypot(_Ua[_ys0, _xs0] - _mUa,
                        _Ub[_ys0, _xs0] - _mUb)
               <= float(cfg.shadow_step_du_max))
        # (b) bounded cumulative drift from the seed prototype:
        # |L* - L*_seed| <= shade_l_gate AND cumulative chroma
        # hypot(a*-a*_seed, b*-b*_seed) <= colour_gate [Build Z7g].
        # A shading walk may traverse L* (<=35) but never drifts
        # hue onto another material (the cat1 blanket walk and
        # cat5 horn leak walked chroma step-by-step under Z7f).
        _drift_l_bound = np.where(_shade_dir_ok[ys, xs],
                                  _shade_l_wide, _shade_l)
        _drift_ok = (np.abs(lab_l[ys, xs] - _seed_proto[0])
                     <= _drift_l_bound) \
            & ((np.hypot(lab_a[ys, xs] - _seed_proto[1],
                         lab_b[ys, xs] - _seed_proto[2]) <= _step_c)
               # [Build Z9.5 F9] hue-stable scaled chroma (shadow
               # multiply) is not cumulative hue drift.
               | (_shade_dir_ok[ys, xs]
                  & (_Cr_seed[ys, xs] >= 0.2) & (_Cr_seed[ys, xs] <= 5.0)))
        # Local surface reference: mean of the local-std fields over
        # the ERODED region (interior, excluding the 2px frontier
        # band) part of a small window around each frontier pixel.
        # Erosion is essential (see git history): referencing the
        # full region lets admitted ramp pixels drag the reference
        # across a material step.
        interior = binary_erosion(region, structure=kernel, iterations=2)
        # [Build Z7f audit hygiene] the seed core belongs to the
        # reference from iteration 0.  Before the grown region is
        # large enough to have a two-pixel erosion, falling back to
        # the whole frontier lets the first admitted rind define
        # the texture/orientation references; the seed is the only
        # evidence known to be interior at that point.
        ref_src = interior | seed_mask
        _ref_nodisp = ref_src & (~_disp_mask)
        if int(_ref_nodisp.sum()) >= 3:
            ref_src = _ref_nodisp
        # [Build Z7g perf] per-ring uniform_filters run on the
        # active crop (region+frontier bbox padded by win+4)
        # instead of the whole frame.  The pad exceeds every
        # window radius used here (win and 3), so values sampled
        # at frontier pixels are IDENTICAL to the full-frame
        # computation (mode="nearest" edge replication cannot
        # reach win+4 px inward).
        _pad = int(win) + 4
        _rys2, _rxs2 = np.nonzero(region)
        _cy0 = max(0, int(_rys2.min()) - _pad)
        _cy1 = min(shape[0], int(_rys2.max()) + _pad + 1)
        _cx0 = max(0, int(_rxs2.min()) - _pad)
        _cx1 = min(shape[1], int(_rxs2.max()) + _pad + 1)
        _sl = (slice(_cy0, _cy1), slice(_cx0, _cx1))
        _win_n = float(win * win)

        def _uf(field, size):
            return uniform_filter(field[_sl], size=size,
                                  mode="nearest")
        # [Build Z9.5 F9] reference samples shadow-excluded: ref
        # pixels within the (pooled) shadow edge band carry
        # bilateral-lstd readings inflated by the window
        # straddling the multiply step (measured 13.7 vs clean
        # medians 5.6 lit / 2.9 shadow), biasing tref so neither
        # side's candidates match.  Clean-sided refs only; fall
        # back to all refs if exclusion would empty the pool.
        _ref_clean = ref_src & (_shadow_map
                                < float(cfg.shadow_step_shadow_min))
        _ref_use = _ref_clean if int(_ref_clean.sum()) >= 3 else ref_src
        cnt_c = _uf(_ref_use.astype(np.float64), size=win) * _win_n
        tsum3_c = _uf(np.where(_ref_use, _lstd3, 0.0), size=win) * _win_n
        tsum9_c = _uf(np.where(_ref_use, lstd9, 0.0), size=win) * _win_n
        _oys = ys - _cy0
        _oxs = xs - _cx0
        cnt = cnt_c[_oys, _oxs]
        tref3 = np.where(cnt >= 3.0,
                         tsum3_c[_oys, _oxs] / np.maximum(cnt, 1e-9),
                         float(np.median(_lstd3[_ref_use])))
        tref9 = np.where(cnt >= 3.0,
                         tsum9_c[_oys, _oxs] / np.maximum(cnt, 1e-9),
                         float(np.median(lstd9[_ref_use])))
        # [Build Z7f audit revision] the adjacent-step test stands
        # ALONGSIDE the legacy local term as an alternative path:
        # admission needs the legacy gate against the running
        # median OR (adjacent steps all within gate AND bounded
        # seed drift).  The OR is essential -- the running median
        # is dominated by the majority-bright side of a shaded
        # cosphere, so the legacy term alone stalls shading at the
        # median while the adjacent test walks it (measured: legacy
        # replica stalls at x~72 on the sigma=2 ramp scene;
        # adjacent-only crosses, cv2 Lab round-trip quantisation
        # notwithstanding).  The global seed-prototype gate bounds
        # total departure on both paths.
        # [Build Z9.5 F9] a shadow-crossing candidate's bilateral
        # lstd pair is not comparable to the lit-side reference
        # (the window straddles the multiply step; measured stall
        # at the default gate on textured shadow scenes).  The
        # _shadow_step witness (consensus shadow + |du| + ratio)
        # already vetted this pixel; neutralise the lstd pair
        # for it.  Interior growth past the edge re-references
        # against the windowed eroded interior as usual.
        # [Build Z9.5 F9b] the neutralisation additionally requires
        # an actual LUMINANCE STEP vs the admitted neighbours: a
        # same-colour texture seam fires the shadow witness
        # (chromaticity preserved, seam shadow likelihood measured
        # 0.84) yet has no multiply step -- there the lstd pair is
        # exactly the gate that must seal (measured leak 5.3 cols
        # without this condition on the z7b texture scene).
        _lstd_ok = (np.abs(_lstd3[ys, xs] - tref3)
                    <= float(cfg.texture_gate)) \
            & (np.abs(lstd9[ys, xs] - tref9)
               <= float(cfg.texture_gate))
        # [Build Z9.5 F9b] approach-side candidates (2px before
        # the step) also straddle: their own dL* vs admitted
        # neighbours is ~0 but the step sits inside their lstd
        # window -- witness it with the precomputed windowed
        # step map (smoothed L*, +-2px opposite difference).
        _shadow_bypass = _shadow_step & (
            (np.abs(lab_l[_ys0, _xs0] - _sum_l / _den_nn)
             > 0.35 * _step_l)
            | (_lstep2[_ys0, _xs0] > _step_l))
        # [Phase B/Addendum-4] separate colour/texture CLAIMS
        # instead of AND-vetoing them: a frontier pixel is admitted
        # when both claims pass; when they DISAGREE (exactly one
        # passes) the third witness -- the enclosure wall between
        # the pixel and the agreed core (enclosure value AT the
        # pixel, same diffusion that gates the seed filter) --
        # arbitrates.  Both-fail still rejects.  The ridge block
        # and par_hard vetoes below still apply to every path.
        _colour_claim = global_ok[ys, xs] \
            & ((dloc <= float(cfg.colour_gate))
               | ((_near_ok | _shadow_step) & _drift_ok))
        _texture_claim = _lstd_ok | _shadow_bypass
        _disputed = _colour_claim ^ _texture_claim
        _nb_depth = np.full(len(ys), 10 ** 6, np.int64)
        for _dy in (-1, 0, 1):
            for _dx in (-1, 0, 1):
                if _dy == 0 and _dx == 0:
                    continue
                _qy = np.clip(ys + _dy, 0, shape[0] - 1)
                _qx = np.clip(xs + _dx, 0, shape[1] - 1)
                _in = region[_qy, _qx]
                _nb_depth = np.where(
                    _in,
                    np.minimum(_nb_depth,
                               _disp_depth[_qy, _qx].astype(np.int64)),
                    _nb_depth)
        # [Cleanup-1] B5 border can't-tell is encoded as the
        # neutral enclosure 0.5 (exact float; only the encoder
        # writes it).  Silent treatment as < dispute_enc_min made
        # can't-tell act as a NO vote.  Now: abstain waives the
        # enclosure-LEVEL requirement (the depth cap below still
        # governs) -- the pixel is neither walled-off nor walled-in
        # by the border band; chain depth from both-pass remains
        # the binding constraint.
        _enc_vals = enclosure[ys, xs]
        _third_witness = ((_enc_vals >= float(cfg.dispute_enc_min))
                          | (_enc_vals == 0.5)) \
            & ((_nb_depth + 1) <= int(cfg.dispute_max_depth))
        ok = (_colour_claim & _texture_claim) \
            | (_disputed & _third_witness)
        # energy-gated high-coherence ridge block [audit B.3]:
        # a candidate is blocked when the material it is ENTERING
        # is a high-coherence energetic ridge AND the admitted
        # interior is orientation-INCOHERENT (double-angle
        # resultant of the eroded interior neighbourhood below
        # texture_coh_min).  No dominant-angle matching anywhere:
        # a coherently-oriented admitted interior (striped fur,
        # a shading ramp) is never blocked by this term, so
        # subject-internal orientation variation (rotating tabby
        # bands) still unites; an isotropic interior (plain fur)
        # cannot creep into a linear ridge (blinds slat, carpet
        # stripe).  Two measured refinements over the naive
        # reading:
        #   * the resultant is taken over the ERODED interior
        #     (ref_src), not the frontier band -- a frontier-band
        #     mean is poisoned within a few iterations by the
        #     first creeping ridge pixels (resultant 0.14 -> 0.98
        #     measured), which then "agree" with the probe and
        #     open the floodgate; the eroded interior stays pure;
        #   * the candidate's own coherence is contaminated at a
        #     material seam (the 9x9 tensor straddles both sides;
        #     boundary candidates read coh<0.75 for ~4 px past the
        #     seam), so coherence/energy are probed a
        #     frame-scaled near distance (_p_near) OUTWARD
        #     (away from the admitted-neighbour centroid) into
        #     candidate-side material.  Isotropic fur ahead reads
        #     coh~0.25 (never strong); a smooth shading ramp reads
        #     high coh at ~zero trace (below the noise floor --
        #     never strong); a linear ridge ahead reads coh=1.0
        #     at full trace.
        # noise floor = 10% of the interior median trace (the
        # audit's trace>noise_floor): a median floor would never
        # fire -- matched-std stripes carry ~the same trace as fur
        # (measured 2150 vs 2400) -- while a smooth ramp's trace
        # (~8) sits two orders below the floor.
        _e_ref = 0.1 * float(np.median(_ori_energy[ref_src]))
        # NOTE: the candidate pixel's OWN coherence is deliberately
        # not a term: within +-4 px of ANY strong edge (including
        # the object's own boundary) the 9x9 tensor straddles the
        # edge and reads coh~1, so an own-pixel test carves a dead
        # band inside every boundary (measured: own-term walls at
        # 4 px inside a greyscale step; small-object capture
        # 0.35).  The outward sustained probe reads candidate-side
        # material clear of the seam instead.
        # [Build Z7g perf] _yy_g/_xx_g hoisted before the loop;
        # the 3x3 centroid sums run on the same active crop.
        _cnt3_c = _uf(region.astype(np.float64), size=3) * 9.0
        _mx3_c = _uf(_xx_g * region, size=3) * 9.0
        _my3_c = _uf(_yy_g * region, size=3) * 9.0
        _dc = np.maximum(_cnt3_c[_oys, _oxs], 1e-9)
        _odx = xs - _mx3_c[_oys, _oxs] / _dc
        _ody = ys - _my3_c[_oys, _oxs] / _dc
        _olen = np.hypot(_odx, _ody)
        _has_dir = _olen > 1e-6
        _pxs = np.clip(np.round(xs + np.where(_has_dir,
                        _p_near * _odx / np.maximum(_olen, 1e-9), 0.0))
                       .astype(int), 0, shape[1] - 1)
        _pys = np.clip(np.round(ys + np.where(_has_dir,
                        _p_near * _ody / np.maximum(_olen, 1e-9), 0.0))
                       .astype(int), 0, shape[0] - 1)
        # sustained-coherence requirement: a single step EDGE also
        # reads coh~1 in the tensor band +-4 px around it, and a
        # probe landing on the object's OWN boundary would block
        # growth ~6 px early (measured: greyscale step coverage
        # stalls at a vertical wall 8 px before the step).  A
        # stripe FIELD stays coherent _p_far-p_near further along the same
        # outward ray; a step does not.  Require both probes.
        _pxs2 = np.clip(np.round(xs + np.where(_has_dir,
                        _p_far * _odx / np.maximum(_olen, 1e-9), 0.0))
                        .astype(int), 0, shape[1] - 1)
        _pys2 = np.clip(np.round(ys + np.where(_has_dir,
                        _p_far * _ody / np.maximum(_olen, 1e-9), 0.0))
                        .astype(int), 0, shape[0] - 1)
        _probe_strong = _has_dir \
            & (_ori_coh[_pys, _pxs] > float(cfg.texture_coh_hi)) \
            & (_ori_energy[_pys, _pxs] > _e_ref) \
            & (_ori_coh[_pys2, _pxs2] > float(cfg.texture_coh_hi)) \
            & (_ori_energy[_pys2, _pxs2] > _e_ref)
        _cand = _probe_strong
        if _cand.any():
            # [Build Z7g perf] cropped filter + offset sampling
            # (identical values at frontier pixels, see above).
            _nb_c = _uf(ref_src.astype(np.float64), size=win)
            _mx_c = _uf(_ori_ux * ref_src, size=win)
            _my_c = _uf(_ori_uy * ref_src, size=win)
            _cys = ys[_cand]
            _cxs = xs[_cand]
            _den_n = np.maximum(_nb_c[_cys - _cy0, _cxs - _cx0], 1e-9)
            _res = np.hypot(_mx_c[_cys - _cy0, _cxs - _cx0] / _den_n,
                            _my_c[_cys - _cy0, _cxs - _cx0] / _den_n)
            _block = _res < float(cfg.texture_coh_min)
            _idx = np.nonzero(_cand)[0]
            ok[_idx[_block]] = False

        if par_hard is not None:
            # [Build Z8b L2b] strong motion-residual ridges block
            # growth OUTSIDE the eroded warped belief mask directly;
            # INSIDE it they block only when corroborated -- the
            # runner's pre-loop cause/T-junction map, or here in-loop
            # when the colour step itself rejects the candidate
            # (~(_near_ok | _shadow_step)).  _near_ok is referenced
            # only inside this loop, by construction.
            if _par_eroded is not None:
                _par_block = par_hard[ys, xs] & (
                    ~_par_eroded[ys, xs] | _par_corr[ys, xs]
                    | (~(_near_ok | _shadow_step)))
                _par_frontier_vetoes += int((_par_block & ok).sum())
                ok = ok & (~_par_block)
            else:
                _par_frontier_vetoes += int(
                    (par_hard[ys, xs] & ok).sum())
                ok = ok & (~par_hard[ys, xs])
        if not ok.any():
            break
        _dispute_admitted_px += int((ok & _disputed).sum())
        _new_depth = np.where(_colour_claim & _texture_claim, 0,
                              _nb_depth + 1)
        _disp_depth[ys[ok], xs[ok]] = _new_depth[ok].astype(np.int16)
        _dm = ok & _disputed
        if _dm.any():
            _disp_mask[ys[_dm], xs[_dm]] = True
        region[ys[ok], xs[ok]] = True

    # Stripe completion: closing bridges narrow rejected channels in
    # the surround (a few px of out-of-gate fur must not leave an
    # interior stripe connected to the exterior), hole-fill then
    # marks enclosed rejected pixels (stripes) interior.  Closing
    # adds at most a ``close_radius`` rind on the exterior boundary.
    # Parallax-hard pixels are removed afterwards and only
    # seed-connected components survive, so closing can never bridge
    # a depth edge into a leak.
    #
    # [Build Z7f audit hygiene] three caps keep that completion
    # from becoming an uncontrolled leak path:
    #   * run the morphology only in the grown region's bounding
    #     box expanded by the closing radius (the active bbox);
    #     pixels outside it cannot be created by completion;
    #   * strong, un-shadowed MULTI/COLOUR_ONLY typed walls are
    #     masked out of the final completion additions.  The mask
    #     is applied geometrically after hole-fill: a wall pixel
    #     added by closing/fill is removed when it lies within
    #     ``close_radius`` of background that is exterior-connected
    #     in the closed set.  Enclosed interior stripes are
    #     retained (their wall pixels are separated from exterior
    #     background by the grown figure), while an exterior
    #     material rind is not painted over merely because closing
    #     bridged a narrow channel.  Shadow-consistent luminance
    #     edges stay fillable, as before;
    #   * already-grown pixels are never removed by this cap: the
    #     wall mask is intersected with ``~region`` and the grown
    #     region is unioned back below.
    _close_r = int(cfg.close_radius)
    _cause = np.asarray(layers.cause)
    _shadow = (np.zeros(shape, float) if layers.shadow is None
               else np.asarray(layers.shadow, float))
    _wall = ((np.isin(_cause, (CAUSE_MULTI, CAUSE_COLOUR_ONLY)))
             & (np.asarray(layers.strength, float)
                >= float(cfg.strength_norm))
             & (_shadow < 0.5)
             & (~region))
    if _close_r > 0 and region.any():
        _rys, _rxs = np.nonzero(region)
        _by0 = max(0, int(_rys.min()) - _close_r)
        _by1 = min(shape[0], int(_rys.max()) + _close_r + 1)
        _bx0 = max(0, int(_rxs.min()) - _close_r)
        _bx1 = min(shape[1], int(_rxs.max()) + _close_r + 1)
        _crop = region[_by0:_by1, _bx0:_bx1]
        _closed_crop = binary_closing(
            _crop, structure=_kernel_x, iterations=_close_r)
        closed = np.zeros(shape, bool)
        closed[_by0:_by1, _bx0:_bx1] = _closed_crop
        closed |= region
    elif region.any():
        closed = region.copy()
    else:
        closed = region.copy()
    filled = binary_fill_holes(closed)
    if _wall.any():
        # Exterior-connected background in the closed set.  Wall
        # additions within the closing radius of that background
        # are an exterior rind/bridge and are removed; wall pixels
        # sealing an enclosed interior stripe are farther than
        # that from exterior background and survive hole-fill.
        _bg_lab, _n_bg = label(~closed)
        if _n_bg:
            _border_labels = np.unique(np.concatenate([
                _bg_lab[0, :], _bg_lab[-1, :],
                _bg_lab[:, 0], _bg_lab[:, -1]]))
            _border_labels = _border_labels[_border_labels > 0]
            if _border_labels.size:
                _ext_bg = np.isin(_bg_lab, _border_labels)
                _near_ext = binary_dilation(
                    _ext_bg, structure=_kernel_x,
                    iterations=max(1, _close_r))
                filled &= ~(_wall & _near_ext)
    _par_stripped_px = 0
    if par_hard is not None:
        _filled_pre_par = filled.copy()
        if _par_eroded is not None:
            filled = filled & (~(par_hard
                                 & (~_par_eroded | _par_corr)))
        else:
            filled = filled & (~par_hard)
        _par_stripped_px = int((_filled_pre_par & ~filled).sum())
    lab_img, _ = label(filled)
    keep = np.unique(lab_img[seed_mask])
    keep = keep[keep > 0]
    # [p6ext audit] when the par_hard strip removed EVERY seed's
    # component, `keep` is empty: under a parallax veto nothing may
    # leak in (the disconnected filled region was previously
    # unioned wholesale).  With par_hard=None the legacy behaviour
    # (filled kept whole) is bit-identical.
    if keep.size:
        added = np.isin(lab_img, keep) & filled
    elif par_hard is not None:
        added = np.zeros(shape, bool)
    else:
        added = filled
    # Union with the grown region: closing may erode border tendrils,
    # and grown pixels are never removed.  The component restriction
    # applies to ADDED pixels only, which is what stops a
    # closing-bridged parallax crossing from becoming a leak.
    mask = region | added
    n_filled = int((mask & ~region).sum())
    if int(mask.sum()) <= n_seed:
        return _abstain("growth_empty")

    contour = mask & ~binary_erosion(mask)
    prob_growth = np.clip(gaussian_filter(mask.astype(np.float64),
                                          float(cfg.soft_sigma),
                                          mode="nearest"),
                          0.0, 1.0)
    # [Build Z7c] border-ownership gain fusion (read-only gain layer;
    # the binary mask above stays the measured consistency region).
    # [Build Z7f audit fix] corrected fusion: enclosure [0,1] as
    # unipolar support, growth [0,1] as the bipolar backbone
    # (see _fuse_gain); the signed map is not retained.
    prob = _fuse_gain(enclosure, prob_growth, dord,
                      tuple(cfg.ownership_weights))
    barrier = _barrier_weight(layers, cfg, par)
    contrib: Dict[str, float] = {}
    cc = np.asarray(layers.cause)[contour]
    for code, name in ((CAUSE_MULTI, "multi_cue"),
                       (CAUSE_COLOUR_ONLY, "colour_only"),
                       (CAUSE_TEXTURE_ONLY, "texture_only"),
                       (CAUSE_MOTION_ONLY, "motion_only"),
                       (CAUSE_LUMINANCE_ONLY, "luminance_only")):
        contrib[f"contour_{name}"] = float(np.mean(cc == code)) \
            if cc.size else 0.0
    contrib["barrier_mean_on_contour"] = float(barrier[contour].mean()) \
        if contour.any() else 0.0
    if par is not None:
        contrib["parallax_mean_on_contour"] = float(par[contour].mean()) \
            if contour.any() else 0.0
    contrib["interior_colour_dist_median"] = float(np.median(d_glob[mask]))
    contrib["interior_b_texture_median"] = float(np.median(tex[mask]))
    contrib["interior_local_std_median"] = float(np.median(lstd[mask]))
    contrib["filled_hole_pixels"] = float(n_filled)
    contrib["seed_pixels"] = float(n_seed)
    contrib["enclosure_mean_in_mask"] = float(enclosure[mask].mean()) \
        if mask.any() else 0.0
    # [Build Z7d] enclosure saturation audit: percentiles, the
    # fraction clipped at exactly 1.0, and in/out contrast (the Z7c
    # barrier saturated ~95% of real frames; contrast near 0 with a
    # clip fraction near 1 flags a saturated field honestly).
    _enc_out = enclosure[~mask]
    contrib["enclosure_mean_out_mask"] = float(_enc_out.mean()) \
        if _enc_out.size else 0.0
    contrib["enclosure_contrast"] = contrib["enclosure_mean_in_mask"] \
        - contrib["enclosure_mean_out_mask"]
    contrib["enclosure_frac_at_1"] = float(np.mean(enclosure >= 1.0 - 1e-6))
    _ep = np.percentile(enclosure, (10.0, 50.0, 90.0))
    contrib["enclosure_p10"] = float(_ep[0])
    contrib["enclosure_p50"] = float(_ep[1])
    contrib["enclosure_p90"] = float(_ep[2])
    contrib["ownership_mean_in_mask"] = float(prob[mask].mean()) \
        if mask.any() else 0.0
    _shadow = getattr(layers, "shadow", None)
    if _shadow is not None and contour.any():
        contrib["shadow_mean_on_contour"] = float(
            np.asarray(_shadow, float)[contour].mean())
    if dord is not None:
        contrib["depth_order_mean_in_mask"] = float(dord[mask].mean()) \
            if mask.any() else 0.0
        contrib["depth_order_mean_on_seeds"] = float(dord[seed_mask].mean()) \
            if n_seed else 0.0
    _si = dict(seed_info or {})
    _si["par_hard_px"] = int(par_hard.sum()) if par_hard is not None else 0
    _si["par_frontier_vetoes"] = int(_par_frontier_vetoes)
    _si["dispute_admitted_px"] = int(_dispute_admitted_px)
    _si["par_stripped_px"] = int(_par_stripped_px)
    return FigureRegion(mask=mask, prob=prob, contour=contour,
                        abstain_reason=None, available=available,
                        contributions=contrib, seed_pixels=n_seed,
                        mask_pixels=int(mask.sum()),
                        enclosure=enclosure, ownership=prob,
                        seed_source=seed_source,
                        seed_info=_si)
```

### `p6ext/figure.py:1808-1846` — def `corroboration_ok`

```python
def corroboration_ok(cold_pts, n_kept, cold_lab_median=None,
                       ref_lab=None, lab_gate=34.0, min_cold=3,
                       min_frac=0.20, strong_cold=6) -> bool:
    """[Build Z8d Part 1 #4] cold-corroboration witness for the
    temporal-persistence TTL reset.

    A pop corroborates (resets TTL + overwrites the stored mask
    with a fresh prototype) only when ALL hold:
    * at least ``min_cold`` cold-verified kept seed points;
    * cold corroboration is substantial: cold points are at
      least ``min_frac`` of all kept seeds OR at least
      ``strong_cold`` independent cold points survive.  (A
      3-point cold minority riding a 90%-temporal cluster --
      the cat5 tree-lock measured at t236: fg_cold=3 of 51
      candidates, 27 kept, 10 inside the true cat mask -- must
      not reset the clock; but 6+ cold points at ~12% share on a
      temporal-dominated still-cat pop (cat5 t99: 6/51) are
      genuine tracked-foreground corroboration -- the pure
      frac>=0.20 form aged those TTLs into coverage loss.)
    * when a stored pure prototype exists, the median Lab at the
      cold points lies within ``lab_gate`` of it (cold points on
      a drifted surface must not re-anchor the track).
    Genuine still-cat persistence passes (cold pool is the
    tracked foreground identity, on-prototype by the seed
    filter's own belief gate).  Non-corroborated pops take the
    temporal-validation path instead (geometry refresh only,
    prototype preserved, TTL ages) -- never a hard abstain."""
    n_cold = 0 if cold_pts is None else len(cold_pts)
    if n_cold < int(min_cold):
        return False
    if n_kept and n_cold < int(strong_cold) \
            and n_cold / float(n_kept) < float(min_frac):
        return False
    if cold_lab_median is not None and ref_lab is not None:
        if float(np.linalg.norm(
                np.asarray(cold_lab_median, float)
                - np.asarray(ref_lab, float))) > float(lab_gate):
            return False
    return True
```

### `p6ext/figure.py:403-702` — def `filter_seed_points`

```python
def filter_seed_points(points, pair_cos=None, point_lab=None, *,
                       belief_mask=None, belief_lab=None, shape=None,
                       point_enc=None, is_cold=None,
                       border_modes=None,
                       cfg: Optional[SeedFilterConfig] = None
                       ) -> Tuple[np.ndarray, Dict[str, object]]:
    """[Build Z7d] Core-interior filter for verified seed candidates.

    Z7c seeded F directly from ``matched_anchors`` intersected with
    homography-residual foreground.  The bank web is broad (it covers
    the whole frame) and camera motion also moves blanket/blinds, so
    off-object candidates survived both gates and locked F onto
    background (cat1 t52 top-blanket lock; cat5 t51 blinds).  This
    filter rejects such candidates in four zero-hardcoded steps
    (the enclosure gate is what stops a poisoned belief from
    sustaining itself: points outside every sealed region are
    rejected before belief appearance is even consulted):

    1. **Memory-match appearance** — ``pair_cos`` (per-candidate
       median descriptor cosine across COLOUR/SURFACE/BOUNDARY/
       STRUCTURE against the bank anchor it matched) must clear
       ``app_cos_min``.  Cross-material proximity accidents (a
       blanket place paired to a fur bank anchor under drift) score
       low; same-place matches score high.
    2. **Enclosure support** — ``point_enc`` (the dense enclosure
       value at the point, from :func:`_enclosure_map`) must clear
       ``enc_min``.  A seed is interior evidence for a figure;
       points the bounded diffusion reaches freely (open
       background, frame-border strips) carry no such evidence —
       measured: legitimate kept points >= 0.33, border junk
       <= 0.12 (cat1/cat5 candidate distributions).
    3. **Belief appearance** — when a tracked belief exists, the
       candidate's Lab colour must lie within ``lab_gate`` of the
       belief prototype (median Lab of the previous accepted F mask,
       warped to this frame).  Background places that legitimately
       match their own bank places still fail here: they are not the
       tracked subject's appearance.  Frame-border-strip candidates
       are likewise rejected when enough interior survivors remain
       (the runner's Z5 border-strip rule: camera pans drag edge
       tracks into coherent border chains that otherwise win
       cold-start dominance).
    4. **Spatial coherence / core-interiority** — survivors are
       clustered by single linkage at ``link_radius``.  With a belief
       mask, a cluster is core iff at least ``core_frac_min`` of its
       points fall inside the warped belief.  Without a belief
       (cold start), the largest cluster must strictly dominate
       (more than ``dominance_min`` of survivors; a tie abstains).
       Isolated strays never seed.
    5. **Cold re-acquisition** [Build Z7g] — ``is_cold`` marks
       candidates from the runner's fg-verified cold pool (active
       runner-native foreground identity; temporal self-seeds are
       never cold).  With a belief mask, temporal clusters must
       satisfy step 4 strictly, but a cluster that is >=
       ``cold_reacq_frac`` cold, has >= ``min_cluster_points``
       points, median ``pair_cos`` >= ``cold_reacq_cos`` and
       median enclosure >= ``enc_min`` is kept even with zero
       belief overlap: an articulated part that moved outside the
       warped previous mask (turning head) re-acquires from
       memory evidence instead of locking out, while stray
       low-cosine or majority-temporal drift stays gated out.

    Abstention is first-class: when no coherent verified cluster
    survives, this returns an empty (0, 2) array plus a reason in
    ``info`` — callers must propagate the abstention, never fall
    back to unfiltered seeds.  Pure function of its inputs; the
    caller owns belief tracking (previous F mask warped by motion)
    and descriptor scoring (bank vs current snapshot).
    """
    cfg = cfg or SeedFilterConfig()
    pts = np.asarray(points, float)
    if pts.ndim != 2 or pts.shape[1:] != (2,):
        raise ValueError(f"points must have shape (n, 2), got {pts.shape}")
    n = int(pts.shape[0])
    if is_cold is not None:
        _ic = np.asarray(is_cold, bool).ravel()
        if _ic.shape != (n,):
            raise ValueError(f"is_cold must have shape ({n},), "
                             f"got {_ic.shape}")
    else:
        _ic = None
    info: Dict[str, object] = {"n_cand": n, "n_app_ok": n, "n_enc_ok": n,
                               "n_lab_ok": n, "n_border_rejected": 0,
                               "n_border_app_rejected": 0,
                               "border_app": "absent",
                               "seed_points": [],
                               "n_survivors": n, "n_clusters": 0,
                               "cluster_sizes": [], "kept": 0,
                               "n_cluster_kept": 0,
                               "n_cold_reacquired_clusters": 0,
                               "n_cold_kept": 0,
                               "reason": "ok"}
    if n == 0:
        info["reason"] = "empty_candidates"
        return np.zeros((0, 2), float), info
    keep = np.ones(n, bool)
    if pair_cos is not None:
        pc = np.asarray(pair_cos, float).ravel()
        if pc.shape != (n,):
            raise ValueError(f"pair_cos must have shape ({n},), "
                             f"got {pc.shape}")
        keep &= pc >= float(cfg.app_cos_min)
        info["n_app_ok"] = int(keep.sum())
        if not keep.any():
            info["reason"] = "appearance_gate_empty"
            info["n_enc_ok"] = 0
            info["n_lab_ok"] = 0
            info["n_survivors"] = 0
            return np.zeros((0, 2), float), info
    if point_enc is not None:
        # Enclosure support: a seed is interior evidence for a
        # figure; points the enclosure diffusion reaches freely
        # (open background, frame-border strips, regions no sealed
        # contour encloses) are not.  Calibrated gap (cat1/cat5):
        # legitimate kept points >= 0.33, junk <= 0.12.
        pe = np.asarray(point_enc, float).ravel()
        if pe.shape != (n,):
            raise ValueError(f"point_enc must have shape ({n},), "
                             f"got {pe.shape}")
        keep &= pe >= float(cfg.enc_min)
        info["n_enc_ok"] = int(keep.sum())
        if not keep.any():
            info["reason"] = "enclosure_gate_empty"
            info["n_lab_ok"] = 0
            info["n_survivors"] = 0
            return np.zeros((0, 2), float), info
    if point_lab is not None and belief_lab is not None:
        pl = np.asarray(point_lab, float)
        if pl.shape != (n, 3):
            raise ValueError(f"point_lab must have shape ({n}, 3), "
                             f"got {pl.shape}")
        proto = np.asarray(belief_lab, float).ravel()
        if proto.shape != (3,):
            raise ValueError(f"belief_lab must have shape (3,), "
                             f"got {proto.shape}")
        dist = np.sqrt(((pl - proto[None, :]) ** 2).sum(axis=1))
        keep &= dist <= float(cfg.lab_gate)
        info["n_lab_ok"] = int(keep.sum())
        if not keep.any():
            info["reason"] = "belief_lab_gate_empty"
            info["n_survivors"] = 0
            return np.zeros((0, 2), float), info
    info["n_lab_ok"] = int(keep.sum())
    # [Build Z8a.1 #6] frame-border "not figure" appearance witness:
    # candidates whose Lab matches a DOMINANT border appearance mode
    # are background by appearance, wherever they sit.  Small
    # touches are tolerated (a subject touching the border keeps
    # its non-matching points -- the mode it contributes is a
    # minor share and its appearance differs from the background
    # modes); when rejection would drop survivors below
    # min_cluster_points the witness falls back to keeping
    # everyone (a subject whose appearance matches its surround
    # is never emptied).  Subject-fills-frame guard: one mode
    # covering >= border_fill_share of the strip AND matching
    # >= that share of survivors -> abstain (that mode may BE the
    # subject).  Raw maps are never modified; gates candidates only.
    if point_lab is not None and border_modes:
        _pl = np.asarray(point_lab, float)
        _modes = [(np.asarray(m[0], float).ravel(), float(m[1]))
                  for m in border_modes
                  if np.asarray(m[0], float).shape == (3,)]
        if _pl.shape == (n, 3) and _modes:
            _gate = float(cfg.border_app_gate)
            _dists = [np.sqrt(((_pl - _ml[None, :]) ** 2).sum(axis=1))
                      for _ml, _sh in _modes]
            _matches = np.zeros(n, bool)
            for _d in _dists:
                _matches |= _d <= _gate
            _top = int(np.argmax([_sh for _ml, _sh in _modes]))
            _top_share = _modes[_top][1]
            _nsurv = max(int(keep.sum()), 1)
            _top_match_frac = float(
                (keep & (_dists[_top] <= _gate)).sum()) / _nsurv
            if (_top_share >= float(cfg.border_fill_share)
                    and _top_match_frac
                    >= float(cfg.border_fill_share)):
                info["border_app"] = "abstained_subject_fills_frame"
            else:
                _nonmatch = keep & ~_matches
                if int(_nonmatch.sum()) >= int(cfg.min_cluster_points):
                    info["n_border_app_rejected"] = \
                        int((keep & _matches).sum())
                    keep = _nonmatch
                    info["n_lab_ok"] = int(keep.sum())
                    info["border_app"] = "applied"
                else:
                    info["border_app"] = "applied_fallback_kept"
    if shape is not None:
        # [Build Z9.5 F8] positional border-strip rejection REMOVED
        # (was the appearance witness's fallback: it fired even
        # when border_modes was absent/applied, double-rejecting
        # border-touching subjects and polluting the CP4 witness
        # OFF/ON ablation -- OFF must mean NO border rule).  The
        # measured failure it guarded (cat1 t52 bottom-edge chain
        # winning cold-start dominance) is covered by the
        # appearance witness above: chain points sit on border-
        # strip pixels, so their Lab matches a dominant mode by
        # construction.  `shape` is retained for signature
        # compatibility (validated when supplied); the strip
        # fraction still scopes border_appearance_modes.
        shp = tuple(int(s) for s in shape)
        if len(shp) != 2:
            raise ValueError(f"shape must be (H, W), got {shape}")
    surv = pts[keep]
    info["n_survivors"] = int(len(surv))
    if len(surv) == 0:
        info["reason"] = "appearance_gate_empty"
        return np.zeros((0, 2), float), info

    # Single-linkage clustering (union-find; n is a place-web subset,
    # so the O(n^2) pairwise pass is bounded and deterministic).
    m = len(surv)
    parent = list(range(m))

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    r2 = float(cfg.link_radius) ** 2
    d2 = ((surv[:, None, :] - surv[None, :, :]) ** 2).sum(axis=2)
    ii, jj = np.where(np.triu(d2 <= r2, k=1))
    for a, b in zip(ii.tolist(), jj.tolist()):
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    clusters: Dict[int, list] = {}
    for idx in range(m):
        clusters.setdefault(_find(idx), []).append(idx)
    groups = sorted(clusters.values(), key=lambda g: -len(g))
    info["n_clusters"] = int(len(groups))
    info["cluster_sizes"] = [int(len(g)) for g in groups]

    if belief_mask is not None:
        bm = np.asarray(belief_mask, bool)
        if bm.ndim != 2:
            raise ValueError(f"belief_mask must be 2D, got {bm.shape}")
        bh, bw = bm.shape
        xs = np.clip(np.round(surv[:, 0]).astype(int), 0, bw - 1)
        ys = np.clip(np.round(surv[:, 1]).astype(int), 0, bh - 1)
        inside = bm[ys, xs]
        # [Build Z7g] survivor-aligned evidence for cold
        # re-acquisition (step 5): cold flag, real pair cosine and
        # enclosure of the SURVIVING points only.
        _cold_surv = _ic[keep] if _ic is not None else None
        _pc_surv = np.asarray(pair_cos, float).ravel()[keep] \
            if pair_cos is not None else None
        _pe_surv = np.asarray(point_enc, float).ravel()[keep] \
            if point_enc is not None else None
        kept_idx: list = []
        for g in groups:
            if len(g) < int(cfg.min_cluster_points):
                continue
            _core_ok = float(inside[g].mean()) \
                >= float(cfg.core_frac_min)
            _cold_ok = False
            if _cold_surv is not None \
                    and float(_cold_surv[g].mean()) \
                    >= float(cfg.cold_reacq_frac):
                if _pc_surv is not None \
                        and float(np.median(_pc_surv[g])) \
                        >= float(cfg.cold_reacq_cos) \
                        and (_pe_surv is None
                             or float(np.median(_pe_surv[g]))
                             >= float(cfg.enc_min)):
                    _cold_ok = True
            if _core_ok or _cold_ok:
                kept_idx.extend(g)
                if _cold_ok and not _core_ok:
                    info["n_cold_reacquired_clusters"] = \
                        int(info["n_cold_reacquired_clusters"]) + 1
        info["n_cluster_kept"] = int(len(kept_idx))
        if _cold_surv is not None and kept_idx:
            info["n_cold_kept"] = int(_cold_surv[kept_idx].sum())
        if not kept_idx:
            info["reason"] = "no_core_cluster"
            return np.zeros((0, 2), float), info
    else:
        top = groups[0]
        if len(top) < int(cfg.min_cluster_points) \
                or len(top) <= float(cfg.dominance_min) * m:
            info["reason"] = "no_dominant_cluster"
            return np.zeros((0, 2), float), info
        kept_idx = list(top)
        info["n_cluster_kept"] = int(len(kept_idx))
        if _ic is not None:
            info["n_cold_kept"] = int(_ic[keep][kept_idx].sum())

    if len(kept_idx) < int(cfg.min_kept_points):
        info["reason"] = "too_few_after_filter"
        return np.zeros((0, 2), float), info
    kept_idx.sort()
    out = surv[np.asarray(kept_idx, int)]
    info["kept"] = int(len(out))
    info["reason"] = "ok"
    # [Build Z8a.1 #5] actual kept seed points for x-ray sheets
    # (reporting only; distinct from the uniform place web).
    info["seed_points"] = [[float(x), float(y)] for x, y in
                           out.astype(np.float64)]
    return out.astype(np.float64), info
```

### `p6ext/figure.py:2009-2087` — def `rasterize_depth_order`

```python
def rasterize_depth_order(cue, places, shape,
                          support_radius: Optional[float] = None
                          ) -> Optional[np.ndarray]:
    """Rasterize a dorsal ordinal-depth ``CueResult`` onto a signed
    [-1, 1] HxW map (+1 = near side of the ordinal edges).

    Returns None whenever the cue abstains (unobservable ego sign,
    inconsistent epipolar flow, too few static points, ...) -- the
    caller then passes ``depth_order=None`` and F abstains on the
    parallax cue honestly.  Place depths come from a weighted
    least-squares solve over the ordinal edges (near > far by the
    edge margin, weighted by edge confidence, weakly anchored at
    0), normalised by max |depth|; the dense map is the
    nearest-place (Voronoi) fill, lightly smoothed.  The result
    modulates ownership gain only -- it never labels the figure
    mask (``near != figure``)."""
    if cue is None or not getattr(cue, "observable", False):
        return None
    edges = getattr(cue, "ordinal_edges", ()) or ()
    plist = list(places) if places is not None else []
    if len(plist) < 2 or not edges:
        return None
    idx = {}
    anchors = []
    for i, p in enumerate(plist):
        pid = getattr(p, "place_id", None)
        if pid is None:
            return None
        idx[pid] = i
        anchors.append(tuple(map(float, p.anchor)))
    rows, rhs, wts = [], [], []
    for e in edges:
        ni = idx.get(getattr(e, "near_id", None))
        fi = idx.get(getattr(e, "far_id", None))
        if ni is None or fi is None or ni == fi:
            continue
        conf = float(getattr(e, "confidence", 0.5) or 0.0)
        margin = float(getattr(e, "margin", 0.0) or 0.0)
        w = max(conf, 1e-3)
        row = np.zeros(len(plist))
        row[ni] = w
        row[fi] = -w
        rows.append(row)
        rhs.append(w * margin)
        wts.append(w)
    if not rows:
        return None
    A = np.vstack(rows + [0.05 * np.eye(len(plist))])
    b = np.array(rhs + [0.0] * len(plist))
    try:
        d, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    scale = float(np.abs(d).max()) if len(d) else 0.0
    if not np.isfinite(scale) or scale <= 1e-12:
        return None
    d = d / scale
    h, w = int(shape[0]), int(shape[1])
    seed = np.ones((h, w), bool)
    aval = np.zeros((h, w), float)
    used = np.zeros((h, w), bool)
    for (ax, ay), dv in zip(anchors, d):
        xi = int(np.clip(round(ax), 0, w - 1))
        yi = int(np.clip(round(ay), 0, h - 1))
        if not used[yi, xi]:
            seed[yi, xi] = False
            aval[yi, xi] = dv
            used[yi, xi] = True
    # [Build Z7f audit fix] the guard is "no place landed in-frame"
    # (nothing to rasterize), not "every pixel was landed on" --
    # the latter wrongly nulled dense-but-valid depth maps.
    if not used.any():
        return None
    _, inds = distance_transform_edt(seed, return_indices=True)
    out = aval[tuple(inds)]
    sigma = max(1.0, 0.35 * float(support_radius)) \
        if support_radius else 2.0
    out = gaussian_filter(out, sigma=sigma, mode="nearest")
    return np.clip(out, -1.0, 1.0).astype(np.float32)
```

### `p6ext/figure.py:279-291` — def `seeds_from_points`

```python
def seeds_from_points(points: Sequence[Tuple[float, float]],
                      shape: Tuple[int, int], radius: int = 2) -> np.ndarray:
    """Rasterise (x, y) seed points into a bool mask of small discs."""
    h, w = shape
    mask = np.zeros((h, w), bool)
    r = int(radius)
    for (x, y) in points:
        xi, yi = int(round(float(x))), int(round(float(y)))
        for yy in range(max(0, yi - r), min(h, yi + r + 1)):
            for xx in range(max(0, xi - r), min(w, xi + r + 1)):
                if (xx - xi) ** 2 + (yy - yi) ** 2 <= r * r:
                    mask[yy, xx] = True
    return mask
```

### `p6ext/keyframe.py:140-142` — class `AnchorResult`

```python
class AnchorResult:
    status: Status
    anchored_ids: tuple = ()
```

### `p6ext/keyframe.py:175-269` — class `KeyframeController`

```python
class KeyframeController:
    def __init__(self, ports, sigma_px, patch_radius, P0=None, tau_res=1.0, tau_mi=0.5,
                 min_parallax=np.radians(2), cooldown=3, max_reject=5):
        self.ports, self.sigma = ports, sigma_px
        self.P0 = np.eye(6) if P0 is None else P0
        self.tau_res, self.tau_mi = tau_res, tau_mi
        self.min_parallax, self.cooldown, self.max_reject = min_parallax, cooldown, max_reject
        self.bins, self.patches = ViewBins(), PatchMap(patch_radius)
        self.ledger, self.life, self.live = NoveltyLedger(), Lifecycle(), Liveness()
        self.reset()

    def reset(self):
        for x in (self.bins, self.patches, self.ledger, self.live):
            x.reset()
        self.life = Lifecycle(self.life.ttl)
        self.drift, self.pose, self.wait, self.rejects = {}, {}, {}, {}

    def _patch_info(self, o):
        info, members = {}, {}
        for pid, q in o.info.items():
            if pid in o.canon:
                k = self.patches.key(o.part_id, o.canon[pid])
                if k is not None and np.isfinite(q):
                    info[k] = max(q, info.get(k, 0.0))
                    members.setdefault(k, []).append(pid)
        return info, members

    def step(self, parts):
        tracked = {p for o in parts for p in o.info}
        gone = self.life.tick(tracked)
        for d in self.drift.values():
            d.forget(gone)

        for o in parts:
            p = o.part_id
            for pid in o.info:
                if pid not in self.life.state:
                    self.life.born(pid, o.parents.get(pid))
            key, settled = None, False
            if o.R_cam_part is not None and o.c_cam is not None:
                key, settled = self.bins.observe(p, o.R_cam_part, o.c_cam, o.ref_dist)
            drift = self.drift.setdefault(p, Drift())
            pose = self.pose.setdefault(p, PoseInfo(self.P0))
            info, members = self._patch_info(o)
            novel = self.ledger.novel(p, key, info) if settled else set()

            reasons = []
            _dres = getattr(o, "drift_residual_px", None)
            if drift.update(_dres if _dres is not None
                            else o.residual_px) >= self.tau_res * self.sigma:
                reasons.append("drift")
            if pose.mi(o.J_new, self.sigma) >= self.tau_mi:
                reasons.append("information")
            if novel:
                reasons.append("novel_view")
            if self.wait.get(p, 0) > 0:
                self.wait[p] -= 1
                continue
            if not reasons:
                continue

            res = self.ports.anchor(o, reasons, o.parallax_rad >= self.min_parallax)
            if res.status is Status.ACCEPTED:
                self.rejects[p] = 0
                self.life.anchor(res.anchored_ids)
                drift.m.clear()
                pose.commit(o.J_new, self.sigma)
                if novel:
                    ids = {i: o.info[i] for k in novel for i in members[k]}
                    self.ports.accumulate(p, key, ids)
                    self.ledger.commit(p, key, info, novel)
            elif res.status is Status.REFRESHED_2D:
                drift.m.clear()
                self.live.alive()
                # [Build Z hook] opt-in 2D sink: log novel-view info
                # WITHOUT ledger/pose commit, so a later 3D anchor
                # may still count this view.  The same view may be
                # logged repeatedly -- treat as a log, not evidence.
                if novel and self.ports.accumulate_2d:
                    self.ports.accumulate_2d(
                        p, key, {i: o.info[i] for k in novel for i in members[k]})
            else:
                self.wait[p] = self.cooldown
                if res.status is Status.REJECTED:
                    self.rejects[p] = self.rejects.get(p, 0) + 1

        st = [self.life.state[i] for i in tracked]
        failing = sum(len(o.info) for o in parts
                      if self.rejects.get(o.part_id, 0) >= self.max_reject)
        why = self.live.update(st.count(Birth.ANCHORED), st.count(Birth.UNATTACHED),
                               len(tracked), failing / max(len(tracked), 1))
        if why:
            self.reset()
            self.ports.reinit(why)
        return why
```
