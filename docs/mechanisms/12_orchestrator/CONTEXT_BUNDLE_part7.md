### `motion_ego_rigidity/deform.py:108-397` — class `DeformGraph`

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

### `motion_ego_rigidity/deform.py:82-105` — def `fit_similarity_2d`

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

### `motion_ego_rigidity/ego.py:56-60` — class `EgoRegime`

```python
class EgoRegime(Enum):
    STATIC = 1
    PLANAR_2D = 2
    TRANSLATION_PARALLAX = 3
    UNOBSERVABLE = 4
```

### `motion_ego_rigidity/ego.py:6-8` — def `_spread`

```python
def _spread(p, wh, grid=3, cells=4):
    c = np.clip((p / np.asarray(wh) * grid).astype(int), 0, grid - 1)
    return len({tuple(x) for x in c}) >= cells
```

### `motion_ego_rigidity/ego.py:153-223` — def `classify_ego_regime`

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

### `motion_ego_rigidity/ego.py:11-46` — def `estimate_ego`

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

### `motion_ego_rigidity/ego_cohort.py:13-27` — def `_ego_similarity_2d`

```python
def _ego_similarity_2d(prev_xy, cur_xy, bg_mask):
    """[Phase B/Addendum-1] ego similarity from background tracks
    (prev -> cur) for tracked_view_input's distant-point
    transform.  Returns fit_similarity_2d's (s, R, t) or None
    when ego abstains (<3 finite background pairs / degenerate)."""
    try:
        _p = np.asarray(prev_xy, float)
        _c = np.asarray(cur_xy, float)
        _m = np.asarray(bg_mask, bool) & np.isfinite(_p).all(1) \
            & np.isfinite(_c).all(1)
        if int(_m.sum()) < 3:
            return None
        return fit_similarity_2d(_p[_m], _c[_m])
    except Exception:
        return None
```

### `motion_ego_rigidity/ego_cohort.py:30-38` — def `_epoch_order`

```python
def _epoch_order(e):
    """[Phase A3d] numeric-aware epoch ordering: numeric epochs
    (and numeric strings) order by VALUE (2 < 10 -- the lexical
    str() order sorts "10" < "2"); non-numeric labels sort
    lexically after all numeric ones."""
    try:
        return (0, float(e), "")
    except (TypeError, ValueError):
        return (1, 0.0, str(e))
```

### `motion_ego_rigidity/ego_cohort.py:41-83` — def `_founding_cohort`

```python
def _founding_cohort(tids, epochs, founded_at, min_n=8):
    """[Z9.5 CP4] Stage-2 test cohort: pins enrolled at the part's
    founding frame, window expanded chronologically until the
    cohort reaches ``min_n`` pins (or exhausts ``tids``).

    Canon is frozen per pin at enrollment, mapped into the part
    frame (defined at FIRST enrollment) by the RIGID camera pose
    of that epoch.  Under articulation a pin enrolled late therefore
    encodes the BENT configuration: mixing epochs in one rigidity
    test lets the pose fit absorb the deformation (and inflates
    dof), diluting the chi2 until a real hinge reads 'rigid'
    forever (test_build_v articulated + test_build_r hinge
    regressions, bisected to CP1's wider cand admission).  This is
    the Stage-2 analogue of F15's common-epoch restriction in
    ``rigidity_2d_test``: one test, one reference snapshot -- the
    founding one.  Split children inherit same-epoch canon by
    construction (Build S frame transform), so for them the
    cohort is simply all pins.  Missing epoch info (hand-built
    part dicts) falls back to the legacy all-pins cohort."""
    tids = list(tids)
    if not tids or not epochs:
        return tids
    ep = {t: epochs.get(t, founded_at) for t in tids}
    if founded_at is None:
        founded_at = min(ep.values(), key=_epoch_order)
    groups = {}
    for t in tids:
        groups.setdefault(ep[t], []).append(t)
    chosen = []
    _epochs_used = 0
    for e in sorted(groups, key=_epoch_order):
        # [Phase A3d] fold cap: reaching min_n by folding MANY
        # later epochs (long tracks whose founding pins died down
        # to 1-2 survivors) silently re-mixes epochs -- the exact
        # CP4 failure this helper exists to prevent.  Expansion
        # is now bounded to the founding epoch + the NEXT one; a
        # still-small cohort (< min_n, possibly < 4 -> caller
        # abstains) is honest where a 5-epoch blend is not.
        if chosen and (len(chosen) >= min_n or _epochs_used >= 2):
            break
        chosen.extend(groups[e])
        _epochs_used += 1
    return chosen or tids
```

### `motion_ego_rigidity/keyframe.py:140-142` — class `AnchorResult`

```python
class AnchorResult:
    status: Status
    anchored_ids: tuple = ()
```

### `motion_ego_rigidity/keyframe.py:175-269` — class `KeyframeController`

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

### `motion_ego_rigidity/keyframe.py:122-136` — class `PartObs`

```python
class PartObs:
    part_id: str
    info: Dict[str, float]                  # persistent track id -> quality in [0,1]
    residual_px: Dict[str, np.ndarray] = field(default_factory=dict)
    R_cam_part: Optional[np.ndarray] = None
    c_cam: Optional[np.ndarray] = None
    canon: Dict[str, np.ndarray] = field(default_factory=dict)   # id -> part-frame xyz
    parents: Dict[str, str] = field(default_factory=dict)        # newborn -> parent
    J_new: Optional[np.ndarray] = None      # (2m,6)
    parallax_rad: float = 0.0
    ref_dist: Optional[float] = None
    #: [Build S] anchor-predicted residuals for Drift (obs minus the
    #: rigid prediction from anchor geometry -- see Drift).  None
    #: falls back to residual_px (legacy callers/tests).
    drift_residual_px: Optional[Dict[str, np.ndarray]] = None
```

### `motion_ego_rigidity/keyframe.py:166-172` — class `Ports`

```python
class Ports:
    anchor: Callable        # (PartObs, reasons, allow_3d) -> AnchorResult
    accumulate: Callable    # (part_id, bin_key, {track_id: quality})
    reinit: Callable        # (reason); must also reset the L5 evidence
    # [Build Z hook] opt-in SEPARATE 2D evidence sink (its own
    # Evidence instance); never mixed into 3D ACCEPTED totals.
    accumulate_2d: Optional[Callable] = None
```

### `motion_ego_rigidity/keyframe.py:15-19` — class `Status`

```python
class Status(Enum):
    ACCEPTED = 1
    REJECTED = 2
    ABSTAINED = 3       # not enough to judge
    REFRESHED_2D = 4    # 2D keyframe refresh; no L5
```

### `motion_ego_rigidity/keyframe.py:146-162` — class `TopDownBelief`

```python
class TopDownBelief:
    """[Build Z3] gated top-down object belief (off by default).

    ``active`` is strictly False unless confidence clears the
    runner's threshold (>= 0.6) AND the belief was confirmed within
    the last ``max_stale`` frames (runner decays confidence x0.7 per
    unconfirmed frame).  When inactive, suppression/points/labels
    are sanitized to empty by the runner -- no stale mask persists.
    """
    active: bool = False
    source: str = "abstain"          # "3d_verified"|"2d_common_fate"|"abstain"
    object_id: Optional[str] = None
    confidence: float = 0.0          # [0, 1]
    expected_fg_points: Tuple[Tuple[float, float], ...] = ()
    expected_fg_bbox: Optional[Tuple[float, float, float, float]] = None
    part_labels: Dict[Any, str] = field(default_factory=dict)   # tid -> part_id
    suppress_from_ego: Tuple[Any, ...] = ()                     # object tids
```

### `motion_ego_rigidity/projectors.py:23-35` — class `Ortho`

```python
class Ortho:
    is_perspective = False

    def __init__(self, scale, cx=0.0, cy=0.0):
        self.s, self.c = scale, np.array([cx, cy], float)

    def project(self, X):
        return self.s * X[:, :2] + self.c

    def jacobian(self, X):
        J = np.zeros((len(X), 2, 3))
        J[:, 0, 0] = J[:, 1, 1] = self.s
        return J
```

### `motion_ego_rigidity/projectors.py:6-20` — class `Pinhole`

```python
class Pinhole:
    is_perspective = True

    def __init__(self, f, cx=0.0, cy=0.0):
        self.f, self.c = f, np.array([cx, cy], float)

    def project(self, X):
        return self.f * X[:, :2] / np.maximum(X[:, 2:], 1e-6) + self.c

    def jacobian(self, X):
        Z = np.maximum(X[:, 2], 1e-6)
        J = np.zeros((len(X), 2, 3))
        J[:, 0, 0] = J[:, 1, 1] = self.f / Z
        J[:, :, 2] = -self.f * X[:, :2] / Z[:, None] ** 2
        return J
```

### `motion_ego_rigidity/projectors.py:57-112` — def `fit_pose`

```python
def fit_pose(X, cov, uv, proj, sigma, R, t, iters=50):
    """Returns R, t, chi2, rank (number of observable pose DOF).

    [Build Q guards] empty input returns (R0, t0, inf, 0); the LM
    damping lam is clamped to [1e-12, 1e12] (previously unbounded
    growth could overflow to inf/nan on divergent residuals); a
    singular (H + lam*D) solve escalates lam instead of crashing,
    and a linearise failure stops the loop keeping the current
    estimate.  Rank-deficient subsets (n=4 seams) therefore return
    cleanly.  Numerics on well-posed inputs are unchanged."""
    X = np.asarray(X, float)
    if len(X) == 0:
        return np.array(R, float), np.array(t, float), float("inf"), 0
    R, t, lam = np.array(R, float), np.array(t, float), 1e-3
    I = np.tile(np.eye(3), (len(X), 1, 1))

    def linearise(R, t):
        Xr = X @ R.T
        W, J = whitener(Xr + t, R @ cov @ R.T, proj, sigma)
        r = np.einsum("nij,nj->ni", W, uv - proj.project(Xr + t)).ravel()
        dw = -np.cross(np.eye(3)[None], Xr[:, None, :])     # d(exp(w)x)/dw = -[x]x
        A = (W @ J @ np.concatenate([dw, I], 2)).reshape(-1, 6)
        return W, r, A

    r = A = None
    for _ in range(iters):
        try:
            W, r, A = linearise(R, t)
        except np.linalg.LinAlgError:
            break
        H = A.T @ A
        D = np.diag(np.diag(H) + 1e-6)
        try:
            step = np.linalg.solve(H + lam * D, A.T @ r)
        except np.linalg.LinAlgError:
            if lam >= 1e12:
                break
            lam = min(lam * 10, 1e12)
            continue
        R1 = Rotation.from_rotvec(step[:3]).as_matrix() @ R
        t1 = t + step[3:]
        r1 = np.einsum("nij,nj->ni", W, uv - proj.project(X @ R1.T + t1)).ravel()
        if r1 @ r1 < r @ r:
            R, t, lam = R1, t1, max(lam / 3, 1e-12)
            if np.linalg.norm(step) < 1e-9:
                break
        else:
            lam = min(lam * 10, 1e12)
    if A is None:
        return R, t, float("inf"), 0
    try:
        _, r, A = linearise(R, t)
    except np.linalg.LinAlgError:
        return R, t, float(r @ r), 0
    sv = np.linalg.svd(A, compute_uv=False)
    return R, t, float(r @ r), int((sv > 1e-7 * sv[0]).sum())
```

### `motion_ego_rigidity/rigidity.py:78-90` — class `Persist`

```python
class Persist:
    """Act on a verdict only after `n` consecutive repeats; 'unknown' holds."""

    def __init__(self, n=3):
        self.n, self.state, self._c, self._k = n, "unknown", None, 0

    def update(self, v):
        if v != "unknown":
            self._k = self._k + 1 if v == self._c else 1
            self._c = v
            if self._k >= self.n:
                self.state = v
        return self.state
```

### `motion_ego_rigidity/rigidity.py:36-58` — def `perspective_relief_px`

```python
def perspective_relief_px(xy_px, centre_px, z, Z_mean):
    """90th-percentile perspective relief (px).

    [Build V] was np.max: a single outlier depth pin inflated the
    relief-scaled acceptance gate arbitrarily (measured: one z=30
    pin -> _staged_accept 26.2px = 20% of image width).  p90 keeps
    the relief magnitude of the bulk surface while ignoring the
    extreme tail.  Non-finite pins are dropped; a non-positive or
    non-finite Z_mean (only possible when callers pass un-offset
    orbit z -- see runner._build_inputs) returns 0.0 so callers
    fall back to their absolute acceptance floor instead of an
    exploded/infinite gate."""
    z = np.asarray(z, float)
    Z_mean = float(Z_mean)
    if not np.isfinite(Z_mean) or Z_mean <= 0:
        return 0.0
    ok = np.isfinite(z)
    if not ok.any():
        return 0.0
    r = np.linalg.norm(np.asarray(xy_px, float)[ok]
                       - np.asarray(centre_px, float), axis=1)
    vals = np.abs(r * (z[ok] - float(z[ok].mean())) / Z_mean)
    return float(np.percentile(vals, 90)) if len(vals) else 0.0
```

### `motion_ego_rigidity/rigidity.py:11-33` — def `reference_cov`

```python
def reference_cov(X_ref, f, baseline, sigma_px):
    """Pinhole two-view covariance from REFERENCE geometry only.

    [Build S] rows with non-finite or non-positive metric Z (cannot
    occur for enrolled visible points, but CAN under Ortho/relative-z
    callers) get a consistent isotropic fallback instead of ray=None
    division blowups: finite, PD, and honestly wide."""
    X_ref = np.asarray(X_ref, float)
    Z = X_ref[:, 2]
    f = max(float(f), 1e-9)
    baseline = max(float(baseline), 1e-9)
    ok = np.isfinite(Z) & (Z > 1e-9)
    Zc = np.where(ok, Z, float(np.median(Z[ok])) if ok.any() else 1.0)
    ray = X_ref / Zc[:, None]
    sz = Zc ** 2 * np.sqrt(2) * sigma_px / (f * baseline)
    C = sz[:, None, None] ** 2 * ray[:, :, None] * ray[:, None, :]
    lat = (Zc * sigma_px / f) ** 2
    C[:, 0, 0] += lat
    C[:, 1, 1] += lat
    if not ok.all():
        bad_var = lat + sz ** 2
        C[~ok] = np.eye(3)[None] * bad_var[~ok][:, None, None]
    return C
```

### `motion_ego_rigidity/rigidity.py:248-337` — def `rigidity_2d_test`

```python
def rigidity_2d_test(part_id, xy_ref, xy_cur, track_ids, persist, *, sigma_px=2.0,
                     alpha=0.01, min_motion_px=2.0, dorsal_scene=None, fold_priors=None,
                     place_to_tid: Optional[Mapping] = None, epochs=None):
    """Use one Persist per part. Non-planar relief under large rotation can read non-rigid.

    [Build Z9.5 F15] ``epochs`` (optional, aligned with track_ids):
    the anchor-epoch label of each track's REFERENCE position.  A
    single affine fit is only meaningful within one reference
    snapshot; when epochs are supplied the test restricts itself
    to the largest common-epoch cohort (ties -> smallest label)
    and other-epoch tracks are excluded from fit AND labels.
    Legacy callers (single-snapshot reference dicts) pass None."""
    ref, cur = np.asarray(xy_ref, float), np.asarray(xy_cur, float)
    ids = list(track_ids)
    m = np.isfinite(ref).all(1) & np.isfinite(cur).all(1)
    ref, cur, ids = ref[m], cur[m], [i for i, k in zip(ids, m) if k]
    if epochs is not None:
        ep = [e for e, k in zip(list(epochs), m) if k]
        if len(ep) != len(ids):
            raise ValueError("epochs must align with track_ids")
        _counts = {}
        for e in ep:
            _counts[e] = _counts.get(e, 0) + 1
        if _counts:
            # [Phase A3b] numeric epoch ordering for the tie-break:
            # str(e) sorts "10" < "2", silently preferring a LATER
            # epoch cohort on ties.  Numeric epochs (and numeric
            # strings) order by value; non-numeric labels fall
            # back to lexical order after all numeric ones.
            def _epoch_order(e):
                try:
                    return (0, float(e), "")
                except (TypeError, ValueError):
                    return (1, 0.0, str(e))
            _best = min(_counts,
                        key=lambda e: (-_counts[e], _epoch_order(e)))
            _cm = np.array([e == _best for e in ep], bool)
            ref, cur = ref[_cm], cur[_cm]
            ids = [i for i, k in zip(ids, _cm) if k]

    def no(reason, motion=0.0):
        persist.update("unknown")
        return Rigidity2DResult(part_id, "unknown", False, 0.0, reason, motion_px=motion)

    n = len(ids)
    if n < 6:
        return no("fewer_than_6_tracks")
    motion = float(np.quantile(np.linalg.norm(cur - ref, axis=1), 0.9))
    if motion < min_motion_px:
        return no("insufficient_motion", motion)
    _, sv, Vt = np.linalg.svd(ref - ref.mean(0), full_matrices=False)
    if sv[1] <= 0.05 * sv[0]:
        return no("collinear_reference", motion)

    c_one, n_keep_one = _affine_cost(ref, cur, sigma_px)
    p = float(chi2.sf(c_one, 2 * n_keep_one - 6))
    verdict = "non_rigid" if p < alpha else "rigid"
    confirmed = persist.update(verdict)
    labels = {}
    if verdict == "non_rigid":
        s = (ref - ref.mean(0)) @ Vt[0]
        masks = [s <= b for b in np.unique(np.quantile(s, np.linspace(0.2, 0.8, 7)))]
        for comp in getattr(dorsal_scene, "components", ()):
            # [Build Z fix] components carry place_ids; map to track
            # ids through place_to_tid when supplied (identity else).
            member = {str((place_to_tid or {}).get(pid, pid))
                      for pid in comp.place_ids}
            masks.append(np.array([str(i) in member for i in ids]))
        passing = []
        for lo in masks:
            if lo.sum() < 4 or (~lo).sum() < 4:
                continue
            (ca, ka), (cb, kb) = (_affine_cost(ref[g], cur[g], sigma_px)
                                  for g in (lo, ~lo))
            coherent = all(chi2.sf(c, 2 * k - 6) >= alpha
                           for c, k in ((ca, ka), (cb, kb)))
            if coherent and c_one - ca - cb > 7 * np.log(2 * n) + 6:
                gap = np.linalg.norm(ref[lo][:, None] - ref[~lo][None], axis=2)
                border = [ids[i] for i in np.flatnonzero(lo)[gap.min(1) <= 1.5 * gap.min()]]
                prior = np.mean([(fold_priors or {}).get(i, 0.0) for i in border]) \
                    if border else 0.0
                passing.append((ca + cb, float(prior), lo))
        if passing:
            best = min(x[0] for x in passing)
            lo = max((x for x in passing if x[0] <= best + 4), key=lambda x: (x[1], -x[0]))[2]
            labels = {i: int(not k) for i, k in zip(ids, lo)}
    conf = float(min(1.0, motion / (3 * min_motion_px)))
    return Rigidity2DResult(part_id, verdict, True, conf, p_value=p, motion_px=motion,
                            split_ready=bool(labels) and confirmed == "non_rigid",
                            labels=labels)
```

### `motion_ego_rigidity/rigidity.py:61-75` — def `rigidity_test`

```python
def rigidity_test(X_ref, cov, uv, visible, proj, sigma, R0, t0, observable_z,
                  relief_px=None, alpha=0.01):
    """'rigid' | 'non_rigid' | 'unknown'."""
    if not observable_z:
        return "unknown"
    if not proj.is_perspective and (relief_px is None or relief_px > sigma):
        return "unknown"            # deformation and projection error not separable
    m = visible & np.isfinite(uv).all(1) & np.isfinite(X_ref).all(1)
    if m.sum() < 4:
        return "unknown"
    s = np.linalg.svd(X_ref[m] - X_ref[m].mean(0), compute_uv=False)
    if s[1] <= 1e-3 * s[0]:
        return "unknown"
    _, _, c, rank = fit_pose(X_ref[m], cov[m], uv[m], proj, sigma, R0, t0)
    return "non_rigid" if chi2.sf(c, 2 * m.sum() - rank) < alpha else "rigid"
```

### `motion_ego_rigidity/rigidity.py:102-166` — def `seam_test`

```python
def seam_test(X, cov, uv, s, proj, sigma, R0, t0, widths=(0.15, 0.35),
              margin=6.0, band_margin=6.0):
    """Shared-visible, finite points only. Prismatic joints are not modelled.

    ``margin`` penalises deformable models (hinge/band) against the
    rigid fit; ``band_margin`` [Build S] separately penalises "band"
    against "hinge" in model selection -- raising ``margin`` to
    suppress rigid false splits must not misclassify smooth
    deformation as a sharp hinge (the pre-S code charged the full
    rigid margin against band in BOTH comparisons).

    [Build Q note] The whitener W is frozen at the rigid fit
    (computed once from the rigid pose/covariances and reused for
    every hinge/band candidate). At large hinge angles the true
    per-point covariances rotate with the parts, so W goes stale;
    the shipped 35deg hinge test passes comfortably, but very
    large-angle hinge scores should be read as approximate. The
    n=4 split-subset fits rely on projectors.fit_pose's Build Q
    guards (lam clamp + LinAlgError handling) to return cleanly on
    rank-deficient subsets instead of throwing.
    """
    n = len(X)
    span = np.ptp(s) if n else 0
    if n < 8 or span <= 0:
        return SeamResult("unknown")
    R, t, c_rigid, _ = fit_pose(X, cov, uv, proj, sigma, R0, t0)
    W, _ = whitener(X @ R.T + t, R @ cov @ R.T, proj, sigma)
    size, pen = np.ptp(X, axis=0).max(), np.log(2 * n)
    best = {}
    for b in np.unique(np.quantile(s, np.linspace(0.2, 0.8, 7))):
        lo = s <= b
        if lo.sum() < 4 or (~lo).sum() < 4:
            continue
        Ra, ta = fit_pose(X[lo], cov[lo], uv[lo], proj, sigma, R, t)[:2]
        Rb = fit_pose(X[~lo], cov[~lo], uv[~lo], proj, sigma, R, t)[0]
        rv = Rotation.from_matrix(Ra.T @ Rb).as_rotvec()
        p0 = X[np.argsort(np.abs(s - b))[:4]].mean(0)
        for wd in (0.0, *widths):
            if wd == 0:
                w = (s > b).astype(float)
            else:
                g = np.clip((s - b) / (wd * span) + 0.5, 0, 1)
                w = g * g * (3 - 2 * g)

            def res(q):
                base = Rotation.from_rotvec(q[:3]).as_matrix() @ Ra
                Y = Rotation.from_rotvec(w[:, None] * q[6:9]).apply(X - q[9:]) + q[9:]
                r = np.einsum("nij,nj->ni", W, uv - proj.project(Y @ base.T + q[3:6]))
                return np.concatenate([r.ravel(), (q[9:] - p0) / (10 * size)])

            for start in (rv, np.zeros(3)):
                q0 = np.concatenate([np.zeros(3), ta, start, p0])
                q = least_squares(res, q0, x_scale="jac", max_nfev=60).x
                c = float((res(q)[:2 * n] ** 2).sum())
                name, k = ("hinge", 12) if wd == 0 else ("band", 13)
                score = c + k * pen
                if name not in best or score < best[name][0]:
                    best[name] = (score, float(b), float(wd), q[9:], q[6:9])
    if not best:
        return SeamResult("unknown")
    name = min(best, key=lambda k: best[k][0]
               + (band_margin if k == "band" else 0.0))
    if best[name][0] + margin >= c_rigid + 6 * pen:
        return SeamResult("rigid")
    return SeamResult(name, *best[name][1:])
```

### `motion_ego_rigidity/tracking_view.py:60-463` — def `tracked_view_input`

```python
def tracked_view_input(prev_graph: Any, image: np.ndarray,
                       positions: Mapping[Any, Sequence[float]],
                       keep_ids: Any = None,
                       live_ids: Any = None,
                       support_radius: Any = None,
                       ego_sim: Any = None
                       ) -> frontend.ViewInput:
    """Zero-Gabor tracked snapshot: previous graph, moved anchors.

    The dense field is EMPTY (no Gabor bank is built); readouts are
    re-pooled from ``image`` at the moved anchor positions by
    `build_place_map`.  ``positions`` maps graph node id -> (x, y) in
    the new frame; nodes absent from the map keep their old anchor
    (the caller controls the tracked population).

    [Phase B/Addendum-1] position validity: measured updates
    landing out of frame are NEVER clipped -- the node is marked
    stale and removed.  Sidecar displacement borrowing is capped
    at 1 support radius (enrollment geometry); farther points
    take the ego similarity ``ego_sim`` ((s, R, t) from
    ``fit_similarity_2d`` on background tracks) instead of a
    dragged neighbour displacement, and are marked stale when
    ego abstains (``ego_sim=None``) or the result leaves the
    frame.  Untracked anchored nodes ego-transform when ego
    measured (stale if that leaves the frame) and keep the F2
    legacy position when ego abstains.
    [Cleanup-3 transparency] this ego-abstain legacy-keep is a
    deliberate compromise to preserve 3 older F2 pins: when ego_sim
    abstains we cannot honestly transform untracked anchors, yet
    staling them all broke the F2 population contracts.  The cost
    is documented frozen positions on ego-abstain frames; revisit
    only with those pins renegotiated, never silently.

    [Phase B/Addendum-2] ``object`` is decoupled from ``what
    moves``: the F2 anchored-dead prune no longer lets motion
    membership veto a place.  Colour/surface continuity PROPOSES
    still connected parts (patch-colour match within 1 support
    radius of a LIVE anchor, capped at 20% of live count);
    proposals are recorded in ``graph.b2_proposers``, excluded
    from derive's frame computation, sig-demoted in selection,
    and never feed back as motion evidence.  Ego abstain -> no
    proposal (legacy prune).

    ``keep_ids`` [Build S]: when given, non-kept nodes are PRUNED
    from the copied graph (child re-slicing), so the built map
    cannot carry parent/sibling Places.

    [Build Z9.5 F2] scene-graph population is now LIVE-tracking
    driven, decoupled from foreground identity: position entries
    for nodes absent from the previous graph (replenished
    ``nid < 0`` Shi-Tomasi tracks) are ADDED as live anchors at
    their current coordinates instead of being silently dropped, and
    when ``live_ids`` is given, previous-graph nodes explained by
    NO live track are pruned as genuinely dead -- floored so the
    remaining anchor count never drops below ``PLACE_MIN`` (an
    fg-only `positions` dict must never starve the scene graph).
    Callers that cannot enumerate every live track pass
    ``live_ids=None`` (legacy: update-only, no prune)."""
    graph = copy.deepcopy(prev_graph)
    anchors = getattr(graph.subgraph, "anchor_of_node", None)
    # [Build Z9.5 CP3 regression fix for CP1 F2] unseen ids are
    # ADDED only on the live-tracking path (live_ids given, int
    # track ids from step_frame).  The legacy path restores the
    # Z9 update-only guard: _reslice_child passes str(nid) keys
    # that must never be inserted alongside int node ids (mixed
    # types crashed downstream sorting in build_place_map --
    # test_build_s reslice regression).
    _add_new = live_ids is not None

    def _legacy_key(mapping, nid):
        # [p6ext audit] legacy path (never _add_new): a str(nid)
        # key from _reslice_child resolves to the live int node id
        # when -- and only when -- that int key already exists in
        # the mapping; unseen ids are never inserted (mixed
        # str/int keys crashed downstream sorting).
        if nid in mapping:
            return nid
        if isinstance(nid, str):
            try:
                _ik = int(nid)
            except (TypeError, ValueError):
                return None
            if _ik in mapping:
                return _ik
        return None

    _disp_old = dict(anchors) if anchors else {}
    # [Phase B/Addendum-1] frame bounds + ego transform + stale set.
    _img_arr = np.asarray(image)
    _fh, _fw = _img_arr.shape[:2]
    _cap = float(support_radius) if support_radius else max(
        8.0, max(_fw, _fh) / 8.0)

    def _in_frame(_x, _y):
        return 0.0 <= float(_x) < _fw and 0.0 <= float(_y) < _fh

    def _ego_xy(_x, _y):
        if ego_sim is None:
            return None
        try:
            _s, _Rm, _tv = ego_sim
            _pv = _s * (_Rm @ np.array([float(_x), float(_y)])) + _tv
            return float(_pv[0]), float(_pv[1])
        except Exception:
            return None

    _stale = set()
    _updated_keys = set()

    def _drift_ok(_k, _fx, _fy):
        """[Commit D] firm max-drift cap on MEASURED updates: a track
        jumping more than 2 support radii from its reference (ego-
        predicted position when ego measured, else its previous
        anchor) is a correspondence failure, not motion -- the node
        goes stale instead of teleporting the anchor population
        (and every place pooled on it) across the frame."""
        _old = _disp_old.get(_k)
        if _old is None:
            return True
        _ref = _ego_xy(float(_old[0]), float(_old[1]))
        if _ref is None:
            _ref = (float(_old[0]), float(_old[1]))
        return math.hypot(_fx - _ref[0], _fy - _ref[1]) <= 2.0 * _cap

    if anchors is not None:
        for nid, xy in positions.items():
            _fx, _fy = float(xy[0]), float(xy[1])
            _k = nid if _add_new else _legacy_key(anchors, nid)
            if _k is None:
                continue
            if not _in_frame(_fx, _fy) or not _drift_ok(_k, _fx, _fy):
                _stale.add(_k)
                continue
            anchors[_k] = (_fx, _fy)
            _updated_keys.add(_k)
    node_positions = getattr(graph, "node_positions", None)
    if node_positions:
        for nid, xy in positions.items():
            _fx, _fy = float(xy[0]), float(xy[1])
            _k = nid if _add_new else _legacy_key(node_positions, nid)
            if _k is None:
                continue
            if not _in_frame(_fx, _fy) or not _drift_ok(_k, _fx, _fy):
                _stale.add(_k)
                continue
            node_positions[_k] = (_fx, _fy)
            _updated_keys.add(_k)
    #: [S2.2-5] propagate tracked anchor motion to UNANCHORED
    #: sidecar nodes (border-ownership / end-stopped / corner /
    #: junction detections riding node_positions + the t/vertex
    #: position lists; no anchor_of_node entry, hence no track):
    #: they previously froze at enrollment coordinates while the
    #: anchors (and the places sampling them) moved on, silently
    #: zeroing BOUNDARY[24/26/28/30] in tracked maps (X-ray z4
    #: dead slots).  Each sidecar point takes the displacement of
    #: its nearest tracked anchor in enrollment geometry;
    #: signatures stay stale by design (zero-Gabor refresh).
    _disp_src = []
    _disp_vec = []
    for _nid, _xy in positions.items():
        _k = _nid if _add_new else _legacy_key(_disp_old, _nid)
        if _k is not None and _k in _disp_old and _k not in _stale:
            _ox, _oy = _disp_old[_k]
            _disp_src.append((float(_ox), float(_oy)))
            _disp_vec.append((float(_xy[0]) - float(_ox),
                              float(_xy[1]) - float(_oy)))
    if _disp_src:
        from scipy.spatial import cKDTree as _KDTree
        _tree = _KDTree(np.asarray(_disp_src, dtype=np.float64))
        _dvec = np.asarray(_disp_vec, dtype=np.float64)

        def _shift(_xy):
            # [Phase B/Addendum-1] borrow only within 1 support
            # radius; beyond it follow ego only; None = stale.
            _xyv = np.asarray(_xy, dtype=np.float64)
            _d, _i = _tree.query(_xyv)
            if float(_d) <= _cap:
                _sx = float(_xyv[0] + _dvec[int(_i)][0])
                _sy = float(_xyv[1] + _dvec[int(_i)][1])
            else:
                _e = _ego_xy(float(_xyv[0]), float(_xyv[1]))
                if _e is None:
                    return None
                _sx, _sy = _e
            if not _in_frame(_sx, _sy):
                return None
            return (_sx, _sy)

        if node_positions:
            for _nid in list(node_positions):
                if anchors is not None:
                    _nk = (_nid if _add_new
                           else _legacy_key(anchors, _nid))
                    if _nk is not None and _nk in anchors:
                        continue  # anchored: moved (or consistently stale)
                _sh = _shift(node_positions[_nid])
                if _sh is None:
                    _stale.add(_nid)
                    continue
                node_positions[_nid] = _sh
        _tj = getattr(graph, "t_junction_positions", None)
        if _tj:
            _new_tj = []
            for r in _tj:
                if len(r) >= 2:
                    _sh = _shift((float(r[0]), float(r[1])))
                    if _sh is not None:
                        _new_tj.append(_sh + tuple(r[2:]))
                else:
                    _new_tj.append(r)
            graph.t_junction_positions = _new_tj
        _vj = getattr(graph, "vertex_junction_positions", None)
        if _vj:
            _new_vj = []
            for r in _vj:
                if len(r) >= 3:
                    _sh = _shift((float(r[1]), float(r[2])))
                    if _sh is not None:
                        _new_vj.append((r[0], _sh[0], _sh[1])
                                       + tuple(r[3:]))
                else:
                    _new_vj.append(r)
            graph.vertex_junction_positions = _new_vj
    # [Phase B/Addendum-1] anchored nodes with no measured update
    # this frame: follow ego when ego measured (never frozen at
    # enrollment coords under a moving camera); an ego result
    # out of frame is stale.  When ego abstains the F2 legacy
    # contract stands (keep old anchor -- the caller controls
    # the population via positions/live_ids); stale-on-abstain
    # applies to the capped-borrowing sidecar population above.
    if anchors is not None:
        for _nid in list(anchors):
            if _nid in _updated_keys or _nid in _stale:
                continue
            _ox, _oy = anchors[_nid]
            _e = _ego_xy(float(_ox), float(_oy))
            if _e is None:
                continue
            if not _in_frame(_e[0], _e[1]):
                _stale.add(_nid)
                continue
            anchors[_nid] = _e
            if node_positions is not None and _nid in node_positions:
                node_positions[_nid] = _e
    if live_ids is not None and anchors is not None:
        _live = set(live_ids)
        _n_keep = sum(1 for _n in anchors if _n in _live)
        from channels_placemap.placemap_v2_precompute import PLACE_MIN as _PLACE_MIN
        if _n_keep >= int(_PLACE_MIN):
            _anchored = set(anchors)
            _dead = [n for n in anchors if n not in _live]
            # [Phase B/Addendum-2] motion no longer vetoes places:
            # an anchored-but-idle node (its track read as
            # background/still this frame) is KEPT when
            # colour/surface continuity PROPOSES it -- its current
            # patch colour matches (mean |dRGB| <= 20) a LIVE
            # anchor within 1 support radius, proposals capped
            # at 20% of the live count, best matches first
            # (single step; chained variants flooded ~2000
            # anchors/frame on cat1 and starved figure seeds --
            # measured, see commit).  The proposal is
            # recorded on the graph (b2_proposers); proposed
            # places keep their ego/legacy position and never
            # count back as motion evidence.  Ego abstain ->
            # no proposal -> legacy prune (abstention, not yes).
            _proposed = {}
            if _dead and ego_sim is not None:
                _img3 = _img_arr
                if _img3.ndim == 3 and _img3.shape[2] >= 3:
                    _img3 = _img3[:, :, :3]
                def _patch_col(_xy):
                    _cx = int(round(float(_xy[0])))
                    _cy = int(round(float(_xy[1])))
                    _x0 = max(0, _cx - 2); _x1 = min(_fw, _cx + 3)
                    _y0 = max(0, _cy - 2); _y1 = min(_fh, _cy + 3)
                    if _x1 <= _x0 or _y1 <= _y0:
                        return None
                    _pat = _img3[_y0:_y1, _x0:_x1]
                    _org = _pat.reshape(-1, _pat.shape[-1]) \
                        if _pat.ndim == 3 else _pat.reshape(-1, 1)
                    return _org.astype(np.float64).mean(axis=0)
                _src_ids = [n for n in anchors if n in _live]
                _src_pos = {}
                _src_col = {}
                for _n in _src_ids:
                    _c = _patch_col(anchors[_n])
                    if _c is not None:
                        _src_pos[_n] = (float(anchors[_n][0]),
                                        float(anchors[_n][1]))
                        _src_col[_n] = _c
                _cand = {}
                for _n in _dead:
                    _c = _patch_col(anchors[_n])
                    if _c is not None:
                        _cand[_n] = (float(anchors[_n][0]),
                                     float(anchors[_n][1]), _c)
                from scipy.spatial import cKDTree as _KD2
                # [Phase B/Addendum-2 fix] single-step proposals
                # only (no chaining/snap search -- measured on
                # cat1 those flooded ~2000 anchors/frame and
                # starved figure seeds): a dead anchor proposes
                # only if it sits within 1 support radius of a
                # LIVE anchor with patch-colour diff <= 20, and
                # total proposals are capped at 20% of the live
                # count (best colour matches first).
                if _src_pos:
                    _sids = list(_src_pos)
                    _tree2 = _KD2(np.array([_src_pos[n]
                                            for n in _sids]))
                    _cids = sorted(_cand)
                    _dd, _ii = _tree2.query(
                        np.array([_cand[n][:2] for n in _cids]))
                    _scored = []
                    for _k, _n in enumerate(_cids):
                        if float(_dd[_k]) > _cap:
                            continue
                        _ref = _src_col[_sids[int(_ii[_k])]]
                        _diff = float(np.abs(_cand[_n][2] - _ref)
                                      .mean())
                        if _diff <= 20.0:
                            _scored.append((_diff, _n))
                    _scored.sort()
                    # [Cleanup-3] floor of 8 must never exceed the
                    # live count itself (tiny-live frames: proposals
                    # bounded by construction, not just by the 20%
                    # rule at normal counts).
                    _max_prop = min(len(_src_ids),
                                    max(8, len(_src_ids) // 5))
                    for _diff, _n in _scored[:_max_prop]:
                        _proposed[_n] = "colour_surface"
            _prune = [n for n in _dead if n not in _proposed]
            for _nid in _prune:
                del anchors[_nid]
            if _proposed:
                try:
                    graph.b2_proposers = dict(_proposed)
                except Exception:
                    pass
                # demote: drop stale sigs so derive_place_map ranks
                # proposals at the lowest family priority ("sample")
                # -- they fill unclaimed slots, never displacing a
                # measured anchor at ego-approximate positions.
                _sigs = getattr(graph, "sigs", None)
                if isinstance(_sigs, dict):
                    for _n in _proposed:
                        _sigs.pop(_n, None)
                        _sigs.pop(str(_n), None)
            if node_positions:
                #: [S2.2-5] unanchored sidecar detections (border
                #: ownership / end-stopped / corner / junction:
                #: node_positions without an anchor_of_node entry)
                #: are not tracks and never appear in live_ids;
                #: deleting their positions here zeroed
                #: BOUNDARY[24/26/28/30] in every runner tracked map
                #: (they ride the propagation above instead).
                #: Anchored-but-dead nodes are still pruned.
                for _nid in [n for n in node_positions
                             if n not in _live and n in _anchored
                             and n not in _proposed]:
                    del node_positions[_nid]
    if _stale:
        if anchors is not None:
            for _nid in _stale:
                anchors.pop(_nid, None)
        if node_positions:
            for _nid in _stale:
                node_positions.pop(_nid, None)
    if keep_ids is not None or _stale:
        _sub_nodes = getattr(graph.subgraph, "nodes", ()) or ()
        # [Commit 2] live-tracking additions (nid<0 replenishments)
        # ride anchors/node_positions but were never subgraph members;
        # the stale prune used to seed _keep from _sub_nodes alone, so
        # ANY single stale node wiped every newly added node via
        # _restrict_graph_nodes.  Surviving new keys now join the keep
        # set (and the node set, so their positions survive restrict);
        # genuinely stale keys are still removed below, and an
        # explicit keep_ids still wins outright.
        _live_new = ((_updated_keys - _stale)
                     if (_add_new and keep_ids is None) else set())
        _keep = (set(keep_ids) if keep_ids is not None
                 else set(_sub_nodes) | _live_new)
        _stale_str = {str(_s) for _s in _stale}
        _keep = {k for k in _keep
                 if k not in _stale and str(k) not in _stale_str}
        if _keep:
            import dataclasses as _dc
            if _dc.is_dataclass(graph):
                if _live_new:
                    graph = _dc.replace(
                        graph, subgraph=_dc.replace(
                            graph.subgraph,
                            nodes=frozenset(set(_sub_nodes)
                                            | (_live_new & _keep)
                                            | (set(_sub_nodes) & _keep))))
                graph = _restrict_graph_nodes(graph, _keep)
            elif getattr(graph.subgraph, "nodes", None) is not None:
                # plain-namespace graphs (unit-test fakes are not
                # dataclasses): restrict the node set in place.
                graph.subgraph.nodes = frozenset(
                    n for n in (set(graph.subgraph.nodes) | _live_new)
                    if n in _keep or str(n) in _keep)
    empty_dense = DenseField(nodes=(), maps={}, stats={})
    return frontend.ViewInput(
        frontend.ViewFields(np.asarray(image), empty_dense), graph)
```

### `similarity_scoring/correspondence.py:44-45` — class `NoCorrespondence`

```python
class NoCorrespondence(ValueError):
    """No supported shared pose/assignment; no score is available."""
```

### `similarity_scoring/correspondence.py:74-844` — def `match_pair`

```python
def match_pair(pm_a: PlaceMap, pm_b: PlaceMap, *,
               geoms_a: Optional[Dict[str, ChannelGeometry]] = None,
               geoms_b: Optional[Dict[str, ChannelGeometry]] = None,
               selection: str = "blended",
               coverage_mode: str = "multiply",
               vote_mode: str = "per_channel",
               edge_weight_mode: str = "coupled",
               refine_mode: str = "robust",
               kind_mode: str = "strict",
               assign_mode: str = "hungarian",
               c_out: Optional[float] = 0.5,
               llr_profile=None,
               vsim: Optional[VS.VariableSimilarity] = None,
               vsim_mode: Optional[str] = None,
               diagnostics: bool = False,
               region: Optional[Sequence[float]] = None,
               region_a: Optional[Sequence[float]] = None,
               region_b: Optional[Sequence[float]] = None,
               kernel_mode: str = KERNEL_MODE,
               temperature_override: Optional[Dict[str, float]] = None,
               sharpening: float = 1.0,
               gate_frac: Optional[float] = None,
               use_struct_floor: bool = False,
               rel_pool: str = "mean",
               rel_use_warp: bool = True,
               rel_max_pairs: Optional[int] = None,
               count_missing_edges: bool = False,
               rel_holdout: bool = False,
               channel_fuse_mode: str = "linear",
               local_consistency: bool = True,
               repetition_weighting: bool = True,
               query_weighting: bool = False,
               query_self: Optional[QW.QuerySelfWeights] = None,
               motif_model: Optional[Any] = None,
               motif_weight: float = 0.25,
               motif_max_edges: int = 8,
               active_channels: Optional[Sequence[str]] = None,
               proposal_pool: str = "trimmed",
               orbit_views: Optional[Sequence[Any]] = None,
               pose_known_views: Optional[Sequence[Any]] = None,
               pose_band_width_extent_frac: float = 0.05,
               unified_fusion: bool = False,
               unified_coverage: bool = False,
               model_channel_weights=None,
               condition_confidence=None,
               coverage_llr_weight: float = 1.0,
               kp_meta_a=None
               ) -> Dict[str, Any]:
    """The one shared correspondence for (pm_a -> pm_b).

    [Build A3] default assignment is one-to-one Hungarian with dustbin
    ``c_out=0.5`` (abstains on occluded/infeasible Places).  ``selection":
    * ``selection="blended"`` -- non-negative cost = distance +
      FEAT_LAMBDA * (1 - readout feature) + topology mismatch; ``"geom_first"``
      -- geometry+typed edges decide the pair, readout is a tiny tie-break.
    ``active_channels`` limits score fusion AND proposal generation:
    pose-Hough votes and the refinement feature matrix are computed
    over the included channels only [1C.2]. Proper subsets disable
    cross-channel motif scoring.
    ``proposal_pool`` selects the proposal-vote matrix: ``"trimmed"``
    (build-F default; drops the single weakest channel per pair so one
    collapsed channel cannot veto proposals), ``"linear"`` (plain channel
    mean), or ``"joint"`` (legacy geometric mean, kept only for A/B).
    ``region=(cx, cy, extent)`` (fovea disk) restricts matching itself
    to in-region Places on both sides [Build O] (index masks into
    _refine; places/geoms are never sliced so ids stay aligned);
    ``region=None`` (default) keeps every Place a candidate.
    [Build P] ``region_a`` / ``region_b`` override the legacy
    both-sides ``region`` per side (a side's effective region is its
    ``region_*`` if given, else ``region``); pass ``region_a=region,
    region_b=None`` semantics via ``region=None, region_a=region``
    when the region lives in map A's frame only (pipeline).

    [Build H] ``pose_known_views=(view_a, view_b)`` (elev-azim specs) is an
    explicit ORACLE upper-bound diagnostic: candidate pairs are restricted
    upstream via ``bundle3d.filter_candidates`` (epipolar bands) before
    proposals/pose/assignment.  It is never part of the camera-free
    headline metric; invalid angles raise ``ValueError``.
    [Build M] each entry may instead be a ``camera_adapter.CameraPose``
    or raw 3x3 SO(3) matrix (arbitrary calibrated cameras, opaque
    string view IDs); the ``pairs ⊆ allowed`` hard gate is identical.

    [Build F] ``channel_fuse_mode="linear"`` and ``use_struct_floor=False"
    are the defaults: no Tukey outlier discard and no STRUCTURE hard veto.

    [P0-6] ablation knobs:
    * ``assign_mode`` may be set to ``"union_best"`` or ``"local"``.
    * ``coverage_mode="multiply"`` -- coverage multiplies every channel
      score (shipped).  ``"separate"`` -- coverage is reported only, never
      multiplied into the similarity.

    [M70 Pack 1] additive knobs (defaults preserve baseline):
    * ``use_struct_floor`` -- the STRUCT_FLOOR pose-collapse damp (default
      False; True opts back into the old hard veto ablation).
    * ``rel_pool`` -- pooling of ``_relational_term`` over pair-of-pairs:
      "mean" (shipped) | "trimmed" (10% each tail) | "median".
    * ``rel_use_warp`` -- True warps the A inter-place vector by the fitted
      rotation R (shipped); False compares in the identity frame.
    * ``rel_max_pairs`` -- None (shipped default) uses the FULL pair set;
      an int opts back into the explicit linspace cap.

    ``scores["conf"]`` is geometry-only **conditional on the correspondence
    selected by this match**: its metrics/weights do not use readout values,
    but changing readouts may change the selected pairs and hence the
    conditional statistic. It is not a marginal geometry-only re-match.
    """
    if selection not in ("blended", "geom_first"):
        raise ValueError("unknown selection %r" % (selection,))
    if coverage_mode not in ("multiply", "separate"):
        raise ValueError("unknown coverage_mode %r" % (coverage_mode,))
    if vote_mode not in ("joint", "per_channel"):
        raise ValueError("unknown vote_mode %r" % (vote_mode,))
    if edge_weight_mode not in ("coupled", "geometry_only"):
        raise ValueError("unknown edge_weight_mode %r" % (edge_weight_mode,))
    if refine_mode not in ("robust", "ls"):
        raise ValueError("unknown refine_mode %r" % (refine_mode,))
    if kind_mode not in ("strict", "soft"):
        raise ValueError("unknown kind_mode %r" % (kind_mode,))
    if assign_mode not in ("union_best", "local", "hungarian"):
        raise ValueError("unknown assign_mode %r" % (assign_mode,))
    #: [Build F2] calibrated PAVA hooks: a supplied dustbin LLR curve
    #: replaces the uncalibrated 0.5/0.25/0.25 cost against c_out=0.
    coverage_llr, dustbin_llr = _resolve_llr_profile(llr_profile)
    #: [Build J / L4] unified fusion consumes the profile's per-channel
    #: curves + combo weights; fail loud without them (no silent legacy
    #: fallback that would mask a misconfigured caller).
    _ch_curves, _combo_w = None, None
    if unified_fusion:
        _prof = llr_profile
        if isinstance(_prof, CAL.CalibratedLLRProfile):
            _ch_curves, _combo_w = _prof.channels, _prof.combo_weights
        elif isinstance(_prof, Mapping):
            _ch_curves = _prof.get("channels")
            _combo_w = _prof.get("combo_weights")
        elif _prof is not None:
            _ch_curves = getattr(_prof, "channels", None)
            _combo_w = getattr(_prof, "combo_weights", None)
        if not _ch_curves:
            raise ValueError(
                "unified_fusion requires an LLR profile with per-channel "
                "curves")
    if c_out is None:
        c_out = 0.5
    c_out = float(c_out)
    if not math.isfinite(c_out):
        raise ValueError("c_out must be finite")
    #: [Build F2] calibrated dustbin profile ALWAYS uses c_out = 0 (the
    #: LLR zero-crossing); a caller cannot silently keep the uncalibrated
    #: 0.5 threshold or another value.
    if dustbin_llr is not None:
        c_out = 0.0
    elif c_out <= 0.0:
        raise ValueError("c_out must be finite and > 0")
    if channel_fuse_mode not in ("tukey", "linear"):
        raise ValueError("unknown channel_fuse_mode %r" % (channel_fuse_mode,))
    if not (math.isfinite(float(coverage_llr_weight))
            and float(coverage_llr_weight) >= 0.0):
        raise ValueError("coverage_llr_weight must be finite and >= 0")
    if proposal_pool not in ("joint", "trimmed", "linear"):
        raise ValueError("unknown proposal_pool %r" % (proposal_pool,))
    # [Part 4] Build-G bounded local_warp DELETED (unused by the
    # runner; the legacy local_consistency residual field in _refine
    # -- sigma=2R, elementwise clip -- is the sole local warp).
    if orbit_views is not None and len(tuple(orbit_views)) != 2:
        raise ValueError("orbit_views must be a (view_a, view_b) pair")
    #: [Build H] pose-known candidate restriction (ORACLE diagnostic only,
    #: default OFF): known camera angles (elev-azim view specs) restrict
    #: the correspondence candidate set via bundle3d.filter_candidates
    #: BEFORE any proposal/pose step.  Invalid angles fail loudly here --
    #: an explicit opt-in must never silently degrade to unfiltered.
    _pose_known_diag: Optional[Dict[str, Any]] = None
    if pose_known_views is not None:
        _pk = tuple(pose_known_views)
        if len(_pk) != 2:
            raise ValueError("pose_known_views must be a (view_a, view_b) pair")
        _pw = float(pose_band_width_extent_frac)
        if not (math.isfinite(_pw) and _pw >= 0.0):
            raise ValueError("pose_band_width_extent_frac must be finite >= 0")
        import geometry_3d.bundle3d as _B3D
        #: [Build M] validate via the resolver: elev-azim tags take the
        #: verbatim legacy path; CameraPose / raw SO(3) matrices are
        #: accepted directly (opaque IDs only via CameraPose).
        _B3D._resolve_camera(_pk[0]); _B3D._resolve_camera(_pk[1])
    #: [Build B1] vsim=None stays backward-compatible (fixed kernel); a
    #: supplied fitted profile uses its own active mode unless the caller
    #: explicitly overrides vsim_mode.
    if vsim_mode is None:
        vsim_mode = vsim.mode if vsim is not None else "fixed"
    if vsim_mode not in VS.VSIM_MODES:
        raise ValueError("unknown vsim_mode %r" % (vsim_mode,))
    if kernel_mode not in KERNEL_MODES:
        raise ValueError("unknown kernel_mode %r" % (kernel_mode,))
    if not (math.isfinite(float(sharpening)) and float(sharpening) > 0.0):
        raise ValueError("sharpening must be finite and > 0")
    if gate_frac is not None and not (math.isfinite(float(gate_frac))
                                      and float(gate_frac) > 0.0):
        raise ValueError("gate_frac must be finite and > 0")
    if rel_pool not in REL_POOLS:
        raise ValueError("unknown rel_pool %r" % (rel_pool,))
    if rel_max_pairs is not None and int(rel_max_pairs) < 2:
        raise ValueError("rel_max_pairs must be >= 2 or None, got %r"
                         % (rel_max_pairs,))
    if temperature_override is not None:
        bad = [ch for ch, t in temperature_override.items()
               if ch not in CHANNELS or not (math.isfinite(float(t)) and float(t) > 0.0)]
        if bad:
            raise ValueError("invalid temperature override: %r" % (bad,))
    descriptor_version = CT.descriptor_version_of_readouts(pm_a.readouts)
    if CT.descriptor_version_of_readouts(pm_b.readouts) != descriptor_version:
        raise ValueError("descriptor version mismatch between views")
    version_temps = CT.readout_temperature_for(descriptor_version)
    temps = {ch: float((temperature_override or {}).get(
        ch, version_temps[ch])) for ch in CHANNELS}
    t0 = time.perf_counter()
    za = {ch: _normed(pm_a.readouts, ch, descriptor_version)
          for ch in CHANNELS}
    zb = {ch: _normed(pm_b.readouts, ch, descriptor_version)
          for ch in CHANNELS}
    pa_xy = np.asarray([p.anchor for p in pm_a.places], dtype=np.float64)
    pb_xy = np.asarray([p.anchor for p in pm_b.places], dtype=np.float64)
    #: [Build O] `region` (fovea disk) restricts MATCHING to in-region
    #: places on both sides via index masks threaded into _refine
    #: (pm places/geoms are never sliced, so place_ids and geoms keys
    #: stay aligned with the full anchor arrays).  It previously only
    #: moved _global_scale's percentiles.
    #: [Build P] per-side region resolution (see docstring).
    _reg_a = region_a if region_a is not None else region
    _reg_b = region_b if region_b is not None else region
    keep_a = _in_region(pa_xy, _reg_a) if _reg_a is not None else None
    keep_b = _in_region(pb_xy, _reg_b) if _reg_b is not None else None
    #: [Build O, clarified Build P] degenerate-region fallback: a
    #: side keeping fewer than 4 places cannot determine any
    #: correspondence family (4 is the codebase's pose/
    #: correspondence floor), so that side is non-restrictive
    #: instead of collapsing matching to NoCorrespondence.  Still
    #: triggers on the B3 fixture (2/6 kept: its 32x32 salience
    #: image is scale-mismatched to the synthetic placemap); after
    #: Build P's per-side scoping it no longer triggers on the
    #: wiring-smoke fixture (candidate side unrestricted).
    if keep_a is not None and int(keep_a.sum()) < 4:
        keep_a = np.ones(len(pa_xy), dtype=bool)
    if keep_b is not None and int(keep_b.sum()) < 4:
        keep_b = np.ones(len(pb_xy), dtype=bool)
    ca = (np.median(pa_xy[keep_a], axis=0) if (keep_a is not None
          and keep_a.any()) else np.median(pa_xy, axis=0))
    cb = (np.median(pb_xy[keep_b], axis=0) if (keep_b is not None
          and keep_b.any()) else np.median(pb_xy, axis=0))
    rs_a = np.asarray([p.r_norm for p in pm_a.places])
    rs_b = np.asarray([p.r_norm for p in pm_b.places])
    fam_a = [p.landmark for p in pm_a.places]
    fam_b = [p.landmark for p in pm_b.places]
    n_a, n_b = len(pm_a.places), len(pm_b.places)
    sx, sy = _global_scale(pm_a, pm_b, region_a=_reg_a, region_b=_reg_b)
    if vsim is not None and vsim_mode != "fixed" and vsim.mode != vsim_mode:
        #: [P0 fix] the EXPLICIT vsim_mode wins over the mode stored in the
        #: profile.  Without this, a learned_static profile passed with
        #: vsim_mode="structure_modulated" left params.mode="learned_static",
        #: so _dim_scale / modulation_scale silently returned 1.0 while
        #: scores reported modulated=True (silent no-op).
        from dataclasses import replace as _dc_replace
        vsim = _dc_replace(vsim, mode=vsim_mode)
    #: [Build O] the vsim=None default takes the INPUTS' descriptor
    #: version -- v1-dim params on v2 readouts silently mis-scored.
    P0 = VS.default_params(descriptor_version) \
        if vsim_mode == "fixed" else (
            vsim if vsim is not None
            else VS.default_params(descriptor_version))
    #: [Build B2] within-view repetition weights (fit-free, query/own view
    #: only), optional query-only weights, and optional fitted motif model.
    rep_a = (QW.repetition_weights_by_channel(pm_a)
             if repetition_weighting else None)
    rep_b = (QW.repetition_weights_by_channel(pm_b)
             if repetition_weighting else None)
    qw_self = (query_self if query_self is not None else
               QW.query_self_weights(pm_a, geoms_a)) if (query_weighting or query_self is not None) else None
    query_motifs, cand_motifs = (), ()
    # [1C.2] This is a scoring ablation: score fusion AND proposal
    # generation (pose-Hough votes + refinement feature matrix) are
    # restricted to `included`; the shared correspondence machinery
    # (families, refinement, assignment) is reused, not duplicated.
    included = tuple(CHANNELS if active_channels is None else active_channels)
    if not included or len(set(included)) != len(included) or set(included) - set(CHANNELS):
        raise ValueError("active_channels must be a nonempty subset of CHANNELS")
    if set(included) != set(CHANNELS):
        motif_model = None
    if motif_model is not None and geoms_a is not None and geoms_b is not None:
        import similarity_scoring.motifs as MOT
        query_motifs = MOT.extract_motifs(pm_a, geoms_a,
                                          max_edges_per_center=motif_max_edges)
        cand_motifs = MOT.extract_motifs(pm_b, geoms_b,
                                         max_edges_per_center=motif_max_edges)

    # --- combined separable similarity (cached pairwise) --------------------
    def comb(i: int, j: int) -> float:
        """GEOMETRIC mean of temperature-scaled channel agreements.

        [root-cause fix] The arithmetic mean let three saturated generic
        channels (BOUNDARY/COLOUR on smooth green objects) drown a STRUCTURE
        collapse, flattening the proposal weights so the pose Hough had no
        signal and a noise/antipodal cell won.  exp(-mean_c(d_c / T_c))
        penalises any-channel disagreement, restoring true-pair dominance in
        the vote.

        [M13] WHY GEOMETRIC HERE BUT ARITHMETIC ELSEWHERE -- the means are
        not mixed casually, they serve different roles:
        * ``comb`` weights a PROPOSAL in a Hough vote: one collapsed
          channel must veto the cell, i.e. a soft-min (geometric mean of
          exp(-d) == exp(-mean d)); averaging would let three saturated
          channels outvote the collapse (the root-cause fix above).
        * ``_score``'s node blend and ``by_channel`` REPORT a match
          quality: channels are complementary evidence there, so the
          unbiased arithmetic mean of per-channel agreements is the
          honest average (coverage/typed terms then modulate it).
        * ``view_evidence`` averages per-channel CALIBRATED LLRs: under the
          working independence approximation, mean of log-likelihood
          ratios == sum/k, i.e. arithmetic in log space is the product of
          likelihood ratios with a k-scaled exponent -- the standard,
          transparent pooling of evidence.
        * ``_place_feature`` averages per-dim z-differences: a plain
          feature mean, no probabilistic claim.
        No other averaging rule is introduced anywhere in Phase A."""
        return float(prop_mat[int(i), int(j)])

    #: [v2.3 Block D / v2.3.1] full vectorized A x B channel-agreement
    #: matrices, feature matrix and proposal-vote matrix, computed once per
    #: pair and shared by every pose-family assignment refinement.
    #: [Part 3] v2 COLOUR abstention masks deleted with v2: v1 has no
    #: abstention flag, so _agreement_matrices always sees None
    #: (all-False semantics) for the only remaining descriptor version.
    col_abst_a = col_abst_b = None
    _allowed = None  #: [Build I] hard gate handed to _refine (pose-known)
    channel_mats, feat_mat, comb_mat = _agreement_matrices(
        za, zb, kernel_mode, temperatures=temps,
        col_abst_a=col_abst_a, col_abst_b=col_abst_b)
    if pose_known_views is not None:
        #: [Build H] restrict candidates UPSTREAM: every agreement matrix
        #: (per-channel, combined, feature) is zeroed outside the epipolar
        #: bands, so proposals, Hough votes, pose fits and assignment costs
        #: all see only pose-feasible pairs.  NaN abstention semantics
        #: INSIDE the bands are preserved (np.where keeps them).
        _allowed_map = _B3D.filter_candidates(
            pm_a, pm_b, _pk[0], _pk[1],
            width_extent_frac=_pw) if _pw > 0 else _B3D.filter_candidates(
            pm_a, pm_b, _pk[0], _pk[1])
        _idx_b = {p.place_id: j for j, p in enumerate(pm_b.places)}
        _allowed = np.zeros((len(pm_a.places), len(pm_b.places)), dtype=bool)
        for _i, _p in enumerate(pm_a.places):
            for _qid in _allowed_map.get(_p.place_id, ()):
                _j = _idx_b.get(_qid)
                if _j is not None:
                    _allowed[_i, _j] = True
        channel_mats = np.where(_allowed[None, :, :], channel_mats, 0.0)
        comb_mat = np.where(_allowed, comb_mat, 0.0)
        #: [Build I] NaN (not 0.0) outside the bands: _refine treats only
        #: non-finite feat as abstention; a finite 0.0 scored
        #: pair_q = 0.5*(1-dj) and could beat the dustbin (Step 0 leak).
        feat_mat = np.where(_allowed, feat_mat, np.nan)
        _n_tot = int(_allowed.size)
        _n_all = int(_allowed.sum())
        #: [Build M] JSON-safe view labels: opaque view_id strings for
        #: CameraPose inputs (never a dataclass repr), str() for tags.
        _pose_known_diag = dict(
            view_a=_B3D._view_label(_pk[0]), view_b=_B3D._view_label(_pk[1]),
            width_extent_frac=float(_pw),
            n_allowed_pairs=_n_all, n_total_pairs=_n_tot,
            allowed_frac=(float(_n_all / _n_tot) if _n_tot else 0.0),
            mean_candidates_per_query=(
                float(_n_all / len(pm_a.places)) if len(pm_a.places) else 0.0))
    if set(included) != set(CHANNELS):
        #: [1C.2 ablation honesty] a strict ``active_channels`` subset
        #: gates PROPOSAL generation too, not only final score fusion:
        #: inactive channels may not vote in the pose Hough
        #: (prop_mat) nor steer refinement through the feature matrix
        #: (feat_mat).  The full-channel default path below is
        #: untouched (bit-identical).
        _idx = [CHANNELS.index(c) for c in included]
        _sub = channel_mats[_idx]
        _fin = np.isfinite(_sub)
        _cnt = _fin.sum(axis=0)
        _sub_comb = np.where(
            _cnt > 0,
            np.exp(np.where(_fin, np.log(np.maximum(_sub, 1e-6)), 0.0
                            ).sum(axis=0) / np.maximum(_cnt, 1)),
            0.0)
        if _allowed is not None:
            _sub_comb = np.where(_allowed, _sub_comb, 0.0)
        if len(_idx) == 1:
            #: "trimmed" would drop the only channel and zero every
            #: proposal; a single included channel votes as itself.
            prop_mat = np.where(_fin[0], _sub[0], 0.0)
        else:
            prop_mat = _proposal_matrix(_sub, _sub_comb, proposal_pool)
        _sub_feat = np.where(
            _cnt > 0,
            np.where(_fin, _sub, 0.0).sum(axis=0) / np.maximum(_cnt, 1),
            0.0)
        #: preserve NaN abstention semantics of the original feat_mat
        #: (pose-band exterior stays NaN, never a finite 0.0 that
        #: could beat the dustbin inside _refine).
        feat_mat = np.where(np.isfinite(feat_mat), _sub_feat, feat_mat)
    else:
        prop_mat = _proposal_matrix(channel_mats, comb_mat, proposal_pool)

    # --- sparse proposals ---------------------------------------------------
    fam_b_idx: Dict[str, List[int]] = {}
    for j, f in enumerate(fam_b):
        fam_b_idx.setdefault(f, []).append(j)

    def _stratified(ids: List[int], k: int) -> List[int]:
        """[root-cause fix] round-robin over a 4x4 grid of B's anchor bbox --
        the old `[:BRIDGE_SAMPLE]` took the first k in salience order, which
        clustered in one map region and starved proposals elsewhere."""
        if len(ids) <= k:
            return list(ids)
        xy = pb_xy[np.asarray(ids, dtype=int)]
        lo = pb_xy.min(axis=0)
        span = np.maximum(pb_xy.max(axis=0) - lo, 1e-6)
        g = np.clip(((xy - lo) / span * 4.0).astype(int), 0, 3)
        buckets: Dict[Tuple[int, int], List[int]] = {}
        for slot, j in enumerate(ids):
            buckets.setdefault((int(g[slot, 0]), int(g[slot, 1])),
                               []).append(int(j))
        out: List[int] = []
        while len(out) < k:
            grew = False
            for key in sorted(buckets):
                if buckets[key]:
                    out.append(buckets[key].pop(0))
                    grew = True
                    if len(out) >= k:
                        break
            if not grew:
                break
        return out

    #: [Build L / audit #17-note] "sample" bridges only TOP-UP small
    #: families: when a family already has >= BRIDGE_SAMPLE (=50)
    #: candidates the bridge sample is skipped for that row — bridges
    #: exist to give sparse families cross-family proposals, not to
    #: dilute well-populated ones.  (Verified: this guard is the
    #: existing `len(cands) < BRIDGE_SAMPLE` condition; unchanged.)
    bridges = _stratified(fam_b_idx.get("sample", []), BRIDGE_SAMPLE)
    prop: List[Tuple[float, int, int]] = []        # coarse, i, j
    for i in range(n_a):
        cands = list(fam_b_idx.get(fam_a[i], ()))
        if len(cands) < BRIDGE_SAMPLE:
            cands = cands + [j for j in bridges if j not in set(cands)]
        for j in cands:
            dr = abs(float(rs_a[i] - rs_b[j]))
            fam_bonus = 1.0 if fam_a[i] == fam_b[j] else 0.7
            coarse = fam_bonus * math.exp(-(dr / 0.25) ** 2) * comb(i, j)
            prop.append((coarse, i, j))
    prop.sort(key=lambda t: (-t[0], t[1], t[2]))
    #: [v2.3 Block F] keep the FULL proposal list for the per-channel vote
    #: diagnostic; the joint Hough vote still uses only the top COARSE_KEEP.
    all_prop = list(prop)
    prop = prop[:COARSE_KEEP]
    if not prop:                                                     # pragma: no cover
        raise NoCorrespondence("no proposals for %r -> %r" % (pm_a.view_id, pm_b.view_id))

    # --- vote pose families (rotation x translation, global aniso scale) ----
    #: [Audit] translation votes live in MAP-B coordinates (tx, ty are
    #: differences of B-frame positions), so the bin width uses map B's
    #: support radius (falling back to A's only when B's is degenerate),
    #: not A's -- with very different map scales the old A-scale bin
    #: smeared/shrank the B-frame translation vote.
    sr_b = (pm_b.support_radius if float(pm_b.support_radius) > 0.0
            else pm_a.support_radius)
    bin_t = max(TRANS_BIN_FRAC * sr_b, 1e-6)
    #: [root-cause fix] vote rotation from ANGLE-SIDE positions warped by the
    #: same model the affine uses (A_mat = R @ diag(sx, sy)): the old frame-
    #: angle difference th_b - th_a ignored the anisotropic scale, so true
    #: upright pairs spread across quadrants and smeared the 0-degree Hough
    #: peak below the noise floor.  Near-centroid levers (unstable angles)
    #: are skipped, mirroring the placemap r_norm guard.
    #: [Build A3] the old code overwrote the median ``cb`` with a mean at
    #: line ~348, mixing a median ca with a mean cb.  Use the median centre
    #: consistently for pose voting and the upright seed (robust to
    #: occluded/outlier Places); ``cb`` is never overwritten.
    va_s = (pa_xy - ca) * np.array([sx, sy])       # A offsets -> B aspect
    vb_o = pb_xy - cb
    ang_a = np.arctan2(va_s[:, 1], va_s[:, 0])
    ang_b = np.arctan2(vb_o[:, 1], vb_o[:, 0])
    #: [Audit] levers gate B-frame offsets by B's scale (vb_o), A-frame
    #: offsets by A's scale (va_s): a single A-scale lever wrongly
    #: rejected near-centroid B partners on a much larger B map.
    lever_min_a = 0.15 * pm_a.support_radius
    lever_min_b = 0.15 * sr_b
    #: [v2 / section 4.2] JOINT vote (shipped) or PER-CHANNEL vote:
    #: each typed channel casts its own Hough votes over its own readout
    #: agreement, and the per-channel vote maps both seed candidate pose
    #: families AND measure cross-channel vote agreement/conflict.  Every
    #: surviving family is still refined into ONE SharedAlignment.
    def _cell_of(i: int, j: int) -> Optional[Tuple[int, int, int]]:
        if (float(np.hypot(va_s[i, 0], va_s[i, 1])) < lever_min_a
                or float(np.hypot(vb_o[j, 0], vb_o[j, 1])) < lever_min_b):
            return None
        rot = _wrap(float(ang_b[j] - ang_a[i]))
        r_bin = int(rot / ROT_BIN) % 24
        A0 = _rot_scale(float(rot), sx, sy)
        pred = _warp(pa_xy[i:i + 1], A0, np.zeros(2), ca)[0]
        tx, ty = pb_xy[j] - pred
        tb = (int(math.floor(tx / bin_t)), int(math.floor(ty / bin_t)))
        return (r_bin, tb[0], tb[1])

    cells: Dict[Tuple[int, int, int], float] = {}
    cells_ch: Dict[str, Dict[Tuple[int, int, int], float]] = {
        ch: {} for ch in CHANNELS}
    cells_all_ch: Dict[str, Dict[Tuple[int, int, int], float]] = {
        ch: {} for ch in CHANNELS}
    for coarse, i, j in prop:
        key = _cell_of(i, j)
        if key is None:
            continue
        cells[key] = cells.get(key, 0.0) + coarse
        if vote_mode == "per_channel":
            #: [v2 fix] INDEPENDENT channel votes: weight by this channel's
            #: own fam/dr/agreement term ONLY -- never by the joint all-channel
            #: ``coarse``/``comb``, which pre-suppressed a channel that
            #: disagreed with the others before voting.
            base = ((1.0 if fam_a[i] == fam_b[j] else 0.7)
                    * math.exp(-(abs(float(rs_a[i] - rs_b[j])) / 0.25) ** 2))
            for ci, ch in enumerate(CHANNELS):
                ch_comb = float(channel_mats[ci, i, j])
                if not math.isfinite(ch_comb):
                    #: [Build F3b] abstained COLOUR pair: no COLOUR vote
                    continue
                cells_ch[ch][key] = (cells_ch[ch].get(key, 0.0)
                                     + base * ch_comb)
    if vote_mode == "per_channel":
        #: [v2.3 Block F] per-channel vote DIAGNOSTIC sees ALL proposals, not
        #: just the joint-filtered top COARSE_KEEP.
        for coarse, i, j in all_prop:
            key = _cell_of(i, j)
            if key is None:
                continue
            base = ((1.0 if fam_a[i] == fam_b[j] else 0.7)
                    * math.exp(-(abs(float(rs_a[i] - rs_b[j])) / 0.25) ** 2))
            for ci, ch in enumerate(CHANNELS):
                ch_comb = float(channel_mats[ci, i, j])
                if not math.isfinite(ch_comb):
                    #: [Build F3b] abstained COLOUR pair: no COLOUR vote
                    continue
                cells_all_ch[ch][key] = (cells_all_ch[ch].get(key, 0.0)
                                         + base * ch_comb)
    top_cells = sorted(cells.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_FAMILIES]
    #: [root-cause fix] ALWAYS evaluate an upright (rot ~ 0) hypothesis
    #: centred on the two centroids, so a split/low-vote 0-degree peak is
    #: never dropped in favour of an antipodal or noise cell.
    seed_key = (0, int(math.floor(cb[0] / bin_t)),
                int(math.floor(cb[1] / bin_t)))
    cand_cells = list(top_cells)
    if seed_key not in [key for key, _v in cand_cells]:
        cand_cells.append((seed_key, cells.get(seed_key, 0.0)))
    channel_top: Dict[str, Optional[Tuple[int, int, int]]] = {}
    if vote_mode == "per_channel":
        seen_keys = {k for k, _v in cand_cells}
        for ch in CHANNELS:
            ranked = sorted(cells_ch[ch].items(),
                            key=lambda kv: (-kv[1], kv[0]))[:2]
            #: diagnostic top comes from ALL proposals; family seeding still
            #: uses the joint-filtered cells_ch for backward behavior.
            ranked_all = sorted(cells_all_ch[ch].items(),
                                key=lambda kv: (-kv[1], kv[0]))
            channel_top[ch] = ranked_all[0][0] if ranked_all else None
            for key, val in ranked:
                if key not in seen_keys:
                    cand_cells.append((key, float(cells.get(key, val))))
                    seen_keys.add(key)

    #: [Part 3] the v2 all-abstained-COLOUR vote removal died with
    #: v2 (v1 COLOUR always votes).
    idx_a = _typed_indexes(geoms_a)
    idx_b = _typed_indexes(geoms_b)
    target_b = _typed_target_indexes(geoms_b)
    edge_cache: Dict[Any, float] = {}
    best: Dict[str, Any] = None
    families: List[Dict[str, Any]] = []
    best_key = None
    best_diag: Dict[str, float] = {}
    for (r_bin, bx, by), votes in cand_cells:
        rot = (r_bin + 0.5) * ROT_BIN
        A = _rot_scale(rot, sx, sy)
        t0v = np.array([(bx + 0.5) * bin_t, (by + 0.5) * bin_t])
        fam_diag: Dict[str, float] = {}
        pairs, A, t = _refine(pm_a, pm_b, A, t0v, ca, pb_xy,
                              geoms_a=geoms_a, geoms_b=geoms_b,
                              selection=selection, refine_mode=refine_mode,
                              kind_mode=kind_mode, kernel_mode=kernel_mode,
                              assign_mode=assign_mode, c_out=c_out,
                              dustbin_llr=dustbin_llr,
                              feature_mat=feat_mat,
                              allowed=_allowed,
                              keep_a=keep_a, keep_b=keep_b,
                              local_consistency=local_consistency,
                              idx_a=idx_a, idx_b=idx_b, target_b=target_b,
                              edge_cache=edge_cache, gate_frac=gate_frac,
                              diag_out=fam_diag,
                              kp_meta_a=kp_meta_a)
        if len(pairs) < 3:                                          # pragma: no cover
            families.append({"rot_deg": math.degrees(rot), "votes": float(votes),
                             "n": len(pairs), "combined": 0.0})
            continue
        if float(np.linalg.det(A)) <= 0.0:
            families.append({"rot_deg": math.degrees(rot), "votes": float(votes),
                             "n": len(pairs), "combined": 0.0})
            continue                        #: [audit 1C] mirror flip
        _pa = pa_xy[np.asarray([p[0] for p in pairs], dtype=int)]
        _pb = pb_xy[np.asarray([p[1] for p in pairs], dtype=int)]
        _res = np.linalg.norm(_warp(_pa, A, t, ca) - _pb, axis=1)
        _med_res = float(np.median(_res)) if len(_res) else float("inf")
        fam_r_geom = float(np.exp(-_med_res / max(float(pm_a.support_radius), 1e-9)))
        #: [Build D3] score motifs AFTER pairs form and require matched
        #: motif centers to agree with the shared correspondence.
        if motif_model is not None and query_motifs and cand_motifs:
            fam_pair_map = {pm_a.place_ids[i]: pm_b.place_ids[j]
                            for i, j in pairs}
            fam_motif_score = float(motif_model.match_score(
                query_motifs, cand_motifs, vsim=P0, pair_map=fam_pair_map))
        else:
            fam_motif_score = 0.0
        score = _score(pairs, za, zb, pm_a, pm_b, geoms_a, geoms_b, A,
                       coverage_mode=coverage_mode, r_geom=fam_r_geom,
                       edge_weight_mode=edge_weight_mode, kind_mode=kind_mode,
                       vsim=P0, vsim_mode=vsim_mode, diagnostics=diagnostics,
                       kernel_mode=kernel_mode, temperatures=temps,
                       sharpening=float(sharpening),
                       use_struct_floor=bool(use_struct_floor),
                       rel_pool=rel_pool,
                       rel_use_warp=bool(rel_use_warp),
                       rel_max_pairs=rel_max_pairs,
                       count_missing_edges=count_missing_edges,
                       rel_holdout=rel_holdout,
                       channel_fuse_mode=channel_fuse_mode,
                       idx_a=idx_a, idx_b=idx_b, target_b=target_b,
                       repetition_a=rep_a, repetition_b=rep_b,
                       repetition_weighting=bool(repetition_weighting),
                       query_self=qw_self, motif_score=fam_motif_score,
                       motif_weight=float(motif_weight), active_channels=included,
                       coverage_llr=coverage_llr,
                       unified_fusion=bool(unified_fusion),
                       unified_coverage=bool(unified_coverage),
                       channel_curves=_ch_curves, combo_weights=_combo_w,
                       model_prior=model_channel_weights,
                       condition_confidence=condition_confidence,
                       coverage_llr_weight=float(coverage_llr_weight))
        families.append({"rot_deg": math.degrees(rot), "votes": float(votes),
                         "n": len(pairs),
                         "combined": float(score["combined"])})
        if best is None or score["combined"] > best["score"]:
            best = {"pairs": pairs, "A": A, "t": t, "score": score["combined"],
                    "scores": score, "votes": float(votes), "rot": rot,
                    #: [Audit] report the r_geom _score ACTUALLY used for
                    #: topology modulation (the independent geometry-only
                    #: reliability when that pass ran; fam_r_geom only as
                    #: the no-geometry fallback it was passed in as), so
                    #: the exposed value is not a second, readout-coupled
                    #: number under the same name.  Pinned behaviour
                    #: (test_build_b1) is on _score's own r_geom.
                    "r_geom": float(score.get("r_geom", fam_r_geom)),
                    "family_key": (r_bin, bx, by)}
            best_key = (r_bin, bx, by)
            best_diag = dict(fam_diag)
    if best is None:                                                # pragma: no cover
        raise NoCorrespondence("no correspondence family survived for %r -> %r"
                         % (pm_a.view_id, pm_b.view_id))

    pairs = tuple(sorted((pm_a.place_ids[i], pm_b.place_ids[j])
                         for i, j in best["pairs"]))
    rot_final, sx_f, sy_f = _decompose(best["A"])
    tilt = math.degrees(math.acos(min(max(min(sx_f, sy_f) / max(sx_f, sy_f),
                                          0.0), 1.0)))
    if sy_f < sx_f:
        tilt = -tilt
    ts = best["t"]
    alignment = SharedAlignment(
        query_view=pm_a.view_id, stored_view=pm_b.view_id, pairs=pairs,
        rotation=rot_final % TWO_PI, scale_x=max(sx_f, 1e-3),
        scale_y=max(sy_f, 1e-3), translation=(float(ts[0]), float(ts[1])),
        tilt_deg=float(tilt), combined_score=float(best["score"]),
        channel_scores=tuple((ch, float(best["scores"]["by_channel"][ch]))
                             for ch in CHANNELS))
    #: [Build G] bounded-warp diagnostics + optional orbit depth.  Both
    #: are opt-in: legacy calls (no flags) see neither key.
    _extra_result: Dict[str, Any] = {}
    if _pose_known_diag is not None:
        #: [Build H] oracle-diagnostic provenance (pose-known arm only).
        _extra_result["pose_known"] = dict(_pose_known_diag)
    if orbit_views is not None:
        try:
            import motion_ego_rigidity.dorsal as _dorsal
            _lifted, _depths, _meta = _dorsal.orbit_depth(
                pm_a, pm_b, alignment, orbit_views[0], orbit_views[1])
            _obs = [bool(d.observable) for d in _depths]
            _extra_result["orbit_depth"] = {
                "observable_frac": (float(np.mean(_obs)) if _obs else 0.0),
                "n_observable": int(sum(_obs)),
                "n_places": int(len(_obs)),
                "depths": [d.to_dict() for d in _depths],
                "meta": {k: (list(v) if isinstance(v, tuple) else v)
                         for k, v in _meta.items()},
            }
        except (ValueError, TypeError, KeyError, IndexError,
                AttributeError) as exc:  # graceful abstention, never fabricated z
            _extra_result["orbit_depth"] = {
                "observable_frac": 0.0, "n_observable": 0,
                "n_places": int(len(pm_a.places)),
                "depths": [], "reason": "abstain: %s" % (exc,),
            }
    return {
        **_extra_result,
        "alignment": alignment,
        "seconds": float(time.perf_counter() - t0),
        "n_matched": len(pairs),
        "assign_mode": assign_mode,
        "c_out": float(c_out),
        "local_consistency": bool(local_consistency),
        "assignment_efficiency": float(best_diag.get(
            "assignment_efficiency", 0.0)),
        "in_gate_frac": float(best_diag.get("in_gate_frac", 1.0)),
        #: [M70 Pack 1] raw affine exports of the winning family: the exact
        #: matrices ``_warp`` refined (``x_b = A (x_a - a_center) + t``),
        #: with ``a_center`` = median of map A's anchors -- no polar
        #: decomposition, so shear survives for post_affine_residual_report
        #: / ARAP decisions.  Additive: every pre-Pack-1 key is preserved.
        "a_matrix": np.asarray(best["A"], dtype=np.float64),
        "translation": (float(ts[0]), float(ts[1])),
        "a_center": (float(ca[0]), float(ca[1])),
        #: [M70 Pack 1] uniqueness margin of the winning assignment:
        #: per matched A place, best feature minus the second-best feature
        #: in the SAME A row (local vs union_best analysis).
        "uniqueness_margin_mean": float(best_diag.get(
            "uniqueness_margin_mean", 0.0)),
        "uniqueness_margin_min": float(best_diag.get(
            "uniqueness_margin_min", 0.0)),
        #: [Item 6] pre-warp global extent ratios: the aspect-mismatch
        #: feature for the GEOM LLR curve (sx != sy = foreshortening).
        "global_scale": (float(sx), float(sy)),
        #: [Build A3] explicit geometry reliability from alignment residual.
        "r_geom": float(best.get("r_geom", 0.0)),
        "family_votes": best["votes"],
        "topology": {ch: float(best["scores"]["topology"][ch])
                     for ch in CHANNELS},
        #: [audit 1A] node + typed summaries exposed for Item-6 LLR
        #: calibration (blend weights both; never max()).
        "scores": best["scores"],
        #: [Build B2] query-only weights and motif evidence (auditable).
        "query_weights": (qw_self.to_dict() if qw_self is not None else None),
        "repetition_weighting": bool(repetition_weighting),
        "motif_score": float(best["scores"].get("motif_score", 0.0)),
        "motif_weight": float(motif_weight),
        #: every evaluated pose family (diagnostics / Item-6 analysis).
        "families": families,
        #: [v2] selectable knobs reported for auditability
        "vote_mode": vote_mode, "proposal_pool": proposal_pool,
        "edge_weight_mode": edge_weight_mode,
        "refine_mode": refine_mode, "kind_mode": kind_mode,
        "vsim_mode": vsim_mode, "kernel_mode": kernel_mode,
        #: [v2 / section 4.2] per-channel voting verdict
        "channel_votes": {ch: (list(channel_top.get(ch))
                               if channel_top.get(ch) is not None else None)
                          for ch in CHANNELS} if vote_mode == "per_channel"
        else {},
        "vote_conflict": _vote_conflict(channel_top, best_key)
        if vote_mode == "per_channel" else None,
        "llr_profile": bool(llr_profile is not None),
        "coverage_llr": bool(coverage_llr is not None),
        "dustbin_llr": bool(dustbin_llr is not None),
        "pair_qualities": list(best_diag.get("pair_qualities", ())),
        "candidate_qualities": list(best_diag.get("candidate_qualities", ())),
    }
```

### `similarity_scoring/correspondence_score.py:240-291` — def `_unified_channel_sum`

```python
def _unified_channel_sum(by_channel, fuse_channels, channel_curves,
                         combo_weights, model_prior,
                         condition_confidence) -> float:
    """[Build J / L4] Single-multiplication unified channel evidence:

        S = sum_ch model_prior[ch] * condition_confidence[ch]
                 * combo_weight[ch] * LLR_ch(by_channel[ch])

    over ``fuse_channels`` only (abstained channels contribute nothing --
    never a fabricated 0.0 agreement penalized by its curve).  Missing
    prior/confidence/combo entries default to 1.0; a channel without a
    curve contributes 0.  This is the ONLY weighting in unified mode:
    vsim channel weights / query-self channel weights / knob scales are
    NOT multiplied on top (non-stacking contract, unit-tested).
    """
    total = 0.0
    prior_d = model_prior or {}
    conf_d = condition_confidence or {}
    combo_d = combo_weights or {}
    # [Build Z8a.1 #4] sign-split visibility: when the runner
    # supplies a geometric visibility fraction (condition_confidence
    # "_visibility" key, STRUCTURE conf already scaled by it), the
    # STRUCTURE term's negative part is attenuated by vis while its
    # positive part is restored to the unscaled (vis==1) weight.
    # Visibility therefore NEVER reduces a positive LLR and only
    # softens negatives; impostors (no "_visibility" key) are
    # untouched bit-identically.
    # [Build Z8d Part 1 #1] the restore now reads the carried
    # "_visibility_unscaled" sentinel directly (no division), so a
    # positive STRUCTURE LLR keeps its full vis==1 weight at EVERY
    # vis in [0, 1] including 0.0; legacy confs without the sentinel
    # fall back to the guarded w/vis restore.
    _vis = conf_d.get("_visibility")
    _vis_unscaled = conf_d.get("_visibility_unscaled")
    for ch in fuse_channels:
        curve = channel_curves.get(ch) if channel_curves else None
        if curve is None:
            continue
        llr = float(curve.score(float(by_channel[ch])))
        w = (float(prior_d.get(ch, 1.0)) * float(conf_d.get(ch, 1.0))
             * float(combo_d.get(ch, 1.0)))
        if ch == "STRUCTURE" and _vis is not None and llr > 0.0:
            if _vis_unscaled is not None:
                w = (float(prior_d.get(ch, 1.0))
                     * float(_vis_unscaled)
                     * float(combo_d.get(ch, 1.0)))
            else:
                _v = float(_vis)
                if 0.0 < _v < 1.0 and float(conf_d.get(ch, 1.0)) > 0.0:
                    w = w / _v      # restore unscaled positive weight
        total += w * llr
    return float(total)
```

### caller `scripts/inspect_channels.py:1-20` (references `Stage1Runner`)

```python
#!/usr/bin/env python3
"""Build Z5 visual-layers audit (read-only): what the front-end lenses,
nodes and the four segregated channels actually produce on cat1/cat5,
and how zero-Gabor tracked rebuilds (t>0) differ from the full front-end
(t=0) on the exact same frame.  Mirrors scripts/inspect_memory.py's
runner setup exactly (enroll + Stage1Runner closed loop, strict 2D),
with the five Z4 flags ON; additionally builds, per target frame, the
FULL front-end place map (frontend.load_view + build_place_map) and a
legacy ungated zero-Gabor tracked map for drift isolation.

Outputs (docs/verification/xray_channels by default):
  lenses_<tag>_t*.png        every DenseField map, large, with stats
  nodes_<tag>_t*.png         dense/graph funnel + baseline-vs-Z4 places
  channel_<ch>_<tag>_t*.png  per-channel reconstructions on the real image
  t0_vs_tracked_<tag>_t*.png full vs zero-Gabor tracked, same frame
  channel_stats.json         dead/flat/saturated + separation + drift
  index.html
Nothing here feeds back into production; no numbers are hidden.
"""
import argparse
```

### caller `scripts/inspect_channels.py:100-128` (references `build_tracked_map`)

```python
            h, w = fr.shape[:2]
            frames.append(cv2.resize(
                fr, (width, max(1, round(h * width / w))),
                interpolation=cv2.INTER_AREA))
        idx += 1
    cap.release()
    return frames


# --------------------------------------------------------------- captures
def readout_matrices(pm, surface_lum_only=True):
    """pm -> per-channel (n, dim) float arrays + place metadata.

    ``surface_lum_only`` must match the mode the map was BUILT with
    (production default True: build_place_map/build_tracked_map);
    panel_surface labels SURFACE[26]/[27] from it (Commit A)."""
    rods = {r.place_id: r for r in pm.readouts}
    n = len(pm.places)
    mats = {}
    for ch in CHANNELS:
        attr = CH_ATTR[ch]
        m = np.zeros((n, DIMS[ch]), dtype=np.float64)
        for i, p in enumerate(pm.places):
            v = np.asarray(getattr(rods[p.place_id], attr, ()), float)
            k = min(DIMS[ch], len(v))
            if k:
                m[i, :k] = v[:k]
        mats[ch] = m
    #: [Remediation R3/F10] flags derived from the REAL BOUNDARY
```
