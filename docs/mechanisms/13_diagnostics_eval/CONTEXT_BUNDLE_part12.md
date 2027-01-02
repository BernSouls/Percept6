### `motion_ego_rigidity/accumulate.py:4-57` — class `Evidence`

```python
class Evidence:
    """score(part_id, {track_id: quality}) -> {object_id: llr or None}.
    Your scorer applies model_prior and condition_confidence, once."""

    def __init__(self, score):
        self.score, self.log = score, []
        # [Build W] finalized segments archived by _reinit: entries
        # already scored into a dead segment stay countable in
        # totals() forever (they were real observations), while the
        # live log restarts clean with the new segment.  Entries are
        # MOVED (never copied), so archive + log always partition
        # the full history -- no double-counting across reinit.
        self.archive = []

    def __call__(self, part_id, bin_key, info, place_map=None):
        # [Build V] place_map is forwarded only when explicitly
        # supplied (split-keyframe replay scoring a masked per-child
        # map); legacy 2-arg scorers and callers are untouched.
        _kw = {} if place_map is None else {"place_map": place_map}
        for obj, llr in self.score(part_id, info, **_kw).items():
            if llr is not None and np.isfinite(llr):
                self.log.append((part_id, bin_key, obj, float(llr)))

    @property
    def n_total(self):
        """Entries across archived segments + the live segment."""
        return len(self.archive) + len(self.log)

    def totals(self):
        out = {}
        for _, _, obj, llr in self.archive + self.log:
            out[obj] = out.get(obj, 0.0) + llr
        return out

    def archive_segment(self):
        """Finalize the live segment across a tracking reinit
        [Build W]: move (not copy) log entries into the archive so
        totals() keeps them while the new segment starts empty.
        Archived entries are immutable from here on -- drop_part
        prunes only the live log, so recycled part ids after a
        reinit can never delete or double-count a dead segment's
        evidence."""
        if self.log:
            self.archive.extend(self.log)
            self.log = []

    def drop_part(self, part_id):          # before re-slicing after a split
        # Live segment only: archived (finalized) entries belong to
        # dead segments and must survive part-id recycling [Build W].
        self.log = [e for e in self.log if e[0] != part_id]

    def reset(self):
        self.log.clear()
        self.archive.clear()
```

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

### `motion_ego_rigidity/dorsal.py:219-264` — class `Flow`

```python
class Flow:
    place_id: str
    vx: float = 0.
    vy: float = 0.
    coherence: float = 0.
    normal_only: bool = False
    confidence: float = 0.
    state: str = ''
    reason: str = ''

    def __post_init__(self):
        c = _clip(self.confidence)
        if not isfinite(self.speed) or not isfinite(self.coherence):
            raise ValueError('nonfinite flow')
        coherence = max(0., min(1., float(self.coherence)))
        object.__setattr__(self, 'coherence', coherence)
        state = self.state or ('aperture_1d' if self.normal_only else
                               'measured' if c else 'unmeasurable')
        if state not in ('measured', 'aperture_1d', 'unmeasurable') or (state == 'measured' and not c):
            raise ValueError('invalid flow state or confidence')
        normal = state == 'aperture_1d'
        reason = ('measured_zero' if not self.speed else 'ok') if state == 'measured' else (
            'aperture_1d' if normal else self.reason or 'missing')
        object.__setattr__(self, 'state', state)
        object.__setattr__(self, 'reason', reason)
        object.__setattr__(self, 'normal_only', normal)
        object.__setattr__(self, 'confidence', min(c, .1) if normal else 0. if state == 'unmeasurable' else c)

    @property
    def speed(self):
        return hypot(self.vx, self.vy)

    @property
    def direction(self):
        return angle(self.vy, self.vx)

    @property
    def observable(self):
        return self.state == 'measured'

    def to_dict(self):
        return vars(self).copy()

    @classmethod
    def from_dict(cls, d):
        return cls(**d)
```

### `motion_ego_rigidity/dorsal.py:415-448` — class `GlobalMotion`

```python
class GlobalMotion:
    center: Point
    translation: Point = (0., 0.)
    expansion: float = 0.
    spin: float = 0.
    confidence: float = 0.

    def __post_init__(self):
        object.__setattr__(self, 'confidence', _clip(self.confidence))

    def to_dict(self):
        return vars(self).copy()

    @classmethod
    def from_dict(cls, d):
        return cls(**dict(d, center=tuple(d['center']), translation=tuple(d['translation'])))

    def predict(self, point):
        x, y = (a-b for a, b in zip(point, self.center))
        return (self.translation[0]+self.expansion*x-self.spin*y,
                self.translation[1]+self.spin*x+self.expansion*y)

    @property
    def divergence(self):
        return 2*self.expansion

    @property
    def curl(self):
        return 2*self.spin

    @property
    def ttc(self):
        rate = hypot(1+self.expansion, self.spin)-1
        return 1/rate if self.confidence and rate > .001 else None
```

### `motion_ego_rigidity/dorsal.py:268-280` — class `MotionField`

```python
class MotionField:
    samples: Tuple[Flow, ...]

    @property
    def place_ids(self):
        return tuple(f.place_id for f in self.samples)

    def to_dict(self):
        return {'samples': [f.to_dict() for f in self.samples]}

    @classmethod
    def from_dict(cls, d):
        return cls(tuple(map(Flow.from_dict, d['samples'])))
```

### `motion_ego_rigidity/dorsal.py:1174-1288` — def `motion_parallax_order`

```python
def motion_parallax_order(pm, field, global_motion, ego_regime, *, fg_weights=None,
                          noise_px=0.5, k_sigma=2.5, max_pairs_per_node=4,
                          gyro_omega=None) -> CueResult:
    """`field` must be RAW image flow, not ego-compensated or residual flow."""
    name, regime = "motion_parallax", _cue_regime(ego_regime)

    def no(reason):
        return _cue_abstain(name, reason, regime=regime)

    if regime != "TRANSLATION_PARALLAX":
        return no("no_translation_parallax")
    if gyro_omega is not None and np.linalg.norm(gyro_omega) > 1e-3:
        return no("rotation_compensation_needs_focal_length")
    # [Build Z8a.1 #1] parallel-flow shortcut CLOSED.  The Z8a L1
    # "verified-parallel" unlock (||R-I||_F < 0.02) was unsafe: a
    # yaw rotation and a translation produce IDENTICAL flow on a
    # near-frontal plane, and the ego fit's R is not an independent
    # witness -- on the synthetic yaw case (128px translate+yaw,
    # near subject centred) the near-parallel branch projected
    # rho signs that INVERTED the true depth order.  The shortcut
    # now stays OFF entirely: parallel flow without a gyro
    # witness abstains "yaw_translation_ambiguity" honestly.  It
    # may only reopen when an INDEPENDENT occlusion witness (an
    # occlusion-order edge between the same pair of places)
    # resolves the near side; when the two disagree the cue
    # abstains (never an inverted edge).  Neighbouring places
    # only -- cross-frame pairing of distant places is not a
    # witness.
    no_rotation = gyro_omega is not None

    pos = {p.place_id: p.anchor for p in pm.places}
    rows = [(s.place_id, pos[s.place_id], (s.vx, s.vy)) for s in field.samples
            if s.place_id in pos and s.confidence > 0 and not s.normal_only
            and np.isfinite([s.vx, s.vy]).all()
            and (fg_weights or {}).get(s.place_id, 0.0) <= 0.5]
    if len(rows) < 6:
        return no("insufficient_static_points")
    ids = [r[0] for r in rows]
    P = np.array([r[1] for r in rows], float)
    V = np.array([r[2] for r in rows], float)
    speed = np.linalg.norm(V, axis=1)
    fit = speed > 2 * noise_px
    if fit.sum() < 6:
        return no("insufficient_motion")

    N = np.c_[-V[:, 1], V[:, 0]] / np.maximum(speed, 1e-9)[:, None]
    sv = np.linalg.svd(N[fit], compute_uv=False)
    foe = None
    if sv[-1] / sv[0] >= 0.2:                        # flow lines meet at a finite FOE
        use = fit.copy()
        for _ in range(5):
            #: [Audit] the IRLS inlier set can collapse onto near-
            #: parallel normals (one flow direction survives): the FOE
            #: lstsq is then rank-deficient.  Re-check the SVD rank on
            #: the CURRENT inliers and stop with the previous foe.
            _svu = np.linalg.svd(N[use], compute_uv=False)
            if len(_svu) < 2 or _svu[0] <= 0 or _svu[-1] / _svu[0] < 0.2:
                break
            foe = np.linalg.lstsq(N[use], (N[use] * P[use]).sum(1), rcond=None)[0]
            r = P - foe
            dist = np.maximum(np.linalg.norm(r, axis=1), 1e-9)
            radial = (V * r).sum(1) / dist
            perp = np.linalg.norm(V - radial[:, None] * r / dist[:, None], axis=1)
            inl = perp <= k_sigma * noise_px
            use = inl & fit
            if use.sum() < 6:
                break
        sign = np.sign(np.median(radial[use])) if use.any() else 0
        bad = use.sum() < 6 or inl.mean() < 0.7 or np.mean(radial[use] * sign > 0) < 0.9
        if bad:
            return no("inconsistent_epipolar_flow" if no_rotation
                      else "yaw_translation_ambiguity")
        rho, sig = sign * radial / dist, noise_px / dist
    else:
        if not no_rotation:
            return no("yaw_translation_ambiguity")
        d = np.linalg.svd(V[fit], full_matrices=False)[2][0]
        d = d if np.median(V[fit] @ d) > 0 else -d
        rho = V @ d
        #: [Audit] allow rho within noise of zero: a point whose flow
        #: along d is a hair negative is parallel-flow-consistent, not
        #: counter-flow evidence (the hard rho > 0 gate dropped valid
        #: near-zero-depth-rate inliers).
        inl = (np.linalg.norm(V - rho[:, None] * d, axis=1) <= k_sigma * noise_px) \
            & (rho >= -k_sigma * noise_px)
        if inl.mean() < 0.7:
            return no("inconsistent_epipolar_flow")
        sig = np.full(len(V), noise_px)

    edges, degree, seen = [], np.zeros(len(ids), int), set()
    good = np.flatnonzero(inl)
    scale = max(float(np.abs(rho[good]).max()), 1e-12)
    for i in good:
        for j in good[np.argsort(np.linalg.norm(P[good] - P[i], axis=1))]:
            if degree[i] >= max_pairs_per_node:
                break
            key = frozenset((i, j))
            if i == j or key in seen or degree[j] >= max_pairs_per_node:
                continue
            z = abs(rho[i] - rho[j]) / np.hypot(sig[i], sig[j])
            if z <= k_sigma:
                continue
            near, far = (i, j) if rho[i] > rho[j] else (j, i)
            edges.append(OrdinalEdge(ids[near], ids[far], name,
                                     float(min(1.0, z / (2 * k_sigma))),
                                     float(abs(rho[i] - rho[j]) / scale)))
            degree[i] += 1
            degree[j] += 1
            seen.add(key)
    if not edges:
        return no("no_significant_depth_separation")
    return CueResult(name, True, float(inl.mean()), regime=regime,
                     values={"foe_xy": None if foe is None else tuple(map(float, foe)),
                             "n_static": int(inl.sum())},
                     ordinal_edges=tuple(edges))
```

### `motion_ego_rigidity/dorsal.py:288-325` — def `tracked`

```python
def tracked(pm, source, alignment=None, *, confidence=None):
    """Tracks: (vx,vy[,confidence]), dicts or get_velocity(id), or next map.
    Optional confidence mapping keyed by (a,b) or a, parallel sequence, or callable(a,b).
    """
    pairs = dict(alignment.pairs) if alignment is not None else None
    targets = {p.place_id: p for p in source.places} if hasattr(source, 'places') else None

    def read(i, p):
        k = p.place_id
        try:
            j = pairs[k] if pairs is not None else k
            if targets is not None:
                v = np.subtract(targets[j].anchor, p.anchor)
            else:
                v = source.get_velocity(k) if hasattr(source, 'get_velocity') else source[k]
            if v is None:
                return Flow(k)
            if isinstance(v, dict):
                v = (v['vx'], v['vy'], v.get('confidence', 1.))
            if len(v) == 2 and not np.isscalar(v[0]):
                v = (*v[0], v[1])
            x, y, c = map(float, v if len(v) == 3 else (*v, 1.))
            if confidence is not None:
                if callable(confidence):
                    c = confidence(k, j)
                elif hasattr(confidence, 'get'):
                    c = confidence.get((k, j), confidence.get(k, c))
                else:
                    c = confidence[i]
            elif hasattr(source, 'get_confidence'):
                c = source.get_confidence(k)
            c = float(c)
        except KeyError:
            return Flow(k)
        if not (isfinite(hypot(x, y)) and isfinite(c)):
            return Flow(k, reason='nonfinite')
        return Flow(k, x, y, confidence=c) if c > 0 else Flow(k, reason='zero_confidence')
    return MotionField(tuple(read(i, p) for i, p in enumerate(pm.places)))
```

### `motion_ego_rigidity/ego.py:56-60` — class `EgoRegime`

```python
class EgoRegime(Enum):
    STATIC = 1
    PLANAR_2D = 2
    TRANSLATION_PARALLAX = 3
    UNOBSERVABLE = 4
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

### `motion_ego_rigidity/fg_split.py:59-64` — def `_spread_cells`

```python
def _spread_cells(pts, wh, grid=3):
    if len(pts) == 0:
        return 0
    c = np.clip((pts / np.asarray(wh, float) * grid).astype(int),
                0, grid - 1)
    return len({tuple(x) for x in c})
```

### `motion_ego_rigidity/fg_split.py:99-182` — def `split_bg_fg`

```python
def split_bg_fg(prev_xy, cur_xy, ages, wh, bg_disp_px=1.0, seed=0,
                border_textured=None, return_mode=False):
    """Real-input bg/fg split (no oracle mask).

    Hypotheses H0 (camera still, zero-motion witnesses) and H1
    (camera moved, dominant-motion RANSAC similarity) compete over
    the aged tracks; see module docstring.  The winner classifies
    ALL finite tracks (including age==1).  On abstain the returned
    bg mask is EMPTY (all False) and callers must yield fg=[].
    ``border_textured`` False refuses H1 promotion entirely
    (turntable guard); None keeps the legacy <=bg_disp_px still
    set as H0.
    """
    def _ret(mask, mode):
        return (mask, mode) if return_mode else mask

    prev_xy = np.asarray(prev_xy, float)
    cur_xy = np.asarray(cur_xy, float)
    n = len(prev_xy)
    if n == 0:
        return _ret(np.zeros(0, bool), "empty")
    ages_a = np.asarray(ages)
    finite = np.isfinite(prev_xy).all(axis=1) & np.isfinite(cur_xy).all(axis=1)
    disp = np.linalg.norm(cur_xy - prev_xy, axis=1)
    aged = finite & (ages_a >= 2)
    thr = 0.35 if border_textured is not None else bg_disp_px
    # [Z9.5 Bug B] classification sets cover ALL finite tracks.
    h0_all = finite & (disp <= thr)
    strict_all = finite & (disp <= 0.35)

    if border_textured is False:
        # [Build U preserved] featureless border: H1 promotion
        # refused; honest strict witnesses only (all finite tracks).
        if strict_all.sum() >= 12 and _spread_cells(prev_xy[strict_all], wh) >= 4:
            return _ret(strict_all, "static_strict")
        return _ret(strict_all, "static_strict_featureless")

    cand = np.flatnonzero(aged)
    if len(cand) < 12:
        # t=1 / sparse-aged fallback: compete on all finite tracks.
        cand = np.flatnonzero(finite)
    if len(cand) < 12:
        return _ret(h0_all, "static_sparse")

    h0_mode = "static_strict" if border_textured is not None else "static"
    h0_cand = h0_all[cand]
    h0_ok = bool(h0_cand.sum() >= 12
                 and _spread_cells(prev_xy[cand[h0_cand]], wh) >= 4)

    inl, T = _ransac_dominant(prev_xy[cand], cur_xy[cand], seed)
    if inl is None:
        if h0_ok:
            return _ret(h0_all, h0_mode)
        return _ret(h0_all, "static_no_consensus")
    s_, R_, t_ = T
    resid_all = np.linalg.norm(s_ * prev_xy @ R_.T + t_ - cur_xy, axis=1)
    mask1_all = finite & (resid_all <= 2.0)
    spread1 = bool(mask1_all.sum() >= 12
                   and _spread_cells(prev_xy[mask1_all], wh) >= 4)

    if _near_identity(T):
        # Hypotheses coincide (still camera): legacy H0 wins when
        # it qualifies; otherwise the identity inliers are the
        # witnesses under their legacy mode name.
        if h0_ok:
            return _ret(h0_all, h0_mode)
        if spread1:
            return _ret(mask1_all, "dominant")
        return _ret(h0_all, "static_consensus_spread_fail")

    e0 = int(h0_cand.sum()) if h0_ok else 0
    e1 = int(mask1_all[cand].sum()) if spread1 else 0
    n_cand = int(len(cand))
    if e1 > n_cand / 2 and e1 > 1.5 * e0:
        return _ret(mask1_all, "dominant")
    if e0 > n_cand / 2 and e0 >= e1:
        return _ret(h0_all, h0_mode)
    # [Z9.5 Bug A] no clear majority winner: ABSTAIN with an EMPTY
    # bg mask (unobservable ego) instead of guessing -- and never
    # label everything bg (that fed conflicting fg tracks to ego).
    empty = np.zeros(n, bool)
    if e0 >= 12 and e1 >= 12:
        return _ret(empty, "abstain_ambiguous")
    return _ret(empty, "abstain_unobservable")
```
