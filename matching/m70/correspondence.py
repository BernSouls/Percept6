"""[M70 / Item 4] ONE shared Place A -> Place B correspondence for a view pair.

Sparse proposals vote pose families; the top families are refined into a
single shared alignment scored by combined separable Place similarity PLUS the
four typed continuity geometries; every channel is then scored at THAT SAME
shared pair set -- binding comes free, with no CrossChannelBridge and no
per-channel re-alignment.

Pose tolerance (the ETH-80 45-90 degree rule): the warp is a 6-parameter
affine (rotation + ANISOTROPIC x/y scale + bounded shear/translation), so
out-of-plane views compress one axis without being rejected by a rigid-2D
model.  ``SharedAlignment`` stores the decomposed rotation, sx/sy, translation
and a tilt estimate ``arccos(min/max scale)`` in degrees.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import _require_enabled
from matching.m70.continuity import _wrap, _zscore, W_MIN
from matching.m70.contracts import (CHANNELS, ChannelGeometry, PlaceMap,
                                    SharedAlignment)

TWO_PI = 2.0 * math.pi

#: pose-family voting.
ROT_BIN: float = TWO_PI / 24.0                 # 15 degrees
TRANS_BIN_FRAC: float = 0.5                    # of the map's support radius
TOP_FAMILIES: int = 3
#: refinement.
GATE_FRAC: float = 1.5                         # x support radius
REFINE_ROUNDS: int = 2
TOPO_LAMBDA: float = 0.35                      # continuity weight in rescoring
COARSE_KEEP: int = 600
#: cross-family bridge proposals per place (sparse, but not landmark-locked).
BRIDGE_SAMPLE: int = 50


def _global_scale(pm_a: PlaceMap, pm_b: PlaceMap) -> Tuple[float, float]:
    """(sx, sy): robust bbox extent ratios of the two maps' Place anchors.

    Anisotropic on purpose -- vertical foreshortening (45-90 degree ETH-80
    views) shows up as sx != sy instead of failing a rigid scale test.
    """
    def wh(pm: PlaceMap) -> Tuple[float, float]:
        xy = np.asarray([p.anchor for p in pm.places], dtype=np.float64)
        lo = np.percentile(xy, 5, axis=0)
        hi = np.percentile(xy, 95, axis=0)
        d = np.maximum(hi - lo, 1.0)
        return float(d[0]), float(d[1])
    wa, ha = wh(pm_a)
    wb, hb = wh(pm_b)
    return max(wb / wa, 1e-3), max(hb / ha, 1e-3)


def _warp(pts: np.ndarray, A: np.ndarray, t: np.ndarray,
          ca: np.ndarray) -> np.ndarray:
    """x_b ~= A (x_a - ca) + t   (A: 2x2 affine, ca: A's centroid)."""
    return (pts - ca) @ A.T + t


def match_pair(pm_a: PlaceMap, pm_b: PlaceMap, *,
               geoms_a: Optional[Dict[str, ChannelGeometry]] = None,
               geoms_b: Optional[Dict[str, ChannelGeometry]] = None,
               ) -> Dict[str, Any]:
    """The one shared correspondence for (pm_a -> pm_b).  Fail-closed flag."""
    _require_enabled("m70.match_pair")
    t0 = time.perf_counter()
    za = {ch: _zscore(pm_a.readouts, ch) for ch in CHANNELS}
    zb = {ch: _zscore(pm_b.readouts, ch) for ch in CHANNELS}
    pa_xy = np.asarray([p.anchor for p in pm_a.places], dtype=np.float64)
    pb_xy = np.asarray([p.anchor for p in pm_b.places], dtype=np.float64)
    ca = np.median(pa_xy, axis=0)
    cb = np.median(pb_xy, axis=0)
    rs_a = np.asarray([p.r_norm for p in pm_a.places])
    rs_b = np.asarray([p.r_norm for p in pm_b.places])
    th_a = np.asarray([p.theta for p in pm_a.places])
    th_b = np.asarray([p.theta for p in pm_b.places])
    fam_a = [p.landmark for p in pm_a.places]
    fam_b = [p.landmark for p in pm_b.places]
    n_a, n_b = len(pm_a.places), len(pm_b.places)
    gate = GATE_FRAC * pm_a.support_radius
    sx, sy = _global_scale(pm_a, pm_b)

    # --- combined separable similarity (cached pairwise) --------------------
    def comb(i: int, j: int) -> float:
        return float(np.mean([
            math.exp(-float(np.mean((za[ch][i] - zb[ch][j]) ** 2)))
            for ch in CHANNELS]))

    # --- sparse proposals ---------------------------------------------------
    fam_b_idx: Dict[str, List[int]] = {}
    for j, f in enumerate(fam_b):
        fam_b_idx.setdefault(f, []).append(j)
    bridges = fam_b_idx.get("sample", [])[:BRIDGE_SAMPLE]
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
    prop = prop[:COARSE_KEEP]
    if not prop:                                                     # pragma: no cover
        raise ValueError("no proposals for %r -> %r" % (pm_a.view_id, pm_b.view_id))

    # --- vote pose families (rotation x translation, global aniso scale) ----
    bin_t = max(TRANS_BIN_FRAC * pm_a.support_radius, 1e-6)
    cells: Dict[Tuple[int, int, int], float] = {}
    for coarse, i, j in prop:
        rot = _wrap(float(th_b[j] - th_a[i]))
        r_bin = int(rot / ROT_BIN) % 24
        A0 = _rot_scale(float(rot), sx, sy)
        pred = _warp(pa_xy[i:i + 1], A0, np.zeros(2), ca)[0]
        tx, ty = pb_xy[j] - pred
        tb = (int(math.floor(tx / bin_t)), int(math.floor(ty / bin_t)))
        key = (r_bin, tb[0], tb[1])
        cells[key] = cells.get(key, 0.0) + coarse
    top_cells = sorted(cells.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_FAMILIES]

    best: Dict[str, Any] = None
    for (r_bin, bx, by), votes in top_cells:
        rot = (r_bin + 0.5) * ROT_BIN
        A = _rot_scale(rot, sx, sy)
        t0v = np.array([(bx + 0.5) * bin_t, (by + 0.5) * bin_t])
        pairs, A, t = _refine(pm_a, pm_b, A, t0v, ca, gate, pb_xy)
        if len(pairs) < 3:                                          # pragma: no cover
            continue
        score = _score(pairs, za, zb, pm_a, pm_b, geoms_a, geoms_b)
        if best is None or score["combined"] > best["score"]:
            best = {"pairs": pairs, "A": A, "t": t, "score": score["combined"],
                    "scores": score, "votes": float(votes), "rot": rot}
    if best is None:                                                # pragma: no cover
        raise ValueError("no correspondence family survived for %r -> %r"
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
    return {
        "alignment": alignment,
        "seconds": float(time.perf_counter() - t0),
        "n_matched": len(pairs),
        "family_votes": best["votes"],
        "topology": {ch: float(best["scores"]["topology"][ch])
                     for ch in CHANNELS},
    }


def _rot_scale(rot: float, sx: float, sy: float) -> np.ndarray:
    c, s = math.cos(rot), math.sin(rot)
    return np.array([[c * sx, -s * sy], [s * sx, c * sy]])


def _refine(pm_a, pm_b, A, t, ca, gate, pb_xy
            ) -> Tuple[List[Tuple[int, int]], np.ndarray, np.ndarray]:
    """Greedy gated assignment <-> least-squares affine, REFINE_ROUNDS times."""
    pa_xy = np.asarray([p.anchor for p in pm_a.places], dtype=np.float64)
    pairs: List[Tuple[int, int]] = []
    for _ in range(max(int(REFINE_ROUNDS), 0)):
        pred = _warp(pa_xy, A, t, ca)
        d = np.hypot(pred[:, None, 0] - pb_xy[None, :, 0],
                     pred[:, None, 1] - pb_xy[None, :, 1])
        d = np.where(d <= gate, d, np.inf)
        pairs: List[Tuple[int, int]] = []
        used_b = set()
        order = np.argsort(d.min(axis=1))
        for i in order:
            row = d[int(i)]
            if not np.isfinite(row).any():
                continue
            j = int(np.argmin(row))
            if np.isfinite(row[j]) and j not in used_b:
                pairs.append((int(i), j))
                used_b.add(j)
        if len(pairs) < 3:                                          # pragma: no cover
            break
        ii = np.asarray([p[0] for p in pairs])
        jj = np.asarray([p[1] for p in pairs])
        X = np.hstack([pa_xy[ii] - ca, np.ones((len(ii), 1))])
        Y = pb_xy[jj]
        sol, *_ = np.linalg.lstsq(X, Y, rcond=None)
        A = sol[:2, :].T
        t = sol[2, :]
    return pairs, A, t


def _score(pairs, za, zb, pm_a, pm_b, geoms_a, geoms_b
           ) -> Dict[str, Any]:
    """Combined separable similarity + continuity agreement at the SAME pairs."""
    by_channel = {ch: [] for ch in CHANNELS}
    for i, j in pairs:
        for ch in CHANNELS:
            by_channel[ch].append(
                math.exp(-float(np.mean((za[ch][i] - zb[ch][j]) ** 2))))
    means = {ch: float(np.mean(v)) for ch, v in by_channel.items()}
    topo = {ch: 0.0 for ch in CHANNELS}
    if geoms_a and geoms_b:
        match_ab = {i: j for i, j in pairs}
        out_a = {ch: {} for ch in CHANNELS}
        out_b = {ch: {} for ch in CHANNELS}
        for ch in CHANNELS:
            for e in geoms_a[ch].edges:
                if e.weight >= W_MIN:
                    out_a[ch].setdefault(e.a, set()).add(e.b)
            for e in geoms_b[ch].edges:
                if e.weight >= W_MIN:
                    out_b[ch].setdefault(e.a, set()).add(e.b)
        ida = {p: k for k, p in enumerate(pm_a.place_ids)}
        for ch in CHANNELS:
            vals = []
            for i, j in pairs:
                na = out_a[ch].get(pm_a.place_ids[i], set())
                nb = out_b[ch].get(pm_b.place_ids[j], set())
                if not na and not nb:
                    continue
                agreed = 0
                for x in na:
                    i2 = ida.get(x)
                    if i2 is not None and i2 in match_ab:
                        x2 = pm_b.place_ids[match_ab[i2]]
                        if x2 in nb:
                            agreed += 1
                vals.append(agreed / max(len(na), len(nb), 1))
            topo[ch] = float(np.mean(vals)) if vals else 0.0
    blended = {ch: means[ch] + TOPO_LAMBDA * topo[ch] for ch in CHANNELS}
    final = float(np.mean(list(blended.values())))
    return {"by_channel": means, "topology": topo, "combined": final}


def _decompose(A: np.ndarray) -> Tuple[float, float, float]:
    """(rotation, sx, sy) from a 2x2 affine via the polar decomposition."""
    U, S, Vt = np.linalg.svd(A)
    D = np.diag([1.0, 1.0 if np.linalg.det(U @ Vt) >= 0 else -1.0])
    R = U @ D @ Vt
    rot = math.atan2(R[1, 0], R[0, 0]) % TWO_PI
    sx, sy = float(S[0]), float(S[1])
    if sy > sx:
        sx, sy = sy, sx
        rot = (rot + math.pi / 2) % TWO_PI
    return rot, max(sx, 1e-3), max(sy, 1e-3)
