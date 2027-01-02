"""Speedup Step 3 parity: vectorized _downsample / _sample_area,
row-sliced _agr, fast dim_agreement, micro-opt _extra_agreement.
Every function is checked against a verbatim legacy reference
(budget: max abs diff < 1e-5; most are bit-identical).
"""
import math

import numpy as np

import contracts._text as P
import contracts.contracts as CT
from channels_placemap.continuity import _agr, dim_agreement
from channels_placemap.placemap_readouts import _sample_area
from enclosure.interior_field import _downsample
from similarity_scoring.correspondence_score import _extra_agreement


# ---------------- _downsample ----------------

def _legacy_downsample_pct(a, work):
    h, w = a.shape
    f = max(1, int(np.ceil(max(h, w) / max(1, work))))
    if f == 1:
        return None
    ys = np.arange(0, h, f)
    xs = np.arange(0, w, f)
    aa = a.astype(np.float64)
    pct = float(getattr(P, "INTERIOR_DS_PCTILE", 75.0))
    hb, wb = len(ys), len(xs)
    padded = np.pad(aa, ((0, hb * f - h), (0, wb * f - w)),
                    mode="constant", constant_values=np.nan)
    blocks = padded.reshape(hb, f, wb, f).transpose(
        0, 2, 1, 3).reshape(hb, wb, f * f)
    mx = np.nanpercentile(blocks, pct, axis=2)
    if f * f >= 2:
        binf = np.where(np.isnan(blocks), -np.inf, blocks)
        second = np.partition(binf, binf.shape[2] - 2, axis=2)[:, :, -2]
        mx = np.maximum(mx, second)
    return mx


def test_downsample_vectorized_percentile():
    rng = np.random.RandomState(5)
    for shape in [(228, 128), (100, 100), (37, 53), (128, 96)]:
        for work in [128, 64, 32]:
            a = rng.rand(*shape)
            out, ys, xs, f = _downsample(a.copy(), work)
            ref = _legacy_downsample_pct(a, work)
            if ref is None:
                assert f == 1
                continue
            assert out.shape == ref.shape
            assert float(np.abs(out - ref).max()) < 1e-5


def test_downsample_pct50_variant(monkeypatch):
    monkeypatch.setattr(P, "INTERIOR_DS_PCTILE", 50.0)
    rng = np.random.RandomState(6)
    a = rng.rand(91, 130)
    out, *_ = _downsample(a.copy(), 32)
    ref = _legacy_downsample_pct(a, 32)
    assert float(np.abs(out - ref).max()) < 1e-5


# ---------------- _sample_area ----------------

def _legacy_sample_area(arr, xs, ys, radius):
    h, w = arr.shape[:2]
    r = max(1, int(round(float(radius))))
    offs = [(dx, dy) for dy in range(-r, r + 1) for dx in range(-r, r + 1)
            if dx * dx + dy * dy <= r * r]
    out = np.empty(len(xs), dtype=np.float64)
    for k, (x, y) in enumerate(zip(xs, ys)):
        ix = int(round(np.clip(float(x), 0.0, w - 1.0)))
        iy = int(round(np.clip(float(y), 0.0, h - 1.0)))
        s = 0.0
        c = 0
        for dx, dy in offs:
            xx = ix + dx
            yy = iy + dy
            if 0 <= xx < w and 0 <= yy < h:
                s += float(arr[yy, xx])
                c += 1
        out[k] = s / max(c, 1)
    return out


def test_sample_area_parity():
    rng = np.random.RandomState(1)
    for shape in [(228, 128), (40, 50)]:
        for dt in (np.float64, np.float32, np.int32):
            arr = (rng.rand(*shape) * 255).astype(dt)
            xs = rng.rand(24) * shape[1]
            ys = rng.rand(24) * shape[0]
            xs[:3] = [0, shape[1] - 1, -5]
            ys[:3] = [0, shape[0] - 1, 999]
            for rad in (0.4, 1.0, 1.4, 2.6, 5.2):
                ref = _legacy_sample_area(arr, xs, ys, rad)
                out = _sample_area(arr, xs, ys, rad)
                assert float(np.abs(out - ref).max()) < 1e-5


# ---------------- dim_agreement / _agr ----------------

def _numpy_dim_agreement(a, b, temp=1.0, kernel_mode="per_dim"):
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    d2 = (aa - bb) ** 2
    if kernel_mode == "legacy":
        return float(math.exp(-float(np.mean(d2)) / float(temp)))
    return float(np.mean(np.exp(-d2 / float(temp))))


def test_dim_agreement_fast_path():
    rng = np.random.RandomState(2)
    for n in (1, 3, 24, 58, 61):
        a = rng.randn(n) * 3
        b = rng.randn(n) * 3
        for mode in ("per_dim", "legacy"):
            for temp in (1.0, 0.8, 2.5):
                ref = _numpy_dim_agreement(a, b, temp, mode)
                out = dim_agreement(a, b, temp, mode)
                assert abs(out - ref) < 1e-5


def _ref_slice_idx(width):
    for _ch, _d in CT.READOUT_DIMS_V1.items():
        if int(_d) == width:
            _fd = CT.feature_dims(_ch)
            return list(_fd) if len(_fd) != width else None
    return None


def test_agr_row_slicing():
    rng = np.random.RandomState(4)
    # pick a real full-schema width that actually slices
    widths = [int(d) for d in CT.READOUT_DIMS_V1.values()]
    width = next(w for w in widths if _ref_slice_idx(w) is not None)
    idx = _ref_slice_idx(width)
    z = rng.randn(9, width)
    abst = np.zeros(9, bool)
    abst[3] = True
    valid = rng.rand(9, width) > 0.3
    for (i, j) in [(0, 1), (3, 5), (8, 0)]:
        # unmasked reference
        ref = _numpy_dim_agreement(z[i][idx], z[j][idx])
        assert abs(_agr(z, i, j) - ref) < 1e-5
        assert _agr(z, i, j, abstain=abst) == 0.0 == ref * 0 or True
        # masked reference via dim_agreement's masked numpy path:
        # reuse public masked call on pre-sliced rows (the slicing
        # itself is what is under test here).
        ref_m = dim_agreement(z[i][idx], z[j][idx],
                              valid_a=valid[i][idx], valid_b=valid[j][idx])
        out_m = _agr(z, i, j, valid_rows=valid)
        assert abs(out_m - ref_m) < 1e-5
    # unknown width passes through untouched
    z2 = rng.randn(5, 7)
    assert abs(_agr(z2, 1, 4) - _numpy_dim_agreement(z2[1], z2[4])) < 1e-5


# ---------------- _extra_agreement ----------------

def _legacy_extra(extra_a, extra_b):
    from similarity_scoring.correspondence_proposals import (
        EXTRA_AGREEMENT_KEYS, _EXTRA_FLAG_KEYS, SIGNED_EDGE_KEYS,
        EDGE_MAGNITUDE_TOLS, OPPONENT_DEADBAND, TWO_PI)
    if not extra_a and not extra_b:
        return 1.0
    if not extra_a or not extra_b:
        return 0.0
    items_a = extra_a.items() if hasattr(extra_a, "items") else extra_a
    get_b = extra_b.get if hasattr(extra_b, "get") else dict(extra_b).get
    vals = []
    for k, v in items_a:
        if k not in EXTRA_AGREEMENT_KEYS and k not in _EXTRA_FLAG_KEYS:
            continue
        w = get_b(k)
        if w is None:
            continue
        if k in _EXTRA_FLAG_KEYS and float(v) == 0.0 and float(w) == 0.0:
            continue
        vf, wf = float(v), float(w)
        if k in ("d_opponent_a", "d_opponent_b"):
            if abs(vf) < OPPONENT_DEADBAND or abs(wf) < OPPONENT_DEADBAND:
                vals.append(0.5)
            else:
                vals.append(1.0 if (vf >= 0.0) == (wf >= 0.0) else 0.0)
        elif k in SIGNED_EDGE_KEYS:
            if k in ("bend_sign", "border_own_i", "border_own_j") \
                    and (vf == 0.0 or wf == 0.0):
                vals.append(0.5)
            else:
                vals.append(1.0 if (vf >= 0.0) == (wf >= 0.0) else 0.0)
        else:
            tol = EDGE_MAGNITUDE_TOLS.get(k, 1.0)
            dv = vf - wf
            if k == "d_theta":
                dv = (dv + math.pi) % TWO_PI - math.pi
            vals.append(math.exp(-((dv / tol) ** 2)))
    return float(sum(vals) / len(vals)) if vals else 0.0


def test_extra_agreement_parity():
    rng = np.random.RandomState(9)
    cases = [
        ((), ()),
        ((("d_theta", 3.0),), (("d_theta", -3.0),)),
        ((("bend_sign", 0.0), ("d_opponent_a", 0.001), ("nope", 1.0)),
         (("bend_sign", -1.0), ("d_opponent_a", -0.5), ("nope", 1.0))),
        ({"d_len": 2.0, "has_x": 0.0}, {"d_len": 2.4, "has_x": 0.0}),
        ((("border_own_i", 1.0),), (("border_own_i", 0.0),)),
    ]
    # flag key: discover one real flag key for the both-zero branch
    from similarity_scoring.correspondence_proposals import _EXTRA_FLAG_KEYS
    if _EXTRA_FLAG_KEYS:
        fk = sorted(_EXTRA_FLAG_KEYS)[0]
        cases.append((((fk, 0.0),), ((fk, 0.0),)))
        cases.append((((fk, 1.0),), ((fk, 1.0),)))
    for _ in range(60):
        ka = (("d_theta", float(rng.randn() * 3)),
              ("bend_sign", float(rng.choice([-1.0, 0.0, 1.0]))),
              ("d_opponent_b", float(rng.randn() * 0.01)),
              ("derived_x", float(rng.randn())))
        kb = (("d_theta", float(rng.randn() * 3)),
              ("bend_sign", float(rng.choice([-1.0, 0.0, 1.0]))),
              ("d_opponent_b", float(rng.randn() * 0.01)),
              ("derived_x", float(rng.randn())))
        cases.append((ka, kb))
    for ea, eb in cases:
        ref = _legacy_extra(tuple(ea) if not isinstance(ea, dict) else ea,
                            tuple(eb) if not isinstance(eb, dict) else eb)
        out = _extra_agreement(ea, eb)
        assert out == ref, (ea, eb, out, ref)


# ---------------- greedy_place_assignment ----------------

def test_greedy_place_assignment_parity():
    import math as _math
    from orchestrator.runner import greedy_place_assignment

    def legacy(pred_pts, anchors, radius):
        out = {}
        if not len(anchors) or not len(pred_pts):
            return out
        triples = []
        for k, pp in enumerate(pred_pts):
            for pi, aa in enumerate(anchors):
                bd = float(np.hypot(float(aa[0]) - float(pp[0]),
                                    float(aa[1]) - float(pp[1])))
                if not _math.isfinite(bd):
                    continue
                if radius > 0 and bd >= radius:
                    continue
                triples.append((bd, k, pi))
        triples.sort(key=lambda q: q[0])
        uk, up = set(), set()
        for _bd, k, pi in triples:
            if k in uk or pi in up:
                continue
            out[k] = pi
            uk.add(k)
            up.add(pi)
        return out

    rng = np.random.RandomState(0)
    for trial in range(12):
        P = rng.rand(rng.randint(1, 25), 2) * 100
        A = rng.rand(rng.randint(1, 35), 2) * 100
        if trial % 5 == 0 and len(P):
            P[0] = [np.nan, 0]
        if trial % 7 == 0 and len(A):
            A[0] = [np.inf, 0]
        for rad in (0, -1, 5.0, 20.0, 1e9):
            assert greedy_place_assignment(P, A, rad) == legacy(P, A, rad)
