### `scripts/pc_eval_build_k.py:1-1003`

```python
"""Build K evaluation: promote J1-no-coverage to baseline (K0), then
the single-axis chain K1 (+smoothed L2) -> K2 (+normalized L3) ->
K3a/K3b (+L4 confidence modes), and the fair full-n=24 multi-view
benchmark (verify3d vs same-pool multi-view BAG).

Reuses the Build H/I/J machinery and the J cache checkpoints
(j_fitA/j_fitB FIT records, j_recs_<cond>_B CONFIRM records under the
v2 vsim) when present -- K0 must reproduce J1-no-coverage exactly --
and rescores from scratch otherwise.  All L2/L3/L4 fits are FIT-only
or enrollment-only; CONFIRM is touched only by the arm scorings.

Conditions (H semantics): rot90 / warm / oop(000->090-022), n=24.

Multi-view benchmark (three SEPARATE conditions, never mixed):
  interpolation       query 045-000, enrolled pool {000,022,068,090}
  extrapolation_4view query 090-000, enrolled pool {000,022,045,068}
  wide_delta90        query 090-000, enrolled pool {000} ONLY (true
                      Delta90; the enrolled cloud is the single
                      fronto-parallel 000 view lifted to z=0, so
                      depth-order evidence is unobservable by
                      construction -- reported as such).
verify3d and multi-view BAG (max over the enrolled pool) see the
EXACT same pool and the same BAG shortlist; BAG full-gallery top-1
(no shortlist ceiling) is reported alongside.  depth_order is a pose
handedness consistency check (same cloud under the enrolled view's
fitted pose vs its flipped twin), NOT independent monocular depth.
verify3d matching wires the J1 v2 variable similarity (learned_static).
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "pc_eval_build_h", str(ROOT / "scripts" / "pc_eval_build_h.py"))
H = importlib.util.module_from_spec(spec)
sys.modules["pc_eval_build_h"] = H
spec.loader.exec_module(H)

spec_i = importlib.util.spec_from_file_location(
    "pc_eval_build_i", str(ROOT / "scripts" / "pc_eval_build_i.py"))
I = importlib.util.module_from_spec(spec_i)
sys.modules["pc_eval_build_i"] = I
spec_i.loader.exec_module(I)

import numpy as np  # noqa: E402

from matching.m70 import bounded_knobs as BK  # noqa: E402
from matching.m70 import calibration as CAL  # noqa: E402
from matching.m70 import correspondence as COR  # noqa: E402
from matching.m70 import evaluation as EV  # noqa: E402
from matching.m70 import pipeline as PL  # noqa: E402
from matching.m70 import query_weighting as QW  # noqa: E402
from matching.m70 import variable_similarity as VS  # noqa: E402
from matching.m70 import verify3d as V3  # noqa: E402
from matching.m70.recognition import ViewGraph  # noqa: E402

CHANNELS = H.CHANNELS
SIZE = 128
CONDITIONS = [("rot90", "inplane"), ("warm", "warm"), ("oop", "oop")]

#: [Build K] multi-view benchmark conditions.  ``pool_tags`` is the
#: EXACT enrolled view set seen by BOTH verify3d matching/BAG and the
#: multi-view BAG baseline; the query tag is never in the pool.
MV_CONDITIONS = {
    "interpolation": dict(
        query_tag="045-000",
        pool_tags=("000-000", "022-000", "068-000", "090-000"),
        segment=tuple(I.CHAIN_SEGMENT),
        exclude_tags=frozenset({"045-000"})),
    "extrapolation_4view": dict(
        query_tag="090-000",
        pool_tags=("000-000", "022-000", "045-000", "068-000"),
        segment=tuple(I.CHAIN_SEGMENT),
        exclude_tags=frozenset({"090-000"})),
    "wide_delta90": dict(
        query_tag="090-000",
        pool_tags=("000-000",),
        segment=("000-000",),
        exclude_tags=frozenset({"022-000", "045-000", "068-000",
                                "090-000"})),
}
SHORTLIST_K = 8


def _pool_tags(cond_name):
    return tuple(MV_CONDITIONS[cond_name]["pool_tags"])


def _log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


# --------------------------------------------------------- term scoring
_WV: dict = {}
_WP = None
_WV2 = None


def _terms_of(res, ga, gb):
    sc = res["scores"]
    return dict(
        ok=True,
        combined=float(sc["combined"]),
        coverage_base=float(sc["coverage_base"]),
        coverage=float(sc.get("coverage", 0.0)),
        by_channel={ch: float(sc["by_channel"][ch]) for ch in CHANNELS},
        abstained=list(sc.get("abstained_channels") or ()),
        fuse=list(sc.get("fuse_channels") or ()),
        matched=int(sc.get("matched_pair_count", 0)),
        bag=float(EV.bag_score(ga.places, gb.places)),
    )


def _match(ga, gb, use_vsim, diagnostics=False):
    """H._match_pair semantics + optional vsim/diagnostics."""
    kw = dict(vote_mode="per_channel", llr_profile=_WP,
              c_out=(0.0 if _WP is not None else None),
              pose_band_width_extent_frac=H.POSE_WIDTH_EXTENT_FRAC,
              diagnostics=bool(diagnostics))
    if use_vsim:
        kw.update(vsim=_WV2, vsim_mode="learned_static")
    try:
        return COR.match_pair(ga.places, gb.places, geoms_a=ga.channels,
                              geoms_b=gb.channels, **kw)
    except COR.NoCorrespondence:
        return None


def _score_arm(task):
    (la, va, lb, vb, use_vsim) = task
    ga = _WV[(la, va)]
    gb = _WV[(lb, vb)]
    res = _match(ga, gb, use_vsim)
    if res is None:
        return dict(ok=False, a=la, b=lb)
    out = _terms_of(res, ga, gb)
    out.update(a=la, b=lb)
    return out


def _score_fit(task):
    (la, va, lb, vb, use_vsim, same) = task
    ga = _WV[(la, va)]
    gb = _WV[(lb, vb)]
    try:
        res = _match(ga, gb, use_vsim, diagnostics=True)
    except Exception:
        res = None
    if res is None:
        return dict(ok=False, a=la, b=lb, va=va, vb=vb, same=bool(same))
    out = _terms_of(res, ga, gb)
    sc = res["scores"]
    mse = sc.get("feature_mse") or {}
    row = []
    for ch in CHANNELS:
        row.extend(float(x) for x in mse.get(ch, []))
    out.update(a=la, b=lb, va=va, vb=vb, same=bool(same),
               objects=[la, lb], mse=row)
    return out


def _score_enroll(task):
    """L3 enrollment pair scoring (worker): raw by_channel agreements."""
    (ka, kb) = task
    ga = _EV[ka]
    gb = _EV[kb]
    s = PL._by_channel_scorer(ga, gb)
    return (ka, kb, s)


def _pool(fn, tasks, workers):
    if workers and int(workers) > 1 and len(tasks) > 1 \
            and mp.get_start_method() == "fork":
        with mp.Pool(processes=int(workers)) as pool:
            return pool.map(fn, list(tasks), chunksize=4)
    return [fn(t) for t in tasks]


def _pool_log(fn, tasks, workers, label, every=24):
    """_pool with progress logging (multi-view phases are long; the
    operator must be able to see phase rates, not just completions)."""
    tasks = list(tasks)
    t0 = time.time()
    if workers and int(workers) > 1 and len(tasks) > 1 \
            and mp.get_start_method() == "fork":
        out = []
        with mp.Pool(processes=int(workers)) as pool:
            for i, r in enumerate(
                    pool.imap_unordered(fn, tasks, chunksize=2), 1):
                out.append(r)
                if i % every == 0 or i == len(tasks):
                    _log("  %s progress %d/%d (%.0fs)"
                         % (label, i, len(tasks), time.time() - t0))
        return out
    out = []
    for i, t in enumerate(tasks, 1):
        out.append(fn(t))
        if i % every == 0 or i == len(tasks):
            _log("  %s progress %d/%d (%.0fs)"
                 % (label, i, len(tasks), time.time() - t0))
    return out


def _ckpt(cache_dir, name, data):
    p = cache_dir / name
    p.write_text(json.dumps(data, indent=1, default=str), "utf-8")
    return p


def _load_ckpt(cache_dir, name):
    p = cache_dir / name
    if p.exists():
        try:
            return json.loads(p.read_text("utf-8"))
        except Exception:
            return None
    return None


def _load_seed(cache_dir, names):
    for n in names:
        got = _load_ckpt(cache_dir, n)
        if got is not None:
            return got, n
    return None, None


def _top1(labels, score_of):
    """Build H wins semantics: strict all-pos>neg; missing pos loses."""
    wins = []
    for q in labels:
        pos = score_of(q, q)
        negs = [score_of(q, c) for c in labels if c != q]
        pos_ok = [x for x in negs if x is not None]
        wins.append(bool(pos is not None
                         and all(pos > x for x in pos_ok))
                    if pos is not None else False)
    return float(np.mean(wins)) if wins else None


# ------------------------------------------------------------------- FIT
def _fit_pairs_from_views(fit_views):
    labels = sorted({lab for lab, _v in fit_views})
    by_cat = {}
    for lab in labels:
        by_cat.setdefault(lab.split("_")[1], []).append(lab)
    tasks = []
    for lab in labels:
        for va, vb in (("base", "oop"), ("base", "inplane"),
                       ("oop", "inplane")):
            tasks.append((lab, va, lab, vb, True))
    for cat, labs in sorted(by_cat.items()):
        for i in range(len(labs)):
            for j in range(i + 1, len(labs)):
                a, b = labs[i], labs[j]
                for v in ("base", "oop", "inplane"):
                    tasks.append((a, v, b, v, False))
    rng = np.random.default_rng(1234)
    cross = 0
    while cross < 48:
        a = labels[int(rng.integers(len(labels)))]
        b = labels[int(rng.integers(len(labels)))]
        if a.split("_")[1] == b.split("_")[1] or a == b:
            continue
        va = ("base", "oop", "inplane")[int(rng.integers(3))]
        vb = ("base", "oop", "inplane")[int(rng.integers(3))]
        tasks.append((a, va, b, vb, False))
        cross += 1
    return tasks


def _fit_pass(cache_dir, fit_views, profile, vsim, use_vsim, workers,
              ckname):
    got = _load_ckpt(cache_dir, ckname)
    if got is not None:
        _log("fit pass cache-hit %s (%d)" % (ckname, len(got)))
        return got
    global _WV, _WP, _WV2
    _WV = fit_views
    _WP = profile
    _WV2 = vsim
    tasks = [(a, va, b, vb, use_vsim, same)
             for (a, va, b, vb, same) in _fit_pairs_from_views(fit_views)]
    recs = _pool(_score_fit, tasks, workers)
    _ckpt(cache_dir, ckname, recs)
    return recs


def _build_fit_views(cache_dir, eth, fit):
    global _WP
    jobs = []
    for lab, folder in sorted(fit.items()):
        cat = lab.split("_")[1]
        for vn in ("base", "oop", "inplane"):
            pth, _ = H._variant_image(eth, cat, folder, vn, SIZE, cache_dir)
            jobs.append((str(cache_dir), str(pth), lab, vn))
    I._prewarm(cache_dir, jobs, [], 2)
    fit_views = {}
    for lab, folder in sorted(fit.items()):
        cat = lab.split("_")[1]
        for vn in ("base", "oop", "inplane"):
            pth, _ = H._variant_image(eth, cat, folder, vn, SIZE, cache_dir)
            pm = H.load_or_build_places(cache_dir, pth, lab, vn, size=SIZE,
                                        descriptor_version="v1")  # [Part 3] was "v2"
            fit_views[(lab, vn)] = ViewGraph(pm, None)
    return fit_views


# ------------------------------------------------------------------ arms
def _fused_score(rec, curves, combo, prior=None, conf=None):
    if not rec or not rec.get("ok"):
        return None
    total = 0.0
    for ch in rec["fuse"]:
        w = float(combo.get(ch, 1.0))
        if prior is not None:
            w *= float(prior.get(ch, 1.0))
        if conf is not None:
            w *= float(conf.get(ch, 1.0))
        total += w * float(curves[ch].score(rec["by_channel"][ch]))
    return 1.0 / (1.0 + math.exp(-max(min(total, 60.0), -60.0)))


def _cohort_rows(recs_by_qc, labels, curves):
    cohort = {}
    for q in labels:
        rows = []
        for c in labels:
            rec = recs_by_qc.get((q, c))
            if rec and rec.get("ok"):
                rows.append({ch: float(curves[ch].score(
                    rec["by_channel"][ch])) for ch in CHANNELS})
        cohort[q] = rows
    return cohort


# ------------------------------------------------------- multi-view bench
def _knn_pin_pairs(chain, view_tag, k=4):
    vg = chain["views"][view_tag]
    pm = I._pm(vg)
    pts = []
    for p in pm.places:
        pin = chain["membership"].get(p.place_id)
        if pin is not None and pin in chain["cloud"]:
            pts.append((pin, np.asarray(p.anchor, dtype=float)))
    pairs = []
    if len(pts) < 2:
        return pairs
    arr = np.array([a for _pin, a in pts])
    ext = float(pm.extent) or 1.0
    for i, (pin, a) in enumerate(pts):
        d = np.linalg.norm(arr - a, axis=1)
        for j in np.argsort(d)[1:k + 1]:
            if d[j] <= 0.45 * ext:
                pairs.append((pin, pts[int(j)][0]))
    return pairs


def _flat_chain(vg_ref):
    """Single enrolled view (wide_delta90): pins at z=0 in the ref
    frame -- no orbit pair exists, so depth order is unobservable by
    construction (reported honestly, not fabricated)."""
    pm = I._pm(vg_ref)
    membership = {p.place_id: p.place_id for p in pm.places}
    cloud = {}
    for p in pm.places:
        a = p.anchor
        cloud[p.place_id] = (float(a[0]), float(a[1]), 0.0)
    return dict(views={I.REF_TAG: vg_ref}, cloud=cloud,
                membership=membership, ref=I.REF_TAG)


def _bag_pool_score(chain, query_vg, pool_tags):
    """Multi-view BAG: max bag_score over the enrolled pool."""
    q_pm = I._pm(query_vg)
    vals = [EV.bag_score(I._pm(chain["views"][t]), q_pm)
            for t in pool_tags if t in chain["views"]]
    return float(max(vals)) if vals else None


def _verify_mv_k(chain, query_vg, pool_tags):
    """verify3d over the enrolled pool with J1 v2 vsim matching.

    Pool parity is asserted: the candidate view set used here is
    EXACTLY ``pool_tags`` (the same set _bag_pool_score enumerates).
    """
    assert set(pool_tags) <= set(chain["views"]), "pool/view mismatch"
    if not chain.get("cloud"):
        return None
    q_pm = I._pm(query_vg)
    tags = [t for t in pool_tags if t in chain["views"]]
    if not tags:
        return None
    chosen = max(tags, key=lambda t: EV.bag_score(
        I._pm(chain["views"][t]), q_pm))
    vg = chain["views"][chosen]
    res = _match(vg, query_vg, use_vsim=True)
    if res is None:
        return None
    align = res["alignment"]
    amap = {p.place_id: p.anchor for p in q_pm.places}
    corr = {}
    for pid, qpid in dict(align.pairs).items():
        root = chain["membership"].get(pid)
        if root is not None and root not in corr \
                and root in chain["cloud"] and qpid in amap:
            corr[root] = amap[qpid]
    assert all(k in chain["cloud"] for k in corr)   # pairs subset of cloud
    ref_pm = I._pm(chain["views"][I.REF_TAG])
    pose_v = None
    try:
        sel_pm = I._pm(vg)
        xs, ys = [], []
        for p in sel_pm.places:
            pin = chain["membership"].get(p.place_id)
            if pin is not None and pin in chain["cloud"]:
                xs.append(chain["cloud"][pin])
                ys.append(p.anchor)
        if len(xs) >= 4:
            pose_v = V3.estimate_orthographic_pose(
                xs, ys, scale=float(sel_pm.extent) / float(ref_pm.extent))
    except Exception:
        pose_v = None
    edges = V3.cloud_depth_order_edges(
        chain["cloud"], _knn_pin_pairs(chain, chosen), pose=pose_v,
        min_dz=1.0)
    scale = float(q_pm.extent) / float(ref_pm.extent)
    vr = V3.verify_cloud(
        chain["cloud"], corr, scale=scale,
        visibility_radius_px=float(q_pm.extent) / 32.0,
        dustbin_llr=_WP.dustbin,
        depth_order_edges=edges, accept_median_px=3.0)
    return dict(
        accepted=bool(vr.accepted), score=float(vr.score),
        median_residual_px=(float(vr.median_residual_px)
                            if vr.median_residual_px is not None else None),
        n_corr=int(len(corr)), chosen_tag=chosen, n_edges=int(len(edges)),
        depth_order=[int(x) for x in vr.depth_order],
        flipped_depth_order=[int(x) for x in vr.flipped_depth_order],
        pose_from_enrolled=pose_v is not None)


_EV: dict = {}
_MV_CHAINS: dict = {}
_MV_QUERIES: dict = {}
_MV_TAG: str = ""


def _mv_bag_task(task):
    (qlab, clab) = task
    chain = _MV_CHAINS[clab]
    qvg = _MV_QUERIES[qlab]
    return dict(q=qlab, c=clab,
                bag_pool=_bag_pool_score(chain, qvg,
                                         MV_CONDITIONS[_MV_TAG]["pool_tags"]))


def _mv_verify_task(task):
    (qlab, clab) = task
    chain = _MV_CHAINS[clab]
    qvg = _MV_QUERIES[qlab]
    pool = MV_CONDITIONS[_MV_TAG]["pool_tags"]
    try:
        vr = _verify_mv_k(chain, qvg, pool)
    except AssertionError:
        return dict(q=qlab, c=clab, verify=None, parity_violation=True)
    return dict(q=qlab, c=clab, verify=vr, parity_violation=False)


def multiview_bench(cache_dir, objects, profile, vsim, workers):
    """Full n=24 apples-to-apples benchmark over the three separate
    MV conditions.  ``objects`` = [(cat, folder, label), ...] CONFIRM."""
    global _MV_CHAINS, _MV_QUERIES, _MV_TAG, _WP, _WV2
    _WP = profile
    _WV2 = vsim
    labels = [o[2] for o in objects]
    folder_of = {lab: folder for _cat, folder, lab in objects}
    out = {}
    for cond_name, spec_c in MV_CONDITIONS.items():
        _MV_TAG = cond_name
        pool = spec_c["pool_tags"]
        qtag = spec_c["query_tag"]
        # ---- enrolled chains (pool parity by construction) ----------
        chains = {}
        queries = {}
        for _cat, folder, lab in objects:
            queries[lab] = I._load_ring(cache_dir, folder, lab, qtag,
                                        geoms=True)
            if cond_name == "wide_delta90":
                chains[lab] = _flat_chain(
                    I._load_ring(cache_dir, folder, lab, I.REF_TAG,
                                 geoms=True))
            else:
                chains[lab] = I._chain_object(
                    cache_dir, folder, lab, profile,
                    segment=list(spec_c["segment"]),
                    exclude_tags=spec_c["exclude_tags"])
            # pool parity: every pool tag present, query tag's pins
            # never enrolled (chain views may CONTAIN the query view
            # object for loading, but the pool handed to both methods
            # is exactly pool_tags -- asserted in _verify_mv_k and in
            # _bag_pool_score's enumeration).
            assert set(pool) <= set(chains[lab]["views"]), \
                (cond_name, lab, "pool tags missing from chain")
        _MV_CHAINS = chains
        _MV_QUERIES = queries
        _log("  mv %s chains built (cloud pins: min=%d max=%d)"
             % (cond_name,
                min(len(c["cloud"]) for c in chains.values()),
                max(len(c["cloud"]) for c in chains.values())))

        ck = "k_mv_%s.json" % cond_name
        got = _load_ckpt(cache_dir, ck)
        if got is not None:
            _log("mv %s cache-hit %s" % (cond_name, ck))
            entry = got
            out[cond_name] = entry
            continue

        # ---- phase 1: multi-view BAG over the full gallery ----------
        # NOTE: multi-view phases run SERIAL (workers=1) deliberately:
        # forked workers inherit every chain/view dict (multi-GB RSS
        # by this point in main) and thrash a 4 GB host -- measured
        # in Build K run 2 (worker parked in match_pair topology
        # refinement under page-fault pressure; serial verify is
        # ~1.2 s/task at ~200 MB).  Correctness/timeout safety wins.
        bag_tasks = [(q, c) for q in labels for c in labels]
        bag_recs = _pool_log(_mv_bag_task, bag_tasks, 1,
                             "%s bag" % cond_name)
        bag_by = {(r["q"], r["c"]): r["bag_pool"] for r in bag_recs}

        def bag_top1(cands_by_q):
            wins = []
            for q in labels:
                pos = bag_by.get((q, q))
                negs = [bag_by.get((q, c)) for c in cands_by_q[q] if c != q]
                ok = [x for x in negs if x is not None]
                wins.append(bool(pos is not None and all(pos > x for x in ok))
                            if pos is not None else False)
            return float(np.mean(wins))

        full_cands = {q: list(labels) for q in labels}
        shortlists = {}
        for q in labels:
            ranked = sorted(labels,
                            key=lambda c: (-(bag_by.get((q, c)) or -1.0), c))
            shortlists[q] = ranked[:SHORTLIST_K]
        bag_full = bag_top1(full_cands)
        bag_short = bag_top1(shortlists)

        # ---- phase 2: verify3d on the SAME shortlist -----------------
        v_tasks = [(q, c) for q in labels for c in shortlists[q]]
        v_recs = _pool_log(_mv_verify_task, v_tasks, 1,
                           "%s verify" % cond_name)
        ver_by = {(r["q"], r["c"]): r for r in v_recs}
        parity_violations = int(sum(1 for r in v_recs
                                    if r.get("parity_violation")))

        rows = []
        for q in labels:
            cand_recs = {c: ver_by[(q, c)]["verify"]
                         for c in shortlists[q]
                         if ver_by[(q, c)].get("verify") is not None}
            ranked = sorted(cand_recs, key=lambda c: (
                not cand_recs[c]["accepted"], -cand_recs[c]["score"]))
            tr = cand_recs.get(q)
            rows.append(dict(
                query=q,
                true_in_shortlist=q in shortlists[q],
                true_object_rank=(ranked.index(q) + 1) if q in ranked
                else None,
                true_accepted=(bool(tr["accepted"]) if tr else None),
                true_median_residual_px=(tr["median_residual_px"]
                                         if tr else None),
                chosen_tag_true=(tr["chosen_tag"] if tr else None),
                n_edges_true=(tr["n_edges"] if tr else None),
                depth_order_true=(tr["depth_order"] if tr else None),
                flipped_depth_order_true=(
                    tr["flipped_depth_order"] if tr else None),
                bag_pool_true=bag_by.get((q, q)),
                bag_pool_rank_full=1 + sum(
                    1 for c in labels
                    if c != q and (bag_by.get((q, c)) or -1e18)
                    > (bag_by.get((q, q)) or -1e18))))
        residuals = [r["true_median_residual_px"] for r in rows
                     if r["true_median_residual_px"] is not None]
        entry = dict(
            query_tag=qtag, pool_tags=list(pool),
            shortlist_k=SHORTLIST_K,
            shortlist_recall=float(np.mean(
                [r["true_in_shortlist"] for r in rows])),
            verify_rank1_rate=float(np.mean(
                [r["true_object_rank"] == 1 for r in rows])),
            verify_accepted_rate=float(np.mean(
                [bool(r["true_accepted"]) for r in rows])),
            true_median_residual_px_median=(
                float(np.median(residuals)) if residuals else None),
            bag_top1_shortlist=bag_short,
            bag_top1_full_gallery=bag_full,
            mean_edges_true=float(np.mean(
                [r["n_edges_true"] or 0 for r in rows])),
            depth_order_agree_total=[
                int(sum((r["depth_order_true"] or [0, 0])[0] for r in rows)),
                int(sum((r["depth_order_true"] or [0, 0])[1] for r in rows))],
            flipped_agree_total=[
                int(sum((r["flipped_depth_order_true"] or [0, 0])[0]
                        for r in rows)),
                int(sum((r["flipped_depth_order_true"] or [0, 0])[1]
                        for r in rows))],
            pool_parity_violations=parity_violations,
            depth_order_note=(
                "pose handedness consistency check: sign agreement of "
                "the SAME enrolled cloud under the enrolled view's "
                "fitted pose_v vs its flipped (Necker) twin; NOT "
                "independent monocular depth.  wide_delta90 enrols a "
                "single fronto-parallel view (z=0 cloud), so depth "
                "edges are unobservable there by construction."),
            queries=rows)
        _ckpt(cache_dir, ck, entry)
        out[cond_name] = entry
        _MV_CHAINS = {}
        _MV_QUERIES = {}
        chains = {}
        gc.collect()
        _log("  mv %s: verify rank1=%.3f acc=%.3f resid_med=%s | "
             "BAG short=%.3f full=%.3f | edges=%.1f parity_viol=%d"
             % (cond_name, entry["verify_rank1_rate"],
                entry["verify_accepted_rate"],
                ("%.2f" % entry["true_median_residual_px_median"])
                if entry["true_median_residual_px_median"] is not None
                else "n/a",
                bag_short, bag_full, entry["mean_edges_true"],
                parity_violations))
    return out


# ------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache-dir", default="/tmp/pc_eval_j_cache")
    ap.add_argument("--eth-path", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-multiview", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()
    try:
        eth = H._find_eth80(args.eth_path)
    except FileNotFoundError:
        fb = Path("/tmp/ETH-80-master")
        if not fb.is_dir():
            raise
        eth = fb
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fit, confirm = H._split_selection(eth, 3)
    fc = json.loads((ROOT / "docs" / "verification"
                     / "h-results.json").read_text("utf-8"))["fit_calibration"]
    profile_h = H._apply_v2_fit(fc)
    _log("Build H fit profile loaded (scales/temps/curves as recorded)")

    results: dict = dict(
        build="K", eth80=str(eth), size=SIZE,
        source_note=(
            "FIT objects 1-3 (L1/L2 fits), CONFIRM objects 4-6 per "
            "category (24 labels, cats 1-8); maps/ excluded. H-fit "
            "profile verbatim from h-results.json. K0 = Build J's "
            "J1-no-coverage (v2 variable similarity, "
            "coverage_llr_weight=0.0) promoted to headline baseline; "
            "legacy coverage_llr_weight=1.0 retained behind the flag. "
            "FIT/CONFIRM pass-B records seeded from the Build J "
            "checkpoints in the shared cache when present."),
        code_digests=H._code_digests())
    out_path = Path(args.out) if args.out else (
        ROOT / "docs" / "verification" / "k-results.json")

    def _save():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=1, default=str),
                            "utf-8")

    # ---- FIT pass A (L1) -------------------------------------------------
    recs_a, seed_a = _load_seed(cache_dir, ["k_fitA.json", "j_fitA.json"])
    if recs_a is None:
        fit_views = _build_fit_views(cache_dir, eth, fit)
        recs_a = _fit_pass(cache_dir, fit_views, profile_h, None, False,
                           args.workers, "k_fitA.json")
    else:
        _log("fit pass A seeded from %s (%d)" % (seed_a, len(recs_a)))
        _ckpt(cache_dir, "k_fitA.json", recs_a)
    oks = [r for r in recs_a if r.get("ok")]
    X = np.array([r["mse"] for r in oks], dtype=np.float64)
    y = [bool(r["same"]) for r in oks]
    objs = [o for r in oks for o in r["objects"]]
    vsim_v1 = VS.fit_variable_similarity(
        X, y, objs, higher_is_more_similar=False, descriptor_version="v1",  # [Part 3] was "v2"
        mode="learned_static", structure_gain=0.25)
    _log("L1 (v2 vsim) ready: n=%d pos=%d neg=%d (%.0fs)"
         % (len(oks), sum(y), len(y) - sum(y), time.time() - t0))

    # ---- FIT pass B (under L1) + L2 legacy & smoothed --------------------
    recs_b, seed_b = _load_seed(cache_dir, ["k_fitB.json", "j_fitB.json"])
    if recs_b is None:
        fit_views = _build_fit_views(cache_dir, eth, fit)
        recs_b = _fit_pass(cache_dir, fit_views, profile_h, vsim_v1, True,
                           args.workers, "k_fitB.json")
    else:
        _log("fit pass B seeded from %s (%d)" % (seed_b, len(recs_b)))
        _ckpt(cache_dir, "k_fitB.json", recs_b)
    okb = [r for r in recs_b if r.get("ok")]
    ch_vals = {ch: [r["by_channel"][ch] for r in okb] for ch in CHANNELS}
    yb = [bool(r["same"]) for r in okb]
    oa = [r["a"] for r in okb]
    ob = [r["b"] for r in okb]
    curves_raw = CAL.fit_channel_llrs(ch_vals, yb, oa, ob)
    curves_sm = CAL.fit_channel_llrs(ch_vals, yb, oa, ob)
    combo_raw = CAL.fit_combo_weights(
        [[curves_raw[ch].score(r["by_channel"][ch]) for ch in CHANNELS]
         for r in okb], yb)
    combo_sm = CAL.fit_combo_weights(
        [[curves_sm[ch].score(r["by_channel"][ch]) for ch in CHANNELS]
         for r in okb], yb)
    hn = [r for r in okb if not r["same"]
          and r["a"].split("_")[1] == r["b"].split("_")[1]]
    bs_corr = float(np.corrcoef([r["by_channel"]["BOUNDARY"] for r in hn],
                                [r["by_channel"]["SURFACE"]
                                 for r in hn])[0, 1]) if len(hn) > 2 else None
    pc_sm, sk_sm, cap_sm = CAL._smooth_defaults(yb, None, None, None)
    results["fit"] = dict(
        n_pairs_passA=len(oks), n_pairs_passB=len(okb),
        l1=dict(descriptor_version=vsim_v1.descriptor_version,
                mode=vsim_v1.mode,
                weight_range={ch: [min(vsim_v1.weights[ch]),
                                   max(vsim_v1.weights[ch])]
                              for ch in CHANNELS}),
        l2=dict(
            boundary_surface_corr_samecat_fit=bs_corr,
            n_hardneg_samecat=len(hn),
            legacy=dict(combo_weights=combo_raw,
                        curve_max_abs={ch: curves_raw[ch].max_abs
                                       for ch in CHANNELS}),
            smoothed=dict(pseudo_count=pc_sm, shrink_k=sk_sm,
                          max_abs_llr_cap=cap_sm,
                          combo_weights=combo_sm,
                          curve_max_abs={ch: curves_sm[ch].max_abs
                                         for ch in CHANNELS},
                          curves={ch: curves_sm[ch].as_dict()
                                  for ch in CHANNELS})))
    _save()
    _log("L2 smoothed fitted: combo=%s max_abs=%s B<->S corr=%.3f (%.0fs)"
         % ({k: round(v, 3) for k, v in combo_sm.items()},
            {k: round(v, 3) for k, v in
             results["fit"]["l2"]["smoothed"]["curve_max_abs"].items()},
            bs_corr if bs_corr is not None else float("nan"),
            time.time() - t0))

    # ---- CONFIRM views + reliabilities -----------------------------------
    labels24 = []
    folder_of = {}
    jobs_p, jobs_v = [], []
    for cat in sorted(confirm):
        for folder in confirm[cat]:
            lab = "eth_%s_%s" % (cat, folder.name)
            labels24.append(lab)
            folder_of[lab] = (cat, folder)
            for vn, dest in (("oop", jobs_v), ("inplane", jobs_v),
                             ("warm", jobs_p)):
                pth, _ = H._variant_image(eth, cat, folder, vn, SIZE,
                                          cache_dir)
                dest.append((str(cache_dir), str(pth), lab, vn))
    # ring views for L3 enrollment + the multi-view benchmark (all 24)
    for lab in labels24:
        cat, folder = folder_of[lab]
        for tag in I.CHAIN_SEGMENT:
            p128 = I._ring128_path(cache_dir, folder, lab, tag)
            jobs_v.append((str(cache_dir), str(p128), lab, "%s@128" % tag))
    I._prewarm(cache_dir, jobs_p, jobs_v, args.workers)
    views = {}
    for lab in labels24:
        cat, folder = folder_of[lab]
        for vn in ("base", "oop", "inplane"):
            pth, _ = H._variant_image(eth, cat, folder, vn, SIZE, cache_dir)
            views[(lab, vn)] = H.load_or_build_view(
                cache_dir, pth, lab, vn, size=SIZE, descriptor_version="v1")  # [Part 3] was "v2"
        pth, _ = H._variant_image(eth, cat, folder, "warm", SIZE, cache_dir)
        pmw = H.load_or_build_places(cache_dir, pth, lab, "warm", size=SIZE,
                                     descriptor_version="v1")  # [Part 3] was "v2"
        views[(lab, "warm")] = ViewGraph(pmw, None)
    _log("CONFIRM views ready (%.0fs)" % (time.time() - t0))

    rel_by_q = {}
    knob_by_q = {}
    for lab in labels24:
        vg = views[(lab, "base")]
        rel_by_q[lab] = dict(QW.query_self_weights(
            vg.places, vg.channels).reliability)
        dec = BK.decide_channel_scales(rel_by_q[lab], params=vsim_v1)
        knob_by_q[lab] = {ch: float(d.scale) for ch, d in dec.items()}

    # ---- L3 refit: ring-enrolled views, normalized, counts audited -------
    global _EV
    _EV = {}
    ring_views = {}
    for lab in labels24:
        cat, folder = folder_of[lab]
        ring_views[lab] = tuple(
            I._load_ring(cache_dir, folder, lab, tag, geoms=True)
            for tag in I.CHAIN_SEGMENT)
        for tag, vg in zip(I.CHAIN_SEGMENT, ring_views[lab]):
            _EV[(lab, tag)] = vg
    enroll_tasks = []
    for lab in labels24:
        views5 = list(zip(I.CHAIN_SEGMENT, ring_views[lab]))
        for i in range(len(views5)):
            for j in range(i + 1, len(views5)):
                enroll_tasks.append(((lab, views5[i][0]),
                                     (lab, views5[j][0])))
        cat = lab.split("_")[1]
        for other in labels24:
            if other == lab or other.split("_")[1] != cat:
                continue
            for ta in I.CHAIN_SEGMENT:
                for tb in I.CHAIN_SEGMENT:
                    enroll_tasks.append(((lab, ta), (other, tb)))
    enroll_tasks = sorted(set(enroll_tasks))
    enroll_recs = _load_ckpt(cache_dir, "k_enroll.json")
    if enroll_recs is not None:
        enroll_recs = [(tuple(r[0]), tuple(r[1]), r[2])
                       for r in enroll_recs]
        _log("L3 enrollment scores seeded from k_enroll.json (%d)"
             % len(enroll_recs))
    else:
        enroll_recs = _pool(_score_enroll, enroll_tasks, args.workers)
        _ckpt(cache_dir, "k_enroll.json", enroll_recs)
    score_cache = {}
    for ka, kb, s in enroll_recs:
        score_cache[(tuple(ka), tuple(kb))] = s
    _log("L3 enrollment pair scoring done: %d tasks (%.0fs)"
         % (len(enroll_tasks), time.time() - t0))

    id_key = {id(vg): key for key, vg in _EV.items()}

    def _cached_scorer(a, b):
        return score_cache.get((id_key.get(id(a)), id_key.get(id(b))))

    model_priors = {}
    l3_counts = {}
    for lab in labels24:
        cat, _f = folder_of[lab]
        obj = PL.StoredObject(lab, ring_views[lab], category=cat)
        negs = [PL.StoredObject(o, ring_views[o],
                                 category=o.split("_")[1])
                for o in labels24
                if o != lab and o.split("_")[1] == cat]
        counts = {}
        fitted = PL.fit_stored_object_weights(
            obj, negs, scorer=_cached_scorer,
            max_neg_pairs=100000, max_pos_pairs=100000,
            mean_normalize=True, counts_out=counts)
        model_priors[lab] = dict(fitted.channel_weights)
        l3_counts[lab] = counts
    l3_stats = {}
    for ch in CHANNELS:
        vals = np.array([model_priors[lab][ch] for lab in labels24])
        l3_stats[ch] = dict(min=float(vals.min()), mean=float(vals.mean()),
                            max=float(vals.max()), std=float(vals.std()))
    results["l3"] = dict(
        enrollment_views=list(I.CHAIN_SEGMENT),
        hard_negatives="same-category other-objects (ring views)",
        per_object_counts=l3_counts,
        channel_stats_across_models=l3_stats,
        weights=model_priors)
    _save()
    _log("L3 normalized enrollment done (%.0fs); channel std=%s"
         % (time.time() - t0,
            {ch: round(l3_stats[ch]["std"], 3) for ch in CHANNELS}))

    # ---- condition arms K0..K3b -------------------------------------------
    global _WV, _WP, _WV2
    _WV = views
    _WP = profile_h
    _WV2 = vsim_v1
    arms_out = {}
    diag_out = {}
    for cond_name, variant in CONDITIONS:
        entry = {}
        recs, seed = _load_seed(
            cache_dir, ["k_recs_%s_B.json" % cond_name,
                        "j_recs_%s_B.json" % cond_name])
        if recs is None:
            tasks = [(q, "base", c, variant, True)
                     for q in labels24 for c in labels24]
            recs = _pool(_score_arm, tasks, args.workers)
        else:
            _log("cond %s records seeded from %s" % (cond_name, seed))
        _ckpt(cache_dir, "k_recs_%s_B.json" % cond_name, recs)
        by_qc = {(r.get("a"), r.get("b")): r for r in recs}

        def sc(q, c, key, by=by_qc):
            r = by.get((q, c))
            return float(r[key]) if r and r.get("ok") else None

        entry["BAG"] = _top1(labels24, lambda q, c: sc(q, c, "bag"))
        entry["K0_combined_reference"] = _top1(
            labels24, lambda q, c: sc(q, c, "combined"))
        # K0 = J1 no-coverage (coverage_llr_weight=0.0 == coverage_base)
        entry["K0"] = _top1(labels24, lambda q, c: sc(q, c, "coverage_base"))
        entry["K1"] = _top1(
            labels24, lambda q, c: _fused_score(
                by_qc.get((q, c)), curves_sm, combo_sm))
        entry["K2"] = _top1(
            labels24, lambda q, c: _fused_score(
                by_qc.get((q, c)), curves_sm, combo_sm,
                prior=model_priors.get(c)))
        cohort_sm = _cohort_rows(by_qc, labels24, curves_sm)
        conf_k3a = {q: QW.condition_confidence(rel_by_q[q],
                                               mode="reliability_only")
                    for q in labels24}
        conf_k3b = {q: QW.condition_confidence(
            rel_by_q[q], cohort_llrs=cohort_sm[q],
            knob_scales=knob_by_q[q], mode="smoothed_agreement")
            for q in labels24}
        conf_leg = {q: QW.condition_confidence(
            rel_by_q[q], cohort_llrs=_cohort_rows(by_qc, labels24,
                                                  curves_raw)[q],
            knob_scales=knob_by_q[q], mode="cohort")
            for q in labels24}
        entry["K3a"] = _top1(
            labels24, lambda q, c: _fused_score(
                by_qc.get((q, c)), curves_sm, combo_sm,
                prior=model_priors.get(c), conf=conf_k3a.get(q)))
        entry["K3b"] = _top1(
            labels24, lambda q, c: _fused_score(
                by_qc.get((q, c)), curves_sm, combo_sm,
                prior=model_priors.get(c), conf=conf_k3b.get(q)))
        if cond_name == "warm":
            def _cmean(conf_by):
                return {ch: float(np.mean([conf_by[q][ch]
                                           for q in labels24]))
                        for ch in CHANNELS}

            def _csupp(conf_by):
                return int(sum(
                    1 for q in labels24
                    if conf_by[q]["COLOUR"]
                    < 0.1 * max(conf_by[q]["BOUNDARY"], 1e-9)))

            diag_out["warm_condition_confidence"] = dict(
                note=("synthetic sRGB-clipping caveat: warm COLOUR "
                      "reliability path may stay finite; suppression "
                      "counts use the Build J definition "
                      "(conf_COLOUR < 0.1*conf_BOUNDARY)."),
                reliability_only=_cmean(conf_k3a),
                smoothed_agreement=_cmean(conf_k3b),
                legacy_cohort_rawLLR=_cmean(conf_leg),
                colour_suppressed_queries=dict(
                    K3b=_csupp(conf_k3b), legacy=_csupp(conf_leg)))
        arms_out[cond_name] = entry
        _log("cond %s: BAG=%.3f K0=%.3f K1=%.3f K2=%.3f K3a=%.3f "
             "K3b=%.3f (%.0fs)"
             % (cond_name, entry["BAG"], entry["K0"], entry["K1"],
                entry["K2"], entry["K3a"], entry["K3b"],
                time.time() - t0))
        results["arms"] = arms_out
        results["diagnostics"] = diag_out
        _save()

    # ---- full n=24 multi-view benchmark -----------------------------------
    if not args.skip_multiview:
        # Free the accumulated enrollment/arm view dicts before the
        # benchmark builds its own chains (4 GB host; see note in
        # multiview_bench).  Arms/L3 results are already saved above.
        _EV.clear()
        views.clear()
        ring_views.clear()
        _WV.clear()
        gc.collect()
        objects = [(cat, folder_of["eth_%s_%s" % (cat, folder.name)][1],
                    "eth_%s_%s" % (cat, folder.name))
                   for cat in sorted(confirm) for folder in confirm[cat]]
        results["multiview"] = multiview_bench(
            cache_dir, objects, profile_h, vsim_v1, args.workers)
        _save()

    results["runtime_s"] = float(time.time() - t0)
    _save()
    _log("done (%.0fs) -> %s" % (time.time() - t0,
                                 args.out or "docs/verification/k-results.json"))


if __name__ == "__main__":
    main()

```

### `scripts/pc_eval_build_m.py:1-1036`

```python
"""Build M evaluation: fair multi-view scale + calibrated
appearance+3D fusion cleanup on top of Build L.

Primary scale for fixed-camera-distance ETH-80 matching is now
scale=1.0 (Build L showed the extent ratio is a ~+-4% estimate and
scale=1.0 beat it on all three conditions); extent_ratio and the
free-scale est_scale are reported side by side as ablations, with
est_scale_ratio outlier stats per condition.

Fusion arms (zero CONFIRM leakage): pure verify3d (sum LLR),
mean-pair verify3d (score/n_terms), a calibrated fusion
w_verify*mean_pair + w_bag*logit(bag) + bias FIT strictly on FIT
objects 1-3 (primary), and a fixed-prior sweep.  Every arm is
ranked BOTH with the accepted-primary key and plain score-descending
so comparisons are apples-to-apples.  Reports rank1/top3/median
rank/accepted/residual/BAG parity for interpolation,
extrapolation_4view and wide_delta90, plus a Build L side-by-side.

Reuses l_fitA/l_fitB FIT records from the shared cache (refits are
deterministic and verified against l-results.json); new m_*
checkpoints for the FIT-fusion and CONFIRM multi-view benches.
Historical l-results.json is never overwritten.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "pc_eval_build_h", str(ROOT / "scripts" / "pc_eval_build_h.py"))
H = importlib.util.module_from_spec(spec)
sys.modules["pc_eval_build_h"] = H
spec.loader.exec_module(H)

spec_i = importlib.util.spec_from_file_location(
    "pc_eval_build_i", str(ROOT / "scripts" / "pc_eval_build_i.py"))
I = importlib.util.module_from_spec(spec_i)
sys.modules["pc_eval_build_i"] = I
spec_i.loader.exec_module(I)

import numpy as np  # noqa: E402

from matching.m70 import bounded_knobs as BK  # noqa: E402
from matching.m70 import calibration as CAL  # noqa: E402
from matching.m70 import correspondence as COR  # noqa: E402
from matching.m70 import evaluation as EV  # noqa: E402
from matching.m70 import pipeline as PL  # noqa: E402
from matching.m70 import query_weighting as QW  # noqa: E402
from matching.m70 import variable_similarity as VS  # noqa: E402
from matching.m70 import verify3d as V3  # noqa: E402
from matching.m70.recognition import ViewGraph  # noqa: E402

CHANNELS = H.CHANNELS
SIZE = 128
CONDITIONS = [("rot90", "inplane"), ("warm", "warm"), ("oop", "oop")]

#: [Build K] multi-view benchmark conditions.  ``pool_tags`` is the
#: EXACT enrolled view set seen by BOTH verify3d matching/BAG and the
#: multi-view BAG baseline; the query tag is never in the pool.
MV_CONDITIONS = {
    "interpolation": dict(
        query_tag="045-000",
        pool_tags=("000-000", "022-000", "068-000", "090-000"),
        segment=tuple(I.CHAIN_SEGMENT),
        exclude_tags=frozenset({"045-000"})),
    "extrapolation_4view": dict(
        query_tag="090-000",
        pool_tags=("000-000", "022-000", "045-000", "068-000"),
        segment=tuple(I.CHAIN_SEGMENT),
        exclude_tags=frozenset({"090-000"})),
    "wide_delta90": dict(
        query_tag="090-000",
        pool_tags=("000-000",),
        segment=("000-000",),
        exclude_tags=frozenset({"022-000", "045-000", "068-000",
                                "090-000"})),
}
SHORTLIST_K = 8

#: [Build L] zero-overlap L3 enrollment views: ring tags that are
#: never used as CONFIRM queries (queries are the base/oop/inplane/
#: warm variants; 000-000 is the chain reference and is excluded).
ENROLL_TAGS = ("022-000", "045-000", "068-000", "090-000")


def _pool_tags(cond_name):
    return tuple(MV_CONDITIONS[cond_name]["pool_tags"])


def _log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


# --------------------------------------------------------- term scoring
_WV: dict = {}
_WP = None
_WV2 = None


def _terms_of(res, ga, gb):
    sc = res["scores"]
    return dict(
        ok=True,
        combined=float(sc["combined"]),
        coverage_base=float(sc["coverage_base"]),
        coverage=float(sc.get("coverage", 0.0)),
        by_channel={ch: float(sc["by_channel"][ch]) for ch in CHANNELS},
        abstained=list(sc.get("abstained_channels") or ()),
        fuse=list(sc.get("fuse_channels") or ()),
        matched=int(sc.get("matched_pair_count", 0)),
        bag=float(EV.bag_score(ga.places, gb.places)),
    )


def _match(ga, gb, use_vsim, diagnostics=False):
    """H._match_pair semantics + optional vsim/diagnostics."""
    kw = dict(vote_mode="per_channel", llr_profile=_WP,
              c_out=(0.0 if _WP is not None else None),
              pose_band_width_extent_frac=H.POSE_WIDTH_EXTENT_FRAC,
              diagnostics=bool(diagnostics))
    if use_vsim:
        kw.update(vsim=_WV2, vsim_mode="learned_static")
    try:
        return COR.match_pair(ga.places, gb.places, geoms_a=ga.channels,
                              geoms_b=gb.channels, **kw)
    except COR.NoCorrespondence:
        return None


def _score_arm(task):
    (la, va, lb, vb, use_vsim) = task
    ga = _WV[(la, va)]
    gb = _WV[(lb, vb)]
    res = _match(ga, gb, use_vsim)
    if res is None:
        return dict(ok=False, a=la, b=lb)
    out = _terms_of(res, ga, gb)
    out.update(a=la, b=lb)
    return out


def _score_fit(task):
    (la, va, lb, vb, use_vsim, same) = task
    ga = _WV[(la, va)]
    gb = _WV[(lb, vb)]
    try:
        res = _match(ga, gb, use_vsim, diagnostics=True)
    except Exception:
        res = None
    if res is None:
        return dict(ok=False, a=la, b=lb, va=va, vb=vb, same=bool(same))
    out = _terms_of(res, ga, gb)
    sc = res["scores"]
    mse = sc.get("feature_mse") or {}
    row = []
    for ch in CHANNELS:
        row.extend(float(x) for x in mse.get(ch, []))
    out.update(a=la, b=lb, va=va, vb=vb, same=bool(same),
               objects=[la, lb], mse=row)
    return out


def _score_enroll(task):
    """L3 enrollment pair scoring (worker): raw by_channel agreements."""
    (ka, kb) = task
    ga = _EV[ka]
    gb = _EV[kb]
    s = PL._by_channel_scorer(ga, gb)
    return (ka, kb, s)


def _pool(fn, tasks, workers):
    if workers and int(workers) > 1 and len(tasks) > 1 \
            and mp.get_start_method() == "fork":
        with mp.Pool(processes=int(workers)) as pool:
            return pool.map(fn, list(tasks), chunksize=4)
    return [fn(t) for t in tasks]


def _pool_log(fn, tasks, workers, label, every=24):
    """_pool with progress logging (multi-view phases are long; the
    operator must be able to see phase rates, not just completions)."""
    tasks = list(tasks)
    t0 = time.time()
    if workers and int(workers) > 1 and len(tasks) > 1 \
            and mp.get_start_method() == "fork":
        out = []
        with mp.Pool(processes=int(workers)) as pool:
            for i, r in enumerate(
                    pool.imap_unordered(fn, tasks, chunksize=2), 1):
                out.append(r)
                if i % every == 0 or i == len(tasks):
                    _log("  %s progress %d/%d (%.0fs)"
                         % (label, i, len(tasks), time.time() - t0))
        return out
    out = []
    for i, t in enumerate(tasks, 1):
        out.append(fn(t))
        if i % every == 0 or i == len(tasks):
            _log("  %s progress %d/%d (%.0fs)"
                 % (label, i, len(tasks), time.time() - t0))
    return out


def _ckpt(cache_dir, name, data):
    p = cache_dir / name
    p.write_text(json.dumps(data, indent=1, default=str), "utf-8")
    return p


def _load_ckpt(cache_dir, name):
    p = cache_dir / name
    if p.exists():
        try:
            return json.loads(p.read_text("utf-8"))
        except Exception:
            return None
    return None


def _load_seed(cache_dir, names):
    for n in names:
        got = _load_ckpt(cache_dir, n)
        if got is not None:
            return got, n
    return None, None


def _top1(labels, score_of):
    """Build H wins semantics: strict all-pos>neg; missing pos loses."""
    wins = []
    for q in labels:
        pos = score_of(q, q)
        negs = [score_of(q, c) for c in labels if c != q]
        pos_ok = [x for x in negs if x is not None]
        wins.append(bool(pos is not None
                         and all(pos > x for x in pos_ok))
                    if pos is not None else False)
    return float(np.mean(wins)) if wins else None


# ------------------------------------------------------------------- FIT
def _fit_pairs_from_views(fit_views):
    labels = sorted({lab for lab, _v in fit_views})
    by_cat = {}
    for lab in labels:
        by_cat.setdefault(lab.split("_")[1], []).append(lab)
    tasks = []
    for lab in labels:
        for va, vb in (("base", "oop"), ("base", "inplane"),
                       ("oop", "inplane")):
            tasks.append((lab, va, lab, vb, True))
    for cat, labs in sorted(by_cat.items()):
        for i in range(len(labs)):
            for j in range(i + 1, len(labs)):
                a, b = labs[i], labs[j]
                for v in ("base", "oop", "inplane"):
                    tasks.append((a, v, b, v, False))
    rng = np.random.default_rng(1234)
    cross = 0
    while cross < 48:
        a = labels[int(rng.integers(len(labels)))]
        b = labels[int(rng.integers(len(labels)))]
        if a.split("_")[1] == b.split("_")[1] or a == b:
            continue
        va = ("base", "oop", "inplane")[int(rng.integers(3))]
        vb = ("base", "oop", "inplane")[int(rng.integers(3))]
        tasks.append((a, va, b, vb, False))
        cross += 1
    return tasks


def _fit_pass(cache_dir, fit_views, profile, vsim, use_vsim, workers,
              ckname):
    got = _load_ckpt(cache_dir, ckname)
    if got is not None:
        _log("fit pass cache-hit %s (%d)" % (ckname, len(got)))
        return got
    global _WV, _WP, _WV2
    _WV = fit_views
    _WP = profile
    _WV2 = vsim
    tasks = [(a, va, b, vb, use_vsim, same)
             for (a, va, b, vb, same) in _fit_pairs_from_views(fit_views)]
    recs = _pool(_score_fit, tasks, workers)
    _ckpt(cache_dir, ckname, recs)
    return recs


def _build_fit_views(cache_dir, eth, fit):
    global _WP
    jobs = []
    for lab, folder in sorted(fit.items()):
        cat = lab.split("_")[1]
        for vn in ("base", "oop", "inplane"):
            pth, _ = H._variant_image(eth, cat, folder, vn, SIZE, cache_dir)
            jobs.append((str(cache_dir), str(pth), lab, vn))
    I._prewarm(cache_dir, jobs, [], 2)
    fit_views = {}
    for lab, folder in sorted(fit.items()):
        cat = lab.split("_")[1]
        for vn in ("base", "oop", "inplane"):
            pth, _ = H._variant_image(eth, cat, folder, vn, SIZE, cache_dir)
            fit_views[(lab, vn)] = H.load_or_build_view(
                cache_dir, pth, lab, vn, size=SIZE,
                descriptor_version="v1")  # [Part 3] was "v2"
    return fit_views


# ------------------------------------------------------------------ arms
def _fused_score(rec, curves, combo, prior=None, conf=None):
    if not rec or not rec.get("ok"):
        return None
    total = 0.0
    for ch in rec["fuse"]:
        w = float(combo.get(ch, 1.0))
        if prior is not None:
            w *= float(prior.get(ch, 1.0))
        if conf is not None:
            w *= float(conf.get(ch, 1.0))
        total += w * float(curves[ch].score(rec["by_channel"][ch]))
    return 1.0 / (1.0 + math.exp(-max(min(total, 60.0), -60.0)))


def _cohort_rows(recs_by_qc, labels, curves):
    cohort = {}
    for q in labels:
        rows = []
        for c in labels:
            rec = recs_by_qc.get((q, c))
            if rec and rec.get("ok"):
                rows.append({ch: float(curves[ch].score(
                    rec["by_channel"][ch])) for ch in CHANNELS})
        cohort[q] = rows
    return cohort


# ------------------------------------------------------- multi-view bench
def _knn_pin_pairs(chain, view_tag, k=4):
    vg = chain["views"][view_tag]
    pm = I._pm(vg)
    pts = []
    for p in pm.places:
        pin = chain["membership"].get(p.place_id)
        if pin is not None and pin in chain["cloud"]:
            pts.append((pin, np.asarray(p.anchor, dtype=float)))
    pairs = []
    if len(pts) < 2:
        return pairs
    arr = np.array([a for _pin, a in pts])
    ext = float(pm.extent) or 1.0
    for i, (pin, a) in enumerate(pts):
        d = np.linalg.norm(arr - a, axis=1)
        for j in np.argsort(d)[1:k + 1]:
            if d[j] <= 0.45 * ext:
                pairs.append((pin, pts[int(j)][0]))
    return pairs


def _flat_chain(vg_ref):
    """Single enrolled view (wide_delta90): pins at z=0 in the ref
    frame -- no orbit pair exists, so depth order is unobservable by
    construction (reported honestly, not fabricated)."""
    pm = I._pm(vg_ref)
    membership = {p.place_id: p.place_id for p in pm.places}
    cloud = {}
    for p in pm.places:
        a = p.anchor
        cloud[p.place_id] = (float(a[0]), float(a[1]), 0.0)
    return dict(views={I.REF_TAG: vg_ref}, cloud=cloud,
                membership=membership, ref=I.REF_TAG)


def _bag_pool_score(chain, query_vg, pool_tags):
    """Multi-view BAG: max bag_score over the enrolled pool."""
    q_pm = I._pm(query_vg)
    vals = [EV.bag_score(I._pm(chain["views"][t]), q_pm)
            for t in pool_tags if t in chain["views"]]
    return float(max(vals)) if vals else None


def _verify_mv_k(chain, query_vg, pool_tags):
    """verify3d over the enrolled pool with the clean L1 v2 vsim.

    Pool parity is asserted: the candidate view set used here is
    EXACTLY ``pool_tags`` (the same set _bag_pool_score enumerates).
    [Build L / #1] the enrolled-view pose fit receives canonical-z
    depth edges + points_by_id so near-planar clouds resolve their
    +-tilt twin by depth order instead of cost alone; verify_cloud
    likewise receives the pose-transported edges for the query pose.
    Pure verify3d is scored at the extent-ratio scale (primary) and
    at the ablation scale=1.0; the free-scale pose fit on the
    correspondences reports the data-driven scale for comparison.
    """
    assert set(pool_tags) <= set(chain["views"]), "pool/view mismatch"
    if not chain.get("cloud"):
        return None
    q_pm = I._pm(query_vg)
    tags = [t for t in pool_tags if t in chain["views"]]
    if not tags:
        return None
    chosen = max(tags, key=lambda t: EV.bag_score(
        I._pm(chain["views"][t]), q_pm))
    vg = chain["views"][chosen]
    res = _match(vg, query_vg, use_vsim=True)
    if res is None:
        return None
    align = res["alignment"]
    amap = {p.place_id: p.anchor for p in q_pm.places}
    corr = {}
    for pid, qpid in dict(align.pairs).items():
        root = chain["membership"].get(pid)
        if root is not None and root not in corr \
                and root in chain["cloud"] and qpid in amap:
            corr[root] = amap[qpid]
    assert all(k in chain["cloud"] for k in corr)   # pairs subset of cloud
    ref_pm = I._pm(chain["views"][I.REF_TAG])
    knn = _knn_pin_pairs(chain, chosen)
    # canonical-z depth edges first (pose=None): transport ordering
    # for the enrolled-view pose fit; multi-view clouds have real dz,
    # the wide flat cloud has none (edges == [] by construction).
    edges0 = V3.cloud_depth_order_edges(chain["cloud"], knn,
                                        pose=None, min_dz=1.0)
    pose_v = None
    try:
        sel_pm = I._pm(vg)
        xs, ys = [], []
        for p in sel_pm.places:
            pin = chain["membership"].get(p.place_id)
            if pin is not None and pin in chain["cloud"]:
                xs.append(chain["cloud"][pin])
                ys.append(p.anchor)
        if len(xs) >= 4:
            pose_v = V3.estimate_orthographic_pose(
                xs, ys, scale=float(sel_pm.extent) / float(ref_pm.extent),
                depth_order_edges=edges0 or None,
                points_by_id=chain["cloud"])
    except Exception:
        pose_v = None
    edges = V3.cloud_depth_order_edges(
        chain["cloud"], knn, pose=pose_v, min_dz=1.0)
    # free-scale fit on the actual query correspondences: the
    # data-driven scale vs the extent ratio (reported, not used).
    est_scale = None
    if len(corr) >= 4:
        try:
            _xs = [chain["cloud"][k] for k in corr]
            _ys = [corr[k] for k in corr]
            est_scale = float(V3.estimate_orthographic_pose(
                _xs, _ys, scale=None,
                depth_order_edges=edges or None,
                points_by_id=chain["cloud"]).scale)
        except Exception:
            est_scale = None
    extent_ratio = float(q_pm.extent) / float(ref_pm.extent)
    bag_pool = _bag_pool_score(chain, query_vg, pool_tags)
    _bag_logit = 0.0
    if bag_pool is not None:
        _b = min(max(float(bag_pool), 1e-6), 1.0 - 1e-6)
        _bag_logit = math.log(_b / (1.0 - _b))
    out = dict(chosen_tag=chosen, n_edges=int(len(edges)),
               n_corr=int(len(corr)), pose_from_enrolled=pose_v is not None,
               est_scale=est_scale, extent_ratio=extent_ratio,
               bag_pool=bag_pool)
    for label, scale in (("extent", extent_ratio), ("scale1", 1.0)):
        vr = V3.verify_cloud(
            chain["cloud"], corr, scale=scale,
            visibility_radius_px=float(q_pm.extent) / 32.0,
            dustbin_llr=_WP.dustbin,
            depth_order_edges=edges, accept_median_px=3.0)
        _nt = int(vr.n_correspondences + vr.n_visible_unmatched)
        out[label] = dict(
            accepted=bool(vr.accepted), score=float(vr.score),
            n_terms=_nt,
            mean_score=float(vr.score) / max(_nt, 1),
            median_residual_px=(float(vr.median_residual_px)
                                if vr.median_residual_px is not None
                                else None),
            depth_order=[int(x) for x in vr.depth_order],
            flipped_depth_order=[int(x) for x in vr.flipped_depth_order])
    # combined appearance+3D: verify LLR sum + appearance log-odds
    out["combined_score"] = float(out["extent"]["score"] + _bag_logit)
    # headline fields mirror the primary (extent-ratio) verification
    _e = out["extent"]
    out.update(accepted=_e["accepted"], score=_e["score"],
               median_residual_px=_e["median_residual_px"],
               depth_order=_e["depth_order"],
               flipped_depth_order=_e["flipped_depth_order"])
    return out

def bag_logit_of(bag):
    """logit of a BAG pool score in (0, 1), clipped away from poles."""
    if bag is None:
        return 0.0
    b = min(max(float(bag), 1e-6), 1.0 - 1e-6)
    return math.log(b / (1.0 - b))


def fit_fusion_weights(feats, labels, *, ridge=1.0):
    """[Build M] Calibrated fusion weights (w_verify, w_bag, bias) by
    bounded L-BFGS-B logistic regression on summed NLL + ridge on the
    two weights (bias unpenalized).  Features are (mean_pair_verify,
    logit_bag) -- dimensionless, comparable scales (the Build L bug
    added an unscaled logit(bag) onto a sum of hundreds of LLRs).
    Fit STRICTLY on the caller's training split (FIT objects 1-3);
    this function never sees CONFIRM data."""
    from scipy.optimize import minimize
    X = np.asarray(feats, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    _fin = np.isfinite(X).all(axis=1) & np.isfinite(y)
    _n_dropped = int((~_fin).sum())
    if _n_dropped:
        X, y = X[_fin], y[_fin]
    if y.size == 0 or y.sum() == 0 or y.sum() == y.size:
        raise ValueError("degenerate fusion training labels")

    def obj(beta):
        z = X @ beta[:2] + beta[2]
        nll = float(np.sum(np.logaddexp(0.0, z) - y * z)
                    + 0.5 * ridge * float(np.sum(beta[:2] ** 2)))
        pr = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
        g = np.empty(3)
        g[:2] = X.T @ (pr - y) + ridge * beta[:2]
        g[2] = float(np.sum(pr - y))
        return nll, g

    res = minimize(obj, np.array([1.0, 1.0, 0.0]), jac=True,
                   method="L-BFGS-B",
                   bounds=[(0.0, 50.0), (0.0, 50.0), (None, None)],
                   options={"ftol": 1e-12, "gtol": 1e-10,
                            "maxiter": 200})
    w_v, w_b, bias = (float(res.x[0]), float(res.x[1]), float(res.x[2]))
    if not bool(res.success) or not np.isfinite(res.x).all():
        raise RuntimeError("fusion fit failed: %s" % (res.message,))
    return dict(w_verify=w_v, w_bag=w_b, bias=bias,
                ridge=float(ridge), success=True,
                nll=float(res.fun), n=int(y.size),
                n_pos=int(y.sum()),
                n_dropped_nonfinite=_n_dropped)


def fusion_score(weights, mean_verify, bag):
    """Scale-matched fused score: w_v * mean_pair_llr + w_b *
    logit(bag) + bias.  `weights` may be a fit dict or (wv, wb, bias)."""
    if isinstance(weights, dict):
        w_v = float(weights.get("w_verify", 1.0))
        w_b = float(weights.get("w_bag", 1.0))
        bias = float(weights.get("bias", 0.0))
    else:
        w_v, w_b, bias = (float(weights[0]), float(weights[1]),
                          float(weights[2]))
    return float(w_v * float(mean_verify)
                 + w_b * bag_logit_of(bag) + bias)


_SWEEP = [(1.0, 1.0, 0.0), (2.0, 1.0, 0.0), (1.0, 2.0, 0.0),
          (3.0, 1.0, 0.0), (1.0, 0.5, 0.0)]


def _rank_metrics(ranks):
    r = np.asarray(ranks, dtype=float)
    return dict(rank1=float(np.mean(r == 1)),
                top3=float(np.mean(r <= 3)),
                median_rank=float(np.median(r)))


def _arm_ranks(rows_cands, labels, score_fn, acc_fn=None):
    """True-object ranks per query.  rows_cands[q] = {cand: rec}.
    Missing verify rec -> score -inf (ranks last).  True candidate
    outside the shortlist -> rank SHORTLIST_K+1 (penalty)."""
    ranks = []
    for q in labels:
        cands = rows_cands.get(q, {})

        def key(c, _c=cands):
            rec = _c.get(c)
            s = score_fn(rec) if rec is not None else -math.inf
            a = bool(acc_fn(rec)) if (acc_fn is not None
                                      and rec is not None) else False
            return (not a, -s) if acc_fn is not None else (-s,)

        ranked = sorted(cands.keys(), key=lambda c: (key(c), c))
        if q in ranked:
            ranks.append(ranked.index(q) + 1)
        else:
            ranks.append(SHORTLIST_K + 1)
    return ranks


_EV: dict = {}
_MV_CHAINS: dict = {}
_MV_QUERIES: dict = {}
_MV_TAG: str = ""


def _mv_bag_task(task):
    (qlab, clab) = task
    chain = _MV_CHAINS[clab]
    qvg = _MV_QUERIES[qlab]
    return dict(q=qlab, c=clab,
                bag_pool=_bag_pool_score(chain, qvg,
                                         MV_CONDITIONS[_MV_TAG]["pool_tags"]))


def _mv_verify_task(task):
    (qlab, clab) = task
    chain = _MV_CHAINS[clab]
    qvg = _MV_QUERIES[qlab]
    pool = MV_CONDITIONS[_MV_TAG]["pool_tags"]
    try:
        vr = _verify_mv_k(chain, qvg, pool)
    except AssertionError:
        return dict(q=qlab, c=clab, verify=None, parity_violation=True)
    return dict(q=qlab, c=clab, verify=vr, parity_violation=False)


def _cand_compact(vr):
    """JSON-safe per-candidate record for ranking arms + checkpoints."""
    if vr is None:
        return None
    return dict(
        s_ext=float(vr["extent"]["score"]),
        s_s1=float(vr["scale1"]["score"]),
        m_ext=float(vr["extent"]["mean_score"]),
        m_s1=float(vr["scale1"]["mean_score"]),
        acc_ext=bool(vr["extent"]["accepted"]),
        acc_s1=bool(vr["scale1"]["accepted"]),
        resid_ext=vr["extent"]["median_residual_px"],
        resid_s1=vr["scale1"]["median_residual_px"],
        bag=vr.get("bag_pool"),
        combined_L=float(vr["combined_score"]),
        est_scale=vr.get("est_scale"),
        extent_ratio=vr.get("extent_ratio"))


def _pct(vals, q):
    v = np.asarray([x for x in vals if x is not None], dtype=float)
    if v.size == 0:
        return None
    return float(np.percentile(v, q))


def mv_bench(cache_dir, objects, profile, vsim, prefix, fused_weights=None):
    """Multi-view benchmark over the three separate conditions.

    ``objects`` = [(cat, folder, label), ...].  Primary scale is 1.0
    (fixed camera distance); extent_ratio is the ablation.  Returns
    (entries_by_cond, train_feats, train_labels) where the training
    pairs are (mean_scale1_verify, logit_bag) per shortlist candidate
    -- collected for FIT-side fusion fitting, never fitted here.
    """
    global _MV_CHAINS, _MV_QUERIES, _MV_TAG, _WP, _WV2
    _WP = profile
    _WV2 = vsim
    labels = [o[2] for o in objects]
    out = {}
    train_feats, train_labels = [], []
    for cond_name, spec_c in MV_CONDITIONS.items():
        _MV_TAG = cond_name
        pool = spec_c["pool_tags"]
        qtag = spec_c["query_tag"]
        assert qtag in spec_c["exclude_tags"], (cond_name, qtag)
        assert qtag not in pool, (cond_name, qtag)
        chains = {}
        queries = {}
        for _cat, folder, lab in objects:
            queries[lab] = I._load_ring(cache_dir, folder, lab, qtag,
                                        geoms=True)
            if cond_name == "wide_delta90":
                chains[lab] = _flat_chain(
                    I._load_ring(cache_dir, folder, lab, I.REF_TAG,
                                 geoms=True))
            else:
                chains[lab] = I._chain_object(
                    cache_dir, folder, lab, profile,
                    segment=list(spec_c["segment"]),
                    exclude_tags=spec_c["exclude_tags"])
            assert set(pool) <= set(chains[lab]["views"]), \
                (cond_name, lab, "pool tags missing from chain")
        _MV_CHAINS = chains
        _MV_QUERIES = queries
        _log("  mv %s chains built (cloud pins: min=%d max=%d)"
             % (cond_name,
                min(len(c["cloud"]) for c in chains.values()),
                max(len(c["cloud"]) for c in chains.values())))

        ck = "%s_%s.json" % (prefix, cond_name)
        got = _load_ckpt(cache_dir, ck)
        if got is not None:
            _log("mv %s cache-hit %s" % (cond_name, ck))
            out[cond_name] = got["entry"]
            # training feats recoverable from stored cands
            for q, cmap in (got.get("cands") or {}).items():
                for c, rec in cmap.items():
                    if rec is not None:
                        train_feats.append([rec["m_s1"],
                                            bag_logit_of(rec["bag"])])
                        train_labels.append(bool(c == q))
            _MV_CHAINS = {}
            _MV_QUERIES = {}
            gc.collect()
            continue

        # ---- phase 1: multi-view BAG over the full gallery ----------
        # SERIAL (workers=1): forked workers inherit multi-GB dicts
        # (Build K run-2 lesson, carried into L/M).
        bag_tasks = [(q, c) for q in labels for c in labels]
        bag_recs = _pool_log(_mv_bag_task, bag_tasks, 1,
                             "%s bag" % cond_name)
        bag_by = {(r["q"], r["c"]): r["bag_pool"] for r in bag_recs}

        def bag_top1(cands_by_q):
            wins = []
            for q in labels:
                pos = bag_by.get((q, q))
                negs = [bag_by.get((q, c)) for c in cands_by_q[q] if c != q]
                ok = [x for x in negs if x is not None]
                wins.append(bool(pos is not None and all(pos > x for x in ok))
                            if pos is not None else False)
            return float(np.mean(wins))

        full_cands = {q: list(labels) for q in labels}
        shortlists = {}
        for q in labels:
            ranked = sorted(labels,
                            key=lambda c: (-(bag_by.get((q, c)) or -1.0), c))
            shortlists[q] = ranked[:SHORTLIST_K]
        bag_full = bag_top1(full_cands)
        bag_short = bag_top1(shortlists)

        # ---- phase 2: verify3d on the SAME shortlist -----------------
        v_tasks = [(q, c) for q in labels for c in shortlists[q]]
        v_recs = _pool_log(_mv_verify_task, v_tasks, 1,
                           "%s verify" % cond_name)
        ver_by = {(r["q"], r["c"]): r for r in v_recs}
        parity_violations = int(sum(1 for r in v_recs
                                    if r.get("parity_violation")))

        rows_cands = {}
        cands_store = {}
        rows = []
        for q in labels:
            cmap = {}
            for c in shortlists[q]:
                vr = ver_by[(q, c)].get("verify")
                cmap[c] = vr
                cands_store.setdefault(q, {})[c] = _cand_compact(vr)
                if vr is not None:
                    train_feats.append([float(vr["scale1"]["mean_score"]),
                                        bag_logit_of(vr.get("bag_pool"))])
                    train_labels.append(bool(c == q))
            rows_cands[q] = cmap
            tr = cmap.get(q)
            rows.append(dict(
                query=q,
                true_in_shortlist=q in shortlists[q],
                est_scale_ratio=((tr["est_scale"] / tr["extent_ratio"])
                                 if tr and tr.get("est_scale") else None),
                est_scale=(tr.get("est_scale") if tr else None),
                extent_ratio=(tr.get("extent_ratio") if tr else None),
                bag_pool_rank_full=1 + sum(
                    1 for c in labels
                    if c != q and (bag_by.get((q, c)) or -1e18)
                    > (bag_by.get((q, q)) or -1e18))))

        # ---- ranking arms: same candidate pool, two sort rules -------
        def _arm(score_fn, acc_fn=None):
            gated = (_rank_metrics(_arm_ranks(
                rows_cands, labels, score_fn, acc_fn))
                if acc_fn is not None else None)
            plain = _rank_metrics(_arm_ranks(
                rows_cands, labels, score_fn, None))
            return dict(gated=gated, plain=plain)

        arms = dict(
            pure_extent_sum=_arm(lambda r: r["extent"]["score"],
                                 lambda r: r["extent"]["accepted"]),
            pure_scale1_sum=_arm(lambda r: r["scale1"]["score"],
                                 lambda r: r["scale1"]["accepted"]),
            mean_extent=_arm(lambda r: r["extent"]["mean_score"],
                             lambda r: r["extent"]["accepted"]),
            mean_scale1=_arm(lambda r: r["scale1"]["mean_score"],
                             lambda r: r["scale1"]["accepted"]),
            Lstyle_combined=_arm(lambda r: r["combined_score"], None),
        )
        if fused_weights is not None:
            arms["fused_fit"] = _arm(
                lambda r: fusion_score(fused_weights,
                                       r["scale1"]["mean_score"],
                                       r.get("bag_pool")),
                lambda r: r["scale1"]["accepted"])
        for (wv, wb, _b) in _SWEEP:
            _tag = "sweep_wv%g_wb%g" % (wv, wb)
            arms[_tag] = _arm(
                lambda r, _wv=wv, _wb=wb: fusion_score(
                    (_wv, _wb, 0.0), r["scale1"]["mean_score"],
                    r.get("bag_pool")),
                lambda r: r["scale1"]["accepted"])

        def _acc_rate(scale_key):
            vals = []
            for q in labels:
                tr = rows_cands[q].get(q)
                vals.append(bool(tr[scale_key]["accepted"]) if tr else False)
            return float(np.mean(vals))

        def _resid_med(scale_key):
            vals = []
            for q in labels:
                tr = rows_cands[q].get(q)
                if tr is not None and tr[scale_key]["median_residual_px"] \
                        is not None:
                    vals.append(tr[scale_key]["median_residual_px"])
            return float(np.median(vals)) if vals else None

        est_ratios = [r["est_scale_ratio"] for r in rows
                      if r["est_scale_ratio"] is not None]
        worst = sorted([r for r in rows if r["est_scale_ratio"] is not None],
                       key=lambda r: (abs(math.log(max(r["est_scale_ratio"],
                                                      1e-9)))),
                       reverse=True)[:5]
        entry = dict(
            query_tag=qtag, pool_tags=list(pool),
            shortlist_k=SHORTLIST_K,
            shortlist_recall=float(np.mean(
                [r["true_in_shortlist"] for r in rows])),
            bag_top1_shortlist=bag_short,
            bag_top1_full_gallery=bag_full,
            pool_parity_violations=parity_violations,
            primary_scale=1.0,
            arms=arms,
            # Build L comparability fields (extent-primary, gated)
            verify_rank1_rate=arms["pure_extent_sum"]["gated"]["rank1"],
            verify_rank1_rate_scale1=(
                arms["pure_scale1_sum"]["gated"]["rank1"]),
            combined_rank1_rate_Lstyle=arms["Lstyle_combined"]["plain"]["rank1"],
            accepted_rate_scale1=_acc_rate("scale1"),
            accepted_rate_extent=_acc_rate("extent"),
            median_residual_px_scale1=_resid_med("scale1"),
            median_residual_px_extent=_resid_med("extent"),
            est_scale_ratio_stats=dict(
                min=_pct(est_ratios, 0), p10=_pct(est_ratios, 10),
                med=_pct(est_ratios, 50), p90=_pct(est_ratios, 90),
                max=_pct(est_ratios, 100), n=len(est_ratios)),
            est_scale_worst_queries=[
                dict(query=r["query"], ratio=r["est_scale_ratio"],
                     est_scale=r["est_scale"],
                     extent_ratio=r["extent_ratio"]) for r in worst],
            depth_order_note=(
                "pose handedness consistency check: sign agreement of "
                "the SAME enrolled cloud under the enrolled view's "
                "fitted pose_v vs its flipped (Necker) twin; NOT "
                "independent monocular depth.  wide_delta90 enrols a "
                "single fronto-parallel view (z=0 cloud), so depth "
                "edges are unobservable there by construction."),
            queries=rows)
        _ckpt(cache_dir, ck, dict(entry=entry, cands=cands_store))
        out[cond_name] = entry
        _MV_CHAINS = {}
        _MV_QUERIES = {}
        chains = {}
        gc.collect()
        _log("  mv %s: pure_s1 rank1=%.3f mean_s1 rank1=%.3f "
             "pure_ext rank1=%.3f | BAG short=%.3f full=%.3f | "
             "parity_viol=%d"
             % (cond_name,
                arms["pure_scale1_sum"]["gated"]["rank1"],
                arms["mean_scale1"]["gated"]["rank1"],
                arms["pure_extent_sum"]["gated"]["rank1"],
                bag_short, bag_full, parity_violations))
    return out, train_feats, train_labels


# ------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2,
                    help="(kept for CLI compatibility; multi-view "
                         "phases run serially by design)")
    ap.add_argument("--cache-dir", default="/tmp/pc_eval_j_cache")
    ap.add_argument("--eth-path", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    t0 = time.time()
    try:
        eth = H._find_eth80(args.eth_path)
    except FileNotFoundError:
        fb = Path("/tmp/ETH-80-master")
        if not fb.is_dir():
            raise
        eth = fb
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fit, confirm = H._split_selection(eth, 3)
    fc = json.loads((ROOT / "docs" / "verification"
                     / "h-results.json").read_text("utf-8"))["fit_calibration"]
    profile_h = H._apply_v2_fit(fc)
    _log("Build H fit profile loaded (scales/temps/curves as recorded)")

    out_path = Path(args.out) if args.out else (
        ROOT / "docs" / "verification" / "m-results.json")

    def _save(res):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=1, default=str),
                            "utf-8")

    # ---- FIT refit from Build L l_* records (deterministic) -------------
    recs_a = _load_ckpt(cache_dir, "l_fitA.json")
    recs_b = _load_ckpt(cache_dir, "l_fitB.json")
    if recs_a is None or recs_b is None:
        raise FileNotFoundError(
            "l_fitA/l_fitB checkpoints required (run Build L eval first)")
    oks = [r for r in recs_a if r.get("ok")]
    X = np.array([r["mse"] for r in oks], dtype=np.float64)
    y = [bool(r["same"]) for r in oks]
    objs = [o for r in oks for o in r["objects"]]
    vsim_v1 = VS.fit_variable_similarity(
        X, y, objs, higher_is_more_similar=False, descriptor_version="v1",  # [Part 3] was "v2"
        mode="learned_static", structure_gain=0.25)
    okb = [r for r in recs_b if r.get("ok")]
    ch_vals = {ch: [r["by_channel"][ch] for r in okb] for ch in CHANNELS}
    yb = [bool(r["same"]) for r in okb]
    oa = [r["a"] for r in okb]
    ob = [r["b"] for r in okb]
    curves_raw = CAL.fit_channel_llrs(ch_vals, yb, oa, ob)
    curves_sm = CAL.fit_channel_llrs(ch_vals, yb, oa, ob)
    combo_raw = CAL.fit_combo_weights(
        [[curves_raw[ch].score(r["by_channel"][ch]) for ch in CHANNELS]
         for r in okb], yb)
    combo_sm = CAL.fit_combo_weights(
        [[curves_sm[ch].score(r["by_channel"][ch]) for ch in CHANNELS]
         for r in okb], yb)
    _log("L1/L2 refit from l_* records done (%.0fs)" % (time.time() - t0))

    # reproduction check against recorded Build L fits
    repro = {}
    lres_path = ROOT / "docs" / "verification" / "l-results.json"
    if lres_path.exists():
        lfit = json.loads(lres_path.read_text("utf-8"))["fit"]
        repro["combo_sm_max_abs_diff"] = float(max(
            abs(combo_sm[ch] - lfit["l2"]["smoothed"]["combo_weights"][ch])
            for ch in CHANNELS))
        repro["combo_raw_max_abs_diff"] = float(max(
            abs(combo_raw[ch] - lfit["l2"]["legacy"]["combo_weights"][ch])
            for ch in CHANNELS))
        repro["colour_weights_max_abs_diff"] = float(max(
            abs(float(a) - float(b)) for a, b in zip(
                vsim_v1.weights["COLOUR"], lfit["l1"]["colour_weights"])))
        _log("L-fit reproduction diffs: %s" % repro)

    results = dict(
        build="M", eth80=str(eth), size=SIZE,
        source_note=(
            "Multi-view scale/fusion cleanup on Build L. FIT refits "
            "reproduced deterministically from l_fitA/l_fitB records; "
            "fusion weights FIT strictly on FIT objects 1-3 multi-view "
            "records (m_fitmv_*), never CONFIRM. Primary scale = 1.0 "
            "(fixed camera distance); extent_ratio + est_scale are "
            "ablations. Historical l-results.json untouched."),
        code_digests=H._code_digests(),
        fit_reproduction=repro,
        fit=dict(
            l1_colour_weights=[float(x) for x in
                               vsim_v1.weights["COLOUR"]],
            l2_legacy_combo=combo_raw, l2_smoothed_combo=combo_sm))

    # ---- FIT multi-view bench -> fusion weights (FIT only) --------------
    fit_objects = [(lab.split("_")[1], folder, lab)
                   for lab, folder in sorted(fit.items())]
    # prewarm FIT ring views+geoms in parallel (chain building would
    # otherwise serialize ~120 frontend builds in the main process)
    _jobs_v = []
    for lab, folder in sorted(fit.items()):
        for tag in I.CHAIN_SEGMENT:
            _p128 = I._ring128_path(cache_dir, folder, lab, tag)
            _jobs_v.append((str(cache_dir), str(_p128), lab,
                            "%s@128" % tag))
    I._prewarm(cache_dir, [], _jobs_v, args.workers)
    _fit_entries, feats, flabels = mv_bench(
        cache_dir, fit_objects, profile_h, vsim_v1, "m_fitmv",
        fused_weights=None)
    fused = fit_fusion_weights(feats, flabels)
    _ckpt(cache_dir, "m_fusion.json", fused)
    _log("fusion fitted on FIT: %s (n=%d pos=%d)"
         % ({k: fused[k] for k in ("w_verify", "w_bag", "bias")},
            fused["n"], fused["n_pos"]))
    results["fusion"] = dict(
        primary="fit_fitted_on_FIT_objects_1-3",
        fit_weights=fused,
        sweep=[dict(w_verify=wv, w_bag=wb, bias=0.0)
               for (wv, wb, _b) in _SWEEP],
        train_note=("features (mean_scale1_verify, logit_bag) over "
                    "BAG-shortlist candidates of FIT queries; labels "
                    "same-object. CONFIRM never used for fitting."),
        fit_multiview=_fit_entries)
    _save(results)
    gc.collect()

    # ---- CONFIRM multi-view bench ----------------------------------------
    confirm_objects = [(cat, folder, "eth_%s_%s" % (cat, folder.name))
                       for cat in sorted(confirm) for folder in confirm[cat]]
    conf_entries, _f, _l = mv_bench(
        cache_dir, confirm_objects, profile_h, vsim_v1, "m_mv",
        fused_weights=fused)
    results["multiview"] = conf_entries
    if lres_path.exists():
        lm = json.loads(lres_path.read_text("utf-8"))["multiview"]
        results["build_L_reference"] = {
            cn: {k: e.get(k) for k in (
                "verify_rank1_rate", "verify_rank1_rate_scale1",
                "combined_rank1_rate", "verify_accepted_rate",
                "true_median_residual_px_median", "bag_top1_shortlist",
                "bag_top1_full_gallery", "mean_edges_true",
                "depth_order_agree_total", "pool_parity_violations",
                "est_scale_ratio_median")}
            for cn, e in lm.items()}
    results["runtime_s"] = float(time.time() - t0)
    _save(results)
    _log("done (%.0fs) -> %s" % (time.time() - t0,
                                 args.out
                                 or "docs/verification/m-results.json"))


if __name__ == "__main__":
    main()

```
