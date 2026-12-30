### `scripts/pc_eval_build_j.py:1-712`

```python
"""Build J evaluation: Part 1 fixes (J0) then four-layer variable
similarity chain J1(+L1) -> J2(+L2) -> J3(+L3) -> J4(+L4), always vs BAG.

Reuses the Build H/I machinery (split, variants, chaining, shortlist)
with the J cache at /tmp/pc_eval_j_cache.  The Build H FIT calibration
(scales/temps/coverage+dustbin LLR curves) is loaded EXACTLY as recorded
in docs/verification/h-results.json fit_calibration -- the same profile
Build I ran with -- so J0 warm is directly comparable to Build I Step 6
(0.667) before Part 1A disposition is applied (reported as ablations
from stored terms either way).

Conditions (H semantics): query = base view of each CONFIRM object
(24 labels, cats 1-8 x objects 4-6); candidates = the condition variant
of every CONFIRM object.  rot90 = H "inplane" (true in-plane rotation);
warm candidates are places-only ViewGraphs (Build I Step 6 isolation);
rot90/oop candidates are full views with channel geometries.

Arms (cumulative chain, all from stored per-pair terms):
  BAG     descriptor baseline (always reported)
  J0      Build I legacy match_pair (llr_profile, no vsim) = Part 1 fixes
  J0nc    J0 with the coverage-LLR term removed (coverage_base)
  J1      +L1 v2 variable similarity (learned_static) in match_pair
  J2      +L2 per-channel LLR curves + combo weights (post-hoc fusion)
  J3      +L3 candidate's own enrollment channel weights (model_prior)
  J4      +L4 condition confidence (reliability x knob scales x cohort
          signed-LLR agreement) -- the unified single-multiplication sum
Step 3 (multi-view verification, J0 level): held-out interpolation
045-000 and wide-baseline 090-000 with enrolled-view selection by BAG
(leave-query-view-out) + live cloud depth-order edges, vs the Build I
single-ref-view protocol (recomputed internally + recorded constants).
"""
from __future__ import annotations

import argparse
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
    """H._match_pair semantics + optional vsim/diagnostics (the H
    helper does not accept those kwargs)."""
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
    lab = (la, lb)
    if res is None:
        return dict(ok=False, a=la, b=lb, va=va, vb=vb, same=bool(same))
    out = _terms_of(res, ga, gb)
    sc = res["scores"]
    mse = sc.get("feature_mse") or {}
    row = []
    for ch in CHANNELS:
        row.extend(float(x) for x in mse.get(ch, []))
    out.update(a=la, b=lb, va=va, vb=vb, same=bool(same),
               objects=list(lab), mse=row)
    return out


def _pool(fn, tasks, workers):
    if workers and int(workers) > 1 and len(tasks) > 1 \
            and mp.get_start_method() == "fork":
        with mp.Pool(processes=int(workers)) as pool:
            return pool.map(fn, list(tasks), chunksize=4)
    return [fn(t) for t in tasks]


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


# ------------------------------------------------------------------ arms
def _arm_scores(recs_by_qc, labels, curves, combo, priors, conf_by_q):
    """Post-hoc fusions J2/J3/J4 from stored terms (pass-B records)."""
    def llr_of(rec):
        return {ch: float(curves[ch].score(rec["by_channel"][ch]))
                for ch in CHANNELS}

    def fused(q, c, mode):
        rec = recs_by_qc.get((q, c))
        if not rec or not rec.get("ok"):
            return None
        ll = llr_of(rec)
        total = 0.0
        for ch in rec["fuse"]:
            w = float(combo.get(ch, 1.0))
            if mode in ("J3", "J4"):
                w *= float((priors or {}).get(c, {}).get(ch, 1.0))
            if mode == "J4":
                w *= float((conf_by_q or {}).get(q, {}).get(ch, 1.0))
            total += w * ll[ch]
        return 1.0 / (1.0 + math.exp(-max(min(total, 60.0), -60.0)))

    out = {}
    for mode in ("J2", "J3", "J4"):
        out[mode] = _top1(labels, lambda q, c, m=mode: fused(q, c, m))
    # cohort LLR rows per query (for the J4 agreement diagnostic)
    cohort = {}
    for q in labels:
        rows = []
        for c in labels:
            rec = recs_by_qc.get((q, c))
            if rec and rec.get("ok"):
                rows.append(llr_of(rec))
        cohort[q] = rows
    return out, cohort


# ----------------------------------------------------------------- Step 3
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


def _verify_mv(chain, query_vg, profile, exclude_tags, mode):
    """Multi-view (mode='mv') or single-ref (mode='ref') verification."""
    if not chain.get("cloud"):
        return None, {}
    q_pm = I._pm(query_vg)
    if mode == "ref":
        tags = [I.REF_TAG] if I.REF_TAG not in exclude_tags else \
            [t for t in I.CHAIN_SEGMENT if t not in exclude_tags][:1]
    else:
        tags = [t for t in I.CHAIN_SEGMENT
                if t not in exclude_tags and t in chain["views"]]
    if not tags:
        return None, {}
    chosen = max(tags, key=lambda t: EV.bag_score(
        I._pm(chain["views"][t]), q_pm))
    vg = chain["views"][chosen]
    res = H._match_pair(vg, query_vg, llr_profile=profile)
    if res is None:
        return None, dict(chosen_tag=chosen)
    align = res["alignment"]
    amap = {p.place_id: p.anchor for p in q_pm.places}
    corr = {}
    for pid, qpid in dict(align.pairs).items():
        root = chain["membership"].get(pid)
        if root is not None and root not in corr \
                and root in chain["cloud"] and qpid in amap:
            corr[root] = amap[qpid]
    assert all(k in chain["cloud"] for k in corr)
    ref_pm = I._pm(chain["views"][I.REF_TAG])
    edges = []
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
    if mode == "mv":
        edges = V3.cloud_depth_order_edges(
            chain["cloud"], _knn_pin_pairs(chain, chosen), pose=pose_v,
            min_dz=1.0)
    scale = float(q_pm.extent) / float(ref_pm.extent)
    vr = V3.verify_cloud(
        chain["cloud"], corr, scale=scale,
        visibility_radius_px=float(q_pm.extent) / 32.0,
        dustbin_llr=profile.dustbin,
        depth_order_edges=edges, accept_median_px=3.0)
    info = dict(chosen_tag=chosen, n_corr=len(corr), n_edges=len(edges),
                depth_order=list(vr.depth_order),
                flipped_depth_order=list(vr.flipped_depth_order),
                pose_from_enrolled=pose_v is not None)
    return vr, info


def step3_mv(cache_dir, eth, confirm, cats, profile):
    _log("Step 3 (J): multi-view verification arms")
    objects = [(cat, folder, "eth_%s_%s" % (cat, folder.name))
               for cat in cats for folder in confirm[cat]]
    summaries = {}
    for cat, folder, label in objects:
        pm = I._load_ring(cache_dir, folder, label, I.REF_TAG, geoms=False)
        summaries[label] = (pm,) + I._view_summary(pm)

    def shortlist(query_pm, k=8):
        sig, mask = I._view_summary(query_pm)
        ranked = sorted(objects, key=lambda o: I._summary_distance(
            sig, mask, summaries[o[2]][1], summaries[o[2]][2]))
        return [o[2] for o in ranked[:k]]

    held = {label: I._chain_object(
        cache_dir, folder, label, profile,
        segment=I.CHAIN_SEGMENT,
        exclude_tags=frozenset({I.HELD_OUT_TAG}))
        for cat, folder, label in objects}
    full = {label: I._chain_object(
        cache_dir, folder, label, profile, segment=I.CHAIN_SEGMENT)
        for cat, folder, label in objects}

    def run_arm(chain_map, query_tag, exclude, mode):
        rows = []
        for cat, folder, label in objects:
            query_vg = chain_map[label]["views"][query_tag]
            cand = shortlist(I._pm(query_vg))
            results, infos = {}, {}
            for clab in cand:
                vr, info = _verify_mv(chain_map[clab], query_vg, profile,
                                      exclude, mode)
                if vr is not None:
                    results[clab] = vr
                    infos[clab] = info
            ranked = sorted(results, key=lambda c: (
                not results[c].accepted, -results[c].score))
            tr = results.get(label)
            ti = infos.get(label, {})
            rows.append(dict(
                query=label, mode=mode,
                true_object_rank=(ranked.index(label) + 1)
                if label in ranked else None,
                true_accepted=(bool(tr.accepted) if tr else None),
                true_median_residual_px=(tr.median_residual_px
                                         if tr else None),
                chosen_tag_true=ti.get("chosen_tag"),
                n_edges_true=ti.get("n_edges"),
                depth_order_true=ti.get("depth_order"),
                flipped_depth_order_true=ti.get("flipped_depth_order")))
        return rows

    out = {}
    for arm_name, chain_map, qtag, exclude in (
            ("interpolation", held, I.HELD_OUT_TAG,
             frozenset({I.HELD_OUT_TAG})),
            ("wide_baseline", full, I.WIDE_QUERY_TAG,
             frozenset({I.WIDE_QUERY_TAG}))):
        entry = {}
        for mode in ("ref", "mv"):
            rows = run_arm(chain_map, qtag, exclude, mode)
            entry[mode] = dict(
                queries=rows,
                rank1_rate=float(np.mean(
                    [r["true_object_rank"] == 1 for r in rows])),
                accepted_rate=float(np.mean(
                    [bool(r["true_accepted"]) for r in rows])),
                mean_edges=float(np.mean(
                    [r["n_edges_true"] or 0 for r in rows])),
                depth_order_agree_total=[
                    int(sum((r["depth_order_true"] or [0, 0])[0]
                            for r in rows)),
                    int(sum((r["depth_order_true"] or [0, 0])[1]
                            for r in rows))],
                flipped_agree_total=[
                    int(sum((r["flipped_depth_order_true"] or [0, 0])[0]
                            for r in rows)),
                    int(sum((r["flipped_depth_order_true"] or [0, 0])[1]
                            for r in rows))])
        out[arm_name] = entry
        _log("  %s ref rank1=%.3f acc=%.3f | mv rank1=%.3f acc=%.3f "
             "edges=%.1f" % (arm_name,
                             entry["ref"]["rank1_rate"],
                             entry["ref"]["accepted_rate"],
                             entry["mv"]["rank1_rate"],
                             entry["mv"]["accepted_rate"],
                             entry["mv"]["mean_edges"]))
    out["build_i_recorded"] = dict(
        interpolation=dict(rank1_rate=3 / 9, accepted_rate=2 / 9),
        wide_baseline=dict(bag_top1_accuracy=5 / 9,
                           verify_top1_accuracy=3 / 9))
    return out


# ------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache-dir", default="/tmp/pc_eval_j_cache")
    ap.add_argument("--eth-path", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-step3", action="store_true")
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
        build="J", eth80=str(eth), size=SIZE,
        source_note=("FIT objects 1-3 (L1/L2 fits), CONFIRM objects 4-6 "
                     "per category (24 labels, cats 1-8); maps/ excluded. "
                     "H-fit profile loaded from h-results.json verbatim."),
        code_digests=H._code_digests())

    def _save():
        out_path = Path(args.out) if args.out else (
            ROOT / "docs" / "verification" / "j-results.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=1, default=str),
                            "utf-8")

    # ---- FIT views (places-only; lam=0 camera-free fitting) -------------
    fit_views = {}
    _fj = []
    for lab, folder in sorted(fit.items()):
        cat = lab.split("_")[1]
        for vn in ("base", "oop", "inplane"):
            pth, _ = H._variant_image(eth, cat, folder, vn, SIZE, cache_dir)
            _fj.append((str(cache_dir), str(pth), lab, vn))
    I._prewarm(cache_dir, _fj, [], args.workers)
    for lab, folder in sorted(fit.items()):
        cat = lab.split("_")[1]
        for vn in ("base", "oop", "inplane"):
            pth, _ = H._variant_image(eth, cat, folder, vn, SIZE, cache_dir)
            pm = H.load_or_build_places(cache_dir, pth, lab, vn, size=SIZE,
                                        descriptor_version="v1")  # [Part 3] was "v2"
            fit_views[(lab, vn)] = ViewGraph(pm, None)
    _log("FIT views ready (%.0fs)" % (time.time() - t0))

    # ---- L1 fit (pass A FIT scoring) ------------------------------------
    recs_a = _fit_pass(cache_dir, fit_views, profile_h, None, False,
                       args.workers, "j_fitA.json")
    oks = [r for r in recs_a if r.get("ok")]
    X = np.array([r["mse"] for r in oks], dtype=np.float64)
    y = [bool(r["same"]) for r in oks]
    objs = [o for r in oks for o in r["objects"]]
    vsim_v1 = VS.fit_variable_similarity(
        X, y, objs, higher_is_more_similar=False, descriptor_version="v1",  # [Part 3] was "v2"
        mode="learned_static", structure_gain=0.25)
    _log("L1 fitted: n=%d pos=%d neg=%d (%.0fs)"
         % (len(oks), sum(y), len(y) - sum(y), time.time() - t0))

    # ---- L2 fit (pass B FIT scoring under L1) ----------------------------
    recs_b = _fit_pass(cache_dir, fit_views, profile_h, vsim_v1, True,
                       args.workers, "j_fitB.json")
    okb = [r for r in recs_b if r.get("ok")]
    ch_vals = {ch: [r["by_channel"][ch] for r in okb] for ch in CHANNELS}
    yb = [bool(r["same"]) for r in okb]
    oa = [r["a"] for r in okb]
    ob = [r["b"] for r in okb]
    curves = CAL.fit_channel_llrs(ch_vals, yb, oa, ob)
    llr_mat = [[curves[ch].score(r["by_channel"][ch]) for ch in CHANNELS]
               for r in okb]
    combo = CAL.fit_combo_weights(llr_mat, yb)
    profile_j = CAL.CalibratedLLRProfile(
        profile_h.coverage, profile_h.dustbin, channels=curves,
        combo_weights=combo)
    # BOUNDARY<->SURFACE corr on same-category diff-object FIT pairs
    hn = [r for r in okb if not r["same"]
          and r["a"].split("_")[1] == r["b"].split("_")[1]]
    bs_b = [r["by_channel"]["BOUNDARY"] for r in hn]
    bs_s = [r["by_channel"]["SURFACE"] for r in hn]
    bs_corr = float(np.corrcoef(bs_b, bs_s)[0, 1]) if len(hn) > 2 else None
    results["fit"] = dict(
        n_pairs_passA=len(oks), n_pairs_passB=len(okb),
        l1=dict(descriptor_version=vsim_v1.descriptor_version,
                mode=vsim_v1.mode,
                weight_range={ch: [min(vsim_v1.weights[ch]),
                                   max(vsim_v1.weights[ch])]
                              for ch in CHANNELS}),
        l2=dict(combo_weights=combo,
                curve_max_abs={ch: curves[ch].max_abs for ch in CHANNELS},
                boundary_surface_corr_samecat_fit=bs_corr,
                n_hardneg_samecat=len(hn)))
    _save()
    _log("L2 fitted: combo=%s B<->S corr=%.3f (%.0fs)"
         % ({k: round(v, 3) for k, v in combo.items()},
            bs_corr if bs_corr is not None else float("nan"),
            time.time() - t0))

    # ---- CONFIRM views ----------------------------------------------------
    labels24 = []
    folder_of = {}
    jobs_p, jobs_v = [], []
    for cat in sorted(confirm):
        for folder in confirm[cat]:
            lab = "eth_%s_%s" % (cat, folder.name)
            labels24.append(lab)
            folder_of[lab] = (cat, folder)
            for vn, dest in (("base", jobs_v), ("oop", jobs_v),
                             ("inplane", jobs_v), ("warm", jobs_p)):
                pth, _ = H._variant_image(eth, cat, folder, vn, SIZE,
                                          cache_dir)
                dest.append((str(cache_dir), str(pth), lab, vn))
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

    # query reliabilities (base views) + knob scales for J4
    rel_by_q = {}
    for lab in labels24:
        vg = views[(lab, "base")]
        rel_by_q[lab] = dict(QW.query_self_weights(
            vg.places, vg.channels).reliability)
    knob_by_q = {}
    for lab in labels24:
        dec = BK.decide_channel_scales(rel_by_q[lab], params=vsim_v1)
        knob_by_q[lab] = {ch: float(d.scale) for ch, d in dec.items()}

    # ---- L3 enrollment weights -------------------------------------------
    priors = {}
    for lab in labels24:
        cat, _f = folder_of[lab]
        priors[lab] = PL.StoredObject(
            lab, tuple(views[(lab, v)]
                       for v in ("base", "oop", "inplane")),
            category=cat)
    model_priors = {}
    for lab in labels24:
        negs = [priors[o] for o in labels24 if o != lab]
        fitted = PL.fit_stored_object_weights(
            priors[lab], negs, scorer=PL._by_channel_scorer,
            max_neg_pairs=24)
        model_priors[lab] = dict(fitted.channel_weights)
    results["l3_priors"] = model_priors
    _log("L3 enrollment done (%.0fs)" % (time.time() - t0))
    _save()

    # ---- condition arms ---------------------------------------------------
    global _WV, _WP, _WV2
    _WV = views
    _WP = profile_h
    _WV2 = vsim_v1
    arms_out = {}
    diag_out = {}
    for cond_name, variant in CONDITIONS:
        entry = {}
        for mode_name, use_vsim in (("A", False), ("B", True)):
            ck = "j_recs_%s_%s.json" % (cond_name, mode_name)
            recs = _load_ckpt(cache_dir, ck)
            if recs is None:
                tasks = [(q, "base", c, variant, use_vsim)
                         for q in labels24 for c in labels24]
                recs = _pool(_score_arm, tasks, args.workers)
                _ckpt(cache_dir, ck, recs)
            by_qc = {(r.get("a"), r.get("b")): r for r in recs}

            def sc(q, c, key, by=by_qc):
                r = by.get((q, c))
                return float(r[key]) if r and r.get("ok") else None

            entry["BAG_" + mode_name] = _top1(
                labels24, lambda q, c: sc(q, c, "bag"))
            if mode_name == "A":
                entry["J0_combined"] = _top1(
                    labels24, lambda q, c: sc(q, c, "combined"))
                entry["J0_no_coverage"] = _top1(
                    labels24, lambda q, c: sc(q, c, "coverage_base"))
                entry["J0_eq_by_channel"] = _top1(
                    labels24, lambda q, c: (
                        float(np.mean([v for v in
                                       by_qc[(q, c)]["by_channel"].values()]))
                        if by_qc.get((q, c), {}).get("ok") else None))
                for ch in CHANNELS:
                    entry["A_" + ch] = _top1(
                        labels24,
                        lambda q, c, ch=ch: (
                            float(by_qc[(q, c)]["by_channel"][ch])
                            if by_qc.get((q, c), {}).get("ok") else None))
            else:
                entry["J1_combined"] = _top1(
                    labels24, lambda q, c: sc(q, c, "combined"))
                entry["J1_no_coverage"] = _top1(
                    labels24, lambda q, c: sc(q, c, "coverage_base"))
                # J4 confidences need cohort LLRs from this pass first
                _tmp, cohort_tmp = _arm_scores(by_qc, labels24, curves,
                                               combo, model_priors, None)
                conf_by_q = {}
                for q in labels24:
                    conf_by_q[q] = QW.condition_confidence(
                        rel_by_q[q], cohort_llrs=cohort_tmp[q],
                        knob_scales=knob_by_q[q])
                fused, cohort = _arm_scores(by_qc, labels24, curves, combo,
                                            model_priors, conf_by_q)
                entry.update(fused)
                # warm agreement-suppression diagnostic (real LLRs)
                if cond_name == "warm":
                    cm = {ch: float(np.mean([conf_by_q[q][ch]
                                             for q in labels24]))
                          for ch in CHANNELS}
                    cm0 = {ch: float(np.mean([
                        QW.condition_confidence(rel_by_q[q])[ch]
                        for q in labels24])) for ch in CHANNELS}
                    diag_out["warm_condition_confidence"] = dict(
                        with_cohort_agreement=cm,
                        reliability_only=cm0,
                        colour_suppressed_queries=int(sum(
                            1 for q in labels24
                            if conf_by_q[q]["COLOUR"]
                            < 0.1 * max(conf_by_q[q]["BOUNDARY"], 1e-9))))
        arms_out[cond_name] = entry
        _log("cond %s: BAG=%.3f J0=%.3f J0nc=%.3f J1=%.3f J2=%.3f J3=%.3f "
             "J4=%.3f (%.0fs)" % (
                 cond_name, entry["BAG_A"], entry["J0_combined"],
                 entry["J0_no_coverage"], entry["J1_combined"],
                 entry["J2"], entry["J3"], entry["J4"],
                 time.time() - t0))
        results["arms"] = arms_out
        results["diagnostics"] = diag_out
        _save()

    # ---- Step 3 multi-view verification -----------------------------------
    if not args.skip_step3:
        results["step3_mv"] = step3_mv(cache_dir, eth, confirm,
                                       ["1", "2", "3"], profile_h)
        _save()

    results["runtime_s"] = float(time.time() - t0)
    _save()
    _log("done (%.0fs) -> %s" % (time.time() - t0,
                                 args.out or "docs/verification/j-results.json"))


if __name__ == "__main__":
    main()

```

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
