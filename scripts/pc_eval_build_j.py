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
        dustbin_llr=profile.dustbin, visibility_dustbin=True,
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
