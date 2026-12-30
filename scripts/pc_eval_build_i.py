"""Build I evaluation (Steps 0-6).  Run:

    .venv/bin/python scripts/pc_eval_build_i.py [--workers 2]

Reuses the Build H harness helpers (pools, cache, profile) by import so
the split (FIT 1-3 / CONFIRM 4-6 per category), image variants and the
v2 calibration are identical to Build H.  Writes
``docs/verification/i-results.json``.

Arms (reported separately, never blended):
  Step 0  Arm D re-verification (pose-known oracle, oop) post leak-fix,
          plus a hard ``pairs subseteq allowed`` check on positive pairs.
  Step 1  summary_sig shortlist Recall@1/3/5/8 on CONFIRM ring views.
  Step 2  canonical-frame chaining over adjacent ~22deg orbit pairs:
          rigidity-residual distribution, fused-pin counts, adjacent
          orbit_depth observable_frac vs Build G blind-90deg 0.053.
  Step 3  coarse-to-fine verification: (a) held-out intermediate angle
          (090-045) interpolation; (b) wide-baseline (090-090 query vs
          090-000 gallery) BAG head-to-head.  Reported separately.
  Step 4  two-tier scrambled-parts controls (descriptor-level anchor
          permutation; image-level patch permutation, features
          re-measured by a full placemap build): BAG vs 3D separately.
  Step 5  measured rigidity floor (Step 2 p99) for the dorsal hook.
  Step 6  isolated warm corruption-aware weighting (cohort
          query_weights): equal / standard / agreement_scaled fused
          top-1 vs COMBINED / STRUCTURE / COLOUR / BAG.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "pc_eval_build_h", ROOT / "scripts" / "pc_eval_build_h.py")
H = importlib.util.module_from_spec(_spec)
sys.modules["pc_eval_build_h"] = H   # so fork-pool pickling finds _score_one
_spec.loader.exec_module(H)

from matching.m70 import bundle3d as B3D                 # noqa: E402
from matching.m70 import correspondence as COR           # noqa: E402
from matching.m70 import dorsal as D                     # noqa: E402
from matching.m70 import evaluation as EV                # noqa: E402
from matching.m70 import placemap as PM                  # noqa: E402
from matching.m70 import verify3d as V                   # noqa: E402
from matching.m70.query_weighting import query_weights   # noqa: E402
from matching.m70.placemap_v2_precompute import PLACE_MIN

CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")
RING_VIEWS = ["090-%03d" % a for a in
              (0, 22, 45, 68, 90, 112, 135, 158, 180, 202, 225, 248, 270,
               292, 315, 338)]
CHAIN_SEGMENT = ["000-000", "022-000", "045-000", "068-000", "090-000"]
# ^ azimuth-0 meridian, adjacent ~22deg elevation steps (parallax sin~0.37).
# Elevation-90 azimuth steps are roll-only under bundle3d._camera
# (sin_angle ~ 0, orbit_depth can never observe) -- not a usable orbit.
REF_TAG = CHAIN_SEGMENT[0]
HELD_OUT_TAG = "045-000"
WIDE_QUERY_TAG = "090-000"
GALLERY_TAGS = ["000-000", "022-000", "045-000", "068-000", "090-000",
                "022-090", "045-090", "068-090",
                "022-180", "045-180", "068-180",
                "035-045", "035-135"]
# ^ 13 hemisphere-spanning views/object (meridian + azimuth-90/180 columns
# + elevation-35 pair).  Trimmed from 24 for cold-build cost; documented.
PHASE_OOP = ("000-000", "090-022")       # Build H Arm D pose-known oracle pair


def _log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def _pm(vg):
    """ViewGraph -> its PlaceMap (PlaceMaps pass through)."""
    return vg if hasattr(vg, "readouts") else vg.places


# --------------------------------------------------------------------- views
def _ring_path(folder: Path, tag: str) -> Path:
    hits = sorted(folder.glob("-%s.png" % tag)) or sorted(
        folder.glob("*%s.png" % tag))
    if not hits:
        raise FileNotFoundError("no %s view in %s" % (tag, folder))
    return hits[0]


def _load_ring(cache_dir, folder, label, tag, *, geoms):
    """Ring views at 128x128 (the Build H/G working scale: orbit_depth's
    sigma_px / max_rigidity_px gates are tuned there; native 256px builds
    are ~100x slower and trip the 3px rigidity gate -> zero pins)."""
    img_dir = Path(cache_dir) / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    f128 = img_dir / ("%s_%s@128_128x128.png" % (label, tag))
    if not f128.exists():
        from PIL import Image
        with Image.open(_ring_path(folder, tag)) as im:
            Image.fromarray(
                np.asarray(im.convert("RGB").resize((128, 128)))).save(f128)
    variant = "%s@128" % tag
    if geoms:
        return H.load_or_build_view(cache_dir, f128, label, variant,
                                    size=128, descriptor_version="v1")  # [Part 3] was "v2"
    return H.load_or_build_places(cache_dir, f128, label, variant, size=128,
                                  descriptor_version="v1")  # [Part 3] was "v2"


def _view_summary(pm):
    """View-level summary_sig: per-slot mean of pin summary mean/stds over
    slots available in >= half the pins (retrieval-only, Step 1)."""
    sigs, masks = [], []
    for r in pm.readouts:
        avail = tuple(not (ch == "COLOUR" and r.colour[7] > 0.5)
                      for ch in CHANNELS)
        sig = []
        for ch, ok in zip(CHANNELS, avail):
            v = getattr(r, ch.lower())
            sig.extend((float(np.mean(v)), float(np.std(v))) if ok
                       else (0.0, 0.0))
        sigs.append(sig)
        masks.append(avail)
    sigs = np.asarray(sigs, dtype=float)
    masks = np.asarray(masks, dtype=bool)
    out = np.zeros(8)
    for c in range(4):
        rows = masks[:, c]
        if rows.mean() >= 0.5:
            out[2 * c:2 * c + 2] = sigs[rows][:, 2 * c:2 * c + 2].mean(axis=0)
    return out, tuple(bool((masks[:, c].mean() >= 0.5)) for c in range(4))


def _summary_distance(sa, ma, sb, mb):
    dims = []
    for c in range(4):
        if ma[c] and mb[c]:
            dims.extend((2 * c, 2 * c + 1))
    if not dims:
        return math.inf
    d = np.asarray(sa)[dims] - np.asarray(sb)[dims]
    return float(np.sqrt(np.mean(d ** 2)))


# ------------------------------------------------------------------- Step 0
def step0_arm_d(cache_dir, views, confirm, profile, workers):
    _log("Step 0: Arm D re-verification (pose-known oracle, oop)")
    out, recs = H.evaluate_top1(
        views, confirm, profile=profile, workers=workers, warp=True,
        conditions=("oop",), query_weighting=True, pose_known=True)
    cond = out["conditions"]["oop"]
    pos = [r for r in recs if r.get("relation") == "same_instance"
           and r.get("ok")]
    orbit_fracs = [r["orbit"]["observable_frac"] for r in pos
                   if r.get("orbit") is not None]
    vote_conf = [r["vote_conflict"] for r in pos
                 if r.get("vote_conflict") is not None]
    violations, checked = 0, 0
    for r in pos:
        lab = r["q"]
        ga, gb = views[(lab, "base")], views[(lab, "oop")]
        res = H._match_pair(ga, gb, llr_profile=profile, local_warp=True,
                               query_weighting=True,
                               pose_known_views=PHASE_OOP)
        if res is None:
            continue
        allowed = B3D.filter_candidates(_pm(ga), _pm(gb), *PHASE_OOP,
                                        width_extent_frac=0.2)
        checked += 1
        for qa, qb in dict(res["alignment"].pairs).items():
            if qb not in allowed.get(qa, ()):
                violations += 1
    _log("Step 0: Arm D COMBINED top1=%.3f orbit=%.3f subset violations=%d/%d"
         % (cond["COMBINED"]["top1_accuracy"],
            float(np.mean(orbit_fracs)) if orbit_fracs else -1, violations,
            checked))
    return dict(
        arm_d_post_fix={m: cond[m] for m in ("COMBINED", "BAG")},
        orbit_depth_observable_frac_mean=(
            cond["_pairs"]["orbit_observable_frac_pos_mean"]),
        orbit_depth_observable_frac_per_query=orbit_fracs,
        vote_conflict_mean=cond["_pairs"]["vote_conflict_pos_mean"],
        pairs_subset_violations=violations,
        pairs_subset_pairs_checked=checked,
        build_h_pre_fix=dict(top1_combined=0.292,
                             orbit_observable_frac=0.153,
                             vote_conflict_pos=0.333),
        note=("Build H Arm D numbers were computed WITH the Step 0 leak "
              "(finite-0.0 masked features inside _refine); deltas here "
              "are leak-fix effects, not matcher changes."))


# ------------------------------------------------------------------- Step 1
def step1_recall(cache_dir, eth, confirm, cats):
    _log("Step 1: summary_sig shortlist recall on CONFIRM ring views")
    gallery = []
    for cat in cats:
        for folder in confirm[cat]:
            label = "eth_%s_%s" % (cat, folder.name)
            for tag in GALLERY_TAGS:
                try:
                    pm = _load_ring(cache_dir, folder, label, tag,
                                    geoms=False)
                except FileNotFoundError:
                    continue
                sig, mask = _view_summary(pm)
                gallery.append((label, tag, sig, mask))
    hits = {k: [] for k in (1, 3, 5, 8)}
    first_rank = []
    for i, (lab, tag, sig, mask) in enumerate(gallery):
        dists = sorted(
            ((_summary_distance(sig, mask, g[2], g[3]), j)
             for j, g in enumerate(gallery) if j != i))
        rank = next((r + 1 for r, (_, j) in enumerate(dists)
                     if gallery[j][0] == lab), None)
        first_rank.append(rank if rank is not None else len(dists) + 1)
        for k in hits:
            hits[k].append(1.0 if (rank is not None and rank <= k) else 0.0)
    out = dict(gallery_views=len(gallery),
               objects=sorted({g[0] for g in gallery}),
               views_per_object=len(GALLERY_TAGS),
               recall_at={("K%d" % k): float(np.mean(v))
                          for k, v in hits.items()},
               mean_first_hit_rank=float(np.mean(first_rank)),
               median_first_hit_rank=float(np.median(first_rank)))
    _log("Step 1: recall=%s mean_rank=%.2f" % (out["recall_at"],
                                               out["mean_first_hit_rank"]))
    return out


# ------------------------------------------------------------------- Step 2
class _UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        p = self.parent.setdefault(x, x)
        if p != x:
            self.parent[x] = p = self.find(p)
        return p

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _chain_object(cache_dir, folder, label, profile, *, segment,
                  exclude_tags=frozenset()):
    """Canonical-frame cloud for one object from adjacent orbit pairs
    (pose-known gallery construction).  Returns cloud keyed by pin root,
    place->root membership, rigidity residuals, camera-free adjacent
    orbit_depth observable fractions."""
    views = {tag: _load_ring(cache_dir, folder, label, tag, geoms=True)
             for tag in segment}
    ref = segment[0]
    uf = _UnionFind()
    raw_obs: List[Tuple[str, str, Any]] = []   # (place_id, tag, observation)
    residuals: List[float] = []
    orbit_fracs_cf: List[float] = []
    pairs = [(segment[i], segment[i + 1]) for i in range(len(segment) - 1)]
    for va, vb in pairs:
        if va in exclude_tags or vb in exclude_tags:
            continue
        ga, gb = views[va], views[vb]
        ma, mb = _pm(ga), _pm(gb)
        res = H._match_pair(ga, gb, llr_profile=profile,
                               pose_known_views=(va, vb))
        if res is None:
            continue
        align = res["alignment"]
        for a, b in dict(align.pairs).items():
            uf.union(a, b)
        rev = SimpleNamespace(
            pairs={b: a for a, b in dict(align.pairs).items()})
        for mx, my, al, vx, vy in ((ma, mb, align, va, vb),
                                   (mb, ma, rev, vb, va)):
            _lifted, depths, _meta = D.orbit_depth(mx, my, al, vx, vy)
            pmap = {p.place_id: p for p in mx.places}
            for dep in depths:
                if dep.reason in ("ok", "high_rigidity_residual"):
                    residuals.append(float(dep.rigidity_err))
                if not dep.observable:
                    continue
                place = pmap[dep.place_id]
                obs = B3D.reframe_depth(dep, place.anchor, mx.centroid,
                                        vx, ref)
                raw_obs.append((dep.place_id, "aux:%s/%s" % (va, vb), obs))
    for va, vb in pairs:
        if va in exclude_tags or vb in exclude_tags:
            continue
        ga, gb = views[va], views[vb]
        res_cf = H._match_pair(ga, gb, llr_profile=profile,
                                  orbit_views=(va, vb))
        if res_cf is not None and res_cf.get("orbit_depth") is not None:
            orbit_fracs_cf.append(
                float(res_cf["orbit_depth"]["observable_frac"]))
    obs_by_pin: Dict[str, List[Tuple[str, Any]]] = {}
    for pid, tag, obs in raw_obs:
        root = uf.find(pid)
        # fuse_depths requires ONE place_id per call: pin-level fusion
        # rewrites source place ids to the pin root (documented).
        obs_by_pin.setdefault(root, []).append(
            (tag, replace(obs, place_id=root)))
    membership = {pid: uf.find(pid) for pid in uf.parent}
    cloud: Dict[str, tuple] = {}
    fused_ok = 0
    for pin, obs_list in obs_by_pin.items():
        fused = B3D.fuse_depths(obs_list, overlap_inflation=math.sqrt(2.0))
        if fused.observable:
            fused_ok += 1
        #: [Build O] information-form fusion over the reframed
        #: observations (full cov_ref weighting; clean fallbacks
        #: inside) -- replaces the unweighted point mean.
        cloud[pin] = B3D.fuse_chained_points([o for _t, o in obs_list])[0]
    return dict(views=views, cloud=cloud, membership=membership,
                residuals=residuals, orbit_fracs_cf=orbit_fracs_cf,
                n_pins=len(obs_by_pin), n_fused_observable=fused_ok,
                ref=ref)


def step2_chaining(cache_dir, eth, confirm, cats, profile):
    _log("Step 2: canonical-frame chaining (adjacent ~22deg pairs)")
    all_res, all_frac, per_object, chains = [], [], {}, {}
    for cat in cats:
        for folder in confirm[cat]:
            label = "eth_%s_%s" % (cat, folder.name)
            ch = _chain_object(cache_dir, folder, label, profile,
                               segment=CHAIN_SEGMENT)
            chains[label] = ch
            all_res.extend(ch["residuals"])
            all_frac.extend(ch["orbit_fracs_cf"])
            per_object[label] = dict(
                n_pins=ch["n_pins"],
                n_fused_observable=ch["n_fused_observable"],
                n_rigidity_residuals=len(ch["residuals"]),
                orbit_frac_cf_mean=(float(np.mean(ch["orbit_fracs_cf"]))
                                    if ch["orbit_fracs_cf"] else None))
            _log("  %s pins=%d fused=%d orbit_cf=%.3f"
                 % (label, ch["n_pins"], ch["n_fused_observable"],
                    per_object[label]["orbit_frac_cf_mean"] or -1))
    arr = np.asarray(all_res, dtype=float)
    out = dict(
        segment=CHAIN_SEGMENT, ref_frame=CHAIN_SEGMENT[0],
        overlap_inflation=math.sqrt(2.0),
        rigidity_residual_px=dict(
            n=int(len(arr)), median=float(np.median(arr)),
            p90=float(np.percentile(arr, 90)),
            p99=float(np.percentile(arr, 99)), max=float(arr.max())),
        adjacent_orbit_depth_observable_frac_mean=(
            float(np.mean(all_frac)) if all_frac else None),
        build_g_blind_90deg_observable_frac=0.053,
        per_object=per_object, chains=chains,
        note=("Residuals are epipolar-perpendicular triangulation errors "
              "(matcher noise + correspondence error floor), NOT object "
              "non-rigidity: ETH-80 objects are rigid.  Cloud pin xyz = "
              "mean of reframed point_ref observations; fused z from "
              "fuse_depths(overlap_inflation=sqrt(2)) in the ref frame."))
    _log("Step 2: residual median=%.3f p90=%.3f p99=%.3f orbit_cf=%.3f"
         % (out["rigidity_residual_px"]["median"],
            out["rigidity_residual_px"]["p90"],
            out["rigidity_residual_px"]["p99"],
            out["adjacent_orbit_depth_observable_frac_mean"] or -1))
    return out


# ------------------------------------------------------------------- Step 3
def _depth_order_edges(ref_pm, query_pm, align):
    try:
        field = D.tracked(ref_pm, query_pm, align)
        scene = D.analyze(ref_pm, field)
        return [(e.a, e.b) for e in scene.geometry.edges
                if e.kind == "depth_order"]
    except Exception:
        return []


def _verify_with_membership(chain, query_vg, ref_vg, profile):
    if not chain.get("cloud"):
        return None
    res = H._match_pair(ref_vg, query_vg, llr_profile=profile)
    if res is None:
        return None
    align = res["alignment"]
    q_pm, r_pm = _pm(query_vg), _pm(ref_vg)
    amap = {p.place_id: p.anchor for p in q_pm.places}
    corr = {}
    for ref_pid, q_pid in dict(align.pairs).items():
        root = chain["membership"].get(ref_pid)
        if root is not None and root not in corr and root in chain["cloud"]:
            corr[root] = amap[q_pid]
    edges = []
    for a, b in _depth_order_edges(r_pm, q_pm, align):
        ra = chain["membership"].get(a)
        rb = chain["membership"].get(b)
        if ra and rb and ra != rb:
            edges.append((ra, rb))
    scale = float(q_pm.extent) / float(r_pm.extent)
    return V.verify_cloud(
        chain["cloud"], corr, scale=scale,
        visibility_radius_px=float(q_pm.extent) / 32.0,
        dustbin_llr=profile.dustbin,
        depth_order_edges=edges, accept_median_px=3.0)


def step3_verification(cache_dir, eth, confirm, cats, profile, chains):
    _log("Step 3: coarse-to-fine verification arms")
    objects = []
    for cat in cats:
        for folder in confirm[cat]:
            objects.append((cat, folder, "eth_%s_%s" % (cat, folder.name)))
    summaries = {}
    for cat, folder, label in objects:
        pm = _load_ring(cache_dir, folder, label, REF_TAG, geoms=False)
        summaries[label] = (pm,) + _view_summary(pm)

    def shortlist(query_pm, k=8):
        sig, mask = _view_summary(query_pm)
        ranked = sorted(objects, key=lambda o: _summary_distance(
            sig, mask, summaries[o[2]][1], summaries[o[2]][2]))
        return [o[2] for o in ranked[:k]]

    # held-out chains: NO pair touches 090-045 (interpolation honesty)
    _log("Step 3: building held-out chains (%s excluded)" % HELD_OUT_TAG)
    held = {}
    for cat, folder, label in objects:
        held[label] = _chain_object(
            cache_dir, folder, label, profile, segment=CHAIN_SEGMENT,
            exclude_tags=frozenset({HELD_OUT_TAG}))

    interp = []
    for cat, folder, label in objects:
        query_vg = held[label]["views"][HELD_OUT_TAG]
        cand = shortlist(_pm(query_vg))
        results = {}
        for clab in cand:
            vr = _verify_with_membership(
                held[clab], query_vg, held[clab]["views"][REF_TAG],
                profile)
            if vr is not None:
                results[clab] = vr
        ranked = sorted(results, key=lambda c: (
            not results[c].accepted, -results[c].score))
        true_res = results.get(label)
        interp.append(dict(
            query=label, shortlist=cand,
            true_object_rank=(ranked.index(label) + 1)
            if label in ranked else None,
            true_accepted=(bool(true_res.accepted) if true_res else None),
            true_median_residual_px=(true_res.median_residual_px
                                     if true_res else None),
            true_depth_order=(list(true_res.depth_order) if true_res
                              else None)))
        _log("  interp %s rank=%s accepted=%s resid=%s"
             % (label, interp[-1]["true_object_rank"],
                interp[-1]["true_accepted"],
                interp[-1]["true_median_residual_px"]))

    wide = []
    bag_wins = ver_wins = 0
    for cat, folder, label in objects:
        query_vg = chains[label]["views"][WIDE_QUERY_TAG]
        q_pm = _pm(query_vg)
        bag_scores = {clab: EV.bag_score(q_pm, summaries[clab][0])
                      for clab in summaries}
        bag_top = max(bag_scores, key=bag_scores.get)
        cand = shortlist(q_pm)
        results = {}
        for clab in cand:
            vr = _verify_with_membership(
                chains[clab], query_vg, chains[clab]["views"][REF_TAG],
                profile)
            if vr is not None:
                results[clab] = vr
        ranked = sorted(results, key=lambda c: (
            not results[c].accepted, -results[c].score))
        ver_top = ranked[0] if ranked else None
        bag_wins += int(bag_top == label)
        ver_wins += int(ver_top == label)
        wide.append(dict(query=label, bag_top1=bag_top,
                         verify_top1=ver_top,
                         true_in_shortlist=label in cand,
                         true_accepted=(bool(results[label].accepted)
                                        if label in results else None),
                         true_median_residual_px=(
                             results[label].median_residual_px
                             if label in results else None)))
        _log("  wide %s BAG=%s VERIFY=%s" % (label, bag_top, ver_top))
    out = dict(
        interpolation=dict(
            held_out_view=HELD_OUT_TAG,
            queries=interp,
            true_object_rank1_rate=float(np.mean(
                [q["true_object_rank"] == 1 for q in interp])),
            accepted_rate=float(np.mean(
                [bool(q["true_accepted"]) for q in interp]))),
        wide_baseline=dict(
            query_view=WIDE_QUERY_TAG, gallery_ref_view=REF_TAG,
            queries=wide, n=len(wide),
            bag_top1_accuracy=bag_wins / len(wide),
            verify_top1_accuracy=ver_wins / len(wide)),
        note=("Interpolation (held-out intermediate angle, cloud built "
              "without any pair touching the held-out view) and "
              "wide-baseline camera-free verification are reported "
              "separately from BAG and from each other; never blended."))
    _log("Step 3: interp rank1=%.3f accepted=%.3f | wide BAG=%.3f VERIFY=%.3f"
         % (out["interpolation"]["true_object_rank1_rate"],
            out["interpolation"]["accepted_rate"],
            out["wide_baseline"]["bag_top1_accuracy"],
            out["wide_baseline"]["verify_top1_accuracy"]))
    return out


# ------------------------------------------------------------------- Step 4
def step4_scrambled(cache_dir, eth, confirm, chains):
    _log("Step 4: two-tier scrambled-parts controls")
    rng = np.random.default_rng(20261223)
    out = dict(descriptor_level=[], image_level=[])
    for cat in ("1", "2", "3"):
        folder = confirm[cat][0]
        label = "eth_%s_%s" % (cat, folder.name)
        chain = chains[label]
        pm = _pm(chain["views"][REF_TAG])
        anchors = [p.anchor for p in pm.places]
        perm = list(rng.permutation(len(anchors)))
        pm_perm = replace(pm, places=tuple(
            replace(p, anchor=anchors[perm[i]])
            for i, p in enumerate(pm.places)))
        bag_delta = abs(EV.bag_score(pm, pm_perm) - EV.bag_score(pm, pm))
        corr = {}
        for p in pm.places:
            root = chain["membership"].get(p.place_id)
            if root is not None and root in chain["cloud"]:
                corr[root] = next(q.anchor for q in pm_perm.places
                                  if q.place_id == p.place_id)
        vr = (V.verify_cloud(chain["cloud"], corr, scale=1.0,
                             accept_median_px=3.0)
              if chain.get("cloud") else None)
        out["descriptor_level"].append(dict(
            label=label, bag_delta=float(bag_delta),
            verify_accepted=bool(vr.accepted) if vr else None,
            verify_median_residual_px=(vr.median_residual_px
                                       if vr else None)))

        from PIL import Image
        src_path, _lab = H._variant_image(eth, cat, folder, "base", 128,
                                          cache_dir)
        with Image.open(src_path) as im:
            arr = np.asarray(im.convert("RGB"))
        B = arr.shape[0] // 4
        blocks = [arr[i * B:(i + 1) * B, j * B:(j + 1) * B].copy()
                  for i in range(4) for j in range(4)]
        perm16 = rng.permutation(16)
        arr2 = np.zeros_like(arr)
        for dst, src_i in enumerate(perm16):
            dy, dx = divmod(int(dst), 4)
            arr2[dy * B:(dy + 1) * B, dx * B:(dx + 1) * B] = blocks[src_i]
        perm_path = cache_dir / "images" / (
            "eth_%s_%s_patchperm_128x128.png" % (cat, folder.name))
        Image.fromarray(arr2).save(perm_path)
        from matching.m70 import frontend as FE
        view = FE.load_view(str(perm_path))
        pm_img = PM.build_place_map(
            str(perm_path), view_id="%s:patchperm" % label,
            object_id="obj/%s" % label, view_input=view,
            target=PLACE_MIN, descriptor_version="v1",  # [Part 3] was "v2"
            surface_lum_only=True)
        pm_base = H.load_or_build_places(cache_dir, src_path, label,
                                         "base", size=128,
                                         descriptor_version="v1")  # [Part 3] was "v2"
        entry = dict(label=label,
                     bag=float(EV.bag_score(pm_base, pm_img)))
        try:
            res = COR.match_pair(pm_base, pm_img)
        except Exception as exc:
            entry.update(verify_accepted=False,
                         verify_reason=type(exc).__name__)
            out["image_level"].append(entry)
            continue
        cloud = {p.place_id: (p.anchor[0] - pm_base.centroid[0],
                              p.anchor[1] - pm_base.centroid[1], 0.0)
                 for p in pm_base.places}
        amap = {q.place_id: q.anchor for q in pm_img.places}
        corr2 = {a: amap[b] for a, b in dict(res["alignment"].pairs).items()
                 if b in amap}
        vr2 = V.verify_cloud(cloud, corr2, scale=1.0, accept_median_px=3.0)
        entry.update(verify_accepted=bool(vr2.accepted),
                     verify_median_residual_px=vr2.median_residual_px,
                     n_correspondences=vr2.n_correspondences)
        out["image_level"].append(entry)
        _log("  %s desc:BAGd=%.2e/ver_acc=%s img:BAG=%.3f/ver_acc=%s"
             % (label, bag_delta, vr.accepted if vr else None,
                entry["bag"], vr2.accepted))
    out["note"] = ("Tier 1 asserts BAG delta ~= 0 with 3D rejection; "
                   "tier 2 reports BAG vs 3D verification separately "
                   "(features re-measured at moved locations).")
    return out


# ------------------------------------------------------------------- Step 6
def step6_warm(views, profile, workers):
    _log("Step 6: warm cohort weighting arm")
    labels = sorted({lab for lab, _v in views})
    tasks = [(q, "base", c, "warm", False, None, None, False)
             for q in labels for c in labels]
    recs = H._score_tasks(tasks, views, profile, workers)
    by_qc = {}
    for (q, _a, c, _b, *_rest), rec in zip(tasks, recs):
        by_qc[(q, c)] = rec

    def top1(score_fn):
        wins = []
        for q in labels:
            vals = {c: score_fn(q, c) for c in labels}
            vals = {c: v for c, v in vals.items() if v is not None}
            if q not in vals:
                wins.append(False)
                continue
            wins.append(all(vals[q] > v for c, v in vals.items() if c != q))
        return float(np.mean(wins))

    def agr(q, c, ch=None):
        rec = by_qc.get((q, c))
        if not rec or not rec.get("ok"):
            return None
        return float(rec["combined"] if ch is None
                     else rec["by_channel"][ch])

    def bag(q, c):
        rec = by_qc.get((q, c))
        return float(rec["bag"]) if rec and rec.get("ok") else None

    def fused(q, c, weights):
        rec = by_qc.get((q, c))
        if not rec or not rec.get("ok"):
            return None
        return float(sum(weights[ch] * rec["by_channel"][ch]
                         for ch in CHANNELS))

    def weighted_top1(mode):
        wins = []
        w_by_q = {}
        for q in labels:
            rows = {}
            for c in labels:
                rec = by_qc.get((q, c))
                if rec and rec.get("ok"):
                    rows[c] = {ch: float(rec["by_channel"][ch])
                               for ch in CHANNELS}
            if q not in rows:
                wins.append(False)
                continue
            if mode == "equal":
                w = {ch: 1.0 for ch in CHANNELS}
            else:
                qw = query_weights(rows, "uniform", reliability_mode=mode)
                w = {ch: (1.0 if qw.abstained else float(qw.weights[ch]))
                     for ch in CHANNELS}
            w_by_q[q] = w
            vals = {c: fused(q, c, w) for c in rows}
            wins.append(all(vals[q] > v for c, v in vals.items() if c != q))
        return float(np.mean(wins)), w_by_q

    eq, _ = weighted_top1("equal")
    std, w_std = weighted_top1("standard")
    agr_s, w_agr = weighted_top1("agreement_scaled")
    out = dict(
        n_queries=len(labels),
        bag_top1=top1(bag),
        build_h_bag_top1=0.917,
        combined_top1=top1(lambda q, c: agr(q, c)),
        structure_top1=top1(lambda q, c: agr(q, c, "STRUCTURE")),
        colour_top1=top1(lambda q, c: agr(q, c, "COLOUR")),
        equal_weight_agreement_fused_top1=eq,
        standard_query_weights_top1=std,
        agreement_scaled_top1=agr_s,
        mean_weights_standard={ch: float(np.mean(
            [w[ch] for w in w_std.values()])) for ch in CHANNELS},
        mean_weights_agreement_scaled={ch: float(np.mean(
            [w[ch] for w in w_agr.values()])) for ch in CHANNELS},
        note=("Warm matches run WITHOUT channel geometries (isolated "
              "weighting arm; BAG is geometry-free and reproduces the "
              "Build H pool exactly).  Cohort rows are per-candidate "
              "by_channel agreements "
              "(no per-channel LLR curves are shipped; the mode's "
              "max-positive-agreement scaling is what is isolated here). "
              "Synthetic sRGB-clipping caveat applies to warm COLOUR "
              "(Build H s1: residual distortion is in the cast itself)."))
    _log("Step 6: BAG=%.3f COMBINED=%.3f eq=%.3f std=%.3f agr=%.3f"
         % (out["bag_top1"], out["combined_top1"], eq, std, agr_s))
    return out


# ------------------------------------------------------------ cache prewarm
def _build_places_job(job):
    cache_dir, path, label, variant = job
    H.load_or_build_places(Path(cache_dir), Path(path), label, variant,
                           size=128, descriptor_version="v1")  # [Part 3] was "v2"
    return label


def _build_view_job(job):
    cache_dir, path, label, variant = job
    H.load_or_build_view(Path(cache_dir), Path(path), label, variant,
                         size=128, descriptor_version="v1")  # [Part 3] was "v2"
    return label


def _prewarm(cache_dir, jobs_places, jobs_views, workers):
    """Parallel cold builds (fork pool; cache files are the result)."""
    import multiprocessing as mp
    t0 = time.time()
    for name, fn, jobs in (("places", _build_places_job, jobs_places),
                           ("views+geoms", _build_view_job, jobs_views)):
        jobs = sorted(set(jobs))
        if not jobs:
            continue
        _log("prewarm %s: %d jobs" % (name, len(jobs)))
        if workers and int(workers) > 1 and len(jobs) > 1 \
                and mp.get_start_method() == "fork":
            with mp.Pool(processes=int(workers)) as pool:
                for _ in pool.imap_unordered(fn, jobs, chunksize=2):
                    pass
        else:
            for job in jobs:
                fn(job)
        _log("prewarm %s done (%.1fs)" % (name, time.time() - t0))


def _ring128_path(cache_dir, folder, label, tag):
    img_dir = Path(cache_dir) / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    f128 = img_dir / ("%s_%s@128_128x128.png" % (label, tag))
    if not f128.exists():
        from PIL import Image
        with Image.open(_ring_path(folder, tag)) as im:
            Image.fromarray(
                np.asarray(im.convert("RGB").resize((128, 128)))).save(f128)
    return f128


# ----------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache-dir", default="/tmp/pc_eval_h_cache")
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
    fit, confirm = H._split_selection(eth, 3)
    fit_data = json.loads((cache_dir / "fit_v2.json").read_text("utf-8"))
    profile = H._apply_v2_fit(fit_data)
    _log("profile applied: temps=%s" % {
        k: round(v, 4) for k, v in fit_data["temps"].items()})

    results: Dict[str, Any] = dict(
        build="I", eth80=str(eth), size=128,
        source_note=("Build H fit reused (FIT objects 1-3); CONFIRM "
                     "objects 4-6; maps/ excluded by the H split."))

    # parallel cold-cache prewarm, then serial cache-hit loads below
    _jobs_p, _jobs_v = [], []
    _labels24 = []
    _folder_of = {}
    for _cat, _folders in sorted(confirm.items()):
        for _folder in _folders:
            _lab = "eth_%s_%s" % (_cat, _folder.name)
            _labels24.append(_lab)
            _folder_of[_lab] = (_cat, _folder)
            for _variant, _dest in (("base", _jobs_v), ("oop", _jobs_v),
                                    ("warm", _jobs_p)):
                _path, _ = H._variant_image(eth, _cat, _folder, _variant,
                                            128, cache_dir)
                _dest.append((str(cache_dir), str(_path), _lab, _variant))
    _cats13 = ["1", "2", "3"]
    for _cat in _cats13:
        for _folder in confirm[_cat]:
            _lab = "eth_%s_%s" % (_cat, _folder.name)
            for _tag in GALLERY_TAGS:
                try:
                    _p128 = _ring128_path(cache_dir, _folder, _lab, _tag)
                except FileNotFoundError:
                    continue
                _jobs_p.append((str(cache_dir), str(_p128), _lab,
                                "%s@128" % _tag))
            for _tag in CHAIN_SEGMENT:
                _p128 = _ring128_path(cache_dir, _folder, _lab, _tag)
                _jobs_v.append((str(cache_dir), str(_p128), _lab,
                                "%s@128" % _tag))
    _jobs_p = [j for j in _jobs_p
               if (j[2], j[3]) not in {(x[2], x[3]) for x in _jobs_v}]
    _prewarm(cache_dir, _jobs_p, _jobs_v, args.workers)
    views = {}
    for _lab in _labels24:
        _cat, _folder = _folder_of[_lab]
        for _variant in ("base", "warm", "oop"):
            _path, _ = H._variant_image(eth, _cat, _folder, _variant,
                                        128, cache_dir)
            if _variant == "warm":
                # Step 6 isolation: no channel geometries (see step6 note);
                # BAG and the weighting comparison are geometry-free.
                _pmw = H.load_or_build_places(cache_dir, _path, _lab,
                                              _variant, size=128,
                                              descriptor_version="v1")  # [Part 3] was "v2"
                views[(_lab, _variant)] = H.ViewGraph(_pmw, None)
            else:
                views[(_lab, _variant)] = H.load_or_build_view(
                    cache_dir, _path, _lab, _variant, size=128,
                    descriptor_version="v1")  # [Part 3] was "v2"
    _ckpt = Path(args.out) if args.out else (
        ROOT / "docs" / "verification" / "i-results.json")

    def _save():
        _ckpt.parent.mkdir(parents=True, exist_ok=True)
        _ckpt.write_text(json.dumps(results, indent=1, default=str),
                         "utf-8")

    results["step0_leak_fix"] = step0_arm_d(cache_dir, views, confirm,
                                            profile, args.workers)
    _save()

    cats13 = ["1", "2", "3"]
    results["step1_recall"] = step1_recall(cache_dir, eth, confirm, cats13)
    _save()

    s2 = step2_chaining(cache_dir, eth, confirm, cats13, profile)
    chains = s2.pop("chains")
    results["step2_chaining"] = s2
    _save()

    results["step3_verification"] = step3_verification(
        cache_dir, eth, confirm, cats13, profile, chains)
    _save()

    results["step4_scrambled"] = step4_scrambled(cache_dir, eth, confirm,
                                                 chains)
    _save()
    results["step5_rigidity"] = dict(
        measured_floor_px_step2_p99=s2["rigidity_residual_px"]["p99"],
        hook="dorsal.analyze(rigidity_split=True, rigidity_floor=<floor>)",
        synthetic_outcomes=("unit tests: rigid whole-object -> "
                            "components==[] (len<=1 asserted); 2-part "
                            "hinged -> exactly 2 components, hook off -> 1"))

    results["step6_warm_weighting"] = step6_warm(views, profile,
                                                 args.workers)

    out_path = Path(args.out) if args.out else (
        ROOT / "docs" / "verification" / "i-results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results["runtime_s"] = time.time() - t0
    out_path.write_text(json.dumps(results, indent=1, default=str), "utf-8")
    _log("wrote %s (%.1fs)" % (out_path, results["runtime_s"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
