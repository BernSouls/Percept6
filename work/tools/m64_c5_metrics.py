"""M64-C / C5 — INTRINSIC QUALITY METRICS (matcher-independent; DEV).

Sub-metrics (per the C5 definition):
  (a) boundary precision/recall vs mask outline at a stated tolerance
  (b) figure-ground share per node class
  (d) per-class true-vs-impostor AUC + saturation

(c) landmark repeatability and (e) stability are separate stages of this tool
(--stage c / --stage e) so each heavy run stays bounded.

Masks (-map.png) are EVALUATION-ONLY (F8): this tool and its tests are the
ONLY places that read them.  A guard test (tests/test_m64c_c5_mask_isolation.py)
verifies no production module reads masks.

Usage:
  .venv/bin/python work/tools/m64_c5_metrics.py --stage abd
  .venv/bin/python work/tools/m64_c5_metrics.py --stage c
  .venv/bin/python work/tools/m64_c5_metrics.py --stage e
"""
import os
os.environ.setdefault("MATPLOTLIB_AGG", "1")
import sys, json, argparse, time, math
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "work" / "tools")]

import numpy as np
from PIL import Image
from scipy import ndimage

import eth80_frontend as FE
import matching.placement_frontend as PFE
import m58_labels as LB
import parameters as P
from memory.cores import _sig_similarity
from core.registries import is_absent, ABSENT, CIRCULAR_CYCLE_LENGTHS


def _fast_sig_dist(a, b):
    """Fast L1 distance on quantized bins (excludes Absent sentinels).

    Used for the STABILITY / REPEATABILITY metrics, where the full
    population-EMD similarity is too slow.  Returns 0.0 = identical bins,
    larger = more different.  Same-class CANONICAL signatures only; returns
    a large value for mismatched classes.

    Per-slot circular wrap: when ``CIRCULAR_CYCLE_LENGTHS`` declares a
    cycle length for the class/slot, the bin distance is wrapped to
    ``min(abs(a-b), cycle - abs(a-b))``, mirroring the shipped matcher's
    ``signature_matrix.gaussian_bins_block`` (line 160) so the fast proxy
    agrees with the real similarity on orientation-like slots (e.g.
    CONTOUR_PEAK slot 0 is a 12-cycle, so bins 0 and 11 are one apart,
    not eleven).
    """
    if a is None or b is None:
        return 1.0
    cls = getattr(a, "class_", "")
    if cls != getattr(b, "class_", ""):
        return 1.0
    cycles = CIRCULAR_CYCLE_LENGTHS.get(cls, {})
    qa = list(a.quantized)
    qb = list(b.quantized)
    n = min(len(qa), len(qb))
    if n == 0:
        return 0.0
    total = 0.0
    for i in range(n):
        va, vb = qa[i], qb[i]
        if is_absent(va) or is_absent(vb):
            continue
        d = abs(va - vb)
        cycle = cycles.get(i)
        if cycle:
            d = min(d, float(cycle) - d)
        total += d
    # Renormalize by the number of slots actually compared (non-absent on
    # both sides) so the metric is unchanged when a slot is absent on one
    # side but not the other.
    compared = sum(
        1 for i in range(n)
        if not (is_absent(qa[i]) or is_absent(qb[i]))
    )
    if compared == 0:
        return 0.0
    return float(total) / compared


def _fast_sig_sim(a, b):
    """Similarity in [0,1] from the fast L1 distance (1 - normalized dist)."""
    d = _fast_sig_dist(a, b)
    # bins are typically 0..~15; cap the normalization so sim stays in [0,1]
    return max(0.0, 1.0 - d / 16.0)

CORPUS = ROOT / "data" / "ETH-80-master"
DEV_OBJS = ['apple/1', 'apple/2', 'car/1', 'car/2', 'cow/1', 'cow/2', 'cup/1', 'cup/2',
            'dog/1', 'dog/2', 'horse/1', 'horse/2', 'pear/1', 'pear/2', 'tomato/1', 'tomato/2']
STORED_K4 = ("000-000", "045-000", "066-117", "066-243")

#: boundary-bearing node classes (edge/boundary detectors) for (a)
BOUNDARY_CLASSES = frozenset({
    "Boundary", "Contour", "ColorBoundary", "BorderOwnership",
    "ContourFragment", "TextureBoundary",
})

#: landmark classes for (c)
LANDMARK_CLASSES = ("CornerPoint", "CONTOUR_PEAK", "PEAK_CHAIN", "EndStopped")

TOL_PX = 2.0  # stated boundary tolerance (pixels)


# --------------------------------------------------------------------------
# graph building (cached)
# --------------------------------------------------------------------------
def _img(obj, view="000-000"):
    return np.asarray(
        Image.open(LB.image_path(str(CORPUS), obj, view=view)).convert("RGB"),
        dtype=np.uint8)


def _mask(obj, view="000-000"):
    """The evaluation-only mask silhouette (F8)."""
    ip = LB.image_path(str(CORPUS), obj, view=view)
    mp = os.path.join(os.path.dirname(ip), "maps",
                      os.path.basename(ip).replace(".png", "-map.png"))
    return np.asarray(Image.open(mp).convert("L"))


def _build(img, name):
    trace = {}
    # Phase 1.2(a): apply the shipped recipe so the metrics are authoritative
    # under RECIPE ON (harness/matcher default).
    PFE.apply_recipe()
    g = FE.build_graph(img, name, trace=trace)
    positions = {}
    sp = trace.get("step_positions", {})
    for nid, sig in g.sigs.items():
        anchor = g.node_anchor.get(nid)
        if anchor is not None and anchor in sp:
            positions[nid] = (float(sp[anchor][0]), float(sp[anchor][1]))
    return g, positions


def _class_of(g, nid):
    return g.sigs[nid][0]


def _nodes_by_class(g):
    by = defaultdict(list)
    for nid in g.sigs:
        by[_class_of(g, nid)].append(nid)
    return by


# --------------------------------------------------------------------------
# (a) boundary precision/recall vs mask outline
# --------------------------------------------------------------------------
def _mask_outline(mask):
    binary = mask > 127
    er = ndimage.binary_erosion(binary, border_value=0)
    return binary & ~er


def _boundary_pr(g, positions, mask):
    """Precision/recall of boundary nodes vs mask outline at TOL_PX."""
    outline = _mask_outline(mask)
    # distance from every pixel to the outline
    dist = ndimage.distance_transform_edt(~outline)
    h, w = mask.shape
    boundary_nodes = []
    for nid, (x, y) in positions.items():
        if _class_of(g, nid) in BOUNDARY_CLASSES:
            boundary_nodes.append((x, y))
    if not boundary_nodes:
        return {"n_boundary_nodes": 0, "precision": None, "recall": None,
                "tol_px": TOL_PX}
    xi = np.clip([int(round(x)) for x, y in boundary_nodes], 0, w - 1)
    yi = np.clip([int(round(y)) for x, y in boundary_nodes], 0, h - 1)
    on_outline = sum(1 for yy, xx in zip(yi, xi) if dist[yy, xx] <= TOL_PX)
    precision = on_outline / len(boundary_nodes)
    # recall: fraction of outline pixels within TOL_PX of a boundary node
    # build a coverage mask
    cov = np.zeros_like(outline)
    for x, y in boundary_nodes:
        ix, iy = int(round(x)), int(round(y))
        if 0 <= ix < w and 0 <= iy < h:
            y0, y1 = max(0, iy - int(TOL_PX)), min(h, iy + int(TOL_PX) + 1)
            x0, x1 = max(0, ix - int(TOL_PX)), min(w, ix + int(TOL_PX) + 1)
            cov[y0:y1, x0:x1] = 1
    covered = outline & cov
    recall = float(covered.sum()) / float(outline.sum()) if outline.sum() else None
    return {"n_boundary_nodes": len(boundary_nodes),
            "precision": round(precision, 4), "recall": round(recall, 4),
            "tol_px": TOL_PX}


# --------------------------------------------------------------------------
# (b) figure-ground share per class
# --------------------------------------------------------------------------
def _figure_ground(g, positions, mask):
    binary = mask > 127
    h, w = mask.shape
    by = _nodes_by_class(g)
    out = {}
    for cls, nids in by.items():
        fig = 0; ground = 0; unpos = 0
        for nid in nids:
            pos = positions.get(nid)
            if pos is None:
                unpos += 1
                continue
            ix, iy = int(round(pos[0])), int(round(pos[1]))
            if 0 <= ix < w and 0 <= iy < h:
                if binary[iy, ix]:
                    fig += 1
                else:
                    ground += 1
            else:
                unpos += 1
        tot = fig + ground
        out[cls] = {
            "figure": fig, "ground": ground, "unpositioned": unpos,
            "figure_share": round(fig / tot, 4) if tot else None,
        }
    return out


# --------------------------------------------------------------------------
# (d) per-class true-vs-impostor AUC + saturation
# --------------------------------------------------------------------------
def _sig_list(g, cls):
    return [g.sigs[nid][1] for nid in g.sigs if _class_of(g, nid) == cls]


def _pair_auc(true_sims, imp_sims):
    """AUC of true-vs-impostor: P(true_sim > imp_sim)."""
    if not true_sims or not imp_sims:
        return None
    n = 0; win = 0
    for ts in true_sims:
        for isim in imp_sims:
            n += 1
            if ts > isim:
                win += 1
            elif ts == isim:
                win += 0.5
    return round(win / n, 4) if n else None


_CAP_TRUE = 4000
_CAP_IMP = 8000


def _class_auc(graphs_a, graphs_b, cls):
    """For one class: true pairs (same obj, diff view) vs impostor (diff obj).

    graphs_a: {obj: graph} at view 000-000 (base)
    graphs_b: {obj: graph} at view 045-000 (second view, for true pairs)
    Pairs are subsampled to keep the run bounded; the AUC estimate is stable
    at these caps.
    """
    sigs_a = {o: _sig_list(g, cls) for o, g in graphs_a.items()}
    sigs_b = {o: _sig_list(g, cls) for o, g in graphs_b.items()}
    objs = sorted(graphs_a)
    true_sims = []
    for o in objs:
        if o not in sigs_b or not sigs_a[o] or not sigs_b[o]:
            continue
        # true pair: best-match similarity between same-class nodes of the
        # same object across two views
        for s1 in sigs_a[o]:
            for s2 in sigs_b[o]:
                true_sims.append(_sig_similarity(s1, s2))
                if len(true_sims) >= _CAP_TRUE:
                    break
            if len(true_sims) >= _CAP_TRUE:
                break
    imp_sims = []
    for i, o1 in enumerate(objs):
        for o2 in objs[i + 1:]:
            for s1 in sigs_a[o1]:
                for s2 in sigs_a[o2]:
                    imp_sims.append(_sig_similarity(s1, s2))
                    if len(imp_sims) >= _CAP_IMP:
                        break
                if len(imp_sims) >= _CAP_IMP:
                    break
            if len(imp_sims) >= _CAP_IMP:
                break
        if len(imp_sims) >= _CAP_IMP:
            break
    auc = _pair_auc(true_sims, imp_sims)
    # saturation: how far the true mean is above the impostor mean, in sd units
    if true_sims and imp_sims:
        tm = float(np.mean(true_sims)); im = float(np.mean(imp_sims))
        tsd = float(np.std(true_sims)); isd = float(np.std(imp_sims))
        denom = math.sqrt((tsd ** 2 + isd ** 2) / 2.0) + 1e-9
        sat = round((tm - im) / denom, 4)
    else:
        sat = None
    return {"n_true": len(true_sims), "n_imp": len(imp_sims),
            "auc": auc, "saturation": sat,
            "true_mean": round(float(np.mean(true_sims)), 4) if true_sims else None,
            "imp_mean": round(float(np.mean(imp_sims)), 4) if imp_sims else None}


# --------------------------------------------------------------------------
# stage drivers
# --------------------------------------------------------------------------
def stage_abd():
    print("C5 stage ABD: boundary P/R, figure-ground, per-class AUC", flush=True)
    t0 = time.time()
    results = {"objects": {}, "class_auc": {}, "tolerance_px": TOL_PX}
    # build base (000-000) and second-view (045-000) graphs
    base = {}; second = {}
    for obj in DEV_OBJS:
        for tag, store, view in [("base", base, "000-000"),
                                 ("second", second, "045-000")]:
            if obj in store:
                continue
            print("  building %s %s ..." % (obj, view), flush=True)
            g, pos = _build(_img(obj, view), "%s_%s" % (obj, view))
            store[obj] = (g, pos)
            print("    %s: %d nodes" % (obj, len(g.sigs)), flush=True)
    # (a) + (b) on base graphs
    for obj in DEV_OBJS:
        g, pos = base[obj]
        mask = _mask(obj, "000-000")
        results["objects"][obj] = {
            "n_nodes": len(g.sigs),
            "boundary_pr": _boundary_pr(g, pos, mask),
            "figure_ground": _figure_ground(g, pos, mask),
        }
    # (d) per-class AUC
    all_classes = set()
    for obj in DEV_OBJS:
        all_classes.update(_class_of(base[obj][0], n) for n in base[obj][0].sigs)
    for cls in sorted(all_classes):
        n_true = sum(1 for o in DEV_OBJS
                     if _sig_list(base[o][0], cls) and _sig_list(second[o][0], cls))
        if n_true < 2:
            continue
        r = _class_auc(
            {o: base[o][0] for o in DEV_OBJS},
            {o: second[o][0] for o in DEV_OBJS}, cls)
        results["class_auc"][cls] = r
    Path("Topology/m64_c5_metrics.json").write_text(json.dumps(results, indent=1))
    print("C5 ABD written: Topology/m64_c5_metrics.json (%.0fs)" % (time.time() - t0), flush=True)


# --------------------------------------------------------------------------
# (e) stability under noise / blur / illuminant / ±10° rotation
# --------------------------------------------------------------------------
def _perturb_noise(img, sigma=10.0, seed=0):
    rng = np.random.RandomState(seed)
    return np.clip(img.astype(np.float32) + rng.randn(*img.shape) * sigma,
                   0, 255).astype(np.uint8)


def _perturb_blur(img, sigma=1.5):
    from scipy.ndimage import gaussian_filter
    return np.clip(gaussian_filter(img.astype(np.float32), sigma=(sigma, sigma, 0)),
                   0, 255).astype(np.uint8)


def _perturb_illuminant(img, r=1.2, g=1.0, b=0.8):
    arr = img.astype(np.float32)
    arr[..., 0] = np.clip(arr[..., 0] * r, 0, 255)
    arr[..., 1] = np.clip(arr[..., 1] * g, 0, 255)
    arr[..., 2] = np.clip(arr[..., 2] * b, 0, 255)
    return arr.astype(np.uint8)


def _perturb_rotate(img, deg):
    from PIL import Image as _Im
    return np.asarray(_Im.fromarray(img).rotate(deg, resample=_Im.BICUBIC),
                      dtype=np.uint8)


PERTURBATIONS = {
    "noise_s10": lambda im: _perturb_noise(im, 10.0),
    "blur_s1.5": lambda im: _perturb_blur(im, 1.5),
    "illuminant": lambda im: _perturb_illuminant(im),
    "rot_p10": lambda im: _perturb_rotate(im, 10),
    "rot_m10": lambda im: _perturb_rotate(im, -10),
}


def _stability_for_class(g_base, g_pert, cls, cap=10):
    """Mean best-match signature similarity for one class between two graphs.

    Uses the fast quantized-bin distance (the full population-EMD similarity
    is too slow for a stability sweep).  Bounded by `cap` nodes per side.
    """
    sa = [g_base.sigs[n][1] for n in g_base.sigs if _class_of(g_base, n) == cls]
    sb = [g_pert.sigs[n][1] for n in g_pert.sigs if _class_of(g_pert, n) == cls]
    if not sa or not sb:
        return None
    if len(sa) > cap:
        sa = sa[:cap]
    if len(sb) > cap:
        sb = sb[:cap]
    sims = [max(_fast_sig_sim(a, b) for b in sb) for a in sa]
    return round(float(np.mean(sims)), 4)


def stage_e():
    print("C5 stage E: stability under noise/blur/illuminant/±10°", flush=True)
    t0 = time.time()
    # Phase 1.2: expanded beyond cup/1 to all DEV objects so stability is
    # measured per-class across the full ETH-80 DEV set (cup/1 alone was
    # insufficient to characterize per-class stability).
    objs = list(DEV_OBJS)
    results = {"objects": {}, "perturbations": list(PERTURBATIONS),
               "note": "identity = base graph vs itself (determinism verified in C4); "
                       "stability under each perturbation"}
    for obj in objs:
        print("  building %s base + perturbations ..." % obj, flush=True)
        g_base, _ = _build(_img(obj, "000-000"), "e_base_%s" % obj)
        classes = sorted({_class_of(g_base, n) for n in g_base.sigs})
        row = {"n_nodes": len(g_base.sigs), "classes": {}}
        # Phase 1.2 efficiency fix: build each perturbation graph ONCE per
        # object and reuse it for every class.  The previous code rebuilt the
        # identical perturbation graph once per class (~n_classes x redundant
        # builds).  The stability values are unchanged -- same graphs, same
        # _stability_for_class calls -- only the redundant rebuilds are gone.
        pert_graphs = {pname: _build(fn(_img(obj, "000-000")), "e_%s_%s" % (pname, obj))[0]
                       for pname, fn in PERTURBATIONS.items()}
        for cls in classes:
            # identity: base vs base (determinism is covered by C4)
            row["classes"][cls] = {"identity": 1.0}
            for pname in PERTURBATIONS:
                row["classes"][cls][pname] = _stability_for_class(g_base, pert_graphs[pname], cls)
        results["objects"][obj] = row
        print("    %s done (%d classes)" % (obj, len(classes)), flush=True)
    Path("Topology/m64_c5_stability.json").write_text(json.dumps(results, indent=1))
    print("C5 E written: Topology/m64_c5_stability.json (%.0fs)" % (time.time() - t0), flush=True)


# --------------------------------------------------------------------------
# (c) landmark repeatability
# --------------------------------------------------------------------------
def stage_c():
    print("C5 stage C: landmark repeatability", flush=True)
    t0 = time.time()
    results = {"transforms": {}, "near_views": {}}
    trans_objs = ['apple/1', 'car/1', 'cup/1']
    transforms = {
        "mirror": lambda im: np.asarray(
            Image.fromarray(im).transpose(Image.FLIP_LEFT_RIGHT), dtype=np.uint8),
        "rotate_90": lambda im: np.asarray(
            Image.fromarray(im).transpose(Image.ROTATE_90), dtype=np.uint8),
        "rotate_180": lambda im: np.asarray(
            Image.fromarray(im).transpose(Image.ROTATE_180), dtype=np.uint8),
    }
    for obj in trans_objs:
        base_img = _img(obj, "000-000")
        g_base, _ = _build(base_img, "c_base_%s" % obj)
        for tname, fn in transforms.items():
            g_t, _ = _build(fn(base_img), "c_%s_%s" % (tname, obj))
            row = {}
            for cls in LANDMARK_CLASSES:
                sa = [g_base.sigs[n][1] for n in g_base.sigs
                      if _class_of(g_base, n) == cls]
                sb = [g_t.sigs[n][1] for n in g_t.sigs
                      if _class_of(g_t, n) == cls]
                if sa and sb:
                    if len(sa) * len(sb) > 4000:
                        sa = sa[:15]; sb = sb[:15]
                    sims = [max(_fast_sig_sim(a, b) for b in sb) for a in sa]
                    row[cls] = {"n_base": len(sa), "n_trans": len(sb),
                                "repeat_sim": round(float(np.mean(sims)), 4)}
                else:
                    row[cls] = {"n_base": len(sa), "n_trans": len(sb),
                                "repeat_sim": None}
            results["transforms"].setdefault(obj, {})[tname] = row
            print("  %s %s done" % (obj, tname), flush=True)
    print("  building 16 near-view pairs ...", flush=True)
    for obj in DEV_OBJS:
        g0, _ = _build(_img(obj, "000-000"), "cv_base_%s" % obj)
        g1, _ = _build(_img(obj, "045-000"), "cv_sec_%s" % obj)
        row = {}
        for cls in LANDMARK_CLASSES:
            sa = [g0.sigs[n][1] for n in g0.sigs if _class_of(g0, n) == cls]
            sb = [g1.sigs[n][1] for n in g1.sigs if _class_of(g1, n) == cls]
            if sa and sb:
                if len(sa) * len(sb) > 4000:
                    sa = sa[:15]; sb = sb[:15]
                sims = [max(_fast_sig_sim(a, b) for b in sb) for a in sa]
                row[cls] = {"n_v0": len(sa), "n_v1": len(sb),
                            "repeat_sim": round(float(np.mean(sims)), 4)}
            else:
                row[cls] = {"n_v0": len(sa), "n_v1": len(sb), "repeat_sim": None}
        results["near_views"][obj] = row
        print("  %s near-view done" % obj, flush=True)
    Path("Topology/m64_c5_landmarks.json").write_text(json.dumps(results, indent=1))
    print("C5 C written: Topology/m64_c5_landmarks.json (%.0fs)" % (time.time() - t0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="abd",
                    choices=["abd", "c", "e", "all"])
    args = ap.parse_args()
    if args.stage == "abd":
        stage_abd()
    elif args.stage == "e":
        stage_e()
    elif args.stage == "c":
        stage_c()
    else:
        raise SystemExit("use --stage abd|c|e")


if __name__ == "__main__":
    main()
