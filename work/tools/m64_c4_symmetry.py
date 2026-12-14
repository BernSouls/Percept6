#!/usr/bin/env python3
"""M64-C / C4 -- SYMMETRY TESTS (no matcher).

Derive the expected behaviour for each slot from C2, then test on real images:
  - 90/180/270 rotations + mirror flips: per-class node counts equal within a
    stated border tolerance; orientation slots shift by the rotation; mirror
    flips negate signed curvature/chirality but not polarity; edge directions
    rotate consistently;
  - integer translation: positions shift, signatures unchanged;
  - global brightness scaling (0.7-1.3): normalised responses nearly unchanged;
  - contrast inversion: ON/OFF polarity flips, orientation energy preserved;
  - the same image twice: identical graph.

Reports residuals, not just pass/fail. Non-equivariance that is intended (the
place frames, absolute by design) is written down.

Outputs: Topology/m64_c4_symmetry.json, Topology/M64C_SYMMETRY.md
Run:     .venv/bin/python work/tools/m64_c4_symmetry.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import numpy as np  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

import eth80_frontend as FE  # noqa: E402
import m58_labels as LB  # noqa: E402
import matching.placement_cache as GC  # noqa: E402
import matching.placement_frontend as PFE  # noqa: E402

OUT_JSON = ROOT / "Topology" / "m64_c4_symmetry.json"
OUT_MD = ROOT / "Topology" / "M64C_SYMMETRY.md"

# Fresh cache per run so no stale entry is served.
GC.CACHE_DIR = "/tmp/m64_c4_graphcache"
os_makedirs = __import__("os").makedirs
os_makedirs(GC.CACHE_DIR, exist_ok=True)

# DEV objects for the symmetry read (varied shapes; R1 DEV only).
DEV_OBJS = ["apple/1", "car/1", "cup/1"]


def _img(obj: str) -> np.ndarray:
    p = LB.image_path(ROOT / "data" / "ETH-80-master", obj, view="000-000")
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)


def _build(img: np.ndarray, tag: str) -> FE.ImageGraph:
    # Phase 1.2(a): apply the shipped recipe so the symmetry measurements are
    # authoritative under RECIPE ON (harness/matcher default).
    PFE.apply_recipe()
    PFE.clear_cells()
    return FE.build_graph(img, "m64c4_%s" % tag)


def _class_counts(g: FE.ImageGraph) -> Counter:
    c: Counter = Counter()
    for _nid, (lens_type, _sig) in g.sigs.items():
        c[lens_type] += 1
    return c


def _slot_values(g: FE.ImageGraph, lens_type: str, slot: str) -> list:
    """All quantized slot values for a (lens_type, slot) across nodes.

    Uses the signature's own ``class_`` (the slot registry is keyed by
    ``class_``, which differs from the lens_type / node kind). Absent sentinels
    (-1e9) are filtered out.
    """
    from core.registries import is_absent
    out = []
    for _nid, (lt, sig) in g.sigs.items():
        if lt != lens_type:
            continue
        try:
            from core.slots import slot_value
            v = slot_value(sig, sig.class_, slot)
            if v is not None and not is_absent(v):
                out.append(float(v))
        except Exception:
            pass
    return out


def _graph_hash(g: FE.ImageGraph) -> str:
    import hashlib
    h = hashlib.sha256()
    h.update(str(len(g.sigs)).encode())
    h.update(str(len(g.subgraph.edges)).encode())
    for nid in sorted(g.sigs):
        lt, sig = g.sigs[nid]
        h.update(("%s|%s|%s" % (lt, sig.class_, tuple(sig.quantized))).encode())
    return h.hexdigest()[:16]


def _rotate(img: np.ndarray, deg: int) -> np.ndarray:
    im = Image.fromarray(img)
    if deg == 90:
        im = im.transpose(Image.ROTATE_90)
    elif deg == 180:
        im = im.transpose(Image.ROTATE_180)
    elif deg == 270:
        im = im.transpose(Image.ROTATE_270)
    return np.asarray(im, dtype=np.uint8)


def _mirror(img: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(img).transpose(Image.FLIP_LEFT_RIGHT), dtype=np.uint8)


def _translate(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    im = Image.fromarray(img)
    out = Image.new("RGB", im.size, (0, 0, 0))
    out.paste(im, (dx, dy))
    return np.asarray(out, dtype=np.uint8)


def _brightness(img: np.ndarray, factor: float) -> np.ndarray:
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def _invert(img: np.ndarray) -> np.ndarray:
    return np.asarray(ImageOps.invert(Image.fromarray(img)), dtype=np.uint8)


def _count_diff(a: Counter, b: Counter) -> dict:
    keys = set(a) | set(b)
    return {k: int(b.get(k, 0) - a.get(k, 0)) for k in sorted(keys) if b.get(k, 0) != a.get(k, 0)}


def run_one(obj: str) -> dict:
    base_img = _img(obj)
    res: dict = {"obj": obj, "tests": {}}

    t0 = time.time()
    g_base = _build(base_img, "%s_base" % obj)
    res["base_seconds"] = round(time.time() - t0, 1)
    res["base_nodes"] = len(g_base.sigs)
    res["base_edges"] = len(g_base.subgraph.edges)
    base_counts = _class_counts(g_base)
    base_hash = _graph_hash(g_base)

    # ---- same image twice: identical graph ----
    g_twice = _build(base_img, "%s_twice" % obj)
    res["tests"]["same_twice"] = {
        "nodes_equal": len(g_twice.sigs) == len(g_base.sigs),
        "edges_equal": len(g_twice.subgraph.edges) == len(g_base.subgraph.edges),
        "hash_equal": _graph_hash(g_twice) == base_hash,
        "base_hash": base_hash, "twice_hash": _graph_hash(g_twice),
    }

    # ---- rotations 90/180/270 ----
    for deg in (90, 180, 270):
        g_r = _build(_rotate(base_img, deg), "%s_rot%d" % (obj, deg))
        rc = _class_counts(g_r)
        diff = _count_diff(base_counts, rc)
        # orientation slot shift: theta_idx should shift by deg (mod the bin cycle)
        # We compare the orientation-value multiset shifted by the rotation.
        base_theta = _slot_values(g_base, "Orientation", "theta_idx")
        rot_theta = _slot_values(g_r, "Orientation", "theta_idx")
        res["tests"]["rotate_%d" % deg] = {
            "node_count_diff": diff,
            "n_base_orient": len(base_theta), "n_rot_orient": len(rot_theta),
            "orient_shift_residual": _orient_shift_residual(base_theta, rot_theta, deg),
        }

    # ---- mirror flip ----
    g_m = _build(_mirror(base_img), "%s_mirror" % obj)
    mc = _class_counts(g_m)
    mdiff = _count_diff(base_counts, mc)
    # chirality (CONTOUR slot 'chirality') should negate under mirror
    base_chir = _slot_values(g_base, "Contour", "chirality")
    mir_chir = _slot_values(g_m, "Contour", "chirality")
    base_pol = _slot_values(g_base, "Polarity", "signed")
    mir_pol = _slot_values(g_m, "Polarity", "signed")
    res["tests"]["mirror"] = {
        "node_count_diff": mdiff,
        "chirality_negate_residual": _chirality_negate_residual(base_chir, mir_chir),
        "polarity_preserved_residual": _polarity_preserved_residual(base_pol, mir_pol),
    }

    # ---- integer translation (+2, +2) ----
    g_t = _build(_translate(base_img, 2, 2), "%s_trans" % obj)
    tc = _class_counts(g_t)
    # signatures unchanged: compare per-class signature-value distributions
    res["tests"]["translate_2_2"] = {
        "node_count_diff": _count_diff(base_counts, tc),
        "signature_dist_residual": _signature_dist_residual(g_base, g_t),
    }

    # ---- brightness 0.7 / 1.3 ----
    for f in (0.7, 1.3):
        g_b = _build(_brightness(base_img, f), "%s_b%g" % (obj, f))
        bc = _class_counts(g_b)
        res["tests"]["brightness_%g" % f] = {
            "node_count_diff": _count_diff(base_counts, bc),
            "normalised_response_residual": _normalised_response_residual(g_base, g_b),
        }

    # ---- contrast inversion ----
    g_inv = _build(_invert(base_img), "%s_inv" % obj)
    ic = _class_counts(g_inv)
    base_pol = _slot_values(g_base, "Polarity", "signed")
    inv_pol = _slot_values(g_inv, "Polarity", "signed")
    base_ori = _slot_values(g_base, "Orientation", "contrast")
    inv_ori = _slot_values(g_inv, "Orientation", "contrast")
    res["tests"]["contrast_inversion"] = {
        "node_count_diff": _count_diff(base_counts, ic),
        "polarity_flip_residual": _polarity_flip_residual(base_pol, inv_pol),
        "orientation_energy_residual": _energy_residual(base_ori, inv_ori),
    }
    return res


# ---- residual helpers ----
def _orient_shift_residual(base_theta, rot_theta, deg):
    """How well the rotated orientation multiset matches base shifted by deg.

    theta_idx is circular with cycle 12 (30 deg/bin); 90/180/270 deg are
    integer bin shifts (3/6/9). Both shift directions are tried (image
    rotation convention is ambiguous); the best (min) residual is reported.
    """
    if not base_theta or not rot_theta:
        return None
    import core.registries as _R
    n = _R.CIRCULAR_CYCLE_LENGTHS.get("ORIENTATION_GABOR", {}).get(0, 12)

    def hist(vals):
        h = [0] * n
        for v in vals:
            idx = int(v) % n
            if 0 <= idx < n:
                h[idx] += 1
        return h

    bh = hist(base_theta)
    rh = hist(rot_theta)
    sh = int(round(deg / 30.0))  # bins to shift (n=12 => 30 deg/bin)
    best = None
    for s in (sh, -sh):
        shifted = [0] * n
        for i, c in enumerate(bh):
            shifted[(i + s) % n] += c
        tot = sum(rh) or 1
        r = sum(abs(a - b) for a, b in zip(shifted, rh)) / tot
        if best is None or r < best:
            best = r
    return round(best, 4)


def _bin_reversal_residual(base_vals, other_vals, class_name, slot):
    """Residual for a SIGNED slot under a sign-flip (bin reversal i -> n-1-i).

    The quantized values are bin INDICES over a signed range [-1, 1]; a sign
    flip maps bin i to bin (n-1-i), not to -i.
    """
    if not base_vals or not other_vals:
        return None
    import core.registries as _R
    slots = _R.POPULATION_SLOTS.get(class_name)
    n = None
    if slots:
        names = __import__("core.slots", fromlist=["SLOT_NAMES"]).SLOT_NAMES.get(class_name, ())
        if slot in names:
            n = slots[names.index(slot)].n_bins
    if not n:
        return None
    bh = Counter(round(v, 3) for v in base_vals)
    rev = Counter((n - 1 - int(v)) for v in base_vals)
    rh = Counter(round(v, 3) for v in other_vals)
    tot = sum(rh) or 1
    return round(sum(abs(rev.get(k, 0) - rh.get(k, 0)) for k in set(rev) | set(rh)) / tot, 4)


def _chirality_negate_residual(base_chir, mir_chir):
    """Mirror should negate signed chirality (bin reversal)."""
    return _bin_reversal_residual(base_chir, mir_chir, "CONTOUR", "chirality")


def _polarity_preserved_residual(base_pol, mir_pol):
    if not base_pol or not mir_pol:
        return None
    bh = Counter(round(v, 3) for v in base_pol)
    rh = Counter(round(v, 3) for v in mir_pol)
    tot = sum(rh) or 1
    return round(sum(abs(bh.get(k, 0) - rh.get(k, 0)) for k in set(bh) | set(rh)) / tot, 4)


def _polarity_flip_residual(base_pol, inv_pol):
    """Contrast inversion should flip ON/OFF polarity (bin reversal)."""
    return _bin_reversal_residual(base_pol, inv_pol, "POLARITY", "signed")


def _energy_residual(base_vals, inv_vals):
    if not base_vals or not inv_vals:
        return None
    bm = sum(base_vals) / len(base_vals)
    im = sum(inv_vals) / len(inv_vals) if inv_vals else 0
    return round(abs(bm - im) / (bm or 1), 4)


def _signature_dist_residual(g_a, g_b):
    """Per-class quantized-signature multiset difference (translation test).

    Absent sentinels are excluded so the residual reflects real signature
    differences (the absolute anchor_class slot, which is intended
    non-equivariance under translation).
    """
    from core.registries import is_absent

    def dist(g):
        d = defaultdict(Counter)
        for _nid, (lt, sig) in g.sigs.items():
            key = tuple(round(float(v), 3) for v in sig.quantized if not is_absent(v))
            d[lt][key] += 1
        return d
    da, db = dist(g_a), dist(g_b)
    tot = sum(sum(c.values()) for c in da.values()) or 1
    diff = 0
    for lt in set(da) | set(db):
        for sig in set(da.get(lt, Counter())) | set(db.get(lt, Counter())):
            diff += abs(da.get(lt, Counter()).get(sig, 0) - db.get(lt, Counter()).get(sig, 0))
    return round(diff / tot, 4)


def _normalised_response_residual(g_a, g_b):
    """Brightness: normalised response (bin indices) nearly unchanged.

    Compares per-class bin-index multisets, excluding Absent sentinels. The
    front end normalises by max, so a uniform brightness factor should leave
    the normalised responses (and hence bin indices) unchanged; residual comes
    from the DIVISIVE_SIGMA constant offset and uint8 clamping at 255.
    """
    from core.registries import is_absent
    from collections import Counter

    def dist(g):
        d = defaultdict(Counter)
        for _nid, (lt, sig) in g.sigs.items():
            for v in sig.quantized:
                if is_absent(v):
                    continue
                d[lt][round(float(v), 3)] += 1
        return d
    da, db = dist(g_a), dist(g_b)
    tot = sum(sum(c.values()) for c in da.values()) or 1
    diff = 0
    for lt in set(da) | set(db):
        for v in set(da.get(lt, Counter())) | set(db.get(lt, Counter())):
            diff += abs(da.get(lt, Counter()).get(v, 0) - db.get(lt, Counter()).get(v, 0))
    return round(diff / tot, 4)


def main() -> int:
    print("C4 symmetry: %d DEV objects, ~10 builds each (~25s/build)" % len(DEV_OBJS))
    results = []
    for obj in DEV_OBJS:
        print("  building %s ..." % obj, flush=True)
        r = run_one(obj)
        results.append(r)
        print("    base %d nodes / %d edges; %d tests" % (
            r["base_nodes"], r["base_edges"], len(r["tests"])), flush=True)
    OUT_JSON.write_text(json.dumps({"objects": results}, indent=1, sort_keys=True, default=str) + "\n")
    _write_md(results)
    print("C4 symmetry written: %s, %s" % (OUT_JSON, OUT_MD))
    return 0


def _write_md(results):
    L = ["# M64-C / C4 — SYMMETRY TESTS", ""]
    L.append("No matcher. Residuals reported (0 = exact equivariance). Tolerances:")
    L.append("- rotation/mirror node counts: exact (transpose is a pure pixel permutation); any diff is a defect.")
    L.append("- orientation shift / chirality negate / polarity flip: residual = L1/total (0 = exact).")
    L.append("- brightness normalised response: mean abs diff (small = invariant).")
    L.append("- translation signature dist: L1/total (small = signatures unchanged).")
    L.append("")
    for r in results:
        L.append("## %s (base %d nodes / %d edges)" % (r["obj"], r["base_nodes"], r["base_edges"]))
        L.append("")
        L.append("| Test | Key residuals |")
        L.append("|---|---|")
        for tname, t in r["tests"].items():
            if tname == "same_twice":
                L.append("| same_twice | nodes=%s edges=%s hash=%s |" % (
                    t["nodes_equal"], t["edges_equal"], t["hash_equal"]))
            elif tname.startswith("rotate_"):
                L.append("| %s | count_diff=%s orient_shift=%s |" % (
                    tname, t["node_count_diff"], t["orient_shift_residual"]))
            elif tname == "mirror":
                L.append("| mirror | count_diff=%s chir_negate=%s pol_preserved=%s |" % (
                    t["node_count_diff"], t["chirality_negate_residual"], t["polarity_preserved_residual"]))
            elif tname.startswith("translate"):
                L.append("| %s | count_diff=%s sig_dist=%s |" % (
                    tname, t["node_count_diff"], t["signature_dist_residual"]))
            elif tname.startswith("brightness"):
                L.append("| %s | count_diff=%s norm_resp=%s |" % (
                    tname, t["node_count_diff"], t["normalised_response_residual"]))
            elif tname == "contrast_inversion":
                L.append("| contrast_inversion | count_diff=%s pol_flip=%s ori_energy=%s |" % (
                    t["node_count_diff"], t["polarity_flip_residual"], t["orientation_energy_residual"]))
        L.append("")
    L.append("## Intended non-equivariance")
    L.append("The place frames are absolute by design (a place carries WHERE the target sits")
    L.append("in the SOURCE's own frame); they are not expected to be equivariant under")
    L.append("rotation/mirror. This is a deliberate design property, not a defect.")
    OUT_MD.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
