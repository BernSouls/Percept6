"""[M70 Item 6] fit the calibrated LLR Evidence curves on FIT32 only.

usage:
  python work/tools/m70_llr_fit.py            # fit + write profile
  python work/tools/m70_llr_fit.py --verify   # reload + check contracts

Pairs (seed 20261217):
  same  : each fit32 object x its 3 view pairs among
          (090-022, 000-000, 045-000)            = 96 pairs
  cross : seeded partner/views per fit object     = 96 pairs
  res16 : seeded cross-only pairs from the m58 residual objects --
          fitted with NO positives -> must be EXACTLY neutral
          (max |llr| == 0.0, chance == 0.0): the zero-signal contract.

Curves: 4 channels x {node, edge} + BAG:bag (coarse-gate chamfer
agreement).  [v2.3 Block E] GEOM (aspect ratio) is dropped from
calibration and kept only as a raw diagnostic; node/edge statistics are
COVERAGE-AWARE (node_cov / topology_cov).  LOO-21: for each held-out fit
object, refit without any pair touching it, then score that object's own
same-vs-cross pairs -> per-curve AUC.

[v2.3 Blocks C/E] pair pool mode ``--pair-mode test_matched`` builds
fit32-only test-matched pairs (queries on views the library lacks, tilt
families 000/035/045/066, coarse_gate negatives with same-class siblings,
no identical-view negatives, two disjoint fit32 object folds) with
``--pool-meta`` / ``--max-pairs`` / ``--time-budget``.  The old pair mode
stays available via ``--pair-mode old``.

Phase B: [P0-3] the held-out FUSED LOO uses the exact shipped formula
mean_ch(node_c.score + edge_c.score) on the train-fitted curves (no 10th
curve on raw node+edge); [Req-5] a transparent fit32-only per-channel
weight vector is fitted, stored in the profile, and the LOO-21 reports
unweighted vs fit32-weighted fused side by side.

Writes Topology/m70_llr_profile.json (stamped kind='code' provenance).
FIT32 only -- never DEV, never CONFIRM.
Use ``--fit-fusion`` only to reproduce the historical logistic comparison.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import numpy as np                                                # noqa: E402

import parameters as P                                            # noqa: E402
P.MATCH_M70_ENABLED = True

import m58_labels as LB                                           # noqa: E402
import m70_cache as MC                                            # noqa: E402
from matching.m70 import CHANNELS, calibration as CAL             # noqa: E402
from matching.m70 import correspondence as CP                     # noqa: E402
from work.tools import m70_fusion as FU                             # noqa: E402
from matching.m70 import retrieval as RT                          # noqa: E402
from matching.m70.contracts import READOUT_TEMPERATURE            # noqa: E402
from matching.m70 import digests as MG                            # noqa: E402
from _m70_cache_manifest import manifest, verify_manifest, write_manifest  # noqa: E402

CORPUS = str(ROOT / "data" / "ETH-80-master")
VIEWS = ("090-022", "000-000", "045-000")
SEED = 20261217
OUT = ROOT / "Topology" / "m70_llr_profile.json"

#: [v2 Arena] ablation CLI defaults (shipped defaults).  Shared with
#: m70_fit_vsim.py so every refit tool accepts the same flags.
ABLATION_DEFAULTS = {
    "pool_mode": "point", "frame_mode": "radial",
    "vote_mode": "joint", "edge_weight_mode": "coupled",
    "refine_mode": "robust", "kind_mode": "strict",
    "emit_mode": "hard", "assign_mode": "union_best",
    "use_bag": True, "use_relational": True,
    "vsim_mode": "fixed", "vsim_profile": None,
}
#: [P2 fix] per-flag allowed values (validated loudly).
ABLATION_ALLOWED = {
    "pool_mode": ("point", "area"),
    "frame_mode": ("radial", "polarity_gated"),
    "vote_mode": ("joint", "per_channel"),
    "edge_weight_mode": ("coupled", "geometry_only"),
    "refine_mode": ("robust", "ls"),
    "kind_mode": ("strict", "soft"),
    "emit_mode": ("hard", "top2"),
    "assign_mode": ("union_best", "local"),
    "vsim_mode": ("fixed", "learned_static", "structure_modulated"),
}


def parse_ablation(argv):
    """Parse the v2 ablation flags (``--name value``) into a cfg dict.

    [v2.3 Block G] also accepts standalone booleans ``--use-bag`` /
    ``--no-bag`` and ``--use-relational`` / ``--no-relational``.
    """
    cfg = dict(ABLATION_DEFAULTS)
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--all-places":
            raise NotImplementedError(
                "--all-places end-to-end readout scale refitting is not yet wired in "
                "m70_llr_fit.py; use m70_fit_readouts.py --all-places"
            )
        if a == "--nested-object-cv":
            cfg["nested_object_cv"] = True
            i += 1
            continue
        if a.startswith("--"):
            k = a[2:].replace("-", "_")
            if k in ("use_bag", "no_bag", "use_relational", "no_relational"):
                base = k.replace("no_", "use_")
                cfg[base] = not k.startswith("no_")
                i += 1
                continue
            if k in ("bag", "relational") and a.startswith("--no-"):
                cfg["use_" + k] = False
                i += 1
                continue
            if k in ABLATION_DEFAULTS and i + 1 < len(argv):
                v = argv[i + 1]
                if k == "vsim_profile":
                    cfg[k] = None if v == "none" else v
                elif k in ABLATION_ALLOWED:
                    if v not in ABLATION_ALLOWED[k]:
                        raise SystemExit(
                            "bad value for %s: %r (allowed %s)"
                            % (a, v, ", ".join(ABLATION_ALLOWED[k])))
                    cfg[k] = v
                i += 2
                continue
            if a == "--tuned-temps" and i + 1 < len(argv):
                p = Path(argv[i + 1])
                if not p.is_absolute():
                    p = ROOT / p
                doc = json.loads(p.read_text())
                chans = doc.get("channels") or doc
                cfg["temperature_override"] = {
                    str(ch): float(v.get("T", v))
                    for ch, v in chans.items() if ch in CHANNELS}
                i += 2
                continue
            if a == "--sharpening" and i + 1 < len(argv):
                cfg["sharpening"] = float(argv[i + 1])
                i += 2
                continue
        i += 1
    return cfg


def ablation_key(cfg, profile_path=None):
    """Stable ablation key.  Includes the vsim profile CONTENT digest so
    two different profiles with the same mode never share a stats cache."""
    import hashlib
    d = {k: (bool(cfg[k]) if k == "vsim_profile" else cfg[k])
         for k in sorted(ABLATION_DEFAULTS)}
    for k in ("temperature_override", "sharpening", "gate_frac", "all_places", "nested_object_cv"):
        if cfg.get(k) is not None:
            d[k] = (dict(cfg[k]) if isinstance(cfg[k], dict)
                    else cfg[k])
    if profile_path:
        p = Path(profile_path)
        d["vsim_profile_sha1"] = (hashlib.sha1(p.read_bytes()).hexdigest()
                                   if p.exists() else "missing")
    return json.dumps(d, sort_keys=True)


DEFAULT_WORKERS = min(max((os.cpu_count() or 2) - 1, 1), 4)


def parse_workers(argv):
    """``--workers N`` (default: min(cpu-1, 4); 1 = serial fallback)."""
    workers = DEFAULT_WORKERS
    i = 0
    while i < len(argv):
        if argv[i] == "--workers" and i + 1 < len(argv):
            try:
                workers = int(argv[i + 1])
            except ValueError:
                raise SystemExit("bad --workers value %r" % (argv[i + 1],))
            if workers < 1:
                raise SystemExit("--workers must be >= 1")
            i += 2
            continue
        i += 1
    return int(workers)


def stats_ablation_key(cfg, profile_path=None):
    """Reusable per-pair stats cache key.

    Ablation-only fusion toggles (``use_bag``, ``use_relational``) are pinned
    to True: stats_for always computes BAG and relational per-pair values, so
    toggling those flags later must reuse the SAME pair statistics instead of
    recomputing all pairs.  Correspondence/build knobs (including assign_mode,
    vsim profile content, vote/edge/kind/refine modes, pool/frame/emit) stay
    in the key.
    """
    c = dict(cfg)
    c["use_bag"] = True
    c["use_relational"] = True
    c.pop("nested_object_cv", None)
    c.pop("all_places", None)
    return ablation_key(c, profile_path)


def parse_out(argv, default=None):
    """``--out <path>`` target profile path (default: OUT)."""
    out = Path(default) if default is not None else OUT
    for i, a in enumerate(argv):
        if a == "--out" and i + 1 < len(argv):
            out = Path(argv[i + 1])
            if not out.is_absolute():
                out = ROOT / out
    return out


def load_vsim(cfg):
    if not cfg.get("vsim_profile"):
        return None
    import m70_fit_vsim as VS
    prof, _ = VS.load_profile(cfg["vsim_profile"])
    if cfg["vsim_mode"] == "fixed":
        cfg["vsim_mode"] = prof.mode
    return prof


def feature_source(cfg, vsim):
    if vsim is None or cfg["vsim_mode"] == "fixed":
        return "raw_node_topology"
    if cfg["vsim_mode"] == "structure_modulated":
        return "vsim_node_mod+vsim_edge"
    return "vsim_node+vsim_edge"


def load_map(path, key, obj, cfg):
    return MC.load_map(path, key, obj, pool_mode=cfg["pool_mode"],
                       frame_mode=cfg["frame_mode"])


def load_geoms(path, key, obj, cfg):
    return MC.load_geoms(path, key, obj, pool_mode=cfg["pool_mode"],
                         frame_mode=cfg["frame_mode"],
                         emit_mode=cfg.get("emit_mode", "hard"))


def match_cfg(cfg, vsim):
    kw = dict(vote_mode=cfg["vote_mode"],
              edge_weight_mode=cfg["edge_weight_mode"],
              refine_mode=cfg["refine_mode"], kind_mode=cfg["kind_mode"],
              assign_mode=cfg.get("assign_mode", "union_best"),
              vsim=vsim, vsim_mode=cfg["vsim_mode"])
    for k in ("temperature_override", "sharpening", "gate_frac"):
        if cfg.get(k) is not None:
            kw[k] = cfg[k]
    return kw


def fit_objects():
    m = json.loads((ROOT / "Topology" / "m66_s6_fit_manifest.json").read_text())
    return sorted(m["fit_objects"])


def res16_objects():
    return sorted(set(json.loads(
        (ROOT / "Topology" / "m58_null_reserved.json").read_text())["residual"]))


def same_pairs(objs):
    out = []
    for o in objs:
        for i in range(len(VIEWS)):
            for j in range(i + 1, len(VIEWS)):
                out.append((o, VIEWS[i], o, VIEWS[j]))
    return out


def cross_pairs(objs, rng):
    out = []
    for o in objs:
        others = [x for x in objs if x != o]
        for _ in range(3):                    # 3 cross pairs per object = 96
            partner = others[int(rng.integers(len(others)))]
            va = VIEWS[int(rng.integers(len(VIEWS)))]
            vb = VIEWS[int(rng.integers(len(VIEWS)))]
            # canonical direction: lexicographic (object, view) first
            a, b = sorted([(o, va), (partner, vb)])
            out.append((a[0], a[1], b[0], b[1]))
    return out


def _class_of(obj):
    return str(obj).split("/")[0]


def build_nested_object_folds(pairs: Sequence[Any],
                              labs: Sequence[bool],
                              *,
                              n_folds: int = 4) -> List[Tuple[List[int], List[int]]]:
    """Group pairs into nested object folds without straddling pairs.

    Groups objects by ``_class_of(o)`` into ``n_eff = max(2, min(n_folds, len(classes)))``
    folds (fallback to object modulo if ``< 2`` classes). For each fold ``f``,
    ``tr_idx`` keeps pairs with BOTH endpoints outside fold ``f``, and ``va_idx``
    keeps pairs with BOTH endpoints inside fold ``f``.
    """
    objs = sorted(set([p[0] for p in pairs] + [p[2] for p in pairs]))
    classes = sorted(set(_class_of(o) for o in objs))
    if len(classes) >= 2:
        n_eff = max(2, min(int(n_folds), len(classes)))
        class_to_fold = {c: i % n_eff for i, c in enumerate(classes)}
        obj_to_fold = {o: class_to_fold[_class_of(o)] for o in objs}
    else:
        n_eff = max(2, min(int(n_folds), len(objs)))
        obj_to_fold = {o: i % n_eff for i, o in enumerate(objs)}

    splits: List[Tuple[List[int], List[int]]] = []
    for f in range(n_eff):
        tr_idx = [i for i, p in enumerate(pairs)
                  if obj_to_fold[p[0]] != f and obj_to_fold[p[2]] != f]
        va_idx = [i for i, p in enumerate(pairs)
                  if obj_to_fold[p[0]] == f and obj_to_fold[p[2]] == f]
        tr_same = sum(1 for i in tr_idx if labs[i])
        tr_cross = sum(1 for i in tr_idx if not labs[i])
        va_same = sum(1 for i in va_idx if labs[i])
        va_cross = sum(1 for i in va_idx if not labs[i])
        if tr_same == 0 or tr_cross == 0 or va_same == 0 or va_cross == 0:
            raise ValueError(
                "fold %d has degenerate label support: tr_same=%d, tr_cross=%d, va_same=%d, va_cross=%d"
                % (f, tr_same, tr_cross, va_same, va_cross)
            )
        splits.append((tr_idx, va_idx))
    return splits


def _tilt_of(view):
    v = str(view)
    head = v.split("-")[0]
    return head if head in ("000", "035", "045", "066") else head


def _gap_bin(va, vb):
    try:
        g = float(LB.view_gap(str(va), str(vb)))
    except Exception:
        a = str(va).split("-")[0]
        b = str(vb).split("-")[0]
        try:
            g = abs(float(a) - float(b))
        except Exception:
            return "unknown"
    if g < 15.0:
        return "<15"
    if g < 30.0:
        return "15-30"
    if g < 45.0:
        return "30-45"
    return ">=45"


def _forbidden_objects():
    """Objects that a fit32 pair pool must NEVER touch (dev16 + CONFIRM)."""
    forbidden = set()
    try:
        d = json.loads((ROOT / "Topology" / "m70_dev16_manifest.json")
                       .read_text())
        forbidden.update(str(x) for x in d.get("dev_objects") or [])
    except Exception:
        pass
    try:
        d = json.loads((ROOT / "Topology" / "m66_s6_fit_manifest.json")
                       .read_text())
        for q in ((d.get("confirm_audit") or {}).get("confirm_queries") or []):
            if isinstance(q, str):
                forbidden.add(LB.object_of(q) if "-" in q.split("/", 1)[1]
                              else q)
    except Exception:
        pass
    return forbidden


def build_test_matched_pool(metadata, *, max_pairs=None,
                            time_budget_s=None, seed=SEED):
    """[v2.3 Block C] Build the test-matched fit32 pair pool.

    ``metadata`` keys (all optional except queries):
      * ``fit_objects``: 32 fit32 object ids;
      * ``queries``: list of dicts ``{"object", "view", "tilt",
        "library": [[obj, view], ...], "gate_candidates": [[obj, view,
        score], ...]}``.  A query is skipped unless its view is absent from
        that object's library views (queries come from views the library
        lacks).
      * ``library``: fallback library rows (list of [obj, view] rows).
    Enforces: va != vb for every pair (no identical-view negatives);
    negatives come from ``gate_candidates`` top candidates (same-class
    siblings included when available, never random-only); two disjoint
    object folds inside fit32 (fold id from query object's sorted half);
    zero dev16 and zero CONFIRM objects.  Records counts by view gap, tilt
    family and same-class vs cross-class.
    """
    t_start = time.monotonic()
    fit_objs = list(metadata.get("fit_objects") or metadata.get("objects")
                    or [])
    if not fit_objs:
        fit_objs = fit_objects()
    fit_objs = sorted(set(str(o) for o in fit_objs))
    half = max(len(fit_objs) // 2, 1)
    fold_of = {o: (0 if i < half else 1) for i, o in enumerate(fit_objs)}
    if isinstance(metadata.get("folds"), dict):
        for o, f in metadata["folds"].items():
            if o in fold_of:
                fold_of[str(o)] = int(f)
    forbidden = set(_forbidden_objects())
    forbidden |= set(str(x) for x in (metadata.get("dev16") or []))
    forbidden |= set(str(x) for x in (metadata.get("confirm") or []))
    class_of = dict(metadata.get("classes") or {})

    def _cls(o):
        return str(class_of.get(o, _class_of(o)))

    default_lib = metadata.get("library") or []
    neg_per_query = int(metadata.get("negatives_per_query", 4))
    entries = []
    skipped = {"forbidden": 0, "identical_view": 0,
               "query_view_in_library": 0, "no_candidates": 0}
    queries = list(metadata.get("queries") or [])
    rng = np.random.default_rng(int(seed))
    for qi, q in enumerate(queries):
        if time_budget_s is not None and \
                (time.monotonic() - t_start) >= float(time_budget_s):
            break
        qo = str(q.get("object"))
        qv = str(q.get("view"))
        if qo not in fold_of or qo in forbidden:
            skipped["forbidden"] += 1
            continue
        fold = fold_of[qo]
        tilt = str(q.get("tilt") or _tilt_of(qv))
        lib = list(q.get("library") or default_lib or [])
        #: [v2.3 follow-up] normalise BOTH list rows and dict rows before the
        #: query-view-in-library leak check; dict rows must not be skipped.
        lib_all = [((str(r.get("object")), str(r.get("view")))
                    if isinstance(r, dict) else (str(r[0]), str(r[1])))
                   for r in lib]
        if any(lo == qo and lv == qv for lo, lv in lib_all):
            skipped["query_view_in_library"] += 1
            continue
        lib_rows = []
        for lo, lv in lib_all:
            if lo == qo and lv == qv:
                continue
            if lo in forbidden or lv == qv:
                continue
            if fold_of.get(lo, -1) != fold:
                continue
            lib_rows.append((lo, lv))
        positives = [(qo, qv, lo, lv) for lo, lv in lib_rows
                     if lo == qo and lv != qv]
        gates = list(q.get("gate_candidates") or [])
        cands = []
        for g in gates:
            if isinstance(g, dict):
                co, cv, score = (str(g.get("object")), str(g.get("view")),
                                 float(g.get("score", 0.0)))
            else:
                co, cv, score = str(g[0]), str(g[1]), float(g[2])
            if co == qo or cv == qv or co in forbidden:
                if cv == qv:
                    skipped["identical_view"] += 1
                continue
            if fold_of.get(co, -1) != fold:
                continue
            cands.append((co, cv, score))
        #: NO identical-view negatives (va != vb enforced above)
        cands = [(co, cv, sc) for co, cv, sc in cands if cv != qv]
        cands.sort(key=lambda t: (-t[2], t[0], t[1]))
        chosen = []
        seen = set()
        for co, cv, sc in cands:
            key = (co, cv)
            if key in seen:
                continue
            seen.add(key)
            chosen.append((co, cv))
            if len(chosen) >= neg_per_query:
                break
        #: ensure same-class sibling inclusion when the gate offers one
        if not any(_cls(co) == _cls(qo) for co, _cv in chosen):
            siblings = [(co, cv) for co, cv, _sc in cands
                        if _cls(co) == _cls(qo)]
            if siblings:
                if len(chosen) >= neg_per_query and chosen:
                    chosen[-1] = siblings[0][:2]
                else:
                    chosen.append(siblings[0][:2])
        for p in positives:
            if p[1] == p[3]:
                skipped["identical_view"] += 1
                continue
            entries.append({"objects": (p[0], p[2]), "va": p[1],
                            "vb": p[3], "label": True,
                            "fold": fold, "tilt": tilt,
                            "same_class": True})
        for co, cv in chosen:
            if cv == qv:
                skipped["identical_view"] += 1
                continue
            entries.append({"objects": (qo, co), "va": qv, "vb": cv,
                            "label": False, "fold": fold, "tilt": tilt,
                            "same_class": _cls(co) == _cls(qo)})
        if not positives and not chosen:
            skipped["no_candidates"] += 1
    if max_pairs is not None and len(entries) > int(max_pairs):
        #: stratified deterministic cap: keep positives and negatives,
        #: spread across folds and tilt families
        buckets = {}
        for e in entries:
            key = (bool(e["label"]), int(e["fold"]), e["tilt"])
            buckets.setdefault(key, []).append(e)
        keep = []
        keys = sorted(buckets)
        for key in keys:
            arr = buckets[key]
            rng.shuffle(arr)
        idx = {k: 0 for k in keys}
        while len(keep) < int(max_pairs):
            grew = False
            for key in keys:
                if idx[key] < len(buckets[key]):
                    keep.append(buckets[key][idx[key]])
                    idx[key] += 1
                    grew = True
                    if len(keep) >= int(max_pairs):
                        break
            if not grew:
                break
        entries = keep
    report = {
        "n_pairs": len(entries),
        "by_view_gap": {},
        "by_tilt_family": {},
        "by_class": {"same_class": 0, "cross_class": 0},
        "by_label": {"same_object": 0, "cross_object": 0},
        "by_fold": {},
        "max_pairs": max_pairs,
        "time_budget_s": time_budget_s,
        "elapsed_s": round(time.monotonic() - t_start, 3),
        "zero_dev16": True, "zero_confirm": True,
        "skipped": skipped,
    }
    for e in entries:
        gb = _gap_bin(e["va"], e["vb"])
        report["by_view_gap"][gb] = report["by_view_gap"].get(gb, 0) + 1
        t = str(e["tilt"])
        report["by_tilt_family"][t] = \
            report["by_tilt_family"].get(t, 0) + 1
        ck = "same_class" if e["same_class"] else "cross_class"
        report["by_class"][ck] += 1
        lk = "same_object" if e["label"] else "cross_object"
        report["by_label"][lk] += 1
        fk = str(int(e["fold"]))
        report["by_fold"][fk] = report["by_fold"].get(fk, 0) + 1
        #: defensive invariants
        assert e["va"] != e["vb"], "identical-view pair leaked"
    pairs = [(e["objects"][0], e["va"], e["objects"][1], e["vb"])
             for e in entries]
    labels = [bool(e["label"]) for e in entries]
    folds = [int(e["fold"]) for e in entries]
    pair_meta = [{"same_class": bool(e["same_class"]),
                  "tilt": str(e["tilt"]),
                  "fold": int(e["fold"])} for e in entries]
    return {"pairs": pairs, "labels": labels, "folds": folds,
            "pair_meta": pair_meta, "report": report}


def load_pool_metadata(path):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return json.loads(p.read_text(encoding="utf-8"))


def _view_artifacts(oa, va, cfg, cache):
    """Load (PlaceMap, ChannelGeometry, BAG feature matrix) once per view.

    The in-memory cache is local to one stats_for call / worker chunk, so
    repeated pairs over the same view reuse the loaded map/geometries and
    place_features (BAG/coarse-gate) without leaking across runs.
    """
    path = LB.image_path(CORPUS, oa, view=va)
    key = "%s:%s" % (oa, va)
    ck = (path, key, oa)
    got = cache.get(ck)
    if got is not None:
        return got
    pa = load_map(path, key, oa, cfg)
    _, ga = load_geoms(path, key, oa, cfg)
    try:
        feats = RT.place_features(pa)
    except Exception:
        feats = None
    got = (pa, ga, feats)
    cache[ck] = got
    return got


def _stats_one_pair(pair, cfg, vsim, feature, cache):
    oa, va, ob, vb = pair
    pa, ga, qf = _view_artifacts(oa, va, cfg, cache)
    pb, gb, pf = _view_artifacts(ob, vb, cfg, cache)
    res = CP.match_pair(pa, pb, geoms_a=ga, geoms_b=gb,
                        **match_cfg(cfg, vsim))
    sc = res["scores"]
    cov = float(sc.get("coverage", 0.0))
    use_vsim = feature != "raw_node_topology"
    if use_vsim:
        nkey = ("vsim_node_mod"
                if feature == "vsim_node_mod+vsim_edge" else "vsim_node")
        ns, es = sc[nkey], sc["vsim_edge"]
        ns = {ch: float(ns[ch]) * cov for ch in CHANNELS}
        es = {ch: float(es[ch]) * cov for ch in CHANNELS}
    else:
        ns = sc.get("node_cov", sc["node"])
        es = sc.get("topology_cov", sc["topology"])
    sx, sy = res["global_scale"]
    try:
        if qf is not None and pf is not None:
            d = RT.chamfer_distance(qf, pf)
            bag = float(1.0 / (1.0 + d)) if math.isfinite(d) else 0.0
        else:
            bag = 0.0
    except Exception:
        bag = 0.0
    return {
        "node": {ch: float(ns[ch]) for ch in CHANNELS},
        "edge": {ch: float(es[ch]) for ch in CHANNELS},
        "geom": float(min(1.0, abs(math.log(sx / sy)) / math.log(2.0))),
        "bag": bag,
        "coverage": cov,
        "matched_count": float(sc.get("matched_pair_count",
                                      res.get("n_matched", 0))),
        "relational": float(sc.get("relational", 0.0)),
    }


def _stats_chunk_worker(payload):
    """Worker: compute indexed per-pair stats over a deterministic chunk."""
    chunk, cfg, vsim, feature = payload
    cache = {}
    out = {}
    for idx, pair in chunk:
        out[int(idx)] = _stats_one_pair(pair, cfg, vsim, feature, cache)
    return out


def _assemble_stats(records):
    node = {ch: [] for ch in CHANNELS}
    edge = {ch: [] for ch in CHANNELS}
    geom, bag = [], []
    coverage, matched_count, relational = [], [], []
    for rec in records:
        for ch in CHANNELS:
            node[ch].append(float(rec["node"][ch]))
            edge[ch].append(float(rec["edge"][ch]))
        geom.append(float(rec["geom"]))
        bag.append(float(rec["bag"]))
        coverage.append(float(rec["coverage"]))
        matched_count.append(float(rec["matched_count"]))
        relational.append(float(rec["relational"]))
    return {"node": node, "edge": edge, "geom": geom, "bag": bag,
            "coverage": coverage, "matched_count": matched_count,
            "relational": relational}


def stats_for(pairs, cfg=None, vsim=None, feature="raw_node_topology",
              workers=1, batch_size=150):
    """Run the shared correspondence once per pair; return coverage-aware
    stats plus BAG, coverage, matched_pair_count, relational and raw GEOM.

    [v2.3 Block E] node/edge statistics consume ``node_cov`` /
    ``topology_cov`` (coverage-aware), never the pre-coverage raw scores.
    [v2.3.1] ``workers > 1`` distributes deterministic chunks across a
    Windows-safe multiprocessing.Pool and reassembles by original pair index
    (pair order is preserved exactly).  Each worker chunk reuses loaded maps,
    geometries and BAG features across the pairs in that chunk.
    [v2.3.2] Resumable batch checkpointing under work/cache/m70/ keeps
    memory bounded and allows uninterrupted resumption across timeouts/OOMs.
    """
    cfg = cfg or dict(ABLATION_DEFAULTS)
    pairs = list(pairs)
    t0 = time.time()
    records = [None] * len(pairs)
    n_workers = max(int(workers), 1)

    import hashlib
    skey = stats_ablation_key(cfg, cfg.get("vsim_profile"))
    pair_sig = hashlib.sha1(json.dumps([list(p) for p in pairs], sort_keys=True).encode()).hexdigest()[:10]
    skey_sig = hashlib.sha1((skey + "|" + str(feature) + "|" + MG.m70_code_digest()).encode()).hexdigest()[:10]
    ckpt_dir = MC.CACHE_DIR / ("batch_stats_%s_%s" % (pair_sig, skey_sig))
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    n_batches = (len(pairs) + batch_size - 1) // batch_size
    for b_idx in range(n_batches):
        start = b_idx * batch_size
        end = min(len(pairs), start + batch_size)
        ckpt_file = ckpt_dir / ("batch_%04d_%04d.json" % (start, end))
        if ckpt_file.exists():
            try:
                batch_records = json.loads(ckpt_file.read_text())
                if len(batch_records) == end - start:
                    records[start:end] = batch_records
                    print("  pairs [%d..%d]/%d (resumed from batch ckpt)" % (start + 1, end, len(pairs)), flush=True)
                    continue
            except Exception:
                pass

        batch_pairs = pairs[start:end]
        batch_records = [None] * len(batch_pairs)
        if n_workers <= 1 or len(batch_pairs) <= 1:
            cache = {}
            for k, pair in enumerate(batch_pairs):
                batch_records[k] = _stats_one_pair(pair, cfg, vsim, feature, cache)
        else:
            n_chunks = min(len(batch_pairs), max(n_workers * 4, n_workers))
            chunk_size = max(1, (len(batch_pairs) + n_chunks - 1) // n_chunks)
            payloads = []
            for c_start in range(0, len(batch_pairs), chunk_size):
                chunk = list(enumerate(batch_pairs[c_start:c_start + chunk_size], start=c_start))
                payloads.append((chunk, cfg, vsim, feature))
            with Pool(n_workers) as pool:
                for out in pool.imap_unordered(_stats_chunk_worker, payloads):
                    for idx, rec in out.items():
                        batch_records[int(idx)] = rec

        ckpt_file.write_text(json.dumps(batch_records))
        records[start:end] = batch_records
        print("  pairs %d/%d (%.0fs, saved %s)" % (end, len(pairs), time.time() - t0, ckpt_file.name), flush=True)

    return _assemble_stats(records)


def auc(same_vals, cross_vals):
    """P(same > cross) + 0.5 ties; None when either side is empty."""
    if not same_vals or not cross_vals:
        return None
    s = np.asarray(same_vals, dtype=np.float64)
    c = np.asarray(cross_vals, dtype=np.float64)
    return float(((s[:, None] > c[None, :]).sum()
                  + 0.5 * (s[:, None] == c[None, :]).sum()) / (len(s) * len(c)))


def fit_all(node, edge, geom, labs, oa, ob, root=None, bag=None):
    """Fit 4 node + 4 edge LLR curves + BAG (coarse-gate chamfer).

    [v2.3 Block E] GEOM (aspect ratio) is NOT calibrated here; it stays a
    raw diagnostic only.
    """
    curves = {}
    for ch in CHANNELS:
        curves[CAL.curve_key(ch, "node")] = CAL.fit_evidence(
            node[ch], labs, oa, ob, ch, "node", root=root)
        curves[CAL.curve_key(ch, "edge")] = CAL.fit_evidence(
            edge[ch], labs, oa, ob, ch, "edge", root=root)
    if bag is not None:
        curves[CAL.curve_key(CAL.BAG_CHANNEL, "bag")] = CAL.fit_evidence(
            bag, labs, oa, ob, CAL.BAG_CHANNEL, "bag", root=root)
    return curves


def fused_scores(curves, node, edge, idxs, weights=None):
    """[P0-3] the EXACT shipped fused formula: for pair i,
    mean_ch(node_curve.score(node[ch][i]) + edge_curve.score(edge[ch][i])),
    optionally channel-weighted (Req-5: weights normalised by their sum).
    GEOM is excluded (diagnostic-only curve)."""
    w = {ch: float((weights or {}).get(ch, 1.0)) for ch in CHANNELS}
    tw = sum(w.values()) or 1.0
    out = []
    for i in idxs:
        acc = 0.0
        for ch in CHANNELS:
            acc += w[ch] * (curves[CAL.curve_key(ch, "node")].score(node[ch][i])
                            + curves[CAL.curve_key(ch, "edge")].score(edge[ch][i]))
        out.append(acc / tw)
    return out


def channel_weights(node, edge, labs):
    """[Req-5 step 1] transparent non-negative per-channel weights, fit on
    fit32 ONLY: d_ch = mean(same raw node+edge) - mean(cross raw node+edge),
    clipped at 0, normalised to mean weight 1.  All-non-positive -> uniform.
    Re-computed inside each LOO fold from that fold's TRAIN pairs (the
    held-out object never influences its own weights)."""
    sep = {}
    n = len(labs)
    for ch in CHANNELS:
        same_v = [node[ch][i] + edge[ch][i] for i in range(n) if labs[i]]
        cross_v = [node[ch][i] + edge[ch][i] for i in range(n) if not labs[i]]
        sep[ch] = max(0.0, float(np.mean(same_v)) - float(np.mean(cross_v)))
    tot = sum(sep.values())
    if tot <= 0.0:
        return {ch: 1.0 for ch in CHANNELS}
    return {ch: 4.0 * sep[ch] / tot for ch in CHANNELS}


def loo_report(node, edge, geom, labs, oa, ob, held_list, tag="",
               bag=None):
    """Per-curve + fused LOO-21 AUCs (held-out object's own pairs).

    [v2.3 Block E] BAG is included when supplied; GEOM is NOT calibrated
    (dropped from curves, kept as a raw diagnostic report only).
    """
    keys = [CAL.curve_key(ch, r) for ch in CHANNELS for r in ("node", "edge")]
    if bag is not None:
        keys.append(CAL.curve_key(CAL.BAG_CHANNEL, "bag"))
    per_key = {k: [] for k in keys + ["fused", "fused_weighted"]}
    for held in held_list:
        keep = [i for i, (a, b) in enumerate(zip(oa, ob)) if held not in (a, b)]
        here = [i for i in range(len(oa)) if i not in set(keep)]
        if not here:
            continue
        same_i = [i for i in here if labs[i]]
        cross_i = [i for i in here if not labs[i]]
        fitted = {}
        for ch in CHANNELS:
            for rel, arr in (("node", node[ch]), ("edge", edge[ch])):
                k = CAL.curve_key(ch, rel)
                ev = CAL.fit_evidence([arr[i] for i in keep],
                                      [labs[i] for i in keep],
                                      [oa[i] for i in keep], [ob[i] for i in keep],
                                      ch, rel)
                fitted[k] = ev
                a = auc([ev.score(arr[i]) for i in same_i],
                        [ev.score(arr[i]) for i in cross_i])
                if a is not None:
                    per_key[k].append(a)
        if bag is not None:
            kb = CAL.curve_key(CAL.BAG_CHANNEL, "bag")
            evb = CAL.fit_evidence([bag[i] for i in keep],
                                   [labs[i] for i in keep],
                                   [oa[i] for i in keep],
                                   [ob[i] for i in keep],
                                   CAL.BAG_CHANNEL, "bag")
            fitted[kb] = evb
            ab = auc([evb.score(bag[i]) for i in same_i],
                     [evb.score(bag[i]) for i in cross_i])
            if ab is not None:
                per_key[kb].append(ab)
        fh = fused_scores(fitted, node, edge, here)
        af = auc([fh[j] for j, i in enumerate(here) if labs[i]],
                 [fh[j] for j, i in enumerate(here) if not labs[i]])
        if af is not None:
            per_key["fused"].append(af)
        w_fold = channel_weights(
            {ch: [node[ch][i] for i in keep] for ch in CHANNELS},
            {ch: [edge[ch][i] for i in keep] for ch in CHANNELS},
            [labs[i] for i in keep])
        fw = fused_scores(fitted, node, edge, here, weights=w_fold)
        aw = auc([fw[j] for j, i in enumerate(here) if labs[i]],
                 [fw[j] for j, i in enumerate(here) if not labs[i]])
        if aw is not None:
            per_key["fused_weighted"].append(aw)
    out = {}
    for k, v in per_key.items():
        if v:
            out[k] = {"mean_auc": round(float(np.mean(v)), 4),
                      "n": len(v), "min": round(float(np.min(v)), 4),
                      "max": round(float(np.max(v)), 4)}
    print("LOO%s:" % tag, json.dumps(out, indent=1, sort_keys=True), flush=True)
    return out


def parse_pair_args(argv):
    """[v2.3 Block C] CLI args for the test-matched pair pool."""
    out = {"pair_mode": "test_matched", "pool_meta": None,
           "max_pairs": None, "time_budget": None}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--pair-mode" and i + 1 < len(argv):
            v = argv[i + 1]
            if v not in ("test_matched", "old"):
                raise SystemExit("bad --pair-mode %r" % (v,))
            out["pair_mode"] = v
            i += 2
            continue
        if a == "--pool-meta" and i + 1 < len(argv):
            out["pool_meta"] = argv[i + 1]
            i += 2
            continue
        if a == "--max-pairs" and i + 1 < len(argv):
            out["max_pairs"] = int(argv[i + 1])
            i += 2
            continue
        if a == "--time-budget" and i + 1 < len(argv):
            out["time_budget"] = float(argv[i + 1])
            i += 2
            continue
        i += 1
    return out


def cmd_fit() -> int:
    objs = fit_objects()
    assert len(objs) == 32, len(objs)
    pair_args = parse_pair_args(sys.argv[1:])
    meta = None
    if pair_args["pool_meta"]:
        try:
            meta = load_pool_metadata(pair_args["pool_meta"])
        except FileNotFoundError as exc:
            raise SystemExit("pool metadata not found: %s" % exc)
    elif pair_args["pair_mode"] == "test_matched":
        for cand in (ROOT / "Topology" / "m70_fit32_pool_meta.json",
                     ROOT / "Topology" / "m70_pool_meta.json"):
            if cand.exists():
                meta = load_pool_metadata(cand)
                break
    pairs = labs = pair_folds = pair_report = None
    pair_mode_used = "old"
    if pair_args["pair_mode"] == "test_matched":
        if meta is None:
            raise SystemExit(
                "--pair-mode test_matched (the default) needs fit32 pool "
                "metadata. Build it with work/tools/m70_build_pool_meta.py "
                "or pass --pool-meta PATH. Use --pair-mode old only for "
                "the legacy synthetic/ablation pool.")
        pool = build_test_matched_pool(
            meta, max_pairs=pair_args["max_pairs"],
            time_budget_s=pair_args["time_budget"], seed=SEED)
        if not pool["pairs"]:
            raise SystemExit(
                "test-matched pool is empty (report: %s). Rebuild the pool "
                "metadata with work/tools/m70_build_pool_meta.py or pass "
                "--pair-mode old explicitly."
                % json.dumps(pool.get("report") or {}, sort_keys=True))
        pairs = pool["pairs"]
        labs = pool["labels"]
        pair_folds = pool["folds"]
        pair_report = pool["report"]
        pair_mode_used = "test_matched"
    else:
        same = same_pairs(objs)
        rng = np.random.default_rng(SEED)
        cross = cross_pairs(objs, rng)
        pairs = same + cross
        labs = [True] * len(same) + [False] * len(cross)
        fold_of = {o: (0 if i < max(len(objs) // 2, 1) else 1)
                   for i, o in enumerate(sorted(objs))}
        pair_folds = [fold_of.get(p[0], 0) for p in pairs]
        pair_report = {"mode": "old_diagnostic", "n_pairs": len(pairs),
                       "by_class": {"same_class": None, "cross_class": None}}
    oa = [p[0] for p in pairs]
    ob = [p[2] for p in pairs]
    n_same = int(sum(1 for x in labs if x))
    n_cross = len(labs) - n_same
    print("pair_mode=%s same=%d cross=%d (seed %d)"
          % (pair_mode_used, n_same, n_cross, SEED), flush=True)
    if pair_mode_used == "test_matched":
        print("pair pool report:", json.dumps(pair_report, sort_keys=True),
              flush=True)

    #: res16 TRUE-UNSEEN cross pairs (residual minus the 16 objects that
    #: overlap fit32) -- scored by the FITTED fit32 curves below.
    r16 = res16_objects()
    fit_set = set(objs)
    unseen = sorted(set(r16) - fit_set)
    assert len(set(r16) & fit_set) == 16, "res16/fit32 overlap must be 16"
    rng16 = np.random.default_rng(SEED + 1)
    r_pairs = cross_pairs(unseen, rng16)[:48]

    cfg = parse_ablation(sys.argv[1:])
    if cfg.get("all_places"):
        raise NotImplementedError(
            "--all-places end-to-end readout scale refitting is not yet wired in "
            "m70_llr_fit.py; use m70_fit_readouts.py --all-places"
        )
    if "--keep-structure-baseline" in sys.argv and \
            cfg.get("temperature_override"):
        cfg["temperature_override"] = dict(cfg["temperature_override"])
        cfg["temperature_override"]["STRUCTURE"] = float(
            READOUT_TEMPERATURE["STRUCTURE"])
    nested_splits = None
    if cfg.get("nested_object_cv"):
        nested_splits = build_nested_object_folds(pairs, labs, n_folds=4)

    vsim = load_vsim(cfg)
    workers = parse_workers(sys.argv[1:])
    akey = ablation_key(cfg, cfg.get("vsim_profile"))
    skey = stats_ablation_key(cfg, cfg.get("vsim_profile"))
    feature = feature_source(cfg, vsim)
    out_path = parse_out(sys.argv[1:])
    is_default_stats = (json.loads(skey) == {k: bool(v) if k == "vsim_profile"
                                            else v
                                            for k, v in ABLATION_DEFAULTS.items()})
    if is_default_stats:
        CACHE = ROOT / "work" / "cache" / "m70" / "llr_fit_stats.json"
    else:
        import hashlib
        h = hashlib.sha1(skey.encode()).hexdigest()[:10]
        CACHE = (ROOT / "work" / "cache" / "m70"
                 / ("llr_fit_stats_%s.json" % h))
    print("ablation:", akey, "stats_key:", skey, "workers:", workers,
          "features:", feature, flush=True)
    stat_keys = ("node", "edge", "geom", "bag", "coverage",
                 "matched_count", "relational")
    stats = r_stats = None
    stats_manifest = manifest(
        code_digest=MG.m70_code_digest(), profile_sha=None,
        config={"skey": skey, "feature": feature},
        pair_set={"pairs": pairs, "r_pairs": r_pairs},
    )
    if "--refit" not in sys.argv and CACHE.exists():
        verify_manifest(CACHE, stats_manifest)
        c = json.loads(CACHE.read_text())
        stored_skey = c.get("stats_ablation", c.get("ablation"))
        if c.get("pairs") != [list(p) for p in pairs] \
                or c.get("r_pairs") != [list(p) for p in r_pairs] \
                or stored_skey != skey \
                or c.get("feature_source") != feature \
                or not all(k in c for k in stat_keys):
            raise ValueError("stale LLR stats cache identity")
        stats = {k: c[k] for k in stat_keys}
        r_stats = {k: c[("r_" + k)] for k in stat_keys}
        print("stats: manifest-verified cache hit (%s)" % CACHE.name, flush=True)
    if stats is None:
        t0 = time.time()
        stats = stats_for(pairs, cfg, vsim, feature, workers=workers)
        r_stats = stats_for(r_pairs, cfg, vsim, feature, workers=workers)
        print("stats: %.0fs (cached -> %s)" % (time.time() - t0, CACHE),
              flush=True)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        payload = {"pairs": [list(p) for p in pairs],
                   "r_pairs": [list(p) for p in r_pairs],
                   "ablation": akey, "stats_ablation": skey,
                   "feature_source": feature}
        payload.update(stats)
        for k in stat_keys:
            payload["r_" + k] = r_stats[k]
        CACHE.write_text(json.dumps(payload))
        write_manifest(CACHE, stats_manifest)
    node = stats["node"]
    edge = stats["edge"]
    geom = stats["geom"]
    bag = stats["bag"]
    coverage = stats["coverage"]
    matched_count = stats["matched_count"]
    relational = stats["relational"]
    r_node = r_stats["node"]
    r_edge = r_stats["edge"]
    r_bag = r_stats["bag"]
    #: GEOM is raw diagnostic only (dropped from calibration by Block E)
    curves = fit_all(node, edge, geom, labs, oa, ob, bag=bag)
    weights = channel_weights(node, edge, labs)
    print("channel_weights:", json.dumps(weights, sort_keys=True), flush=True)
    for k, ev in curves.items():
        print("curve %-22s max|llr|=%.4f chance=%s" % (k, ev.max_abs, ev.chance),
              flush=True)

    # Fitted fusion is a historical comparison, not part of calibration.
    standardize_fusion = "--standardize-fusion" in sys.argv
    fit_fusion = "--fit-fusion" in sys.argv or standardize_fusion
    fusion_model = None
    if fit_fusion:
        fusion_rows = []
        for i in range(len(pairs)):
            fd = FU.feature_dict(
                bag=bag[i],
                node={ch: node[ch][i] for ch in CHANNELS},
                edge={ch: edge[ch][i] for ch in CHANNELS},
                coverage=coverage[i], matched_count=matched_count[i],
                relational=relational[i])
            fusion_rows.append({"features": fd, "label": bool(labs[i]),
                                "fold": int(pair_folds[i])})
        fusion_model = FU.fit_fusion_model(
            fusion_rows, use_bag=bool(cfg.get("use_bag", True)),
            use_relational=bool(cfg.get("use_relational", True)),
            standardize=standardize_fusion,
            fold_splits=nested_splits)
        FU.validate_model(fusion_model)
        print("fusion:", json.dumps({
            "l2": fusion_model.get("l2"),
            "oof_auc": fusion_model.get("oof_auc"),
            "fold_aucs": fusion_model.get("fold_aucs"),
            "features": fusion_model.get("feature_names")}, sort_keys=True),
            flush=True)

    # ---- score the FITTED curves on true-unseen res16 cross pairs ----
    def _arr(d, e, b, key):
        if key == CAL.curve_key(CAL.BAG_CHANNEL, "bag"):
            return b
        ch, rel = key.split(":")
        return d[ch] if rel == "node" else e[ch]
    res16_report = {}
    n_r = len(r_pairs)
    for k, ev in curves.items():
        vals = [ev.score(v) for v in _arr(r_node, r_edge, r_bag, k)]
        assert all(math.isfinite(v) for v in vals)
        res16_report[k] = {"mean": round(float(np.mean(vals)), 4),
                           "std": round(float(np.std(vals)), 4),
                           "median": round(float(np.median(vals)), 4),
                           "n": n_r, "chance": ev.chance}
    fused_r = [float(np.mean([curves[CAL.curve_key(ch, "node")].score(r_node[ch][i])
                              + curves[CAL.curve_key(ch, "edge")].score(r_edge[ch][i])
                              for ch in CHANNELS])) for i in range(n_r)]
    res16_report["fused_4ch"] = {"mean": round(float(np.mean(fused_r)), 4),
                                 "std": round(float(np.std(fused_r)), 4),
                                 "median": round(float(np.median(fused_r)), 4),
                                 "n": n_r, "chance": 0.0}
    res16_fusion = []
    if fusion_model is not None:
        for i in range(n_r):
            fd = FU.feature_dict(
                bag=r_bag[i],
                node={ch: r_node[ch][i] for ch in CHANNELS},
                edge={ch: r_edge[ch][i] for ch in CHANNELS},
                coverage=r_stats["coverage"][i],
                matched_count=r_stats["matched_count"][i],
                relational=r_stats["relational"][i])
            res16_fusion.append(FU.model_score(fusion_model, fd))
    print("res16 TRUE-UNSEEN cross pairs (n=%d, %d objects, overlap16 excluded),"
          " fitted-curve LLR:" % (n_r, len(unseen)), flush=True)
    for k in sorted(res16_report):
        r = res16_report[k]
        print("  %-22s mean=%8.4f std=%8.4f median=%8.4f"
              % (k, r["mean"], r["std"], r["median"]), flush=True)

    # ---- LOO-21 ----
    loo = loo_report(node, edge, geom, labs, oa, ob, CAL.LOO_OBJECTS,
                     bag=bag)

    CAL.save_profile(out_path, curves, extra={
        "fit": {"n_same": n_same, "n_cross": n_cross, "seed": SEED,
                "views": list(VIEWS), "fit_objects": objs,
                "pair_mode": pair_mode_used,
                "ablation": json.loads(akey), "feature_source": feature},
        "ablation": json.loads(akey),
        "feature_source": feature,
        "pair_mode": pair_mode_used,
        "pair_pool_report": pair_report,
        "coverage_aware": True,
        "bag_channel": True,
        "geom_calibrated": False,
        "raw_geom_diagnostic": {
            "mean_aspect_mismatch": round(float(np.mean(geom)), 4)
            if geom else None,
            "note": "GEOM dropped from calibration; raw diagnostic only"},
        "channel_weights": weights,
        "channel_weights_method": (
            "clip0(mean same (node+edge) - mean cross (node+edge)) per "
            "channel on fit32 pairs, normalised to mean weight 1; "
            "re-fit inside each LOO fold on TRAIN pairs only; node/edge "
            "inputs are coverage-aware (node_cov / topology_cov)"),
        "fusion": fusion_model,
        "fusion_tool_sha256": (hashlib.sha256(Path(FU.__file__).read_bytes()).hexdigest()
                               if fit_fusion else None),
        "fusion_method": (
            "L2-regularized logistic regression (pure NumPy) over BAG + "
            "4 coverage-aware node + 4 coverage-aware edge + coverage + "
            "matched_count + relational; penalty tuned by object-level "
            "cross-fit AUC inside fit32 (fold 0 -> fold 1, fold 1 -> "
            "fold 0); GEOM excluded; use_bag/use_relational toggles")
        if fit_fusion else None,
        "res16_fusion_mean": round(float(np.mean(res16_fusion)), 4)
        if res16_fusion else None,
        "nested_object_cv": bool(cfg.get("nested_object_cv", False)),
        "notes": {
            "M10": ("fit32 view overlap: READOUT_SCALES / "
                    "READOUT_TEMPERATURE and the LLR curves are all fitted "
                    "on the same fit32 objects/views -- correlated reuse, "
                    "disclosed, no cross-fitting claimed"),
            "M11": ("READOUT_SCALES used the first [:100] salience-ranked "
                    "Places per view while runtime matching uses up to 200 "
                    "Places -- subset mismatch, disclosed; "
                    "m70_fit_readouts.py --all-places refits on ALL Places"),
            "coverage_aware": ("[v2.3 Block E] calibration and evidence "
                               "consume coverage-aware node/edge stats "
                               "(node_cov/topology_cov) and include "
                               "matched_pair_count + coverage; BAG "
                               "(coarse-gate chamfer) is calibrated; GEOM "
                               "is raw diagnostic only"),
            "discrimination": ("4-channel 32-object discrimination incl. "
                               "STRUCTURE is the LOO-21 per-channel AUC set "
                               "above (keys <ch>:node / <ch>:edge + BAG:bag); "
                               "the old 5-object cross_view_discrimination "
                               "stays a fast smoke test only"),
        },
        "loo21": loo,
        "res16_unseen": {"n_pairs": n_r, "n_objects": len(unseen),
                         "overlap16_excluded": True,
                         "objects_source":
                             "Topology/m58_null_reserved.json residual minus "
                             "fit32 overlap (16)",
                         "per_curve": res16_report},
    })
    print("wrote", out_path, flush=True)
    return 0


def cmd_verify() -> int:
    out_path = parse_out(sys.argv[1:])
    curves, extra = CAL.load_profile(out_path)
    assert all(ev.chance == 0.0 for ev in curves.values())
    assert len(curves) == 2 * len(CHANNELS) + 1, sorted(curves)
    assert CAL.curve_key(CAL.BAG_CHANNEL, "bag") in curves, sorted(curves)
    assert not any(k.startswith(CAL.GEOM_CHANNEL + ":") for k in curves), \
        "GEOM must not be a calibrated curve (raw diagnostic only)"
    unseen = extra.get("res16_unseen") or {}
    assert unseen.get("n_pairs", 0) > 0 and unseen.get("overlap16_excluded"), \
        unseen
    for k, r in (unseen.get("per_curve") or {}).items():
        assert math.isfinite(r["mean"]) and r["chance"] == 0.0, (k, r)
    loo = extra.get("loo21") or {}
    w = extra.get("channel_weights") or {}
    assert set(w) == set(CHANNELS) and all(v >= 0.0 for v in w.values()), w
    assert "fused" in loo and "fused_weighted" in loo, sorted(loo)
    notes = extra.get("notes") or {}
    assert "M10" in notes and "M11" in notes, sorted(notes)
    assert "coverage_aware" in notes, sorted(notes)
    assert extra.get("coverage_aware") is True
    assert extra.get("geom_calibrated") is False
    assert "ablation" in extra and "feature_source" in extra, sorted(extra)
    assert "pair_pool_report" in extra and "fusion" in extra, sorted(extra)
    if extra["fusion"] is not None:
        FU.validate_model(extra["fusion"])
    print("verify OK: %d curves (BAG included, GEOM dropped), "
          "chance all 0.0, res16 unseen n=%s"
          % (len(curves), unseen.get("n_pairs")))
    print("  channel_weights:", json.dumps(w, sort_keys=True))
    for k in sorted(loo):
        print("  LOO %-22s mean_auc=%.4f n=%d"
              % (k, loo[k]["mean_auc"], loo[k]["n"]))
    return 0


def main() -> int:
    if "--verify" in sys.argv:
        return cmd_verify()
    return cmd_fit()


if __name__ == "__main__":
    raise SystemExit(main())
