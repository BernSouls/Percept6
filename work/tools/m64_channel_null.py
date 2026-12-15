"""M64 / STAGE 3 -- calibrate the PER-CHANNEL null profile on the reserved reference objects.

WHAT IT CALIBRATES.  With the four-channel partition (`matching/channel_graphs.py`) every
lens class belongs to exactly one of BOUNDARY / COLOUR / SURFACE / STRUCTURE and each channel
is aligned INDEPENDENTLY (`align_channel_symmetric`: the better of the two alignment
directions by channel score).  The channel score ``s_c`` is the chance-corrected objective
restricted to the channel's own nodes and edges, so its null is NOT the node null: it is the
mean of ``s_c`` over UNRELATED graph pairs that the same channel aligner scores.  That null is
what `channel_fusion.pair_score` needs for ``positive_evidence(s_c, mu_c)``.

SAME DESIGN AS M58 (`Topology/m58_calibrate_null.py`):
  * REFERENCE OBJECTS -- the SAME 16 reserved objects (`Topology/m58_null_reserved.json`:
    2 per class, seeded) that M58 reserves; they are excluded from every headline decision set
    by the M58 reservation, and nothing here touches DEV or FRESH;
  * REFERENCE PLAN -- the SAME 36 seeded unrelated pairs (`m58_calibrate_null._plan`): 8
    same-class pairs (one per class, two different instances) + 28 cross-class pairs, seeded;
  * REFERENCE VIEW -- the stored `000-000` view of each reserved object;
  * the profile carries the switch digest (`m58_calibrate_null.flag_digest`, which folds every
    `MATCH_*`/`PLACEMENT_*`/`KP_*`/`FE_*` name plus the whole front-end switch tuple and the
    named graph switches), the kernel digest, the partition digest, and the aligner view
    (`joined` -- DENSE_FIELD is a SURFACE member, so the channel partition must see the joined
    graph), so a profile can never be silently reused across a different graph, kernel or
    partition.

PER CHANNEL the profile records:
  * ``null_by_channel[c]``   -- mean over the plan of ``s_c`` (the clipped channel score);
  * ``raw_null_by_channel[c]`` -- mean over the plan of ``x_c`` (the PRE-CLIP channel score),
    which `channel_fusion.negative_evidence` reads against the raw null; when the mean is not
    in (0, 1) the clipped null is recorded instead and the profile says so;
  * ``samples_by_channel[c]`` -- number of plan pairs on which channel c was PRESENT and
    measured (a channel never measured is listed UNCALIBRATED, samples = 0, sentinel null 1.0
    -> zero positive evidence, never a fabricated baseline);
  * every pair's own (s_c, x_c) per channel under ``pairs`` so a re-read can audit any number
    without re-running the aligner.

The profile is written to ``matching/channel_null_profile.json``.  Nothing reads it until
`matching/channel_graphs.load_channel_null_profile` is asked; a missing file raises.

Usage:
  python work/tools/m64_channel_null.py --batch-size 4            # calibrate (resumable)
  python work/tools/m64_channel_null.py --batch-size 4 --resume
  python work/tools/m64_channel_null.py --verify                  # re-run the plan, compare 1e-9
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "Topology") not in sys.path:
    sys.path.insert(0, str(ROOT / "Topology"))

OUT = ROOT / "matching" / "channel_null_profile.json"
PROGRESS = ROOT / "Topology" / "results" / "m64_channel_null_progress.json"
RESERVED = ROOT / "Topology" / "m58_null_reserved.json"
SCHEMA = "m64-channel-null-v1"
PROGRESS_SCHEMA = "m64-channel-null-progress-v1"
SEED = 20261203


def _cal():
    from Topology import m58_calibrate_null as CAL
    return CAL


def reference_objects() -> List[str]:
    """The M58 reserved reference objects (the same 16; never regenerated here)."""
    if not RESERVED.is_file():
        raise FileNotFoundError("the M58 reserved reference set is required: %s" % RESERVED)
    reserved = json.loads(RESERVED.read_text(encoding="utf-8"))
    refs = [str(x) for x in reserved.get("reference_objects") or ()]
    if len(refs) != 16:
        raise RuntimeError("expected 16 reserved reference objects, got %d" % len(refs))
    return refs


def plan() -> List[Tuple[str, str]]:
    """The seeded 36-pair unrelated plan, identical to the M58 node-null calibrator's."""
    CAL = _cal()
    return [(str(a), str(b)) for a, b in CAL._plan(reference_objects())]


def configure() -> Dict[str, Any]:
    """Set the Phase 2R + joined front-end configuration and return the cached state."""
    import parameters as P
    from matching import placement_frontend as FE
    from matching.placement_bundle import shipped_weight

    #: Phase 2R (the gate's phase2r arm): the colour / field / grouping kernel whose graphs
    #: every Stage 3 channel read consumes.
    P.PLACEMENT_NODE_COLOUR = True
    P.PLACEMENT_NODE_COLOUR_LAM_L = 0.0
    P.CHROMATIC_OPPONENT_COLOR_CONSTANCY = True
    P.POLARITY_RICH_FIELD_UNIFIED = True
    P.EDGE_SURFACE_GROUPING_POST_TIER3 = True
    P.RECURRENT_GROUPING_ENABLED = False
    P.RECURRENT_GROUPING_STEPS = 4
    #: The channel partition carries DENSE_FIELD (a SURFACE member), so the aligned graph is
    #: the JOINED graph -- calibrate on the node set the channel aligner will actually read.
    P.PLACEMENT_DENSE_FIELD = True
    P.PLACEMENT_DENSE_JOIN = True
    #: the matcher arm the gate reads (identical to M62Harness(matcher="on"))
    P.MATCH_CORRESPONDENCE = True
    P.MATCH_CORRESPONDENCE_CHARGE = "off"
    P.PLACEMENT_SCORE_EVIDENCE = True
    P.PLACEMENT_SCORE_WEIGHT = 0.0
    #: [M64 / STAGE 4.1] THE SHIPPED CLIQUE K.  The Stage 4 read evaluates the shipped
    #: baseline at MATERIAL_CLIQUE_KNN_K = 6 (the shipped default), and the clique prunes
    #: TEXTURE_BOUNDARY / BORDER_OWNERSHIP candidates in COLOUR + SURFACE (measured: COLOUR
    #: channel edges 526 -> 471 on apple/1), so a null calibrated on K=0 graphs would not
    #: be the null of the graphs the Stage 4 evaluation reads.
    P.MATERIAL_CLIQUE_KNN_K = 6
    P.MATCH_OBJECTIVE = "chance_corrected"
    from matching.placement_bundle import shipped_weight as _sw
    for k, v in FE.matcher_flags(float(_sw())).items():
        setattr(P, k, v)
    FE.apply_recipe()
    #: the cell memo keys on path + dense flags only, never on the graph switches
    FE.clear_cells()
    return {
        "PLACEMENT_NODE_COLOUR": bool(P.PLACEMENT_NODE_COLOUR),
        "PLACEMENT_NODE_COLOUR_LAM_L": float(P.PLACEMENT_NODE_COLOUR_LAM_L),
        "CHROMATIC_OPPONENT_COLOR_CONSTANCY": bool(P.CHROMATIC_OPPONENT_COLOR_CONSTANCY),
        "POLARITY_RICH_FIELD_UNIFIED": bool(P.POLARITY_RICH_FIELD_UNIFIED),
        "EDGE_SURFACE_GROUPING_POST_TIER3": bool(P.EDGE_SURFACE_GROUPING_POST_TIER3),
        "RECURRENT_GROUPING_ENABLED": bool(P.RECURRENT_GROUPING_ENABLED),
        "PLACEMENT_DENSE_FIELD": bool(P.PLACEMENT_DENSE_FIELD),
        "PLACEMENT_DENSE_JOIN": bool(P.PLACEMENT_DENSE_JOIN),
        "MATCH_OBJECTIVE": str(P.MATCH_OBJECTIVE),
    }


def score_pair(ka: str, kb: str) -> Dict[str, Any]:
    """Align every channel of one unrelated pair; return per-channel s_c / x_c."""
    import matching.channel_graphs as CG
    from matching import placement_frontend as FE
    from Topology import m58_calibrate_null as CAL

    pa, pb = CAL._stored(*ka.split("/")), CAL._stored(*kb.split("/"))
    t0 = time.perf_counter()
    img_a, ga, _ = FE.cell(pa, "m64-channel-null")
    img_b, gb, _ = FE.cell(pb, "m64-channel-null")
    t_graph = time.perf_counter() - t0
    t0 = time.perf_counter()
    subs_a = CG.channel_subgraphs(ga.subgraph, ga.sigs, image=img_a)
    subs_b = CG.channel_subgraphs(gb.subgraph, gb.sigs, image=img_b)
    out: Dict[str, Any] = {}
    for ch in CG.CHANNELS:
        sa, sb = subs_a[ch], subs_b[ch]
        if (len(getattr(sa, "nodes", ()) or ()) <= 0
                or len(getattr(sb, "nodes", ()) or ()) <= 0):
            out[ch] = {"present": False, "score": None, "preclip": None}
            continue
        rec = CG.align_channel_symmetric(sa, sb, ga.sigs, gb.sigs, ch,
                                         images=(img_a, img_b))
        out[ch] = {
            "present": bool(rec.get("score") is not None),
            "score": (None if rec.get("score") is None else float(rec["score"])),
            "preclip": (None if rec.get("preclip") is None else float(rec["preclip"])),
            "n_a": int(len(sa.nodes)), "n_b": int(len(sb.nodes)),
            "n_mapped": int(rec.get("n_mapped", 0) or 0),
            "direction": rec.get("direction"),
        }
    #: [M64 / STAGE 4.1 fix 1.5] THE COLOUR-LAB KERNEL.  MATCH_CHANNEL_COLOUR_LAB swaps the
    #: COLOUR channel's node grid for the matcher's raw-CIELAB ring similarity -- a
    #: DIFFERENT kernel, so its null is measured here, on the same 36 reserved pairs, in
    #: the same pass (the COLOUR channel is ~100 nodes: a couple of seconds).
    import parameters as _P
    sa, sb = subs_a["COLOUR"], subs_b["COLOUR"]
    if (len(getattr(sa, "nodes", ()) or ()) > 0
            and len(getattr(sb, "nodes", ()) or ()) > 0):
        _old_lab = bool(getattr(_P, "MATCH_CHANNEL_COLOUR_LAB", False))
        try:
            _P.MATCH_CHANNEL_COLOUR_LAB = True
            rec = CG.align_channel_symmetric(sa, sb, ga.sigs, gb.sigs, "COLOUR",
                                             images=(img_a, img_b))
            out["COLOUR_LAB"] = {
                "present": bool(rec.get("score") is not None),
                "score": (None if rec.get("score") is None else float(rec["score"])),
                "preclip": (None if rec.get("preclip") is None else float(rec["preclip"])),
                "n_a": int(len(sa.nodes)), "n_b": int(len(sb.nodes)),
                "n_mapped": int(rec.get("n_mapped", 0) or 0),
            }
        finally:
            _P.MATCH_CHANNEL_COLOUR_LAB = _old_lab
    return {"channels": out, "graph_s": round(t_graph, 3),
            "align_s": round(time.perf_counter() - t0, 3)}


# ---------------------------------------------------------------------------------------------
# worker pool (spawn: each worker starts from a clean import state; cells cleared per task)
# ---------------------------------------------------------------------------------------------
_WORKER_READY = False


def _worker_task(item: Tuple[int, str, str]) -> Dict[str, Any]:
    global _WORKER_READY
    idx, ka, kb = item
    if not _WORKER_READY:
        configure()
        _WORKER_READY = True
    rec: Dict[str, Any] = {"pair_index": int(idx), "pair": [ka, kb]}
    try:
        rec.update(score_pair(ka, kb))
    except Exception as exc:                               # pragma: no cover - reported
        rec["error"] = "%s: %s" % (type(exc).__name__, exc)
    rec["pid"] = os.getpid()
    try:
        from matching import placement_frontend as _FE
        _FE.clear_cells()
    except Exception:
        pass
    return rec


# ---------------------------------------------------------------------------------------------
# aggregate
# ---------------------------------------------------------------------------------------------
def _mean(vals: List[float]) -> float:
    xs = sorted(float(v) for v in vals)
    return math.fsum(xs) / len(xs) if xs else float("nan")


def aggregate(pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Per-channel means over the completed plan pairs (deterministic order: pair_index)."""
    from matching.channel_graphs import CHANNELS

    ordered = sorted(pairs, key=lambda r: int(r["pair_index"]))
    scores: Dict[str, List[float]] = defaultdict(list)
    preclips: Dict[str, List[float]] = defaultdict(list)
    for r in ordered:
        if "error" in r:
            continue
        chans = r.get("channels") or {}
        for ch in CHANNELS:
            c = chans.get(ch) or {}
            if not c.get("present") or c.get("score") is None:
                continue
            scores[ch].append(float(c["score"]))
            if c.get("preclip") is not None:
                preclips[ch].append(float(c["preclip"]))
    null_by_channel: Dict[str, float] = {}
    raw_by_channel: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    uncal: List[str] = []
    raw_note: Dict[str, str] = {}
    for ch in CHANNELS:
        vals = scores.get(ch, [])
        if not vals:
            uncal.append(ch)
            counts[ch] = 0
            continue
        mu = _mean(vals)
        if not (0.0 <= mu < 1.0):
            raise RuntimeError("channel %s null outside [0,1): %r" % (ch, mu))
        null_by_channel[ch] = float(mu)
        counts[ch] = len(vals)
        raw_vals = preclips.get(ch, [])
        if raw_vals:
            rm = _mean(raw_vals)
            if 0.0 < rm < 1.0:
                raw_by_channel[ch] = float(rm)
                raw_note[ch] = "mean pre-clip channel score over the plan"
            else:
                raw_by_channel[ch] = float(mu)
                raw_note[ch] = ("mean pre-clip channel score %.6f outside (0,1); the clipped "
                                "null stands in (no relative tail can be scaled against it)"
                                % rm)
        else:
            raw_by_channel[ch] = float(mu)
            raw_note[ch] = "no pre-clip sample; the clipped null stands in"
    out = {"null_by_channel": null_by_channel, "raw_null_by_channel": raw_by_channel,
           "samples_by_channel": counts, "uncalibrated_channels": sorted(uncal),
           "raw_null_note": raw_note}
    #: [M64 / STAGE 4.1 fix 1.5] the COLOUR channel's null under MATCH_CHANNEL_COLOUR_LAB
    lab_scores: List[float] = []
    lab_pre: List[float] = []
    for r in ordered:
        if "error" in r:
            continue
        c = (r.get("channels") or {}).get("COLOUR_LAB") or {}
        if c.get("present") and c.get("score") is not None:
            lab_scores.append(float(c["score"]))
            if c.get("preclip") is not None:
                lab_pre.append(float(c["preclip"]))
    if lab_scores:
        mu_lab = _mean(lab_scores)
        if 0.0 <= mu_lab < 1.0:
            out["null_colour_lab"] = float(mu_lab)
            out["samples_colour_lab"] = len(lab_scores)
            rm = _mean(lab_pre) if lab_pre else float("nan")
            out["raw_null_colour_lab"] = float(rm if (0.0 < rm < 1.0) else mu_lab)
    return out


def build_profile(pairs: List[Dict[str, Any]], digest: str,
                  kernel: str) -> Dict[str, Any]:
    from matching.channel_graphs import CHANNELS, partition_digest

    agg = aggregate(pairs)
    ordered = sorted(pairs, key=lambda r: int(r["pair_index"]))
    per_pair = []
    for r in ordered:
        chans = r.get("channels") or {}
        per_pair.append({
            "pair_index": int(r["pair_index"]), "pair": list(r["pair"]),
            "channels": {ch: {k: (None if v is None else v)
                              for k, v in (chans.get(ch) or {}).items()
                              if k in ("present", "score", "preclip", "n_a", "n_b",
                                       "n_mapped")}
                         for ch in CHANNELS},
            "colour_lab": {k: (None if v is None else v)
                           for k, v in (chans.get("COLOUR_LAB") or {}).items()
                           if k in ("present", "score", "preclip", "n_a", "n_b",
                                    "n_mapped")},
        })
    return {
        "schema": SCHEMA,
        "seed": SEED,
        "phase2r": True,
        "estimator": ("per-channel mean over the seeded 36-pair UNRELATED plan of the "
                      "channel's OWN symmetric aligner score `s_c` (the chance-corrected "
                      "objective restricted to the channel's nodes/edges); raw_null is the "
                      "mean of the pre-clip channel score `x_c`; a channel never measured is "
                      "listed uncalibrated (sentinel null 1.0), never given a fabricated "
                      "baseline"),
        "reference_view": "000-000",
        "aligner_view": "joined",
        #: [M64 / STAGE 4.1] the shipped material-clique K the graphs were built at
        "material_clique_knn_k": int(__import__("parameters").MATERIAL_CLIQUE_KNN_K),
        "reference_objects": reference_objects(),
        "reference_pairs": [list(r["pair"]) for r in ordered],
        "partition_digest": partition_digest(),
        "null_by_channel": agg["null_by_channel"],
        "raw_null_by_channel": agg["raw_null_by_channel"],
        "raw_null_note": agg["raw_null_note"],
        "uncalibrated_channels": agg["uncalibrated_channels"],
        "samples_by_channel": agg["samples_by_channel"],
        "null_colour_lab": agg.get("null_colour_lab"),
        "raw_null_colour_lab": agg.get("raw_null_colour_lab"),
        "samples_colour_lab": agg.get("samples_colour_lab", 0),
        "pairs": per_pair,
        "flag_digest": digest,
        "kernel_digest": kernel,
        "channel_kernel_digest": channel_kernel_digest(),
        "leakage": ("references are the M58 reserved residual objects and are EXCLUDED from "
                    "the headline decision set; DEV and FRESH contribute nothing"),
        "how_uncalibrated_is_scored": (
            "null = 1.0 (and raw null 1.0): positive_evidence is zero by construction, so an "
            "uncalibrated channel contributes no invented positive evidence"),
    }


# ---------------------------------------------------------------------------------------------
# resumable store
# ---------------------------------------------------------------------------------------------
def _read_progress() -> Dict[str, Any]:
    if not PROGRESS.is_file():
        return {}
    return json.loads(PROGRESS.read_text(encoding="utf-8"))


def _atomic_write_progress(data: Dict[str, Any]) -> None:
    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    tmp = PROGRESS.with_suffix(PROGRESS.suffix + ".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    tmp.replace(PROGRESS)


def _plan_digest(pl: List[Tuple[str, str]]) -> str:
    return hashlib.sha256(json.dumps([list(p) for p in pl], sort_keys=True).encode()).hexdigest()


def channel_kernel_digest() -> str:
    """sha256 over the channel code that produced the per-channel scores.

    The M58 `kernel_digest` hashes the signature/similarity kernel; the channel score is ALSO
    a property of the channel partition, the k-NN edge builder, the aligner wiring and the
    fusion arithmetic (`matching/channel_graphs.py`, `matching/channel_fusion.py`).  Hashing
    those sources into the profile means a code change to the channel layer invalidates a
    stored channel null instead of silently describing a different computation.
    """
    here = ROOT / "matching"
    h = hashlib.sha256()
    for rel in ("channel_graphs.py", "channel_fusion.py"):
        f = here / rel
        h.update(rel.encode())
        h.update(f.read_bytes() if f.exists() else b"<missing>")
    return h.hexdigest()


def provenance() -> Dict[str, Any]:
    CAL = _cal()
    return {"plan_digest": _plan_digest(plan()), "flag_digest": CAL.flag_digest(),
            "kernel_digest": CAL.kernel_digest(),
            "channel_kernel_digest": channel_kernel_digest()}


def main(args: argparse.Namespace) -> int:
    import parameters as P
    from matching import placement_frontend as FE

    cfg = configure()
    pl = plan()
    prov = provenance()
    print("plan=%d unrelated pairs over %d reserved objects; flag_digest=%s..."
          % (len(pl), len(reference_objects()), prov["flag_digest"][:16]), flush=True)

    if args.verify:
        if not OUT.is_file():
            raise FileNotFoundError("no stored channel null profile to verify: %s" % OUT)
        old = json.loads(OUT.read_text(encoding="utf-8"))
        for k in ("flag_digest", "kernel_digest", "channel_kernel_digest"):
            if old.get(k) != prov[k]:
                print("VERIFY: %s DIFFERS -- the stored profile was calibrated under a "
                      "different %s; regenerate it" % (k, k), flush=True)
                return 2
        pairs: List[Dict[str, Any]] = []
        items = [(i, ka, kb) for i, (ka, kb) in enumerate(pl)]
        if args.workers > 1:
            import concurrent.futures as _cf
            import multiprocessing as _mp
            ctx = _mp.get_context("spawn")
            with _cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
                for n, rec in enumerate(ex.map(_worker_task, items), 1):
                    pairs.append(rec)
                    print("  verify %03d/%03d %s x %s %s" % (
                        n, len(pl), rec["pair"][0], rec["pair"][1],
                        "ERROR " + rec["error"] if "error" in rec else "ok"), flush=True)
        else:
            for i, (ka, kb) in enumerate(pl):
                rec = _worker_task((i, ka, kb))
                pairs.append(rec)
                print("  verify %03d/%03d %s x %s %s" % (
                    i + 1, len(pl), ka, kb,
                    "ERROR " + rec["error"] if "error" in rec else "ok"), flush=True)
        agg = aggregate(pairs)
        worst, bad = 0.0, []
        checked = 0
        for ch, v in sorted(agg["null_by_channel"].items()):
            a_ = old.get("null_by_channel", {}).get(ch)
            checked += 1
            if a_ is None:
                bad.append((ch, a_, v))
                continue
            d = abs(float(a_) - float(v))
            worst = max(worst, d)
            if d > 1e-9:
                bad.append((ch, a_, v, d))
        #: [M64 / STAGE 4.1 fix 1.5] the COLOUR-lab nulls travel with the profile too
        for key in ("null_colour_lab", "raw_null_colour_lab"):
            v = agg.get(key)
            if v is None:
                continue
            checked += 1
            a_ = old.get(key)
            if a_ is None:
                bad.append((key, a_, v))
                continue
            d = abs(float(a_) - float(v))
            worst = max(worst, d)
            if d > 1e-9:
                bad.append((key, a_, v, d))
        print("VERIFY: %d/%d values agree to 1e-9; worst %.3e"
              % (checked - len(bad), checked, worst))
        for b in bad:
            print("   MISMATCH", b)
        return 0 if (not bad and worst <= 1e-9) else 1

    if PROGRESS.is_file() and not args.resume:
        raise FileExistsError("checkpoint exists; pass --resume or remove it explicitly: %s"
                              % PROGRESS)
    data = _read_progress()
    if data.get("pairs") and data.get("plan_digest") not in (None, prov["plan_digest"]):
        raise SystemExit("stored rows belong to a different pair plan; refusing to merge")
    for k in ("flag_digest", "kernel_digest", "channel_kernel_digest"):
        if data.get("pairs") and data.get(k) not in (None, prov[k]):
            raise SystemExit("stored rows were measured under a different %s; refusing to "
                             "merge (remove %s to recalibrate)" % (k, PROGRESS))
    data["plan_digest"] = prov["plan_digest"]
    data["flag_digest"] = prov["flag_digest"]
    data["kernel_digest"] = prov["kernel_digest"]
    data["channel_kernel_digest"] = prov["channel_kernel_digest"]
    data["schema"] = PROGRESS_SCHEMA
    data["config"] = cfg
    rows: List[Dict[str, Any]] = list(data.get("pairs") or [])
    done = {int(r["pair_index"]) for r in rows if "error" not in r}
    if args.max_pairs is not None and args.max_pairs < 1:
        raise ValueError("max_pairs must be positive")
    todo: List[Tuple[int, str, str]] = []
    for i, (ka, kb) in enumerate(pl):
        if i in done:
            continue
        todo.append((i, ka, kb))
    if args.max_pairs is not None:
        todo = todo[:args.max_pairs]
    print("todo=%d of %d pairs; workers=%d" % (len(todo), len(pl), args.workers), flush=True)

    t_all = time.perf_counter()
    if args.workers > 1:
        import concurrent.futures as _cf
        import multiprocessing as _mp
        ctx = _mp.get_context("spawn")
        with _cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            futs = {ex.submit(_worker_task, t): t for t in todo}
            for i, fut in enumerate(_cf.as_completed(futs), 1):
                rec = fut.result()
                rows.append(rec)
                data["pairs"] = rows
                _atomic_write_progress(data)
                print("  [%d/%d] #%03d %s x %s %.1fs%s"
                      % (i, len(todo), rec["pair_index"], rec["pair"][0], rec["pair"][1],
                         rec.get("align_s", 0.0),
                         (" ERROR " + rec["error"]) if "error" in rec else
                         " " + " ".join("%s=%.3f" % (ch, (rec.get("channels", {}).get(ch)
                                                           or {}).get("score") or 0.0)
                                        for ch in ("BOUNDARY", "COLOUR", "SURFACE",
                                                   "STRUCTURE"))),
                      flush=True)
    else:
        for n, (idx, ka, kb) in enumerate(todo, 1):
            rec = _worker_task((idx, ka, kb))
            rows.append(rec)
            data["pairs"] = rows
            _atomic_write_progress(data)
            print("  [%d/%d] #%03d %s x %s graph=%.1fs align=%.1fs%s"
                  % (n, len(todo), idx, ka, kb, rec.get("graph_s", 0.0),
                     rec.get("align_s", 0.0),
                     (" ERROR " + rec["error"]) if "error" in rec else
                     " " + " ".join("%s=%.3f" % (ch, (rec.get("channels", {}).get(ch)
                                                       or {}).get("score") or 0.0)
                                    for ch in ("BOUNDARY", "COLOUR", "SURFACE",
                                               "STRUCTURE"))),
                  flush=True)
    print("batch done in %.1fs; rows=%d/%d" % (time.perf_counter() - t_all, len(rows),
                                               len(pl)), flush=True)

    ok_rows = [r for r in rows if "error" not in r]
    if len(ok_rows) < len(pl):
        print("partial calibration saved; resume with --resume (completed %d/%d pairs)"
              % (len(ok_rows), len(pl)), flush=True)
        return 0

    prof = build_profile(ok_rows, prov["flag_digest"], prov["kernel_digest"])
    OUT.write_text(json.dumps(prof, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    PROGRESS.unlink(missing_ok=True)
    print("wrote %s: %d calibrated channels, uncalibrated %s"
          % (OUT.name, len(prof["null_by_channel"]), prof["uncalibrated_channels"]), flush=True)
    for ch in sorted(prof["null_by_channel"]):
        print("  %-10s null=%.6f raw_null=%.6f n=%d"
              % (ch, prof["null_by_channel"][ch], prof["raw_null_by_channel"][ch],
                 prof["samples_by_channel"][ch]), flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--verify", action="store_true")
    raise SystemExit(main(ap.parse_args()))
