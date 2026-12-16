"""M65 / STAGE 5 -- calibrate the SEPARATE Stage 5 channel null profile on the reserved objects.

WHAT THIS CALIBRATES.  Stage 5 Step 3 turns on the swap-pass budget share
(`MATCH_S5_SWAP_BUDGET_SHARE = 0.10`), which changes the per-channel aligner scores `s_c`
(the chance-corrected objective restricted to the channel's nodes/edges): the swap pass no
longer eats the whole pair budget, the assignment refinement runs to convergence, and the
scores move (probe pair: SURFACE 0.373718 -> 0.375343, BOUNDARY 0.377754 -> 0.377635).  The
channel null `mu_c` is the mean of `s_c` over UNRELATED graph pairs scored by the SAME
aligner, so it must be recalibrated under the Stage 5 switch.

DESIGN (same as `m64_channel_null.py`, which this tool reuses rather than copies):
  * the SAME 16 reserved reference objects (`Topology/m58_null_reserved.json`) and the SAME
    seeded 36-pair unrelated plan (`m58_calibrate_null._plan`) -- nothing touches DEV or
    FRESH, and Stage 4's frozen `matching/channel_null_profile.json` is NEVER rewritten;
  * the reference view is the stored `000-000` view of each reserved object;
  * the profile is written to `matching/channel_null_profile_s5.json`, which
    `channel_graphs.channel_null_profile_path()` selects ONLY while the Stage 5 switch is on;
  * provenance: `flag_digest` (folds every `MATCH_*`/`PLACEMENT_*`/`KP_*`/`FE_*` name -- so it
    moves with `MATCH_S5_SWAP_BUDGET_SHARE`), `kernel_digest`, `channel_kernel_digest`,
    `partition_digest`, plus explicit `stage` / `s5_swap_budget_share` fields.

Usage:
  python work/tools/m65_s5_channel_null.py --workers 2 --batch-size 4
  python work/tools/m65_s5_channel_null.py --workers 2 --resume
  python work/tools/m65_s5_channel_null.py --workers 2 --verify
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "work" / "tools"), str(ROOT / "Topology")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import importlib.util as _ilu  # noqa: E402

_spec = _ilu.spec_from_file_location("m64_channel_null", str(ROOT / "work" / "tools" / "m64_channel_null.py"))
M = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(M)

OUT = ROOT / "matching" / "channel_null_profile_s5.json"
PROGRESS = ROOT / "Topology" / "results" / "m65_s5_channel_null_progress.json"
STAGE = "m65-s5"
SHARE = 0.10

#: the S5 profile is the same schema (the loader validates it) plus provenance fields
SCHEMA = M.SCHEMA


def configure() -> Dict[str, Any]:
    cfg = M.configure()
    import parameters as P
    P.MATCH_S5_SWAP_BUDGET_SHARE = float(SHARE)
    P.MATCH_S5_CHANNEL_RELIABILITY = False   # the null is the mean of s_c; reliability is a fusion step
    P.MATCH_COHORT_CONTRAST = False
    P.MATCH_COHORT_SIGNAL_GATE = 0.25
    P.MATCH_COHORT_SHRINK_FLOOR = 0.20
    cfg["MATCH_S5_SWAP_BUDGET_SHARE"] = float(SHARE)
    return cfg


def _worker_task(item: Tuple[int, str, str]) -> Dict[str, Any]:
    """One plan pair in a fresh (spawned) worker configured for Stage 5."""
    global _READY
    if not globals().get("_READY"):
        configure()
        globals()["_READY"] = True
    rec: Dict[str, Any] = {"pair_index": int(item[0]), "pair": [item[1], item[2]]}
    try:
        rec.update(M.score_pair(item[1], item[2]))
    except Exception as exc:                               # pragma: no cover - reported
        rec["error"] = "%s: %s" % (type(exc).__name__, exc)
    rec["pid"] = os.getpid()
    try:
        from matching import placement_frontend as _FE
        _FE.clear_cells()
    except Exception:
        pass
    return rec


def main(args: argparse.Namespace) -> int:
    import parameters as P

    configure()
    pl = M.plan()
    prov = M.provenance()
    print("S5 plan=%d unrelated pairs; share=%.2f flag_digest=%s..."
          % (len(pl), float(SHARE), prov["flag_digest"][:16]), flush=True)
    if abs(float(P.MATCH_S5_SWAP_BUDGET_SHARE) - float(SHARE)) > 1e-12:
        raise RuntimeError("MATCH_S5_SWAP_BUDGET_SHARE did not stick")

    if args.verify:
        if not OUT.is_file():
            raise FileNotFoundError("no S5 channel null profile to verify: %s" % OUT)
        old = json.loads(OUT.read_text(encoding="utf-8"))
        for k in ("flag_digest", "kernel_digest", "channel_kernel_digest"):
            if old.get(k) != prov[k]:
                print("VERIFY: %s DIFFERS -- the stored S5 profile was calibrated under a "
                      "different %s; regenerate it" % (k, k), flush=True)
                return 2
        items = [(i, ka, kb) for i, (ka, kb) in enumerate(pl)]
        pairs: List[Dict[str, Any]] = []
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
                    i + 1, len(pl), ka, kb, "ERROR " + rec["error"] if "error" in rec else "ok"),
                    flush=True)
        agg = M.aggregate(pairs)
        worst, bad, checked = 0.0, [], 0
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
        print("VERIFY: %d/%d values agree to 1e-9; worst %.3e"
              % (checked - len(bad), checked, worst))
        for b in bad:
            print("   MISMATCH", b)
        return 0 if (not bad and worst <= 1e-9) else 1

    if PROGRESS.is_file() and not args.resume:
        raise FileExistsError("checkpoint exists; pass --resume or remove it explicitly: %s"
                              % PROGRESS)
    data: Dict[str, Any] = (json.loads(PROGRESS.read_text(encoding="utf-8"))
                            if PROGRESS.is_file() else {})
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
    data["schema"] = M.PROGRESS_SCHEMA
    data["stage"] = STAGE
    rows: List[Dict[str, Any]] = list(data.get("pairs") or [])
    done = {int(r["pair_index"]) for r in rows if "error" not in r}
    todo = [(i, ka, kb) for i, (ka, kb) in enumerate(pl) if i not in done]
    if args.max_pairs is not None:
        todo = todo[:args.max_pairs]
    print("todo=%d of %d pairs; workers=%d" % (len(todo), len(pl), args.workers), flush=True)

    def _save():
        tmp = PROGRESS.with_suffix(PROGRESS.suffix + ".tmp")
        tmp.write_text(json.dumps(data, sort_keys=True, indent=1) + "\n", encoding="utf-8")
        tmp.replace(PROGRESS)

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
                _save()
                print("  [%d/%d] #%03d %s x %s %.1fs%s"
                      % (i, len(todo), rec["pair_index"], rec["pair"][0], rec["pair"][1],
                         rec.get("align_s", 0.0),
                         (" ERROR " + rec["error"]) if "error" in rec else
                         " " + " ".join("%s=%.3f" % (ch, (rec.get("channels", {}).get(ch) or {}).get("score") or 0.0)
                                        for ch in ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE"))),
                      flush=True)
    else:
        for n, (idx, ka, kb) in enumerate(todo, 1):
            rec = _worker_task((idx, ka, kb))
            rows.append(rec)
            data["pairs"] = rows
            _save()
            print("  [%d/%d] #%03d %s x %s align=%.1fs%s"
                  % (n, len(todo), idx, ka, kb, rec.get("align_s", 0.0),
                     (" ERROR " + rec["error"]) if "error" in rec else " ok"), flush=True)
    print("batch done in %.1fs; rows=%d/%d" % (time.perf_counter() - t_all, len(rows), len(pl)),
          flush=True)

    ok_rows = [r for r in rows if "error" not in r]
    if len(ok_rows) < len(pl):
        print("partial calibration saved; resume with --resume (completed %d/%d pairs)"
              % (len(ok_rows), len(pl)), flush=True)
        return 0

    prof = M.build_profile(ok_rows, prov["flag_digest"], prov["kernel_digest"])
    prof["stage"] = STAGE
    prof["s5_swap_budget_share"] = float(SHARE)
    prof["s5_note"] = ("calibrated under MATCH_S5_SWAP_BUDGET_SHARE=%.2f on the same 16 reserved "
                       "M58 reference objects and the same 36-pair unrelated plan as the Stage 4 "
                       "profile (matching/channel_null_profile.json, which is not rewritten)"
                       % float(SHARE))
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
