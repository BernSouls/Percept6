"""M66 / STAGE 6 -- calibrate the DEDICATED Stage 6 channel null profile on res16.

WHAT THIS CALIBRATES.  Stage 6 Layer 1 (`MATCH_S6_FEATURE_EVIDENCE = True` with the
FIT32-learned `matching/feature_evidence_s6.json`) and the dedicated swap counter
(`MATCH_S6_SWAP_COUNTER = True`, share 0.10) both move the per-channel scores `s_c`,
so the chance nulls `mu_c` MUST be re-measured under exactly that arm.  The channel
null is the mean of `s_c` over UNRELATED graph pairs scored by the SAME aligner, so
the profile is calibrated on the same 16 reserved reference objects
(`Topology/m58_null_reserved.json`) and the same seeded 36-pair unrelated plan
(`m58_calibrate_null._plan`) as the Stage 4 / Stage 5 profiles -- res16 ONLY: zero
weights or tolerances are learned here (the feature profile was fit on fit32 by
`work/tools/m66_s6_fit.py` and is only APPLIED, never fitted, on these pairs).

Stage 4's `matching/channel_null_profile.json` and Stage 5's
`matching/channel_null_profile_s5.json` are NEVER rewritten.  The output carries
`stage: "m66-s6"` (the loader refuses any lower-stage content under an S6 arm) plus
the feature-profile sha256, so `--verify` re-checks flags, kernel, channel code AND
the exact learned profile the nulls were measured against, to 1e-9.

The declared S6 arm calibrated here (written down before the run):
  MATCH_S6_FEATURE_EVIDENCE=True, MATCH_S6_FEATURE_PROFILE=feature_evidence_s6.json,
  MATCH_S6_SWAP_COUNTER=True, MATCH_S6_SWAP_BUDGET_SHARE=0.10,
  plus the frozen Stage-5 base (share 0.10).  Cohort / pruning switches do not move
  s_c (they re-fuse or skip, never rescore a channel) and stay at their defaults.

Usage:
  python work/tools/m66_s6_channel_null.py --workers 2 --resume
  python work/tools/m66_s6_channel_null.py --workers 2 --verify
"""
from __future__ import annotations

import argparse
import hashlib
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

_spec = _ilu.spec_from_file_location(
    "m64_channel_null", str(ROOT / "work" / "tools" / "m64_channel_null.py"))
M = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(M)

OUT = ROOT / "matching" / "channel_null_profile_s6.json"
PROGRESS = ROOT / "Topology" / "results" / "m66_s6_channel_null_progress.json"
FEATURE_PROFILE = ROOT / "matching" / "feature_evidence_s6.json"
STAGE = "m66-s6"
SHARE = 0.10

SCHEMA = M.SCHEMA


def feature_profile_digest() -> str:
    if not FEATURE_PROFILE.is_file():
        raise FileNotFoundError(
            "the FIT32 feature profile is required before S6 null calibration: %s"
            % FEATURE_PROFILE)
    return hashlib.sha256(FEATURE_PROFILE.read_bytes()).hexdigest()


def configure() -> Dict[str, Any]:
    cfg = M.configure()
    import parameters as P
    #: the frozen Stage-5 base the Stage-6 arm builds on
    P.MATCH_S5_SWAP_BUDGET_SHARE = float(SHARE)
    P.MATCH_S5_CHANNEL_RELIABILITY = False   # reliability is a fusion step, not s_c
    P.MATCH_COHORT_CONTRAST = False
    #: [M66 audit fix 3] mirror the declared DEV arm's raw-evidence cohort gates
    #: (plan: signal_gate 0.10 / shrink_floor 0.05) instead of the unchecked
    #: Stage-4 defaults 0.25 / 0.20 -- the gates do not move s_c, but the profile's
    #: flag digest should describe the arm it was calibrated under.
    P.MATCH_COHORT_SIGNAL_GATE = 0.10
    P.MATCH_COHORT_SHRINK_FLOOR = 0.05
    #: THE DECLARED STAGE-6 ARM (see module docstring)
    P.MATCH_S6_FEATURE_EVIDENCE = True
    P.MATCH_S6_FEATURE_PROFILE = str(FEATURE_PROFILE)
    P.MATCH_S6_SWAP_COUNTER = True
    P.MATCH_S6_SWAP_BUDGET_SHARE = float(SHARE)
    P.MATCH_S6_COHORT_LIVE = False
    P.MATCH_S6_COHORT_RAW_EVIDENCE = False
    cfg["MATCH_S5_SWAP_BUDGET_SHARE"] = float(SHARE)
    cfg["MATCH_S6_FEATURE_EVIDENCE"] = True
    cfg["MATCH_S6_SWAP_COUNTER"] = True
    cfg["MATCH_S6_SWAP_BUDGET_SHARE"] = float(SHARE)
    return cfg


def _worker_task(item: Tuple[int, str, str]) -> Dict[str, Any]:
    """One plan pair in a fresh (spawned) worker configured for Stage 6."""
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
    prov["feature_profile_digest"] = feature_profile_digest()
    print("S6 plan=%d unrelated pairs; share=%.2f flag_digest=%s... feature=%s..."
          % (len(pl), float(SHARE), prov["flag_digest"][:16],
             prov["feature_profile_digest"][:16]), flush=True)
    if not (bool(P.MATCH_S6_FEATURE_EVIDENCE)
            and bool(P.MATCH_S6_SWAP_COUNTER)
            and abs(float(P.MATCH_S6_SWAP_BUDGET_SHARE) - float(SHARE)) <= 1e-12):
        raise RuntimeError("the declared S6 arm did not stick")

    digest_keys = ("flag_digest", "kernel_digest", "channel_kernel_digest",
                   "feature_profile_digest")
    if args.verify:
        if not OUT.is_file():
            raise FileNotFoundError("no S6 channel null profile to verify: %s" % OUT)
        old = json.loads(OUT.read_text(encoding="utf-8"))
        for k in digest_keys:
            #: the profile writes the feature digest under `s6_feature_profile_digest`
            #: (the m65 `build_profile` keys the other digests plainly); reading the
            #: plain name here returned None and always reported a false mismatch.
            stored = old.get("s6_feature_profile_digest"
                             if k == "feature_profile_digest" else k)
            if stored != prov[k]:
                print("VERIFY: %s DIFFERS -- the stored S6 profile was calibrated under a "
                      "different %s (stored=%r); regenerate it"
                      % (k, k, str(stored)[:16]), flush=True)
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
                    i + 1, len(pl), ka, kb,
                    "ERROR " + rec["error"] if "error" in rec else "ok"), flush=True)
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
    for k in digest_keys:
        if data.get("pairs") and data.get(k) not in (None, prov[k]):
            raise SystemExit("stored rows were measured under a different %s; refusing to "
                             "merge (remove %s to recalibrate)" % (k, PROGRESS))
    for k in digest_keys:
        data[k] = prov[k]
    data["schema"] = M.PROGRESS_SCHEMA
    data["stage"] = STAGE
    rows: List[Dict[str, Any]] = list(data.get("pairs") or [])
    done = {int(r["pair_index"]) for r in rows if "error" not in r}
    todo = [(i, ka, kb) for i, (ka, kb) in enumerate(pl) if i not in done]
    if args.max_pairs is not None:
        todo = todo[:args.max_pairs]
    print("todo=%d of %d pairs; workers=%d" % (len(todo), len(pl), args.workers),
          flush=True)

    def _save():
        tmp = PROGRESS.with_suffix(PROGRESS.suffix + ".tmp")
        tmp.write_text(json.dumps(data, sort_keys=True, indent=1) + "\n",
                       encoding="utf-8")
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
                         (" ERROR " + rec["error"]) if "error" in rec else " ok"),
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
    print("batch done in %.1fs; rows=%d/%d"
          % (time.perf_counter() - t_all, len(rows), len(pl)), flush=True)

    ok_rows = [r for r in rows if "error" not in r]
    if len(ok_rows) < len(pl):
        print("partial calibration saved; resume with --resume (completed %d/%d pairs)"
              % (len(ok_rows), len(pl)), flush=True)
        return 0

    prof = M.build_profile(ok_rows, prov["flag_digest"], prov["kernel_digest"])
    prof["stage"] = STAGE
    prof["s6_swap_budget_share"] = float(SHARE)
    prof["s6_feature_profile"] = str(FEATURE_PROFILE.relative_to(ROOT))
    prof["s6_feature_profile_digest"] = prov["feature_profile_digest"]
    prof["s6_note"] = (
        "calibrated under MATCH_S6_FEATURE_EVIDENCE=True (FIT32-learned %s) and "
        "MATCH_S6_SWAP_COUNTER=True share=%.2f on the same 16 reserved M58 reference "
        "objects and the same 36-pair unrelated plan as the Stage 4/5 profiles "
        "(neither of which is rewritten); res16 was NOT used to learn any weight or "
        "tolerance" % (FEATURE_PROFILE.name, float(SHARE)))
    OUT.write_text(json.dumps(prof, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    PROGRESS.unlink(missing_ok=True)
    print("wrote %s: %d calibrated channels, uncalibrated %s"
          % (OUT.name, len(prof["null_by_channel"]), prof["uncalibrated_channels"]),
          flush=True)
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
