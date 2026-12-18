"""M66 / STAGE 6 -- full DEV + Multi-View DEV under the S6 arm, with strict LOO routing
and the mechanism ablations, scored against the frozen Stage 5 baselines.

PROTOCOL (identical plans to Stage 5: `work/tools/m65_s5_dev.py`, same digests):
  * DEV  -- 192 pairs (16 dev objects x {N,M,F} x truth + 3 shortlist impostors).
  * MV   --  64 pairs x the 4 stored views (best-of-4 fused).

STRICT LOO ROUTING (zero leakage, plan section 1.3): a pair whose CANDIDATE id is in
`matching.feature_evidence.DEV_IMPOSTOR_OVERLAP` is scored with that id's
leave-one-out profile `matching/feature_evidence_s6_loo/<id>.json`; every other pair
uses the full `matching/feature_evidence_s6.json`.  Verified before the run:
(dev cands INTERSECT fit32) == overlap exactly, and no dev query is in fit32, so the
routing covers every fit32-touched pair and nothing else (60/192 DEV rows, 20/64 MV
rows are LOO-routed).  The `full` arm also scores each overlap-candidate DEV row a
second time under the FULL profile; `analyse` reports that raw number beside the
LOO-corrected one for diagnosis (the acceptance number is LOO-corrected).

ARMS (each scored on the same plan; S5 baseline numbers are frozen artifacts, not
rerun): `full` (all four mechanisms), `nofeature`, `noswap`, `nocohort` on DEV, and
`full` vs `noprune` on MV (prune is a view-list mechanism; it is a no-op on the
single-view DEV rows, so the DEV prune ablation is the MV one).  `full`/`noswap`/
`nocohort` read the ONE calibrated `matching/channel_null_profile_s6.json`; the
FE-off `nofeature` arm borrows the Stage-5 nulls under the explicit
`MATCH_S6_PROBE_ALLOW_BASE_NULLS=1` hatch (the S6 nulls are FE-on -- see
`apply_arm`), and `noswap`'s swap-on/off calibration delta is declared on its rows
as `null_profile_note`.  `nocohort` does NOT re-align: its per-pair `seg` rows are
copied from `full` (identical alignments) and only `_finalise` runs without the
live cohort.
Cohort is applied LIVE at group completion (plan 2.1): one `cohort_refuse` vector
per query group over raw-evidence records, stored as `final_score` on each row.

Usage:
  python work/tools/m66_s6_dev.py dev  --workers 2 --resume [--max-pairs N]
  python work/tools/m66_s6_dev.py mv   --workers 2 --resume
  python work/tools/m66_s6_dev.py dev  --analyse
  python work/tools/m66_s6_dev.py mv   --analyse
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "work" / "tools"), str(ROOT / "Topology")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import importlib.util as _ilu  # noqa: E402

_spec = _ilu.spec_from_file_location("m65_s5_dev", str(ROOT / "work" / "tools" / "m65_s5_dev.py"))
S5 = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(S5)

import parameters as P  # noqa: E402
from matching import placement_frontend as FE  # noqa: E402
import matching.feature_evidence as FEV  # noqa: E402
import matching.channel_graphs as CG  # noqa: E402
import m64_stage4_seg_arm as SA  # noqa: E402

DEV_OUT = ROOT / "Topology" / "m66_s6_dev.json"
MV_OUT = ROOT / "Topology" / "m66_s6_multiview_dev.json"
DEV_SUMMARY = ROOT / "Topology" / "m66_s6_dev_summary.json"
MV_SUMMARY = ROOT / "Topology" / "m66_s6_multiview_summary.json"
FEATURE_FULL = ROOT / "matching" / "feature_evidence_s6.json"
LOO_DIR = ROOT / "matching" / "feature_evidence_s6_loo"

SCHEMA_DEV = "m66-s6-dev-v1"
SCHEMA_MV = "m66-s6-multiview-dev-v1"

OVERLAP = set(FEV.DEV_IMPOSTOR_OVERLAP)

#: The declared S6 arm (see work/tools/m66_s6_channel_null.py -- the nulls were
#: calibrated under exactly these score-moving switches).
S6_BASE: Dict[str, Any] = {
    "MATCH_S6_FEATURE_EVIDENCE": True,
    "MATCH_S6_SWAP_COUNTER": True,
    "MATCH_S6_SWAP_BUDGET_SHARE": 0.10,
    "MATCH_S6_COHORT_LIVE": True,
    "MATCH_S6_COHORT_RAW_EVIDENCE": True,
    "MATCH_COHORT_CONTRAST": False,      # the live cohort replaces the analytic one
    "MATCH_S6_PRUNE": True,              # MV-only effect; no-op on single-view rows
    "MATCH_S6_PRUNE_VIEWS": 2,           # declared grid {1,2,3} vs the full 4
}

ARMS: Dict[str, Dict[str, Any]] = {
    "full": {},
    "nofeature": {"MATCH_S6_FEATURE_EVIDENCE": False},
    "noswap": {"MATCH_S6_SWAP_COUNTER": False},
    "nocohort": {"MATCH_S6_COHORT_LIVE": False, "MATCH_S6_COHORT_RAW_EVIDENCE": False},
    "noprune": {"MATCH_S6_PRUNE": False},
    #: [M66 / Step 1] EVERY Stage-6 switch off -- the arm must reproduce the
    #: settled Stage-5 rows bit-for-bit (feature evidence off, the dedicated
    #: swap counter off so the shipped S5 share path runs, live/raw cohort off
    #: with the Stage-5 analytic-cohort flag restored, view pruning off).  It
    #: reads the Stage-5 nulls through the normal share routing (share > 0 ->
    #: channel_null_profile_s5.json), never the S6 probe hatch.
    "alloff": {"MATCH_S6_FEATURE_EVIDENCE": False,
               "MATCH_S6_SWAP_COUNTER": False,
               "MATCH_S6_COHORT_LIVE": False,
               "MATCH_S6_COHORT_RAW_EVIDENCE": False,
               "MATCH_COHORT_CONTRAST": True,
               "MATCH_S6_PRUNE": False},
}
DEV_ARMS = ("alloff", "full", "nofeature", "noswap", "nocohort")
MV_ARMS = ("full", "noprune")

#: Frozen Stage 5 baselines (Topology/m65_s5_*_summary.json): DEV (auc, top1), MV best4.
S5_BASELINE_DEV = {"auc": 0.9028, "top1": 0.7917}
S5_BASELINE_MV = {"auc": 0.9375, "top1": 0.9375}

#: [M66 audit fix 3] the LIVE raw-evidence cohort must run on DEV at the Stage-5
#: baseline gates (plan M66_S6_PLAN.md) -- signal_gate 0.10 / shrink_floor 0.05 --
#: never the unchecked Stage-4 defaults 0.25 / 0.20 that `cohort_gate_params()`
#: falls back to when the flags are unset.
REQUIRED_COHORT_GATES = {"signal_gate": 0.10, "shrink_floor": 0.05}


def require_gates() -> Dict[str, float]:
    cg = CG.cohort_gate_params()
    for k, v in REQUIRED_COHORT_GATES.items():
        if abs(float(cg[k]) - float(v)) > 1e-12:
            raise SystemExit(
                "S6 DEV cohort gates must be %s (raw-evidence distribution, plan); "
                "got %s -- configure_s5 did not stick"
                % (REQUIRED_COHORT_GATES, cg))
    return cg


def arm_flags(arm: str) -> Dict[str, Any]:
    if arm not in ARMS:
        raise KeyError("unknown arm %r" % arm)
    flags = dict(S6_BASE)
    flags.update(ARMS[arm])
    return flags


#: [M66 null-routing fix] the ONE calibrated S6 null profile was measured with
#: MATCH_S6_FEATURE_EVIDENCE=ON and MATCH_S6_SWAP_COUNTER=ON together.  The
#: `nofeature` arm turns FE OFF while keeping the 0.10 swap counter, so reading the
#: S6 nulls there would score a FE-off arm against FE-on baselines; it borrows the
#: Stage-5 nulls through the EXPLICIT probe-only hatch instead (B5's declared
#: escape), never silently.  `noswap` keeps FE ON and therefore legitimately reads
#: the S6 profile -- the swap-on/off calibration delta is recorded on every row as
#: `null_profile_note` rather than hidden.
S5_NULL_PROFILE = ROOT / "matching" / "channel_null_profile_s5.json"
BASE_NULL_ARMS = frozenset({"nofeature"})
_base_nulls_env = False


def apply_arm(arm: str) -> Dict[str, Any]:
    global _base_nulls_env
    flags = arm_flags(arm)
    for k, v in flags.items():
        setattr(P, k, v)
    if arm in BASE_NULL_ARMS:
        os.environ["MATCH_S6_PROBE_ALLOW_BASE_NULLS"] = "1"
        os.environ["MATCH_CHANNEL_NULL_PROFILE"] = str(S5_NULL_PROFILE)
        _base_nulls_env = True
    elif _base_nulls_env:
        os.environ.pop("MATCH_S6_PROBE_ALLOW_BASE_NULLS", None)
        os.environ.pop("MATCH_CHANNEL_NULL_PROFILE", None)
        _base_nulls_env = False
    return flags


def null_routing(arm: str) -> Dict[str, str]:
    """The null profile path this arm reads + any declared calibration note."""
    path = str(CG.channel_null_profile_path())
    note = ""
    if arm == "nofeature":
        note = ("FE-off arm borrows channel_null_profile_s5.json under explicit "
                "MATCH_S6_PROBE_ALLOW_BASE_NULLS=1 (the S6 nulls are FE-on)")
    elif arm == "noswap":
        note = ("channel_null_profile_s6.json was calibrated with "
                "MATCH_S6_SWAP_COUNTER=ON; the noswap arm runs it OFF -- declared "
                "calibration mismatch, not re-calibrated")
    return {"null_profile_path": path, **({"null_profile_note": note} if note else {})}


def route_profile(cand: str) -> str:
    """Point MATCH_S6_FEATURE_PROFILE at the LOO profile for an overlap candidate,
    else at the full profile.  Returns the path used (for the row record)."""
    if cand in OVERLAP:
        p = LOO_DIR / (cand.replace("/", "_") + ".json")
        if not p.is_file():
            raise FileNotFoundError(
                "strict-LOO routing requires %s before scoring cand %s" % (p, cand))
        path = str(p)
    else:
        if not FEATURE_FULL.is_file():
            raise FileNotFoundError("missing fitted profile %s" % FEATURE_FULL)
        path = str(FEATURE_FULL)
    P.MATCH_S6_FEATURE_PROFILE = path
    return path


# --------------------------------------------------------------------------- scoring
def _score_dev_row(row: Dict[str, Any], arm: str) -> Dict[str, Any]:
    apply_arm(arm)
    #: [M66 / Step 1] an FE-off arm never READS a profile, so it must never route
    #: (or fail on) one: `route_profile` raises FileNotFoundError on the fitted
    #: files, which the `alloff` arm legitimately does not need -- the flag was
    #: just applied by `apply_arm`, so read it back instead of re-deriving.
    if bool(getattr(P, "MATCH_S6_FEATURE_EVIDENCE", False)):
        profile = route_profile(row["cand"])
    else:
        profile = ""
    rec = S5.score_dev_row(row)
    rec["arm"] = arm
    rec["profile"] = profile
    rec.update(null_routing(arm))     # [M66 null-routing fix] declared, not silent
    if arm == "full" and row["cand"] in OVERLAP:
        #: diagnosis score: the same pair under the FULL (non-LOO) profile.
        P.MATCH_S6_FEATURE_PROFILE = str(FEATURE_FULL)
        rec["seg_raw"] = S5.score_dev_row(row)["seg"]
        rec["profile_raw"] = str(FEATURE_FULL)
    return rec


def _load_rgb(path: str):
    from PIL import Image
    with Image.open(path) as im:
        return im.convert("RGB")


def _score_mv_row(row: Dict[str, Any], arm: str) -> Dict[str, Any]:
    apply_arm(arm)
    #: [M66 / Step 1] FE-off arms never read a profile -- see `_score_dev_row`.
    if bool(getattr(P, "MATCH_S6_FEATURE_EVIDENCE", False)):
        profile = route_profile(row["cand"])
    else:
        profile = ""
    rec: Dict[str, Any] = dict(row)
    rec["arm"] = arm
    rec["profile"] = profile
    rec.update(null_routing(arm))     # [M66 null-routing fix] declared, not silent
    nulls = CG.channel_nulls()
    raws = CG.channel_raw_nulls()
    #: [M66 / 2.3] coarse-to-fine: rank the stored views by the cheap histogram cue
    #: BEFORE any graph is built, then pack+score only the kept ones.
    keep = list(range(len(S5.STORED_VIEWS)))
    if bool(P.MATCH_S6_PRUNE) and int(P.MATCH_S6_PRUNE_VIEWS) < len(keep):
        k = max(1, int(P.MATCH_S6_PRUNE_VIEWS))
        t_cue = time.perf_counter()
        q_img = _load_rgb(SA.image_path(row["query"], row["query_view"]))
        v_imgs = [_load_rgb(SA.image_path(row["cand"], sv)) for sv in S5.STORED_VIEWS]
        order = CG.cheap_view_rank(q_img, v_imgs)
        keep = sorted(order[:k])
        rec["cue_order"] = [S5.STORED_VIEWS[i] for i in order]
        rec["pruned_views"] = [S5.STORED_VIEWS[i]
                               for i in range(len(S5.STORED_VIEWS)) if i not in keep]
        rec["t_cue"] = round(time.perf_counter() - t_cue, 3)
    t0 = time.perf_counter()
    qp = SA.pack(SA.image_path(row["query"], row["query_view"]))
    rec["t_q_graph"] = round(time.perf_counter() - t0, 2)
    views: List[Dict[str, Any]] = []
    for i in keep:
        sv = S5.STORED_VIEWS[i]
        t1 = time.perf_counter()
        cp = SA.pack(SA.image_path(row["cand"], sv))
        t_graph = time.perf_counter() - t1
        t2 = time.perf_counter()
        vrec = SA.view_record(qp, cp, nulls=nulls, raw_nulls=raws)
        seg = S5._slim_seg(vrec)
        seg["score"] = float(vrec["fused"]["score"])
        views.append({"stored_view": sv, "seg": seg,
                      "t_view": round(time.perf_counter() - t2, 2),
                      "t_graph": round(t_graph, 2)})
    rec["views"] = views
    rec["views_scored"] = len(views)
    return rec


def _task(kind: str, arm: str, row: Dict[str, Any]) -> Dict[str, Any]:
    global _READY
    if not globals().get("_READY"):
        S5.configure_s5()
        require_gates()                 # [M66 audit fix 3] raw-evidence gates checked
        globals()["_READY"] = True
    t0 = time.perf_counter()
    try:
        rec = (_score_dev_row(dict(row), arm) if kind == "dev"
               else _score_mv_row(dict(row), arm))
    except Exception as exc:                               # pragma: no cover - reported
        rec = dict(row)
        rec["arm"] = arm
        rec["error"] = "%s: %s" % (type(exc).__name__, exc)
    rec["pair_s"] = round(time.perf_counter() - t0, 2)
    rec["pid"] = os.getpid()
    return rec


# ------------------------------------------------------------------- live cohort / final
def _finalise(kind: str, arm: str, rows: List[Dict[str, Any]],
              only: Optional[set] = None) -> None:
    """Apply the LIVE cohort once per complete query group (plan 2.1) and store
    `final_score` on every row of the group.  Idempotent; `only` restricts the
    group keys touched (used by the run loop so each save costs O(group), not O(rows))."""
    flags = apply_arm(arm)
    #: apply_arm is REQUIRED here: `CG.cohort_refuse` reads P.MATCH_S6_COHORT_LIVE /
    #: MATCH_S6_COHORT_RAW_EVIDENCE / the gate flags at call time, and the parent
    #: process otherwise sits on configure_s5's Stage-5 state (contrast on, raw off)
    #: -- which would silently run the compressed analytic cohort instead of the S6
    #: live RAW path this harness exists to measure.
    live = bool(flags["MATCH_S6_COHORT_LIVE"])
    expected = 1 + S5.N_IMPOSTORS
    groups: Dict[Tuple, List[Dict[str, Any]]] = {}
    for r in rows:
        if r.get("arm") != arm or "error" in r:
            continue
        if kind == "dev":
            if "seg" not in r:
                continue
            key = (r["query"], r["bin"])
        else:
            if not r.get("views"):
                continue
            key = (r["query"],)
        if only is not None and key not in only:
            continue
        groups.setdefault(key, []).append(r)
    for grp in groups.values():
        if len(grp) != expected:
            continue                                        # incomplete group: wait
        grp.sort(key=lambda r: (not r.get("is_truth"), str(r["cand"])))
        if kind == "dev":
            recs = [r["seg"] for r in grp]
            raw_recs = [r.get("seg_raw") or r["seg"] for r in grp]
        else:
            #: object level: the best SCORED view of each candidate, then ONE cohort
            #: vector over those records (never per view).
            recs = [max(r["views"], key=lambda v: float(v["seg"]["score"]))["seg"]
                    for r in grp]
            raw_recs = recs
        if live:
            res = CG.cohort_refuse([{"fused": s.get("fused") or {}} for s in recs])
            scores = [float(s["score"]) for s in res["scores"]]
            applied = bool(res.get("applied"))
            if kind == "dev" and any(r.get("seg_raw") for r in grp):
                rres = CG.cohort_refuse([{"fused": s.get("fused") or {}}
                                         for s in raw_recs])
                raw_scores = [float(s["score"]) for s in rres["scores"]]
            else:
                raw_scores = None
        else:
            scores = [float(s.get("score", 0.0)) for s in recs]
            applied = False
            raw_scores = ([float(s.get("score", 0.0)) for s in raw_recs]
                          if kind == "dev" and any(r.get("seg_raw") for r in grp)
                          else None)
        for i, (r, sc) in enumerate(zip(grp, scores)):
            r["final_score"] = sc
            r["cohort_applied"] = applied
            if raw_scores is not None:
                r["raw_final_score"] = raw_scores[i]
            else:
                r.pop("raw_final_score", None)


# -------------------------------------------------------------------------------- run
def _key(kind: str, r: Dict[str, Any]) -> Tuple:
    if kind == "dev":
        return (str(r.get("arm")), str(r["query"]), str(r["cand"]), str(r["bin"]))
    return (str(r.get("arm")), str(r["query"]), str(r["cand"]))


_CKPT_EVERY = 16
_last_ckpt_n = -1


def _git_checkpoint(path: Path, n_rows: int) -> None:
    """[M66 push rule] path-scoped progress commit+push every `_CKPT_EVERY` rows.

    Multi-hour runs must keep `origin/arena/d8442001-percept6` current with SMALL
    JSON only (never .npz / caches).  A no-op when nothing changed (git reports
    'nothing to commit') and never fatal: a network hiccup must not kill the run.
    """
    global _last_ckpt_n
    if n_rows <= 0 or n_rows == _last_ckpt_n or n_rows % _CKPT_EVERY:
        return
    _last_ckpt_n = n_rows
    import subprocess
    rel = str(path.relative_to(ROOT))
    try:
        subprocess.run(["git", "add", "--", rel], cwd=str(ROOT), check=False,
                       capture_output=True, timeout=30)
        msg = "M66 %s progress: %d rows (checkpoint)" % (path.stem, n_rows)
        c = subprocess.run(["git", "commit", "-m", msg, "--", rel], cwd=str(ROOT),
                           capture_output=True, timeout=30)
        if c.returncode == 0:
            subprocess.run(["git", "push", "origin", "HEAD"], cwd=str(ROOT),
                           check=False, capture_output=True, timeout=60)
            print("  checkpoint pushed: %s (%d rows)" % (rel, n_rows), flush=True)
    except Exception as exc:                                # pragma: no cover
        print("  checkpoint skipped (%s)" % exc, flush=True)


def run(kind: str, args: argparse.Namespace) -> int:
    import concurrent.futures as _cf
    import multiprocessing as _mp

    arms = DEV_ARMS if kind == "dev" else MV_ARMS
    path = DEV_OUT if kind == "dev" else MV_OUT
    schema = SCHEMA_DEV if kind == "dev" else SCHEMA_MV
    plan = S5.dev_plan() if kind == "dev" else S5.mv_plan()
    keys_for_digest = (("query", "cand", "bin", "query_view", "stored_label") if kind == "dev"
                       else ("query", "cand", "query_view"))
    digest = S5.plan_digest(plan, keys_for_digest)
    S5.configure_s5()
    cohort_gates = require_gates()      # [M66 audit fix 3] 0.10 / 0.05, fail loud
    if not FEATURE_FULL.is_file():
        raise SystemExit("run work/tools/m66_s6_fit.py fit first: %s is missing" % FEATURE_FULL)
    data: Dict[str, Any] = (json.loads(path.read_text(encoding="utf-8"))
                            if path.is_file() else {})
    if data.get("plan_digest") not in (None, digest):
        raise SystemExit("stored rows belong to a different plan digest; refusing to merge")
    #: [M66 Step 0] code-digest key: every stored row must have been scored
    #: under THIS code + active profile/null.  Missing key = differ, so rows
    #: restored from before the fix are refused, never silently merged.
    _cdigest = FEV.code_digest()
    _stale = [r for r in (data.get("rows") or [])
              if r.get("code_digest") != _cdigest]
    if _stale:
        raise SystemExit(
            "REFUSED: %d stored row(s) keyed to a different code digest "
            "(e.g. %s keyed %s != current %s); move them to "
            "Topology/invalid_pre_fix/ and re-run"
            % (len(_stale), _key(kind, _stale[0]),
               _stale[0].get("code_digest"), _cdigest))
    done = {_key(kind, r) for r in (data.get("rows") or []) if "error" not in r}
    rows: List[Dict[str, Any]] = list(data.get("rows") or [])
    #: [M66 nocohort-reuse fix] `nocohort` shares its per-pair alignments with
    #: `full` byte-for-byte (only the live cohort differs at `_finalise`), so it
    #: must NOT re-align the plan: phase 1 scores the other arms, phase 2 below
    #: copies `full`'s completed rows and only re-runs `_finalise` without cohort.
    reuse_nocohort = kind == "dev" and "nocohort" in arms
    score_arms = tuple(a for a in arms
                       if not (reuse_nocohort and a == "nocohort"))
    todo: List[Tuple[str, Dict[str, Any]]] = []
    for row in plan:                       # row-major so arms share pack memos
        for arm in score_arms:
            if _key(kind, dict(row, arm=arm)) not in done:
                todo.append((arm, row))
    if args.max_pairs is not None:
        todo = todo[:args.max_pairs]
    print("S6 %s: plan=%d arms=%s done=%d todo=%d%s workers=%d"
          % (kind, len(plan), ",".join(arms), len(done), len(todo),
             " (nocohort reuses full)" if reuse_nocohort else "",
             args.workers), flush=True)

    def _save() -> None:
        rows.sort(key=lambda r: _key(kind, r))
        #: [M66 Step 0] stamp every row + the file with the digest it was
        #: scored under, so a later --resume can refuse mismatches.
        for r in rows:
            r["code_digest"] = _cdigest
        data.update({"schema": schema, "plan_digest": digest,
                     "code_digest": _cdigest,
                     "s6_base": dict(S6_BASE), "cohort_gates": dict(cohort_gates),
                     "arms": {a: arm_flags(a) for a in arms}, "rows": rows})
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n",
                       encoding="utf-8")
        os.replace(tmp, path)
        _git_checkpoint(path, len(rows))   # [M66 push rule] every 16 rows, small JSON

    for arm in arms:                       # resume: re-apply live cohort to loaded rows
        _finalise(kind, arm, rows)
    if todo:
        ctx = _mp.get_context("spawn")

        def _after(rec: Dict[str, Any]) -> None:
            if "error" in rec:
                _save()
                return
            key = ((rec["query"], rec["bin"]) if kind == "dev" else (rec["query"],))
            _finalise(kind, str(rec.get("arm")), rows, only={key})
            _save()

        if args.workers > 1:
            with _cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
                futs = [ex.submit(_task, kind, arm, row) for arm, row in todo]
                for i, fut in enumerate(_cf.as_completed(futs), 1):
                    rec = fut.result()
                    rows.append(rec)
                    _after(rec)
                    print("  [%d/%d] %s %s %s%s pair_s=%.1fs%s"
                          % (i, len(todo), rec.get("arm"), rec.get("query"),
                             rec.get("cand"),
                             ("/" + str(rec.get("bin"))) if kind == "dev" else "",
                             rec.get("pair_s", 0.0),
                             (" ERROR " + rec["error"]) if "error" in rec else ""),
                          flush=True)
        else:
            for i, (arm, row) in enumerate(todo, 1):
                rec = _task(kind, arm, row)
                rows.append(rec)
                _after(rec)
                print("  [%d/%d] %s %s %s%s pair_s=%.1fs%s"
                      % (i, len(todo), arm, rec.get("query"), rec.get("cand"),
                         ("/" + str(rec.get("bin"))) if kind == "dev" else "",
                         rec.get("pair_s", 0.0),
                         (" ERROR " + rec["error"]) if "error" in rec else ""),
                      flush=True)
    else:
        _save()
    if reuse_nocohort:
        #: phase 2: copy every completed `full` row into a `nocohort` row (same
        #: seg / seg_raw / profile -- identical alignments) and let the finalise
        #: pass below store plain per-pair scores without the live cohort.
        full_by_key = {_key("dev", r): r for r in rows if r.get("arm") == "full"}
        copied = skipped = 0
        for row in plan:
            k = _key("dev", dict(row, arm="nocohort"))
            if k in done:
                continue
            src = full_by_key.get(_key("dev", dict(row, arm="full")))
            if src is None or "error" in src:
                skipped += 1            # full not scored yet (or failed): retry later
                continue
            rec = dict(src)
            rec["arm"] = "nocohort"
            rec["reused_from"] = "full"
            rec["pair_s"] = 0.0
            rec["pid"] = os.getpid()
            rows.append(rec)
            copied += 1
        if copied or skipped:
            print("  nocohort reuse: copied %d full rows, %d awaiting full"
                  % (copied, skipped), flush=True)
        if copied:
            _save()
    for arm in arms:
        _finalise(kind, arm, rows)
    _save()
    return 0


# ------------------------------------------------------------------------- analysis
def _raw_get(r: Dict[str, Any]) -> Optional[float]:
    if r.get("raw_final_score") is not None:
        return float(r["raw_final_score"])
    return float(r["final_score"])


def analyse(kind: str) -> int:
    path = DEV_OUT if kind == "dev" else MV_OUT
    out_path = DEV_SUMMARY if kind == "dev" else MV_SUMMARY
    arms = DEV_ARMS if kind == "dev" else MV_ARMS
    S5.configure_s5()
    cohort_gates = require_gates()      # [M66 audit fix 3] recorded in the summary
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("rows") or []
    out: Dict[str, Any] = {"schema": (SCHEMA_DEV if kind == "dev" else SCHEMA_MV) + "-summary",
                           "s6_base": data.get("s6_base"),
                           "cohort_gates": dict(cohort_gates),
                           "s5_baseline": (S5_BASELINE_DEV if kind == "dev"
                                           else S5_BASELINE_MV),
                           "arms": {}, "raw_vs_loo": None}
    for arm in arms:
        a_rows = [r for r in rows if r.get("arm") == arm and "error" not in r
                  and r.get("final_score") is not None]
        get = (lambda r: float(r["final_score"]))
        if kind == "dev":
            summary = S5._dev_summary(a_rows, get)
        else:
            summary = S5._group_summary(a_rows, get)
        n_exh: Dict[str, int] = {ch: 0 for ch in CG.CHANNELS}
        n_tot: Dict[str, int] = {ch: 0 for ch in CG.CHANNELS}
        t_align = []
        views_scored = 0
        t_view = 0.0
        for r in a_rows:
            if kind == "dev":
                segs = [r.get("seg") or {}]
            else:
                segs = [v.get("seg") or {} for v in r.get("views") or []]
                views_scored += int(r.get("views_scored") or 0)
                t_view += sum(float(v.get("t_view") or 0.0) for v in r.get("views") or [])
            for seg in segs:
                t_align.append(float(seg.get("t_align") or 0.0))
                for ch in CG.CHANNELS:
                    c = (seg.get("channels") or {}).get(ch) or {}
                    n_tot[ch] += 1
                    if c.get("budget_exhausted"):
                        n_exh[ch] += 1
        out["arms"][arm] = {
            "flags": arm_flags(arm), "n_rows": len(a_rows), "pair_score": summary,
            #: [M66 null-routing fix] which null profile the arm actually read and
            #: any declared calibration mismatch (noswap) / probe borrow (nofeature)
            "null_profiles": sorted({r.get("null_profile_path") for r in a_rows
                                     if r.get("null_profile_path")}),
            "null_notes": sorted({r.get("null_profile_note") for r in a_rows
                                  if r.get("null_profile_note")}),
            "budget_exhausted": {ch: "%d/%d" % (n_exh[ch], n_tot[ch]) for ch in n_tot},
            "t_align": {"median": sorted(t_align)[len(t_align) // 2] if t_align else None,
                        "sum": round(sum(t_align), 1)},
        }
        if kind == "mv":
            out["arms"][arm]["views_scored"] = views_scored
            out["arms"][arm]["t_view_sum"] = round(t_view, 1)
        print("S6 %s arm=%s: %s  (S5 baseline %s)"
              % (kind, arm, json.dumps(summary), json.dumps(out["s5_baseline"])),
              flush=True)
    if kind == "dev":
        full_rows = [r for r in rows if r.get("arm") == "full" and "error" not in r
                     and r.get("final_score") is not None]
        n_raw = sum(1 for r in full_rows if r.get("raw_final_score") is not None)
        out["raw_vs_loo"] = {
            "n_rows_double_scored": n_raw,
            "loo_corrected": S5._dev_summary(full_rows, lambda r: float(r["final_score"])),
            "raw_full_profile": S5._dev_summary(full_rows, _raw_get),
        }
        print("S6 DEV raw-vs-LOO (double-scored %d rows): LOO %s | raw %s"
              % (n_raw, json.dumps(out["raw_vs_loo"]["loo_corrected"]["overall"]),
                 json.dumps(out["raw_vs_loo"]["raw_full_profile"]["overall"])),
              flush=True)
        #: [M66 audit fix 3 / plan 2.1] CHECK the declared signal_gate against the
        #: RAW positive-evidence distribution: the gate must sit at/below each
        #: channel's raw median (the Stage-5 failure was the compressed median
        #: 0.0391 < gate 0.10 zeroing SURFACE -- raw utilities must not repeat it).
        gate = float(REQUIRED_COHORT_GATES["signal_gate"])
        gate_check: Dict[str, Any] = {}
        for ch in CG.CHANNELS:
            vals = sorted(float(v) for v in (
                ((r.get("seg") or {}).get("fused") or {}).get("raw_utilities", {}).get(ch)
                for r in full_rows)
                if v is not None)
            if not vals:
                continue
            med = vals[len(vals) // 2]
            p90 = vals[min(len(vals) - 1, int(0.9 * len(vals)))]
            n_below = sum(1 for v in vals if v < gate)
            gate_check[ch] = {"raw_median": round(med, 4), "raw_p90": round(p90, 4),
                              "signal_gate": gate,
                              "gated_out_fraction": round(n_below / len(vals), 4),
                              "gate_at_or_below_median": bool(med >= gate)}
        out["raw_evidence_gate_check"] = gate_check
        bad = [ch for ch, d in gate_check.items() if not d["gate_at_or_below_median"]]
        print("S6 raw-evidence gate check (signal_gate=%.2f): %s%s"
              % (gate, json.dumps(gate_check),
                 ("  <-- WARNING channels gated above their raw median: %s" % bad)
                 if bad else ""), flush=True)
    if kind == "mv":
        pruned = {r.get("arm"): sum(len(r.get("pruned_views") or [])
                                    for r in rows if r.get("arm") == arm)
                  for arm in arms}
        out["views_pruned_total"] = pruned
    out_path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n",
                        encoding="utf-8")
    print("wrote %s" % out_path.relative_to(ROOT), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=("dev", "mv"))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    args = ap.parse_args()
    if args.analyse:
        return analyse(args.kind)
    return run(args.kind, args)


if __name__ == "__main__":
    raise SystemExit(main())
