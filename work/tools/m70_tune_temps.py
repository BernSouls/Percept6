#!/usr/bin/env python3
"""[M70 v2.3 Block B] Per-channel temperature / sharpening tuner on fit32.

Consumes the per-pair per-dimension squared z-difference dump produced by
``m70_fit_vsim.py --dump-dz2 PATH`` (schema ``m70-dz2-v1``).  For every
channel it searches T_ch (smaller AND larger than the shipped literals
0.0771 / 0.1695 / 0.4415 / 0.2520) and a single per-channel sharpening
factor by OBJECT-LEVEL leave-one-object-out AUC on pair scores.  The old
e^-1 bisection temperature is reported ONLY as a diagnostic -- it is no
longer the tuning target.

A pair score is computed exactly like runtime: for each matched Place pair
``mean_d exp(-dz_d^2 / T)``, averaged over matched Place pairs, then
sharpened as ``score ** sharpening``.  No exp(-mean(dz^2)/T) path exists.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

import parameters as P
P.MATCH_M70_ENABLED = True

from matching.m70 import CHANNELS

SCHEMA = "m70-dz2-v1"
OLD_T = {"BOUNDARY": 0.0771, "COLOUR": 0.1695,
         "SURFACE": 0.4415, "STRUCTURE": 0.2520}
SHARP_GRID = (0.5, 0.75, 1.0, 1.5, 2.0)
T_MULT_GRID = tuple(float(x) for x in
                    np.geomspace(0.1, 10.0, 25))


def make_dz2_doc(dz_pairs: Sequence[Dict[str, List[List[float]]]],
                 labels: Sequence[bool], oa: Sequence[str],
                 ob: Sequence[str],
                 folds: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Build the JSON-safe per-pair per-dim dz^2 dump document."""
    if len(dz_pairs) != len(labels) or len(labels) != len(oa) \
            or len(ob) != len(oa):
        raise ValueError("dz2 doc length mismatch")
    rows = []
    for i, dp in enumerate(dz_pairs):
        matched = {}
        for ch in CHANNELS:
            matched[ch] = [[float(v) for v in row]
                           for row in (dp.get(ch) or [])]
        rows.append({"objects": [str(oa[i]), str(ob[i])],
                     "label": bool(labels[i]),
                     "fold": int(folds[i]) if folds is not None else 0,
                     "matched": matched})
    return {"schema": SCHEMA, "channels": list(CHANNELS),
            "rows": rows}


def write_dz2_doc(doc: Dict[str, Any], path) -> None:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True))
    tmp.replace(p)


def load_dz2_doc(path) -> Dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("schema") != SCHEMA:
        raise ValueError("unexpected dz2 dump schema %r" % (doc.get("schema"),))
    if list(doc.get("channels") or []) != list(CHANNELS):
        raise ValueError("dz2 dump channels mismatch")
    return doc


def _row_score(matched: Sequence[Sequence[float]], t: float,
               sharp: float) -> float:
    """Runtime-parity channel score for one view pair."""
    if not matched:
        return 0.0
    t = max(float(t), 1e-12)
    vals = []
    for dz in matched:
        arr = np.asarray(dz, dtype=np.float64)
        vals.append(float(np.mean(np.exp(-np.maximum(arr, 0.0) / t))))
    s = float(np.mean(vals))
    return float(max(min(s, 1.0), 0.0) ** float(sharp))


def _auc(y: Sequence[bool], s: Sequence[float]) -> Optional[float]:
    yy = np.asarray(y, dtype=bool)
    ss = np.asarray(s, dtype=np.float64)
    if yy.size == 0 or not np.any(yy) or not np.any(~yy):
        return None
    pos, neg = ss[yy], ss[~yy]
    return float(((pos[:, None] > neg[None, :]).sum()
                  + 0.5 * (pos[:, None] == neg[None, :]).sum())
                 / (len(pos) * len(neg)))


def _e1_diag(rows: Sequence[Dict[str, Any]], ch: str) -> Optional[float]:
    vals = []
    for r in rows:
        for dz in (r.get("matched") or {}).get(ch, []) or []:
            vals.extend(float(v) for v in dz)
    if not vals:
        return None
    D = np.asarray(vals, dtype=np.float64)
    target = math.exp(-1.0)

    def _agr(t):
        return float(np.mean(np.exp(-np.maximum(D, 0.0) / max(t, 1e-12))))

    lo, hi = 1e-5, 1e5
    if _agr(lo) > target:
        return float(lo)
    if _agr(hi) < target:
        return float(hi)
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if _agr(mid) < target:
            lo = mid
        else:
            hi = mid
    return float(math.sqrt(lo * hi))


def tune_channel(rows: Sequence[Dict[str, Any]], ch: str, *,
                 old_t: Optional[float] = None,
                 t_mult_grid: Sequence[float] = T_MULT_GRID,
                 sharp_grid: Sequence[float] = SHARP_GRID) -> Dict[str, Any]:
    """Object-level LOO AUC selection of (T_ch, sharpening) for one channel."""
    old_t = float(old_t if old_t is not None else OLD_T.get(ch, 0.25))
    t_grid = sorted(set([old_t] + [old_t * float(m) for m in t_mult_grid]))
    labels = [bool(r["label"]) for r in rows]
    objects = [tuple(r["objects"]) for r in rows]
    obj_set = sorted({o for pair in objects for o in pair})
    matched_all = [(r.get("matched") or {}).get(ch, []) or [] for r in rows]
    #: precompute score for every (T, sharp) candidate and row
    cands = [(t, sh) for t in t_grid for sh in sharp_grid]
    score_mat = np.zeros((len(cands), len(rows)), dtype=np.float64)
    for ci, (t, sh) in enumerate(cands):
        for i, m in enumerate(matched_all):
            score_mat[ci, i] = _row_score(m, t, sh)
    #: object-level LOO: choose candidate on train objects, score held object
    fold_aucs: List[float] = []
    for held in obj_set:
        test = np.asarray([held in pair for pair in objects], dtype=bool)
        train = ~test
        if not test.any() or not train.any():
            continue
        y_tr = [labels[i] for i in range(len(rows)) if train[i]]
        if not any(y_tr) or all(y_tr):
            continue
        best_ci, best_tr = 0, -1.0
        for ci in range(len(cands)):
            a = _auc(y_tr, score_mat[ci, train])
            if a is not None and a > best_tr + 1e-12:
                best_ci, best_tr = ci, a
        y_te = [labels[i] for i in range(len(rows)) if test[i]]
        if not any(y_te) or all(y_te):
            continue
        a_te = _auc(y_te, score_mat[best_ci, test])
        if a_te is not None:
            fold_aucs.append(a_te)
    #: full-grid pooled AUC for the selected candidate (diagnostic only)
    loo = float(np.mean(fold_aucs)) if fold_aucs else None
    #: choose final candidate by full-data pooled AUC ONLY after LOO report?
    #: To avoid label leakage in the reported LOO choice, select T by
    #: leave-one-object-out performance: evaluate each candidate's mean
    #: held-object AUC when selected by training folds.
    cand_loo: Dict[int, List[float]] = {ci: [] for ci in range(len(cands))}
    for held in obj_set:
        test = np.asarray([held in pair for pair in objects], dtype=bool)
        train = ~test
        if not test.any() or not train.any():
            continue
        y_tr = [labels[i] for i in range(len(rows)) if train[i]]
        y_te = [labels[i] for i in range(len(rows)) if test[i]]
        if not any(y_te) or all(y_te):
            continue
        for ci in range(len(cands)):
            a_te = _auc(y_te, score_mat[ci, test])
            if a_te is not None:
                cand_loo[ci].append(a_te)
    best_ci = 0
    best_score = -1.0
    for ci, vals in cand_loo.items():
        if not vals:
            continue
        s = float(np.mean(vals))
        if s > best_score + 1e-12:
            best_ci, best_score = ci, s
    best_t, best_sharp = cands[best_ci]
    return {
        "channel": ch, "old_T": round(old_t, 6),
        "T": round(float(best_t), 6),
        "sharpening": round(float(best_sharp), 6),
        "loo_auc": (round(float(best_score), 4) if best_score >= 0.0 else None),
        "loo_selected_fold_auc_mean": (round(loo, 4)
                                       if loo is not None else None),
        "t_e1_diag": (round(float(v), 6)
                      if (v := _e1_diag(rows, ch)) is not None else None),
        "n_rows": len(rows),
        "n_objects": len(obj_set),
        "t_grid": [round(float(t), 6) for t in t_grid],
        "sharp_grid": [float(s) for s in sharp_grid],
    }


def tune_doc(doc: Dict[str, Any], *, max_pairs: Optional[int] = None
             ) -> Dict[str, Any]:
    rows = list(doc.get("rows") or [])
    if max_pairs is not None:
        rows = rows[:int(max_pairs)]
    result = {"schema": "m70-temp-tune-v1", "channels": {},
              "method": ("object-level LOO AUC on pair scores, per-channel T "
                         "and sharpening; e^-1 value reported as diagnostic "
                         "only; never exp(-mean(dz^2)/T)")}
    for ch in CHANNELS:
        result["channels"][ch] = tune_channel(rows, ch)
    return result


def main() -> int:
    argv = sys.argv[1:]
    dz_path, out_path, max_pairs = None, None, None
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--dz2" and i + 1 < len(argv):
            dz_path = argv[i + 1]
            i += 2
            continue
        if a == "--out" and i + 1 < len(argv):
            out_path = argv[i + 1]
            i += 2
            continue
        if a == "--max-pairs" and i + 1 < len(argv):
            max_pairs = int(argv[i + 1])
            i += 2
            continue
        i += 1
    if not dz_path:
        raise SystemExit("usage: m70_tune_temps.py --dz2 PATH [--out PATH] "
                         "[--max-pairs N]")
    doc = load_dz2_doc(dz_path)
    res = tune_doc(doc, max_pairs=max_pairs)
    text = json.dumps(res, indent=1, sort_keys=True)
    if out_path:
        p = Path(out_path)
        if not p.is_absolute():
            p = ROOT / p
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
