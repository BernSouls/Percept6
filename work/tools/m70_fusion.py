"""[M70 v2.3 Block E] L2-regularized logistic fusion over coverage-aware evidence.

Pure NumPy (no new dependencies).  Feature order is fixed:

    BAG + 4 node channels + 4 edge channels + coverage
        + matched_count + relational

``BAG`` is the coarse-gate chamfer agreement, ``node``/``edge`` are the
COVERAGE-AWARE calibrated statistics from ``correspondence._score``,
``coverage`` is sqrt(cov_a * cov_b), ``matched_count`` is the number of
matched Place pairs, and ``relational`` is the direct pairwise relational
term (bearing + distance ratio between matched pairs, no typed B edge
needed).

The fitter is strictly object-level cross-fit on two disjoint fit32 object
folds (fold 0 -> score fold 1, fold 1 -> score fold 0); the L2 penalty is
chosen by out-of-fold AUC inside fit32 only.  ``use_bag`` and
``use_relational`` toggle those feature blocks for ablations.  GEOM is not a
feature here (it stays a raw diagnostic only).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import CHANNELS

SCHEMA = "m70-fusion-v1"
FEATURE_NAMES: Tuple[str, ...] = (
    ("BAG",)
    + tuple("%s:node" % ch for ch in CHANNELS)
    + tuple("%s:edge" % ch for ch in CHANNELS)
    + ("coverage", "matched_count", "relational")
)
DEFAULT_L2_GRID: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)


def feature_dict(*, bag: float, node: Mapping[str, float],
                 edge: Mapping[str, float], coverage: float,
                 matched_count: float, relational: float) -> Dict[str, float]:
    d = {"BAG": float(bag), "coverage": float(coverage),
         "matched_count": float(matched_count),
         "relational": float(relational)}
    for ch in CHANNELS:
        d["%s:node" % ch] = float(node.get(ch, 0.0))
        d["%s:edge" % ch] = float(edge.get(ch, 0.0))
    return d


def _expand_feature_tokens(tokens: Sequence[str]) -> set:
    """Expand exact names, channel names (``STRUCTURE`` -> node+edge),
    and the block tokens ``nodes`` / ``edges``."""
    out = set()
    for token in tokens:
        t = str(token)
        if t in FEATURE_NAMES:
            out.add(t)
        elif t == "edges":
            out.update(n for n in FEATURE_NAMES if n.endswith(":edge"))
        elif t == "nodes":
            out.update(n for n in FEATURE_NAMES if n.endswith(":node"))
        elif t in CHANNELS:
            out.update(n for n in FEATURE_NAMES if n.startswith(t + ":"))
        else:
            raise ValueError("unknown fusion feature filter %r" % (token,))
    return out


def active_feature_names(use_bag: bool = True,
                         use_relational: bool = True,
                         include_features: Optional[Sequence[str]] = None,
                         exclude_features: Optional[Sequence[str]] = None
                         ) -> List[str]:
    out = []
    for name in FEATURE_NAMES:
        if name == "BAG" and not use_bag:
            continue
        if name == "relational" and not use_relational:
            continue
        out.append(name)
    if include_features is not None:
        keep = _expand_feature_tokens(include_features)
        out = [n for n in out if n in keep]
    if exclude_features is not None:
        drop = _expand_feature_tokens(exclude_features)
        out = [n for n in out if n not in drop]
    return out


def matrix_from_dicts(rows: Sequence[Mapping[str, float]],
                      names: Sequence[str]) -> np.ndarray:
    return np.asarray([[float(r.get(n, 0.0)) for n in names] for r in rows],
                      dtype=np.float64)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def _auc(y: Sequence[bool], scores: Sequence[float]) -> Optional[float]:
    yy = np.asarray(y, dtype=bool)
    ss = np.asarray(scores, dtype=np.float64)
    if yy.size == 0 or not np.any(yy) or not np.any(~yy):
        return None
    pos = ss[yy]
    neg = ss[~yy]
    return float(((pos[:, None] > neg[None, :]).sum()
                  + 0.5 * (pos[:, None] == neg[None, :]).sum())
                 / (len(pos) * len(neg)))


def fit_logistic(X: np.ndarray, y: Sequence[bool], *,
                 l2: float = 1.0, max_iter: int = 100,
                 tol: float = 1e-9, standardize: bool = True,
                 nonnegative: bool = False) -> Dict[str, Any]:
    """L2-regularized logistic regression (intercept unpenalized), NumPy only.

    ``standardize=True`` (default, baseline behaviour) standardizes features
    inside the solver and converts coefficients back to raw feature units.
    ``standardize=False`` fits the supplied matrix as-is and returns
    coefficients in that matrix's units (used by fit_fusion_model's explicit
    fold-local standardization path).
    ``nonnegative=True`` projects coefficients to w >= 0 at each step.
    """
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    yy = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    if n == 0 or yy.size != n or not np.any(yy > 0.5) or not np.any(yy <= 0.5):
        return {"coef": [0.0] * d, "intercept": 0.0, "l2": float(l2),
                "converged": False}
    if standardize:
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std = np.where(std < 1e-9, 1.0, std)
        Xs = (X - mean) / std
    else:
        mean = np.zeros(d, dtype=np.float64)
        std = np.ones(d, dtype=np.float64)
        Xs = X
    Xa = np.hstack([Xs, np.ones((n, 1), dtype=np.float64)])
    w = np.zeros(d + 1, dtype=np.float64)
    ridge = float(l2)
    converged = False
    if nonnegative:
        try:
            from scipy.optimize import minimize
        except ImportError as exc:
            raise ImportError("nonnegative=True requires scipy installed") from exc
        bounds = [(0.0, None)] * d + [(None, None)]

        def loss_and_grad(w_vec):
            z = Xa @ w_vec
            loss = float(np.mean(np.logaddexp(0.0, z) - yy * z) + 0.5 * ridge * np.sum(w_vec[:d] ** 2))
            p = _sigmoid(z)
            grad = (Xa.T @ (p - yy)) / float(n)
            grad[:d] += ridge * w_vec[:d]
            return loss, grad

        w0 = np.zeros(d + 1, dtype=np.float64)
        res = minimize(loss_and_grad, w0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": int(max_iter), "ftol": 0.0, "gtol": float(tol)})
        w = np.asarray(res.x, dtype=np.float64)
        converged = bool(res.success)
    else:
        for _ in range(int(max_iter)):
            p = _sigmoid(Xa @ w)
            grad = Xa.T @ (p - yy) / float(n)
            grad[:d] += ridge * w[:d]
            W = p * (1.0 - p)
            H = (Xa * W[:, None]).T @ Xa / float(n)
            H[:d, :d] += ridge * np.eye(d)
            H += 1e-8 * np.eye(d + 1)
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(H, grad, rcond=None)[0]
            w_next = w - step
            w = w_next
            if float(np.max(np.abs(step))) < float(tol):
                converged = True
                break
    coef_std = w[:d]
    intercept_std = float(w[d])
    coef = coef_std / std
    if nonnegative:
        coef = np.maximum(coef, 0.0)
    intercept = intercept_std - float(np.dot(coef, mean))
    return {"coef": [float(v) for v in coef], "intercept": float(intercept),
            "train_mean": [float(v) for v in mean],
            "train_std": [float(v) for v in std],
            "l2": float(l2), "converged": bool(converged), "nonnegative": bool(nonnegative)}


def predict_logit(model: Mapping[str, Any],
                  X: np.ndarray) -> np.ndarray:
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    coef = np.asarray(model.get("coef") or [], dtype=np.float64)
    if coef.size == 0 or X.shape[1] != coef.size:
        return np.zeros(X.shape[0], dtype=np.float64)
    if model.get("standardize"):
        mean = np.asarray(model.get("train_mean") or [], dtype=np.float64)
        std = np.asarray(model.get("train_std") or [], dtype=np.float64)
        if mean.size == coef.size and std.size == coef.size:
            std = np.where(std < 1e-9, 1.0, std)
            X = (X - mean) / std
    return X @ coef + float(model.get("intercept", 0.0))


def predict_proba(model: Mapping[str, Any], X: np.ndarray) -> np.ndarray:
    return _sigmoid(predict_logit(model, X))


def fit_fusion_model(rows: Sequence[Mapping[str, Any]], *,
                     use_bag: bool = True,
                     use_relational: bool = True,
                     l2_grid: Sequence[float] = DEFAULT_L2_GRID,
                     fold_key: str = "fold",
                     standardize: bool = False,
                     include_features: Optional[Sequence[str]] = None,
                     exclude_features: Optional[Sequence[str]] = None,
                     allow_unvalidated: bool = False,
                     nonnegative: bool = False,
                     fold_splits: Optional[Sequence[Tuple[Sequence[int], Sequence[int]]]] = None
                     ) -> Dict[str, Any]:
    """Cross-fit L2 logistic fusion on two disjoint fit32 object folds.

    Each row carries ``features`` (dict from :func:`feature_dict`),
    ``label`` (bool), and ``fold`` (0 or 1).  L2 is selected by pooled
    out-of-fold AUC inside fit32 only; the returned model is refit on all
    rows with that penalty and records fold-level OOF AUCs.

    ``standardize=False`` (default) preserves the baseline model exactly.
    ``standardize=True`` standardizes every feature with mean/std computed
    ONLY from that training fold (zero test-fold leakage), selects L2 on the
    fold-local OOF predictions, and stores standardized coefficients plus the
    full-training-fold ``train_mean`` / ``train_std`` for inference.
    ``fold_splits`` optionally overrides ``fold_key`` with explicit (train_idx, val_idx)
    disjoint pairs per fold.
    """
    names = active_feature_names(use_bag, use_relational,
                                 include_features=include_features,
                                 exclude_features=exclude_features)
    fold_splits_mode = "fold_splits" if fold_splits is not None else "fold_key"
    if not rows:
        if not allow_unvalidated:
            raise ValueError("fusion requires at least two effective folds and finite OOF AUC")
        out = {"schema": SCHEMA, "feature_names": names,
               "coef": [0.0] * len(names), "intercept": 0.0,
               "l2": float(l2_grid[0]) if l2_grid else 1.0,
               "use_bag": bool(use_bag),
               "use_relational": bool(use_relational),
               "oof_auc": None, "fold_aucs": {}, "chance": 0.0,
               "oof_n": 0, "fold_splits_mode": fold_splits_mode}
        if standardize:
            out.update({"standardize": True,
                        "train_mean": [0.0] * len(names),
                        "train_std": [1.0] * len(names)})
        return out
    feats = [r["features"] for r in rows]
    X = matrix_from_dicts(feats, names)
    y = np.asarray([bool(r["label"]) for r in rows], dtype=bool)

    if fold_splits is not None:
        splits: List[Tuple[np.ndarray, np.ndarray]] = []
        for k, (tr_idx, va_idx) in enumerate(fold_splits):
            tr_set = set(int(i) for i in tr_idx)
            va_set = set(int(i) for i in va_idx)
            if tr_set & va_set:
                raise ValueError("train and val overlap in fold split %d: %r"
                                 % (k, sorted(tr_set & va_set)))
            tr_mask = np.zeros(len(rows), dtype=bool)
            va_mask = np.zeros(len(rows), dtype=bool)
            for i in tr_set:
                if 0 <= i < len(rows):
                    tr_mask[i] = True
            for i in va_set:
                if 0 <= i < len(rows):
                    va_mask[i] = True
            splits.append((tr_mask, va_mask))
    else:
        folds = np.asarray([int(r.get(fold_key, 0)) for r in rows], dtype=int)
        uniq = sorted(set(int(f) for f in folds))
        splits = [(folds != f, folds == f) for f in uniq]

    best_l2 = float(l2_grid[0]) if l2_grid else 1.0
    best_auc = -1.0
    best_oof: List[float] = []
    best_fold_aucs: Dict[str, Optional[float]] = {}
    best_oof_mask = np.zeros(len(rows), dtype=bool)

    for l2 in l2_grid:
        oof = np.zeros(len(rows), dtype=np.float64)
        oof_mask = np.zeros(len(rows), dtype=bool)
        fold_aucs: Dict[str, Optional[float]] = {}
        ok = True
        for k, (train, test) in enumerate(splits):
            if not train.any() or not test.any():
                continue
            if standardize:
                Xtr = X[train]
                mean = Xtr.mean(axis=0)
                std = Xtr.std(axis=0)
                std = np.where(std < 1e-9, 1.0, std)
                Xtr_s = (Xtr - mean) / std
                Xte_s = (X[test] - mean) / std
                m = fit_logistic(Xtr_s, y[train], l2=float(l2),
                                 standardize=False, nonnegative=nonnegative)
                coef = np.asarray(m["coef"], dtype=np.float64)
                pred = _sigmoid(Xte_s @ coef + float(m["intercept"]))
            else:
                m = fit_logistic(X[train], y[train], l2=float(l2),
                                 nonnegative=nonnegative)
                pred = predict_proba(m, X[test])
            oof[test] = pred
            oof_mask[test] = True
            fa = _auc(y[test], pred)
            fold_aucs[str(k)] = round(float(fa), 4) if fa is not None else None
        if len(splits) < 2 or not oof_mask.any():
            ok = False
        pooled = _auc(y[oof_mask], oof[oof_mask]) if (ok and oof_mask.any()) else None
        score = float(pooled) if pooled is not None else -1.0
        if score > best_auc + 1e-12:
            best_auc = score
            best_l2 = float(l2)
            best_oof = [float(v) for v in oof]
            best_fold_aucs = fold_aucs
            best_oof_mask = oof_mask

    effective_splits = [s for s in splits if np.any(s[0]) and np.any(s[1])]
    if (len(effective_splits) < 2 or best_auc < 0.0) and not allow_unvalidated:
        raise ValueError("fusion requires at least two effective folds and finite OOF AUC")
    if standardize:
        mean_full = X.mean(axis=0)
        std_full = X.std(axis=0)
        std_full = np.where(std_full < 1e-9, 1.0, std_full)
        Xfull_s = (X - mean_full) / std_full
        final = fit_logistic(Xfull_s, y, l2=best_l2, standardize=False,
                             nonnegative=nonnegative)
    else:
        mean_full = std_full = None
        final = fit_logistic(X, y, l2=best_l2, nonnegative=nonnegative)
    model = {
        "schema": SCHEMA, "feature_names": names,
        "coef": list(final["coef"]), "intercept": float(final["intercept"]),
        "l2": float(best_l2), "use_bag": bool(use_bag),
        "use_relational": bool(use_relational),
        "nonnegative": bool(nonnegative),
        "oof_auc": (round(float(best_auc), 4) if best_auc >= 0.0 else None),
        "fold_aucs": best_fold_aucs,
        "oof_predictions": [round(float(v), 6) for v in best_oof],
        "oof_n": int(np.sum(best_oof_mask)),
        "fold_splits_mode": str(fold_splits_mode),
        "chance": 0.0,
    }
    if standardize:
        model.update({
            "standardize": True,
            "train_mean": [float(v) for v in mean_full],
            "train_std": [float(v) for v in std_full],
            "coef_space": "standardized",
        })
    return model


def model_score(model: Optional[Mapping[str, Any]],
                features: Mapping[str, float]) -> float:
    """Apply a stored fusion model to one view's feature dict."""
    if not model:
        return 0.0
    names = list(model.get("feature_names") or [])
    if not names:
        return 0.0
    x = np.asarray([[float(features.get(n, 0.0)) for n in names]],
                   dtype=np.float64)
    return float(predict_proba(model, x)[0])


def validate_model(model: Mapping[str, Any], *, allow_unvalidated: bool = False) -> bool:
    if model.get("schema") != SCHEMA:
        raise ValueError("unexpected fusion schema %r" % (model.get("schema"),))
    names = list(model.get("feature_names") or [])
    coef = list(model.get("coef") or [])
    if len(names) != len(coef):
        raise ValueError("fusion feature_names/coef length mismatch")
    if not all(math.isfinite(float(v)) for v in coef):
        raise ValueError("fusion coefficients must be finite")
    oof_auc = model.get("oof_auc")
    if oof_auc is None:
        if not allow_unvalidated:
            raise ValueError("fusion oof_auc is missing")
    elif not math.isfinite(float(oof_auc)):
        raise ValueError("fusion oof_auc must be finite")
    if "GEOM" in names or any(n.startswith("GEOM") for n in names):
        raise ValueError("GEOM must not be a fusion feature")
    if any(n not in FEATURE_NAMES for n in names):
        raise ValueError("fusion contains an unknown feature name")
    if not math.isfinite(float(model.get("intercept", 0.0))):
        raise ValueError("fusion intercept must be finite")
    if model.get("standardize"):
        tm = list(model.get("train_mean") or [])
        ts = list(model.get("train_std") or [])
        if len(tm) != len(names) or len(ts) != len(names):
            raise ValueError("standardized fusion needs train_mean/train_std")
        if not all(math.isfinite(float(v)) for v in tm) or \
                not all(math.isfinite(float(v)) and float(v) > 0.0 for v in ts):
            raise ValueError("standardized fusion train_mean/std must be finite")
    return True
