"""Evaluation protocols. Every fitted step lives inside the estimator, so it is refit on the
training portion only (no leakage from outer test folds or from the target domain).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

from tbshift.models.classical import scores as model_scores
from tbshift.eval.metrics import youden_threshold


class _FixedConfig:
    """Stand-in for GridSearchCV when the grid has a single point (a pre-specified
    configuration, e.g. the torch heads): fit it directly, no inner search. best_score_ is NaN
    because no inner-CV score was computed."""

    def __init__(self, estimator, grid: dict):
        self.best_params_ = {k: v[0] for k, v in grid.items()}
        self.best_estimator_ = clone(estimator).set_params(**self.best_params_)
        self.best_score_ = float("nan")

    def fit(self, X, y):
        self.best_estimator_.fit(X, y)
        return self


def _is_single_point(grid: dict) -> bool:
    return all(len(v) == 1 for v in grid.values())


def _search(estimator, grid: dict, inner_splits: int, seed: int, n_jobs: int = -1):
    if _is_single_point(grid):
        return _FixedConfig(estimator, grid)
    inner = StratifiedKFold(inner_splits, shuffle=True, random_state=seed)
    return GridSearchCV(clone(estimator), grid, scoring="roc_auc", cv=inner, n_jobs=n_jobs,
                        refit=True, error_score="raise")


OOF_CALIBRATION = "platt_inner_oof"


def _oof_scores(estimator, X, y, splits: int, seed: int, n_jobs: int) -> np.ndarray:
    cv = StratifiedKFold(splits, shuffle=True, random_state=seed)
    s = cross_val_predict(clone(estimator), X, y, cv=cv, n_jobs=n_jobs,
                          method="decision_function" if hasattr(estimator, "decision_function")
                          else "predict_proba")
    return np.asarray(s[:, 1] if s.ndim == 2 else s, dtype=float)


def fit_platt(scores: np.ndarray, y: np.ndarray) -> dict:
    """Increasing affine map score -> log-odds, fitted on training-portion OOF scores.

    The map is monotone, so it never changes the ranking within a fold. Scores are standardised
    before the logistic fit, because a heavily regularised model can return scores with an SD of
    ~1e-3. If the fit is not increasing (no usable signal in the training OOF scores), the map
    falls back to that standardisation alone.
    """
    mu, sd = float(np.mean(scores)), float(np.std(scores))
    sd = sd if sd > 0 else 1.0
    z = ((scores - mu) / sd).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    if not a > 0:
        a, b = 1.0, 0.0
    return {"mu": mu, "sd": sd, "a": a, "b": b}


def apply_platt(scores: np.ndarray, p: dict) -> np.ndarray:
    return p["a"] * (np.asarray(scores, dtype=float) - p["mu"]) / p["sd"] + p["b"]


def nested_cv_oof(X: np.ndarray, y: np.ndarray, estimator, grid: dict,
                  outer_splits: int = 5, inner_splits: int = 5, seed: int = 0,
                  n_jobs: int = -1, calibrate: bool = True) -> dict:
    """Out-of-fold scores from nested CV. Each sample is scored exactly once, by a model that
    never saw it, with hyperparameters chosen by inner CV on that model's training portion.

    The AUC is computed on the pooled out-of-fold scores, so the scores of different outer folds
    must share a scale. With a grid search they need not: e.g. an RBF-SVM with C = 0.01 returns
    near-constant decision values, and one such fold sinks to the bottom (or top) of the pooled
    ranking. So for grid-searched heads each fold's test scores are mapped to log-odds by a Platt
    fit on OOF scores of the chosen configuration within that fold's training portion
    (OOF_CALIBRATION). The map is increasing, so per-fold rankings are unchanged. Fixed-config
    heads (single-point grid) are left as they are: their scale does not change between folds
    through a hyperparameter choice. calibrate=False keeps raw scores for every head (for
    studies pre-registered before this calibration, e.g. analysis_plan_v3).
    """
    y = np.asarray(y).astype(int)
    oof = np.full(len(y), np.nan)
    raw = np.full(len(y), np.nan)
    fold = np.full(len(y), -1, dtype=int)
    chosen = []
    calibrate = calibrate and not _is_single_point(grid)
    outer = StratifiedKFold(outer_splits, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(outer.split(X, y)):
        gs = _search(estimator, grid, inner_splits, seed, n_jobs).fit(X[tr], y[tr])
        raw[te] = model_scores(gs.best_estimator_, X[te])
        entry = {"fold": k, **gs.best_params_, "inner_auc": float(gs.best_score_)}
        if calibrate:
            # Different fold assignment from the grid search, as in source_to_target.
            inner_oof = _oof_scores(gs.best_estimator_, X[tr], y[tr], inner_splits,
                                    seed + 10_000, n_jobs)
            platt = fit_platt(inner_oof, y[tr])
            oof[te] = apply_platt(raw[te], platt)
            entry["calibration"] = platt
        else:
            oof[te] = raw[te]
        fold[te] = k
        chosen.append(entry)
    assert not np.isnan(oof).any()
    return {"scores": oof, "raw_scores": raw, "fold": fold, "chosen_params": chosen,
            "oof_calibration": OOF_CALIBRATION if calibrate else "none"}


def source_to_target(Xs: np.ndarray, ys: np.ndarray, Xt: np.ndarray, estimator, grid: dict,
                     inner_splits: int = 5, seed: int = 0, n_jobs: int = -1) -> dict:
    """Fit on the whole source (hyperparameters by inner CV), score the target once.

    The operating threshold is chosen on the SOURCE only: Youden's J on source out-of-fold
    scores from the selected configuration. It is then applied unchanged to the target.
    """
    ys = np.asarray(ys).astype(int)
    gs = _search(estimator, grid, inner_splits, seed, n_jobs).fit(Xs, ys)
    best = gs.best_estimator_
    # Different fold assignment from the grid search, so the threshold is not chosen on the
    # same folds that selected the configuration.
    src_oof = _oof_scores(best, Xs, ys, inner_splits, seed + 10_000, n_jobs)
    return {
        "target_scores": model_scores(best, Xt),
        "source_oof_scores": src_oof,
        "threshold": youden_threshold(ys, src_oof),
        "chosen_params": {**gs.best_params_, "inner_auc": float(gs.best_score_)},
    }
