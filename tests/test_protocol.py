import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from tbshift.eval.protocol import nested_cv_oof, source_to_target
from tbshift.models.classical import svm_grid, svm_rbf


def _data(n=120, d=5, shift=1.5, seed=0):
    rng = np.random.default_rng(seed)
    y = np.r_[np.zeros(n // 2), np.ones(n - n // 2)].astype(int)
    X = rng.normal(size=(n, d)); X[:, 0] += shift * y
    return X, y


class _RecordingClf(ClassifierMixin, BaseEstimator):
    """Records the row ids it was fitted on (column 0 holds the id)."""
    seen: list = []

    def __init__(self, c=1.0):
        self.c = c

    def fit(self, X, y):
        _RecordingClf.seen.append(set(X[:, 0].astype(int)))
        self.classes_ = np.unique(y)
        return self

    def decision_function(self, X):
        return X[:, 1]

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


def test_nested_cv_scores_every_sample_once_and_never_trains_on_it():
    X, y = _data()
    ids = np.arange(len(y))
    Xi = np.c_[ids, X]
    _RecordingClf.seen = []
    res = nested_cv_oof(Xi, y, _RecordingClf(), {"c": [1.0, 2.0]}, outer_splits=5,
                        inner_splits=3, seed=0, n_jobs=1)
    assert np.isfinite(res["scores"]).all()
    assert sorted(np.bincount(res["fold"])) == [24] * 5
    # Each outer test fold's ids must be absent from every fit made for that fold.
    test_sets = [set(ids[res["fold"] == k]) for k in range(5)]
    fits_per_outer = len(_RecordingClf.seen) // 5
    for k in range(5):
        for fitted in _RecordingClf.seen[k * fits_per_outer:(k + 1) * fits_per_outer]:
            assert not (fitted & test_sets[k])


def test_svm_learns_separable_signal():
    X, y = _data(n=200, shift=3.0)
    res = nested_cv_oof(X, y, svm_rbf(), svm_grid(X.shape[1], C=(1.0,), gamma_factors=(1.0,)),
                        outer_splits=3, inner_splits=3)
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y, res["scores"]) > 0.9


def test_source_to_target_threshold_uses_source_only():
    Xs, ys = _data(seed=1)
    Xt, yt = _data(seed=2)
    grid = svm_grid(Xs.shape[1], C=(1.0,), gamma_factors=(1.0,))
    r1 = source_to_target(Xs, ys, Xt, svm_rbf(), grid, inner_splits=3)
    # The API never receives target labels; the result must also be deterministic.
    r2 = source_to_target(Xs, ys, Xt, svm_rbf(), grid, inner_splits=3)
    assert r1["threshold"] == r2["threshold"]
    np.testing.assert_array_equal(r1["target_scores"], r2["target_scores"])
    assert len(r1["target_scores"]) == len(yt)


def _per_fold_aucs(y, s, fold):
    from sklearn.metrics import roc_auc_score
    return [roc_auc_score(y[fold == k], s[fold == k]) for k in np.unique(fold)]


def test_platt_map_rescues_a_collapsed_fold():
    from sklearn.metrics import roc_auc_score
    from tbshift.eval.protocol import apply_platt, fit_platt
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(40), np.ones(40)].astype(int)
    signal = rng.normal(size=80) + 1.5 * y
    normal = 0.6 * signal - 0.2                  # a typical fold
    collapsed = -0.99 + 0.002 * signal           # C = 0.01: same ranking, tiny SD, offset
    pooled_raw = roc_auc_score(np.r_[y, y], np.r_[normal, collapsed])
    cal = [apply_platt(s, fit_platt(s, y)) for s in (normal, collapsed)]
    pooled_cal = roc_auc_score(np.r_[y, y], np.r_[cal[0], cal[1]])
    per_fold = roc_auc_score(y, signal)
    assert pooled_raw < per_fold - 0.05
    assert abs(pooled_cal - per_fold) < 0.02
    # Monotone: within-fold ranking is unchanged.
    assert roc_auc_score(y, cal[1]) == roc_auc_score(y, collapsed)


def test_platt_map_never_reverses_a_fold():
    from tbshift.eval.protocol import apply_platt, fit_platt
    y = np.r_[np.zeros(30), np.ones(30)].astype(int)
    s = -np.r_[np.zeros(30), np.ones(30)] + np.linspace(0, 0.1, 60)   # anti-correlated
    out = apply_platt(s, fit_platt(s, y))
    assert np.all(np.diff(out[np.argsort(s)]) >= 0)


def test_nested_cv_calibrates_grid_heads_and_keeps_fold_rankings():
    X, y = _data(n=150, shift=1.0, seed=3)
    res = nested_cv_oof(X, y, svm_rbf(), svm_grid(X.shape[1], C=(0.01, 1.0)),
                        outer_splits=5, inner_splits=3, seed=0, n_jobs=1)
    assert res["oof_calibration"] == "platt_inner_oof"
    assert all("calibration" in c for c in res["chosen_params"])
    np.testing.assert_allclose(_per_fold_aucs(y, res["scores"], res["fold"]),
                               _per_fold_aucs(y, res["raw_scores"], res["fold"]))


def test_nested_cv_leaves_fixed_config_heads_uncalibrated():
    X, y = _data()
    res = nested_cv_oof(X, y, svm_rbf(), svm_grid(X.shape[1], C=(1.0,), gamma_factors=(1.0,)),
                        outer_splits=3, inner_splits=3, n_jobs=1)
    assert res["oof_calibration"] == "none"
    np.testing.assert_array_equal(res["scores"], res["raw_scores"])


def test_nested_cv_calibration_can_be_turned_off():
    X, y = _data(n=150, shift=1.0, seed=3)
    res = nested_cv_oof(X, y, svm_rbf(), svm_grid(X.shape[1], C=(0.01, 1.0)),
                        outer_splits=5, inner_splits=3, seed=0, n_jobs=1, calibrate=False)
    assert res["oof_calibration"] == "none"
    np.testing.assert_array_equal(res["scores"], res["raw_scores"])
