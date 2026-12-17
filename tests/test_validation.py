"""Tests of nested CV against a reference built from plain scikit-learn searches.

The reference uses no code from `_validation.py`. It takes the nested splits
from `SteinerSplit.split_nested` and, for each outer fold, fits a real search
on the outer training rows with the inner splits given as `cv`.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.exceptions import FitFailedWarning, NotFittedError
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import check_scoring, make_scorer, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils import _safe_indexing
from sklearn.utils.validation import check_is_fitted

from steinercv._split import SteinerSplit
from steinercv._validation import nested_cross_val_predict, nested_cross_validate

ALPHAS = {"alpha": [0.01, 1.0, 30.0, 300.0]}


class CountingRidge(Ridge):
    n_fits = 0

    def fit(self, X, y, sample_weight=None):
        CountingRidge.n_fits += 1
        return super().fit(X, y, sample_weight)


def regression_data(n=120, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    y = X @ np.array([3.0, -2.0, 1.0, 0.5, 0.0, 0.0]) + 2 * rng.normal(size=n)
    return X, y


def classification_data(n=150, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    p = 1 / (1 + np.exp(-(X[:, 0] - X[:, 1])))
    return X, (rng.uniform(size=n) < p).astype(int)


def reference(search, X, y, cv, groups=None, fit_params=None, outer_scoring=None,
              method=None):
    """Plain nested CV with the same splits: one real search per outer fold."""
    fit_params = fit_params or {}
    ref = {"best_params": [], "cv_results": [], "scores": {}, "preds": None}
    preds = {}
    for train, test, inner in cv.split_nested(X, y, groups):
        rel = [(np.searchsorted(train, a), np.searchsorted(train, b)) for a, b, _ in inner]
        s = clone(search).set_params(cv=rel)
        X_train, X_test = _safe_indexing(X, train), _safe_indexing(X, test)
        fp = {k: v[train] for k, v in fit_params.items()}
        s.fit(X_train, y[train], **fp)
        if hasattr(s, "best_estimator_"):
            est = s.best_estimator_
        else:
            est = clone(s.estimator).set_params(**s.best_params_).fit(X_train, y[train], **fp)
        ref["best_params"].append(s.best_params_)
        ref["cv_results"].append(s.cv_results_)
        scoring = outer_scoring if outer_scoring is not None else s.scoring
        score = check_scoring(s.estimator, scoring)(est, X_test, y[test])
        score = score if isinstance(score, dict) else {"score": score}
        for name, value in score.items():
            key = "test_score" if name == "score" else f"test_{name}"
            ref["scores"].setdefault(key, []).append(value)
        if method is not None:
            for i, p in zip(test, getattr(est, method)(X_test)):
                preds[i] = p
    if method is not None:
        ref["preds"] = np.array([preds[i] for i in range(len(y))])
    return ref


def assert_matches(res, ref):
    assert [str(p) for p in res["best_params"]] == [str(p) for p in ref["best_params"]]
    assert {k for k in res if k.startswith("test_")} == set(ref["scores"])
    for key, value in ref["scores"].items():
        np.testing.assert_allclose(res[key], value, rtol=0, atol=1e-10)
    for mine, theirs in zip(res["inner_cv_results"], ref["cv_results"]):
        keys = [k for k in theirs if k.startswith(("split", "mean_test", "std_test", "rank_test"))]
        assert set(keys) == set(mine) - {"params"}
        for k in keys:
            if k.startswith("rank"):
                assert mine[k].dtype == np.int32
                np.testing.assert_array_equal(mine[k], theirs[k])
            else:
                np.testing.assert_allclose(mine[k], theirs[k], rtol=0, atol=1e-10)


@pytest.mark.parametrize("n_folds, block_size", [(5, 2), (7, 3), (9, 3), (13, 4)])
def test_ridge_grid_matches_reference_and_counts_fits(n_folds, block_size):
    X, y = regression_data()
    cv = SteinerSplit(KFold(n_folds, shuffle=True, random_state=0), block_size)
    search = GridSearchCV(CountingRidge(), ALPHAS, scoring="neg_mean_squared_error")
    n_cand = len(ALPHAS["alpha"])
    n_inner = (n_folds - 1) // (block_size - 1)

    CountingRidge.n_fits = 0
    res = nested_cross_validate(search, X, y, cv=cv)
    assert CountingRidge.n_fits == len(cv.get_blocks()) * n_cand + n_folds

    CountingRidge.n_fits = 0
    ref = reference(search, X, y, cv)
    assert CountingRidge.n_fits == n_folds * n_inner * n_cand + n_folds
    assert_matches(res, ref)
    assert res["best_index"].shape == (n_folds,)


def test_default_scoring():
    X, y = regression_data()
    cv = SteinerSplit(KFold(7, shuffle=True, random_state=0), 3)
    search = GridSearchCV(Ridge(), ALPHAS)
    assert_matches(nested_cross_validate(search, X, y, cv=cv), reference(search, X, y, cv))


@pytest.mark.parametrize(
    "scoring, refit",
    [
        ({"mse": "neg_mean_squared_error", "r2": "r2"}, "r2"),
        (["neg_mean_squared_error", "r2"], "neg_mean_squared_error"),
        ({"mse": "neg_mean_squared_error", "r2": "r2"},
         lambda res: int(np.argmax(res["mean_test_r2"] - res["std_test_r2"]))),
    ],
)
def test_multimetric(scoring, refit):
    X, y = regression_data()
    cv = SteinerSplit(KFold(7, shuffle=True, random_state=0), 3)
    search = GridSearchCV(Ridge(), ALPHAS, scoring=scoring, refit=refit)
    assert_matches(nested_cross_validate(search, X, y, cv=cv), reference(search, X, y, cv))


def test_multimetric_needs_a_rule():
    X, y = regression_data()
    search = GridSearchCV(Ridge(), ALPHAS, scoring=["r2", "neg_mean_squared_error"])
    with pytest.raises(ValueError, match="refit"):
        nested_cross_validate(search, X, y, cv=5)


@pytest.mark.parametrize(
    "outer_scoring", ["r2", {"r2": "r2", "mae": "neg_mean_absolute_error"}]
)
def test_separate_outer_scoring(outer_scoring):
    X, y = regression_data()
    cv = SteinerSplit(KFold(9, shuffle=True, random_state=0), 3)
    search = GridSearchCV(Ridge(), ALPHAS, scoring="neg_mean_squared_error")
    res = nested_cross_validate(search, X, y, cv=cv, scoring=outer_scoring)
    assert_matches(res, reference(search, X, y, cv, outer_scoring=outer_scoring))


def test_randomized_search():
    X, y = regression_data()
    cv = SteinerSplit(KFold(7, shuffle=True, random_state=0), 3)
    search = RandomizedSearchCV(
        Ridge(), {"alpha": loguniform(1e-3, 1e3)}, n_iter=5, random_state=0,
        scoring="neg_mean_squared_error",
    )
    res = nested_cross_validate(search, X, y, cv=cv)
    ref = reference(search, X, y, cv)
    assert [str(p) for p in res["inner_cv_results"][0]["params"]] == [
        str(p) for p in ref["cv_results"][0]["params"]
    ]
    assert_matches(res, ref)


def test_classifier_with_dataframe():
    X, y = classification_data()
    X = pd.DataFrame(X, columns=list("abcd"))
    cv = SteinerSplit(StratifiedKFold(7, shuffle=True, random_state=0), 3)
    search = GridSearchCV(LogisticRegression(), {"C": [0.01, 0.1, 1.0, 10.0]},
                          scoring="roc_auc")
    assert_matches(nested_cross_validate(search, X, y, cv=cv), reference(search, X, y, cv))


def test_grid_of_estimators_in_pipeline():
    X, y = regression_data()
    ridge, tree = Ridge(), DecisionTreeRegressor(random_state=0)
    grid = [
        {"model": [ridge], "model__alpha": [0.1, 10.0]},
        {"model": [tree], "model__max_depth": [2, 4]},
    ]
    pipe = Pipeline([("scale", StandardScaler()), ("model", Ridge())])
    search = GridSearchCV(pipe, grid, scoring="neg_mean_squared_error")
    cv = SteinerSplit(KFold(7, shuffle=True, random_state=0), 3)
    res = nested_cross_validate(search, X, y, cv=cv)
    assert_matches(res, reference(search, X, y, cv))
    for est in (ridge, tree):
        with pytest.raises(NotFittedError):
            check_is_fitted(est)


def unweighted_neg_mse(est, X, y):
    return -mean_squared_error(y, est.predict(X))


def neg_mse_no_weights(y_true, y_pred):
    return -mean_squared_error(y_true, y_pred)


@pytest.mark.parametrize(
    "scoring",
    [
        "neg_mean_squared_error",
        None,
        unweighted_neg_mse,
        {"mse": "neg_mean_squared_error", "plain": make_scorer(neg_mse_no_weights)},
    ],
    ids=["string", "default", "callable", "mixed"],
)
def test_sample_weight(scoring):
    # As in a scikit-learn search, the weights go to every fit and to the inner
    # scorer when it accepts them. The outer scores are not weighted.
    X, y = regression_data()
    w = np.random.default_rng(1).uniform(0.1, 3.0, size=len(y))
    cv = SteinerSplit(KFold(7, shuffle=True, random_state=0), 3)
    refit = "mse" if isinstance(scoring, dict) else True
    search = GridSearchCV(Ridge(), ALPHAS, scoring=scoring, refit=refit)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        res = nested_cross_validate(search, X, y, cv=cv, params={"sample_weight": w})
    n_warned = sum("does not support sample_weight" in str(r.message) for r in record)
    assert n_warned == (1 if scoring is unweighted_neg_mse else 0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The scoring")
        ref = reference(search, X, y, cv, fit_params={"sample_weight": w})
    assert_matches(res, ref)
    plain = nested_cross_validate(search, X, y, cv=cv)
    key = "test_mse" if isinstance(scoring, dict) else "test_score"
    assert not np.allclose(res[key], plain[key])


def test_sample_weight_plain_estimator():
    X, y = regression_data()
    w = np.random.default_rng(1).uniform(0.1, 3.0, size=len(y))
    cv = SteinerSplit(KFold(7, shuffle=True, random_state=0), 3)
    res = nested_cross_validate(Ridge(), X, y, cv=cv, scoring="r2",
                                params={"sample_weight": w})
    train, test, inner = next(cv.split_nested(X))
    inner_scores = [
        r2_score(y[val], Ridge().fit(X[tr], y[tr], sample_weight=w[tr]).predict(X[val]),
                 sample_weight=w[val])
        for tr, val, _ in inner
    ]
    np.testing.assert_allclose(res["inner_cv_results"][0]["mean_test_score"],
                               [np.mean(inner_scores)], atol=1e-10)
    est = Ridge().fit(X[train], y[train], sample_weight=w[train])
    np.testing.assert_allclose(res["test_score"][0], est.score(X[test], y[test]),
                               atol=1e-10)


def test_n_jobs():
    X, y = regression_data()
    cv = SteinerSplit(KFold(7, shuffle=True, random_state=0), 3)
    search = GridSearchCV(Ridge(), ALPHAS, scoring="neg_mean_squared_error")
    a = nested_cross_validate(search, X, y, cv=cv)
    b = nested_cross_validate(search, X, y, cv=cv, n_jobs=2)
    np.testing.assert_array_equal(a["test_score"], b["test_score"])
    np.testing.assert_array_equal(a["best_index"], b["best_index"])
    for ra, rb in zip(a["inner_cv_results"], b["inner_cv_results"]):
        np.testing.assert_array_equal(ra["mean_test_score"], rb["mean_test_score"])


def test_plain_estimator():
    X, y = regression_data()
    cv = SteinerSplit(KFold(7, shuffle=True, random_state=0), 3)
    res = nested_cross_validate(Ridge(), X, y, cv=cv, scoring="r2")
    assert res["best_params"] == [{}] * 7
    for v, (train, test, inner) in enumerate(cv.split_nested(X)):
        rel = [(np.searchsorted(train, a), np.searchsorted(train, b)) for a, b, _ in inner]
        inner_score = cross_val_score(Ridge(), X[train], y[train], cv=rel, scoring="r2")
        np.testing.assert_allclose(
            res["inner_cv_results"][v]["mean_test_score"], [inner_score.mean()], atol=1e-10
        )
        est = Ridge().fit(X[train], y[train])
        np.testing.assert_allclose(res["test_score"][v], est.score(X[test], y[test]),
                                   atol=1e-10)


@pytest.mark.parametrize("n_jobs", [None, 2])
def test_error_score(n_jobs):
    X, y = regression_data()
    cv = SteinerSplit(KFold(7, shuffle=True, random_state=0), 3)
    search = GridSearchCV(Ridge(), {"alpha": [-1.0, 0.1, 10.0]},
                          scoring="neg_mean_squared_error", n_jobs=n_jobs)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        res = nested_cross_validate(search, X, y, cv=cv)
    assert sum(issubclass(w.category, FitFailedWarning) for w in record) == 1
    for results in res["inner_cv_results"]:
        assert np.isnan(results["mean_test_score"][0])
        assert results["rank_test_score"][0] == 3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = reference(search.set_params(n_jobs=None), X, y, cv)
    assert_matches(res, ref)

    with pytest.raises(ValueError):
        nested_cross_validate(search.set_params(error_score="raise"), X, y, cv=cv)
    bad = GridSearchCV(Ridge(), {"alpha": [-1.0, -2.0]}, n_jobs=n_jobs)
    with pytest.raises(ValueError, match="All"):
        nested_cross_validate(bad, X, y, cv=cv)


def test_return_estimator_and_indices():
    X, y = regression_data()
    cv = SteinerSplit(KFold(7, shuffle=True, random_state=0), 3)
    search = GridSearchCV(Ridge(), ALPHAS, scoring="neg_mean_squared_error")
    res = nested_cross_validate(search, X, y, cv=cv, return_estimator=True,
                                return_indices=True)
    scorer = check_scoring(Ridge(), "neg_mean_squared_error")
    tests = res["indices"]["test"]
    for v, (est, params) in enumerate(zip(res["estimator"], res["best_params"])):
        check_is_fitted(est)
        assert est.alpha == params["alpha"]
        np.testing.assert_allclose(scorer(est, X[tests[v]], y[tests[v]]),
                                   res["test_score"][v], atol=1e-10)
        assert not np.intersect1d(res["indices"]["train"][v], tests[v]).size
        assert len(res["indices"]["train"][v]) + len(tests[v]) == len(y)
    assert np.array_equal(np.sort(np.concatenate(tests)), np.arange(len(y)))


def test_predict_regressor():
    X, y = regression_data()
    cv = SteinerSplit(KFold(7, shuffle=True, random_state=0), 3)
    search = GridSearchCV(Ridge(), ALPHAS, scoring="neg_mean_squared_error")
    pred = nested_cross_val_predict(search, X, y, cv=cv)
    ref = reference(search, X, y, cv, method="predict")
    assert pred.shape == y.shape
    np.testing.assert_allclose(pred, ref["preds"], rtol=0, atol=1e-10)


def test_predict_proba_classifier():
    X, y = classification_data()
    cv = SteinerSplit(StratifiedKFold(5, shuffle=True, random_state=0))
    search = GridSearchCV(LogisticRegression(), {"C": [0.01, 1.0]}, scoring="neg_log_loss")
    pred = nested_cross_val_predict(search, X, y, cv=cv, method="predict_proba")
    ref = reference(search, X, y, cv, method="predict_proba")
    assert pred.shape == (len(y), 2)
    np.testing.assert_allclose(pred, ref["preds"], rtol=0, atol=1e-10)


def test_predict_proba_classes_mismatch():
    X, y = classification_data(n=60)
    y[:3] = 2  # a rare class that only the first unshuffled fold holds
    with pytest.raises(ValueError, match="classes_"):
        nested_cross_val_predict(LogisticRegression(), X, y, cv=KFold(5),
                                 method="predict_proba")


def test_int_and_plain_cv_mean_aligned():
    X, y = regression_data()
    search = GridSearchCV(Ridge(), ALPHAS, scoring="neg_mean_squared_error")
    kf = KFold(5, shuffle=True, random_state=0)
    wrapped = nested_cross_validate(search, X, y, cv=SteinerSplit(kf))
    plain = nested_cross_validate(search, X, y, cv=kf)
    np.testing.assert_array_equal(wrapped["test_score"], plain["test_score"])
    a = nested_cross_validate(search, X, y, cv=5)
    b = nested_cross_validate(search, X, y, cv=SteinerSplit(KFold(5)))
    np.testing.assert_array_equal(a["test_score"], b["test_score"])

    Xc, yc = classification_data()
    clf = GridSearchCV(LogisticRegression(), {"C": [0.1, 1.0]})
    a = nested_cross_validate(clf, Xc, yc, cv=5, return_indices=True)
    b = nested_cross_validate(clf, Xc, yc, cv=SteinerSplit(StratifiedKFold(5)),
                              return_indices=True)
    np.testing.assert_array_equal(a["test_score"], b["test_score"])
    for ta, tb in zip(a["indices"]["test"], b["indices"]["test"]):
        np.testing.assert_array_equal(ta, tb)


def test_groups():
    X, y = regression_data()
    groups = np.repeat(np.arange(30), 4)
    cv = SteinerSplit(GroupKFold(7), 3)
    search = GridSearchCV(Ridge(), ALPHAS, scoring="neg_mean_squared_error")
    res = nested_cross_validate(search, X, y, groups=groups, cv=cv, return_indices=True)
    for train, test in zip(res["indices"]["train"], res["indices"]["test"]):
        assert not np.intersect1d(groups[train], groups[test]).size
    for _, _, inner in cv.split_nested(X, y, groups):
        for inner_train, inner_val, _ in inner:
            assert not np.intersect1d(groups[inner_train], groups[inner_val]).size
    assert_matches(res, reference(search, X, y, cv, groups=groups))


def test_sparse_X():
    X, y = regression_data()
    cv = SteinerSplit(KFold(7, shuffle=True, random_state=0), 3)
    search = GridSearchCV(Ridge(), ALPHAS, scoring="neg_mean_squared_error")
    X_sparse = sp.csr_matrix(X)
    res = nested_cross_validate(search, X_sparse, y, cv=cv)
    assert_matches(res, reference(search, X_sparse, y, cv))


def test_precomputed_kernel():
    X, y = regression_data(n=80)
    cv = SteinerSplit(KFold(5, shuffle=True, random_state=0))
    grid = {"C": [0.1, 1.0, 10.0]}
    linear = nested_cross_validate(GridSearchCV(SVR(kernel="linear"), grid), X, y, cv=cv)
    kernel = nested_cross_validate(GridSearchCV(SVR(kernel="precomputed"), grid),
                                   X @ X.T, y, cv=cv)
    np.testing.assert_allclose(kernel["test_score"], linear["test_score"], atol=1e-8)
    assert kernel["best_params"] == linear["best_params"]
