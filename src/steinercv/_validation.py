"""Nested cross-validation that shares inner fits across the outer folds of a block."""

import numbers
import warnings
from inspect import signature

import numpy as np
from scipy.stats import rankdata
from sklearn.base import clone, is_classifier
from sklearn.exceptions import FitFailedWarning
from sklearn.metrics import check_scoring
from sklearn.model_selection import (GridSearchCV, ParameterGrid, ParameterSampler,
                                     RandomizedSearchCV, check_cv)
from sklearn.utils import _safe_indexing, indexable
from sklearn.utils.metaestimators import _safe_split
from sklearn.utils.parallel import Parallel, delayed

from ._split import SteinerSplit, _n_samples


def _only_candidate(results):
    """Choose the single candidate of an estimator that is not a search."""
    return 0


def _unpack(estimator, scoring):
    """Base estimator, candidates, inner scoring, refit rule, error score, n_jobs."""
    if isinstance(estimator, GridSearchCV):
        candidates = list(ParameterGrid(estimator.param_grid))
    elif isinstance(estimator, RandomizedSearchCV):
        candidates = list(ParameterSampler(estimator.param_distributions, estimator.n_iter,
                                           random_state=estimator.random_state))
    else:
        return estimator, [{}], scoring, _only_candidate, np.nan, None
    return (estimator.estimator, candidates, estimator.scoring, estimator.refit,
            estimator.error_score, estimator.n_jobs)


def _fit_params(params, n_samples, indices):
    """Subset the fit parameters that have one row per sample."""
    out = {}
    for key, value in params.items():
        shape = getattr(value, "shape", None)
        if shape is not None:
            per_row = len(shape) > 0 and shape[0] == n_samples
        else:
            per_row = isinstance(value, (list, tuple)) and len(value) == n_samples
        out[key] = _safe_indexing(value, indices) if per_row else value
    return out


def _fit(base, candidate, X, y, train, params):
    """Clone the base estimator, set the candidate and fit on the training rows."""
    est = clone(base).set_params(**clone(candidate, safe=False))
    X_train, y_train = _safe_split(est, X, y, train)
    return est.fit(X_train, y_train, **_fit_params(params, _n_samples(X), train))


def _accepts_weight(scorer):
    """Whether a scorer takes sample_weight, by the test of BaseSearchCV."""
    accept = getattr(scorer, "_accept_sample_weight", None)
    if accept is not None:
        return accept()
    return "sample_weight" in signature(scorer).parameters


def _score(scorer, est, X, y, test, train, weight=None):
    """Score a fitted estimator on the test rows, as a dict of floats."""
    kwargs = {} if weight is None else {"sample_weight": _safe_indexing(weight, test)}
    scores = scorer(est, *_safe_split(est, X, y, test, train), **kwargs)
    if isinstance(scores, dict):
        return {name: float(s) for name, s in scores.items()}
    return {"score": float(scores)}


def _inner_task(base, candidate, X, y, train, vals, params, scorer, weight,
                error_score):
    """Fit once on the rows outside a block and score each validation set."""
    try:
        est = _fit(base, candidate, X, y, train, params)
        return [_score(scorer, est, X, y, val, train, weight) for val in vals], None
    except Exception as exc:
        if error_score == "raise":
            raise
        return None, f"{type(exc).__name__}: {exc}"


def _outer_task(base, candidate, X, y, train, test, params, scorer, method,
                return_estimator):
    """Fit on the outer training rows, then score or predict the test fold."""
    est = _fit(base, candidate, X, y, train, params)
    scores = None if scorer is None else _score(scorer, est, X, y, test, train)
    pred = None
    if method is not None:
        pred = getattr(est, method)(_safe_split(est, X, y, test, train)[0])
    classes = getattr(est, "classes_", None)
    return est if return_estimator else None, classes, scores, pred


def _rank(means):
    """Rank as GridSearchCV does: 1 is best, ties share the lowest rank, NaN is last."""
    if np.isnan(means).all():
        return np.ones_like(means, dtype=np.int32)
    means = np.where(np.isnan(means), np.nanmin(means) - 1, means)
    return rankdata(-means, method="min").astype(np.int32)


def _check_refit(refit, names):
    """Return the metric to choose by; raise if multi-metric has no rule."""
    if callable(refit):
        return None
    if list(names) == ["score"]:
        return "score"
    if isinstance(refit, str) and refit in names:
        return refit
    raise ValueError(
        "With multi-metric scoring, refit must be a metric name or a callable. "
        f"Otherwise there is no rule to choose a candidate. Got refit={refit!r}."
    )


def _select(refit, metric, results):
    """Index of the best candidate, by the rule of BaseSearchCV."""
    if metric is not None:
        return int(results[f"rank_test_{metric}"].argmin())
    best = refit(results)
    if not isinstance(best, numbers.Integral):
        raise TypeError("best_index_ returned is not an integer")
    if best < 0 or best >= len(results["params"]):
        raise IndexError("best_index_ index out of range")
    return int(best)


def _nested(estimator, X, y, groups, scoring, cv, params, n_jobs, pre_dispatch,
            score_outer, method, return_estimator):
    """Run the inner block loop and the outer loop shared by the public functions."""
    X, y, groups = indexable(X, y, groups)
    params = {} if params is None else params
    base, candidates, inner_scoring, refit, error_score, search_jobs = _unpack(estimator,
                                                                               scoring)
    n_jobs = search_jobs if n_jobs is None else n_jobs
    if isinstance(inner_scoring, (list, tuple, set, dict)):
        _check_refit(refit, inner_scoring)
    if not isinstance(cv, SteinerSplit):
        cv = SteinerSplit(check_cv(cv, y, classifier=is_classifier(base)))
    labels = cv.fold_labels(X, y, groups)
    blocks = cv.get_blocks(X, y, groups)
    n_folds = labels.max() + 1
    inner_scorer = check_scoring(base, inner_scoring)
    # As in a scikit-learn search, the inner scores are weighted when the
    # scorer accepts sample_weight.
    weight = params.get("sample_weight")
    if weight is not None and not _accepts_weight(inner_scorer):
        warnings.warn(
            f"The scoring {inner_scorer} does not support sample_weight, which may "
            "lead to statistically incorrect results when fitting with sample_weight.",
            UserWarning,
        )
        weight = None
    parallel = Parallel(n_jobs=n_jobs, pre_dispatch=pre_dispatch)

    splits = []  # the inner training rows and the m validation sets of each block
    for block in blocks:
        in_block = np.isin(labels, block)
        vals = [np.flatnonzero(in_block & (labels != v)) for v in block]
        splits.append((np.flatnonzero(~in_block), vals))
    tasks = [(b, c) for b in range(len(blocks)) for c in range(len(candidates))]
    out = parallel(
        delayed(_inner_task)(base, candidates[c], X, y, *splits[b], params, inner_scorer,
                             weight, error_score)
        for b, c in tasks)
    errors = [err for _, err in out if err is not None]
    if len(errors) == len(out):
        raise ValueError(
            f"All {len(out)} inner fits failed. The first error was: {errors[0]}"
        )
    if errors:
        warnings.warn(
            f"{len(errors)} of {len(out)} inner fits failed. Their scores are set "
            f"to error_score={error_score!r}. The first error was: {errors[0]}",
            FitFailedWarning,
        )
    names = list(next(s for s, exc in out if exc is None)[0])
    metric = _check_refit(refit, names)
    scores = {}
    for (b, c), (task_scores, _) in zip(tasks, out):
        for i, v in enumerate(blocks[b]):
            failed = task_scores is None
            scores[v, b, c] = dict.fromkeys(names, error_score) if failed else task_scores[i]

    inner_results, best_index = [], []
    for v in range(n_folds):
        in_v = [b for b in range(len(blocks)) if v in blocks[b]]
        results = {"params": list(candidates)}
        for name in names:
            arr = np.array([[scores[v, b, c][name] for c in range(len(candidates))]
                            for b in in_v], dtype=float)
            for j, row in enumerate(arr):
                results[f"split{j}_test_{name}"] = row
            results[f"mean_test_{name}"] = arr.mean(axis=0)
            results[f"std_test_{name}"] = arr.std(axis=0)
            results[f"rank_test_{name}"] = _rank(arr.mean(axis=0))
        inner_results.append(results)
        best_index.append(_select(refit, metric, results))

    outer_scorer = None
    if score_outer:
        outer_scorer = inner_scorer if scoring is None else check_scoring(base, scoring)
    trains = [np.flatnonzero(labels != v) for v in range(n_folds)]
    tests = [np.flatnonzero(labels == v) for v in range(n_folds)]
    outer = parallel(
        delayed(_outer_task)(base, candidates[best_index[v]], X, y, trains[v], tests[v],
                             params, outer_scorer, method, return_estimator)
        for v in range(n_folds))
    return dict(candidates=candidates, best_index=np.asarray(best_index, dtype=np.intp),
                inner_cv_results=inner_results, trains=trains, tests=tests, outer=outer)


def nested_cross_validate(estimator, X, y=None, *, groups=None, scoring=None, cv=5,
                          params=None, n_jobs=None, pre_dispatch="2*n_jobs",
                          return_estimator=False, return_indices=False):
    """Estimate the test score of a tuned learner by nested cross-validation.

    This gives what :func:`~sklearn.model_selection.cross_validate` gives for a
    search object, but it shares inner fits, as in the Steiner algorithm of
    `alg:steiner`. Each block of the :class:`SteinerSplit` gets one inner fit
    per candidate, on the rows outside the block. That fit serves the m outer
    folds in the block, so there are V * V' / m inner fits per candidate in
    place of V * V'.

    Parameters
    ----------
    estimator : estimator object
        A :class:`~sklearn.model_selection.GridSearchCV` or
        :class:`~sklearn.model_selection.RandomizedSearchCV`. It is read and
        never fitted. Its base estimator, candidates, `scoring` (the inner
        scoring), `refit` (the selection rule), `error_score` and `n_jobs`
        are used. Its `cv`, `verbose`, `pre_dispatch` and `return_train_score`
        are ignored. A `RandomizedSearchCV` draws its candidates once, so all
        outer folds tune over the same candidates. Any other estimator is not
        tuned, and the result gives its inner CV score in each outer fold.
    X : array-like of shape (n_samples, n_features)
        The data. DataFrames, sparse matrices and precomputed kernels work.
    y : array-like of shape (n_samples,) or (n_samples, n_outputs), default=None
        The target.
    groups : array-like of shape (n_samples,), default=None
        Group labels, passed to the outer splitter.
    scoring : str, callable, list, tuple, set or dict, default=None
        The outer scoring, in any form that
        :func:`~sklearn.metrics.check_scoring` accepts. If None, the inner
        scoring is used. For an estimator that is not a search, this is also
        the inner scoring.
    cv : int, cross-validator or SteinerSplit, default=5
        A :class:`SteinerSplit` is used as given. Anything else is resolved
        with :func:`~sklearn.model_selection.check_cv` and wrapped in a
        `SteinerSplit` of block size 2. So an int or a plain scikit-learn
        splitter means aligned nested CV.
    params : dict, default=None
        Parameters passed to `fit` of every inner and outer fit. A value with
        one row per sample is subset to the training rows. As in a
        scikit-learn search, a `sample_weight` also weights the inner scores
        when the inner scorer accepts it. The outer test scores are not
        weighted, as in `cross_validate`. Use `return_estimator` and
        `return_indices` to compute weighted test scores.
    n_jobs : int, default=None
        Number of jobs to run in parallel. One task is one fit. None means the
        `n_jobs` of the search.
    pre_dispatch : int or str, default="2*n_jobs"
        Passed to :class:`joblib.Parallel`.
    return_estimator : bool, default=False
        Whether to return the estimator fitted on each outer training set.
    return_indices : bool, default=False
        Whether to return the outer training and test indices.

    Returns
    -------
    result : dict
        ``test_score`` (or ``test_<name>`` for each metric of multi-metric
        scoring): array of shape (V,), the outer test scores.
        ``best_index``: int array of shape (V,), the chosen candidate.
        ``best_params``: list of V dicts.
        ``inner_cv_results``: list of V dicts in the format of
        ``GridSearchCV.cv_results_``, without timing and ``param_*`` keys.
        ``estimator``: the V fitted outer estimators, if `return_estimator`.
        ``indices``: dict with lists ``train`` and ``test``, if
        `return_indices`.
    """
    res = _nested(estimator, X, y, groups, scoring, cv, params, n_jobs,
                  pre_dispatch, True, None, return_estimator)
    result = {}
    for name in res["outer"][0][2]:
        key = "test_score" if name == "score" else f"test_{name}"
        result[key] = np.array([scores[name] for _, _, scores, _ in res["outer"]])
    result["best_index"] = res["best_index"]
    result["best_params"] = [res["candidates"][b] for b in res["best_index"]]
    result["inner_cv_results"] = res["inner_cv_results"]
    if return_estimator:
        result["estimator"] = [est for est, _, _, _ in res["outer"]]
    if return_indices:
        result["indices"] = {"train": res["trains"], "test": res["tests"]}
    return result


def nested_cross_val_predict(estimator, X, y=None, *, groups=None, cv=5, params=None,
                             n_jobs=None, pre_dispatch="2*n_jobs", method="predict"):
    """Cross-fit predictions of a tuned learner, tuned by nested cross-validation.

    Each row gets its prediction from the outer fit that did not train on it,
    at the setting that the inner CV of that outer fold chose. This gives what
    :func:`~sklearn.model_selection.cross_val_predict` gives for a search
    object, with the inner fits shared as in :func:`nested_cross_validate`.

    Two calls share their folds only if the splitter is deterministic, for
    example a `KFold` with ``shuffle=True`` and an integer `random_state`.
    This matters when several nuisance functions are cross-fit on the same
    folds.

    Parameters
    ----------
    estimator, X, y, groups, cv, params, n_jobs, pre_dispatch
        As in :func:`nested_cross_validate`.
    method : str, default="predict"
        The method of the fitted estimators to call, such as
        ``"predict_proba"`` or ``"decision_function"``.

    Returns
    -------
    predictions : ndarray of shape (n_samples,) or (n_samples, n_outputs)
        The predictions, in the order of the rows of `X`.
    """
    res = _nested(estimator, X, y, groups, None, cv, params, n_jobs,
                  pre_dispatch, False, method, False)
    if method != "predict":
        classes = [cls for _, cls, _, _ in res["outer"]]
        if classes[0] is not None and any(
            not np.array_equal(classes[0], c) for c in classes[1:]
        ):
            raise ValueError(
                "The outer fits do not all have the same classes_, so their "
                f"{method} columns do not line up. Use a stratified outer "
                "splitter, such as StratifiedKFold."
            )
    preds = np.concatenate([pred for _, _, _, pred in res["outer"]])
    order = np.concatenate(res["tests"])
    out = np.empty_like(preds)
    out[order] = preds
    return out
