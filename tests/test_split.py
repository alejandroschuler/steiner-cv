import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import (
    KFold,
    LeaveOneGroupOut,
    PredefinedSplit,
    RepeatedKFold,
    ShuffleSplit,
    StratifiedKFold,
    cross_val_score,
)

from steinercv._split import SteinerSplit
from steinercv._systems import steiner_system

DESIGNS = [(5, 2), (6, 2), (7, 3), (9, 3), (13, 3), (13, 4), (15, 3), (16, 4), (19, 3)]


def _ascending(a):
    return np.all(np.diff(a) > 0)


@pytest.mark.parametrize("n_folds, block_size", DESIGNS)
def test_nested_structure(n_folds, block_size):
    n = 3 * n_folds + 2  # V does not divide n
    X = np.arange(2 * n).reshape(n, 2)
    outer = KFold(n_folds, shuffle=True, random_state=1)
    cv = SteinerSplit(outer, block_size)
    labels = cv.fold_labels(X)
    blocks = cv.get_blocks(X)
    n_inner = (n_folds - 1) // (block_size - 1)
    assert cv.get_n_splits(X) == n_folds
    assert cv.get_n_inner_splits(X) == n_inner

    for v, (train, test) in enumerate(outer.split(X)):
        assert np.all(labels[test] == v)
    for (tr, te), (tr0, te0) in zip(cv.split(X), outer.split(X)):
        assert np.array_equal(tr, np.sort(tr0)) and np.array_equal(te, np.sort(te0))

    train_by_block = {}
    for v, (train, test, inner) in enumerate(cv.split_nested(X)):
        assert np.array_equal(test, np.flatnonzero(labels == v))
        assert np.array_equal(train, np.flatnonzero(labels != v))
        assert len(inner) == n_inner
        assert [b for _, _, b in inner] == [b for b in range(len(blocks)) if v in blocks[b]]
        vals = np.concatenate([val for _, val, _ in inner])
        assert len(np.unique(vals)) == len(vals)
        assert np.array_equal(np.sort(vals), train)
        for inner_train, inner_val, b in inner:
            for a in (train, test, inner_train, inner_val):
                assert _ascending(a)
            assert not np.intersect1d(inner_train, test).size
            assert not np.intersect1d(inner_train, inner_val).size
            assert np.array_equal(inner_train, np.flatnonzero(~np.isin(labels, blocks[b])))
            others = np.flatnonzero(np.isin(labels, blocks[b]) & (labels != v))
            assert np.array_equal(inner_val, others)
            if b in train_by_block:
                assert np.array_equal(train_by_block[b], inner_train)
            train_by_block[b] = inner_train
    assert len(train_by_block) == len(blocks)


def test_block_size_two_is_leave_one_fold_out():
    X = np.zeros((40, 1))
    cv = SteinerSplit(KFold(6, shuffle=True, random_state=0))
    labels = cv.fold_labels(X)
    for train, _, inner in cv.split_nested(X):
        logo = list(LeaveOneGroupOut().split(train, groups=labels[train]))
        assert len(logo) == len(inner)
        for (tr, val), (itr, ival, _) in zip(logo, inner):
            assert np.array_equal(train[tr], itr)
            assert np.array_equal(train[val], ival)


def test_user_blocks():
    X = np.zeros((30, 1))
    fano = [[0, 1, 3], [1, 2, 4], [2, 3, 5], [3, 4, 6], [4, 5, 0], [5, 6, 1], [6, 0, 2]]
    cv = SteinerSplit(KFold(7), blocks=fano)
    blocks = cv.get_blocks(X)
    assert blocks.shape == (7, 3)
    builtin = SteinerSplit(KFold(7), blocks=steiner_system(7, 3))
    assert np.array_equal(builtin.get_blocks(X), steiner_system(7, 3))
    assert cv.get_n_inner_splits(X) == 3
    for _, _, inner in cv.split_nested(X):
        assert len(inner) == 3

    with pytest.raises(ValueError):
        SteinerSplit(KFold(7), blocks=fano[:-1]).get_blocks(X)
    with pytest.raises(ValueError):
        SteinerSplit(KFold(9), blocks=fano).get_blocks(X)
    with pytest.raises(ValueError):
        SteinerSplit(KFold(5), block_size=5).get_blocks(X)
    with pytest.raises(ValueError):
        SteinerSplit(KFold(5), blocks=[[0, 1, 2, 3, 4]]).get_blocks(X)


@pytest.mark.parametrize(
    "outer", [ShuffleSplit(5, random_state=0), RepeatedKFold(n_splits=3, n_repeats=2)]
)
def test_outer_must_partition(outer):
    X = np.zeros((30, 1))
    with pytest.raises(ValueError, match="partition"):
        SteinerSplit(outer).fold_labels(X)


def test_stratified_and_grouped_outer():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(90, 2))
    y = np.r_[np.zeros(70), np.ones(20)].astype(int)
    cv = SteinerSplit(StratifiedKFold(7, shuffle=True, random_state=0), 3)
    for _, _, inner in cv.split_nested(X, y):
        for _, val, _ in inner:
            assert set(y[val]) == {0, 1}

    groups = np.repeat(np.arange(9), 10)
    cv = SteinerSplit(LeaveOneGroupOut(), 3)
    assert cv.get_n_splits(X, y, groups) == 9
    assert len(list(cv.split_nested(X, y, groups))) == 9
    assert cv.get_n_inner_splits(X, y, groups) == 4

    fold = np.arange(90) % 7
    cv = SteinerSplit(PredefinedSplit(fold), 3)
    assert cv.get_n_splits() == 7
    assert np.array_equal(cv.fold_labels(X), fold)


def test_works_as_plain_cv():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 3))
    y = X.sum(axis=1) + rng.normal(size=80)
    kf = KFold(7, shuffle=True, random_state=0)
    a = cross_val_score(Ridge(), X, y, cv=SteinerSplit(kf, 3))
    b = cross_val_score(Ridge(), X, y, cv=kf)
    np.testing.assert_allclose(a, b)
    assert repr(SteinerSplit(kf, 3)).startswith("SteinerSplit(")
