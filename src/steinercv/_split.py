"""The Steiner cross-validator: outer folds plus the inner splits built from them."""

import numpy as np
from sklearn.model_selection import BaseCrossValidator, check_cv
from sklearn.model_selection._split import GroupsConsumerMixin

from ._systems import check_steiner_system, steiner_system


def _n_samples(X):
    """Number of rows of X."""
    return X.shape[0] if hasattr(X, "shape") else len(X)


class SteinerSplit(GroupsConsumerMixin, BaseCrossValidator):
    """Outer folds of nested cross-validation with inner folds from a Steiner system.

    The outer splitter cuts the rows into V folds. A Steiner system
    S(2, m, V) is a set of blocks, each a set of m fold labels, such that each
    pair of labels lies in exactly one block. When outer fold v is the test
    fold, there is one inner split for each block B that contains v. It
    validates on the folds of B other than v and trains on the folds outside
    B. These V' = (V - 1) / (m - 1) validation sets partition the outer
    training rows. The inner training set depends only on B, so one inner fit
    serves the m outer folds in B. This is the Steiner algorithm of
    `alg:steiner`.

    The method `split` yields the outer folds only, so the object works as
    `cv` in any scikit-learn function. The method `split_nested` also yields
    the inner splits.

    Parameters
    ----------
    cv : int or cross-validator, default=5
        Makes the outer folds. It is resolved with
        :func:`sklearn.model_selection.check_cv`, so an int means a
        :class:`~sklearn.model_selection.KFold` without shuffling. Its test
        sets must partition the rows, as those of `KFold`, `StratifiedKFold`,
        `GroupKFold`, `StratifiedGroupKFold`, `LeaveOneGroupOut` and
        `PredefinedSplit` do. The inner folds are unions of outer folds, so
        they keep the stratification or grouping of the outer folds. Pass a
        shuffled splitter, such as ``KFold(13, shuffle=True, random_state=0)``,
        to get random folds.

    block_size : int, default=2
        The block size m. With 2, the blocks are all pairs of folds and each
        inner validation set is one outer fold. This is aligned nested
        cross-validation, and it exists for every V >= 3. Ignored if `blocks`
        is given.

    blocks : array-like of shape (n_blocks, m), default=None
        Your own Steiner system S(2, m, V) on the labels 0, ..., V - 1. If
        None, the built-in system for V and `block_size` is used.

    Examples
    --------
    >>> import numpy as np
    >>> from sklearn.model_selection import KFold
    >>> from steinercv import SteinerSplit
    >>> X = np.zeros((14, 1))
    >>> cv = SteinerSplit(KFold(7), block_size=3)
    >>> cv.get_n_splits(), cv.get_n_inner_splits(), len(cv.get_blocks())
    (7, 3, 7)
    >>> train, test, inner = next(cv.split_nested(X))
    >>> test
    array([0, 1])
    """

    def __init__(self, cv=5, block_size=2, *, blocks=None):
        self.cv = cv
        self.block_size = block_size
        self.blocks = blocks

    def get_n_splits(self, X=None, y=None, groups=None):
        """Return the number of outer folds V.

        Parameters
        ----------
        X, y, groups : object
            Passed to `get_n_splits` of the outer splitter.

        Returns
        -------
        n_splits : int
            The number of outer folds.
        """
        return check_cv(self.cv).get_n_splits(X, y, groups)

    def get_blocks(self, X=None, y=None, groups=None):
        """Return the blocks of the Steiner system on the outer fold labels.

        Parameters
        ----------
        X, y, groups : object
            Passed to `get_n_splits` of the outer splitter.

        Returns
        -------
        blocks : ndarray of shape (n_blocks, m)
            One row per block, sorted, with rows in lexicographic order.
        """
        n_folds = self.get_n_splits(X, y, groups)
        if self.blocks is None and self.block_size >= n_folds:
            raise ValueError(
                f"block_size={self.block_size} must be smaller than the number "
                f"of outer folds ({n_folds}). Otherwise an inner training set "
                "would be empty."
            )
        if self.blocks is not None:
            blocks = check_steiner_system(self.blocks, n_folds)
        else:
            blocks = steiner_system(n_folds, self.block_size)
        if blocks.shape[1] >= n_folds:
            raise ValueError(
                f"The blocks have size {blocks.shape[1]}, which must be smaller "
                f"than the number of outer folds ({n_folds}). Otherwise an "
                "inner training set would be empty."
            )
        return blocks

    def get_n_inner_splits(self, X=None, y=None, groups=None):
        """Return the number of inner splits V' = (V - 1) / (m - 1) per outer fold.

        Parameters
        ----------
        X, y, groups : object
            Passed to `get_n_splits` of the outer splitter.

        Returns
        -------
        n_inner_splits : int
            The number of inner splits of each outer fold.
        """
        n_folds = self.get_n_splits(X, y, groups)
        m = self.get_blocks(X, y, groups).shape[1]
        return (n_folds - 1) // (m - 1)

    def fold_labels(self, X, y=None, groups=None):
        """Return the outer fold of each row.

        Folds are numbered in the order in which the outer splitter yields
        its test sets.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The data.
        y : array-like of shape (n_samples,), default=None
            The target.
        groups : array-like of shape (n_samples,), default=None
            Group labels, passed to the outer splitter.

        Returns
        -------
        labels : ndarray of shape (n_samples,)
            The outer fold label of each row, from 0 to V - 1.
        """
        labels = np.full(_n_samples(X), -1, dtype=np.intp)
        for v, (_, test) in enumerate(check_cv(self.cv).split(X, y, groups)):
            if (labels[test] != -1).any():
                raise ValueError(
                    "The test sets of the outer splitter overlap. The outer "
                    "folds must partition the rows, as with a K-fold splitter."
                )
            labels[test] = v
        if (labels == -1).any():
            raise ValueError(
                "The test sets of the outer splitter do not cover every row. "
                "The outer folds must partition the rows, as with a K-fold "
                "splitter."
            )
        return labels

    def split(self, X, y=None, groups=None):
        """Generate indices of the outer training and test sets.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The data.
        y : array-like of shape (n_samples,), default=None
            The target.
        groups : array-like of shape (n_samples,), default=None
            Group labels, passed to the outer splitter.

        Yields
        ------
        train : ndarray
            The training indices of outer fold v, ascending.
        test : ndarray
            The test indices of outer fold v, ascending.
        """
        labels = self.fold_labels(X, y, groups)
        for v in range(labels.max() + 1):
            yield np.flatnonzero(labels != v), np.flatnonzero(labels == v)

    def split_nested(self, X, y=None, groups=None):
        """Generate the outer splits together with their inner splits.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The data.
        y : array-like of shape (n_samples,), default=None
            The target.
        groups : array-like of shape (n_samples,), default=None
            Group labels, passed to the outer splitter.

        Yields
        ------
        train : ndarray
            The training indices of outer fold v, ascending.
        test : ndarray
            The test indices of outer fold v, ascending.
        inner : list of tuple
            One ``(inner_train, inner_val, block_index)`` for each block that
            contains v, in block order. `inner_train` holds the rows of the
            folds outside the block. `inner_val` holds the rows of the folds
            in the block other than v. `block_index` is the row of the block
            in `get_blocks`. Inner splits with the same `block_index` have
            the same training rows.
        """
        labels = self.fold_labels(X, y, groups)
        blocks = self.get_blocks(X, y, groups)
        for v in range(labels.max() + 1):
            inner = []
            for b, block in enumerate(blocks):
                if v in block:
                    in_block = np.isin(labels, block)
                    inner.append(
                        (
                            np.flatnonzero(~in_block),
                            np.flatnonzero(in_block & (labels != v)),
                            b,
                        )
                    )
            yield np.flatnonzero(labels != v), np.flatnonzero(labels == v), inner
