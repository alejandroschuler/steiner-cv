# steinercv

Nested cross-validation with V outer folds and V' inner folds usually requires
V * V' inner fits per hyperparameter setting. 
`steinercv` is a `sklearn`-compatible package that cuts the number of fits by half or more by reusing the outer folds as inner folds and caching and reusing fits.

For example, consider nested CV for model selection with four outer folds: `(A,B,C,D)`. 
If we use the same fold splits as the inner folds, when `A` plays the role of test set, `(B,C,D)` play the role of the inner folds. 
In the inner loop, `(B,C,D)` take turns being the validation fold, with the other two together being training data.
In the case where `A` is the test set and `B` is validation, we must train a model on `(C,D)`. 

The key to the speedup in Steiner CV is noticing that this `(C,D)` training run can also be reused for the case where _fold `B` is the test set_ and _fold `A` is the validation set_.
This only works if we reuse the outer folds as inner folds: reshuffling the folds in the inner CV loop makes it impossible to reuse fits.

Steiner CV generalizes this idea to work for certain other numbers V > V' of outer and inner folds by arranging the outer folds into chunks called ``blocks'' within [_Steiner systems_](https://en.wikipedia.org/wiki/Steiner_system). 

As usual, using more folds often improves the statistical properties of the CV estimate at the cost of computation. When using Steiner CV, you can choose the number of inner and outer folds as you would usually (and then match to the closest available Steiner system; see below). This will make your nested CV faster. Alternatively, you can choose to have more folds that you otherwise would, but without paying a computational price.

## Install

From this folder:

```bash
pip install -e .
```

## Nested CV of a tuned learner

Pass a `GridSearchCV` or `RandomizedSearchCV` to `nested_cross_validate`. The inner
folds are read from the `SteinerSplit` object.

```python
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold

from steinercv import SteinerSplit, nested_cross_validate

X, y = make_regression(n_samples=300, n_features=50, n_informative=5, noise=30.0,
                       random_state=0)
search = GridSearchCV(Ridge(), {"alpha": [0.1, 1.0, 10.0, 100.0, 1000.0]},
                      scoring="neg_mean_squared_error")
cv = SteinerSplit(KFold(13, shuffle=True, random_state=0), block_size=4)

result = nested_cross_validate(search, X, y, cv=cv)
print(result["test_score"].mean())
print(result["best_params"][:3])
```

The result is a dict. `test_score` holds the outer test score of each of the
13 folds, evaluated at the setting selected by the inner CV of that fold. `best_index`
and `best_params` indicate those selections. `inner_cv_results` holds one dict per
outer fold in the format of `GridSearchCV.cv_results_`. With
`return_estimator=True` you also get the 13 outer fits, and with
`return_indices=True` the outer training and test rows. 

An int or a plain scikit-learn splitter as `cv` means block size 2. 

## Cross-fitting

`nested_cross_val_predict` returns predictions on each datapoint from an outer fit
that did not train on it, tuned by inner CV. 

```python
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.tree import DecisionTreeClassifier

from steinercv import SteinerSplit, nested_cross_val_predict

rng = np.random.default_rng(0)
X = rng.normal(size=(400, 5))
a = (rng.uniform(size=400) < 1 / (1 + np.exp(-X[:, 0]))).astype(int)
y = X @ np.ones(5) + a + rng.normal(size=400)

cv = SteinerSplit(KFold(7, shuffle=True, random_state=0), block_size=3)
outcome = nested_cross_val_predict(
    GridSearchCV(Ridge(), {"alpha": [0.1, 1.0, 10.0]}), np.c_[X, a], y, cv=cv)
propensity = nested_cross_val_predict(
    GridSearchCV(DecisionTreeClassifier(random_state=0),
                 {"min_samples_leaf": [10, 20, 40, 80]}, scoring="neg_log_loss"),
    X, a, cv=cv, method="predict_proba")[:, 1]
```

## Choosing a design

Steiner systems are defined by the number of elements $V$ (outer folds) and the number of blocks $m$. 
The implied number of inner folds in Steiner CV is $V' = (V-1)/(m-1)$. 

There is not always a Steiner system that gives $(V,V')$-fold CV for arbitrary numbers $(V,V')$ of outer and inner folds.
`SMALL_STEINER_SYSTEMS` lists the built-in systems with block size above 2.
However, block size 2, corresponding to $(V, V'=V-1)$-fold CV, works for any number of outer folds.

| n_folds | block_size | n_inner_folds | n_inner_fits | n_inner_fits_standard | inner_train_fraction |
|---:|---:|---:|---:|---:|---:|
| 7 | 3 | 3 | 7 | 21 | 0.571 |
| 9 | 3 | 4 | 12 | 36 | 0.667 |
| 13 | 3 | 6 | 26 | 78 | 0.769 |
| 13 | 4 | 4 | 13 | 52 | 0.692 |
| 15 | 3 | 7 | 35 | 105 | 0.800 |
| 16 | 4 | 5 | 20 | 80 | 0.750 |
| 19 | 3 | 9 | 57 | 171 | 0.842 |

The fit counts are per candidate. `inner_train_fraction` is the share of all
rows that an inner fit trains on. 

## Steiner system helpers

- `steiner_system(n_points, block_size=2)`: a built-in S(2, block_size, n_points).
- `check_steiner_system(blocks, n_points=None)`: check your own blocks and return them in canonical form.
- `cyclic_steiner_system(n_points, base_blocks)`: develop base blocks modulo `n_points`.
- `projective_geometry(dim, order)`: points and lines of PG(dim, order).
- `affine_geometry(dim, order)`: points and lines of AG(dim, order).
- `steiner_triple_system(n_points)`: an S(2, 3, n_points).
- `design_summary(n_folds, block_size)`: the folds, fits and training fraction of a design.

Pass your own system to the splitter with `SteinerSplit(cv, blocks=...)`.

## Writing your own loop

Some learners fit a whole path of settings at once. You can write the block
loop yourself with `fold_labels` and `get_blocks`. This one fits one lasso path
per block and chooses the penalty of each outer fold.

```python
import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import Lasso, lasso_path
from sklearn.model_selection import KFold

from steinercv import SteinerSplit

X, y = make_regression(n_samples=300, n_features=20, noise=10.0, random_state=0)
cv = SteinerSplit(KFold(7, shuffle=True, random_state=0), block_size=3)
labels, blocks = cv.fold_labels(X), cv.get_blocks()
alphas = np.logspace(1, -2, 20)
loss = np.zeros((7, len(alphas)))  # summed squared error, per outer fold and alpha
for block in blocks:
    train = ~np.isin(labels, block)
    _, coefs, _ = lasso_path(X[train], y[train], alphas=alphas)  # one fit per block
    for v in block:
        val = np.isin(labels, block) & (labels != v)
        loss[v] += ((y[val, None] - X[val] @ coefs) ** 2).sum(axis=0)
for v in range(7):
    test = labels == v
    best = alphas[loss[v].argmin()]
    model = Lasso(alpha=best, fit_intercept=False).fit(X[~test], y[~test])
    print(v, best, ((y[test] - model.predict(X[test])) ** 2).mean())
```

`make_regression` adds no intercept, so the path fits none. With your own
data, centre each training set first.

## Notes

- Shuffle the outer folds, for example with `KFold(13, shuffle=True,
  random_state=0)`. The inner folds are unions of outer folds, so an
  unshuffled splitter gives unshuffled inner folds too.
- The inner folds are reused across outer folds. In small samples the estimate
  can vary a little more than with fresh inner splits. Averaging over repeats
  with new seeds reduces this, and the saved fits pay for the repeats.
- Adaptive searches, such as successive halving, are treated as plain
  estimators. They share no fits.
- `params` go to every inner and outer fit. As in a scikit-learn search, a
  `sample_weight` also weights the inner scores when the scorer accepts it.
  The outer test scores are not weighted, as in `cross_validate`. Use
  `return_estimator` and `return_indices` to compute weighted test scores.
