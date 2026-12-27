"""Component models. Each is a function (train_features, train_label, test_features) -> scores, for hhr.walk_forward."""
import numpy as np
from catboost import CatBoostRegressor

# B2 grid, fixed before the first run (notes/step-9-catboost.md). Simplest first: it is the fallback for short histories.
CAT_GRID = [dict(depth=d, iterations=n) for d in (2, 4) for n in (100, 300)]
MIN_TO_TUNE = 100     # fewer training nights than this: use the simplest setting


def fit_cat(X, y, params, seed):
    return CatBoostRegressor(learning_rate=0.03, l2_leaf_reg=10, loss_function="RMSE", random_seed=seed, thread_count=1,
                             verbose=0, allow_writing_files=False, **params).fit(X.values, y.values)


def catboost(train, y, test, seed=0):
    """Pick the setting on the newest quarter of the training nights, then refit it on all of them."""
    best = CAT_GRID[0]
    if len(train) >= MIN_TO_TUNE:
        cut = len(train) * 3 // 4
        error = [np.mean((fit_cat(train[:cut], y[:cut], p, seed).predict(train[cut:].values) - y[cut:]) ** 2) for p in CAT_GRID]
        best = CAT_GRID[int(np.argmin(error))]
    return fit_cat(train, y, best, seed).predict(test.values)
