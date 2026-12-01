"""Run Cartesian parameter grids using the shared training pipeline."""
from itertools import product
from time import perf_counter

import pandas as pd

from ml.training import train_model


RF_GRID = {
    "n_estimators": [100, 300, 500],
    "max_depth": [5, 10, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", None],
}

LGBM_GRID = {
    "n_estimators": [100, 300, 500],
    "learning_rate": [0.01, 0.05, 0.1],
    "num_leaves": [15, 31, 63],
    "max_depth": [5, 10, -1],
    "min_child_samples": [10, 20, 30],
    "feature_fraction": [0.7, 0.8, 1.0],
    "bagging_fraction": [0.7, 0.8, 1.0],
}

XGB_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.01, 0.05, 0.1],
    "subsample": [0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 1.0],
    "min_child_weight": [1, 3, 5],
    "reg_alpha": [0, 0.1, 1],
    "reg_lambda": [1, 5, 10],
}



def run_rf_grid(df, target, drop_cols=None, categorical_cols=None,
                test_size=0.2, progress=None):
    return run_grid(df, target, "Random Forest", RF_GRID, drop_cols,
                    categorical_cols, test_size, progress)


def run_lgbm_grid(df, target, drop_cols=None, categorical_cols=None,
                  test_size=0.2, progress=None):
    return run_grid(df, target, "LightGBM", LGBM_GRID, drop_cols,
                    categorical_cols, test_size, progress)


def run_xgb_grid(df, target, drop_cols=None, categorical_cols=None,
                 test_size=0.2, progress=None):
    return run_grid(df, target, "XGBoost", XGB_GRID, drop_cols,
                    categorical_cols, test_size, progress)


def run_grid(df, target, model_name, grid, drop_cols=None, categorical_cols=None,
             test_size=0.2, progress=None):
    combinations = list(product(*grid.values()))
    rows = []
    for index, values in enumerate(combinations, start=1):
        params = dict(zip(grid, values))
        started = perf_counter()
        result = train_model(df, target, model_name, params,
                             drop_cols, categorical_cols, test_size)
        tn, fp, fn, tp = sum(result.evaluation["confusion_matrix"], [])
        rows.append({"combination": index, **params,
                     **result.evaluation["metrics"],
                     "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                     "seconds": perf_counter() - started})
        if progress is not None:
            progress(index, len(combinations))
    return pd.DataFrame(rows)
