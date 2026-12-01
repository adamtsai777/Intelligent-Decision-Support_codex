from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from ml.grid_search import RF_GRID, LGBM_GRID, XGB_GRID, run_rf_grid, run_lgbm_grid, run_xgb_grid
from ml.models import build_model


def test_all_combinations_and_exported_metrics():
    evaluation = {"metrics": {"ROC-AUC": 0.75, "F1": 0.6},
                  "confusion_matrix": [[4, 1], [2, 3]]}
    progress = []
    with patch("ml.grid_search.train_model", return_value=SimpleNamespace(evaluation=evaluation)) as train:
        table = run_rf_grid(pd.DataFrame(), "target", progress=lambda i, n: progress.append((i, n)))
    assert len(table) == train.call_count == 243
    expected = set(product(*RF_GRID.values()))
    assert set(table[list(RF_GRID)].itertuples(index=False, name=None)) == expected
    assert progress[-1] == (243, 243)
    assert table.iloc[0][["TN", "FP", "FN", "TP"]].tolist() == [4, 1, 2, 3]
    assert table["ROC-AUC"].eq(0.75).all()
    assert RF_GRID["max_features"] == ["sqrt", "log2", None]
    model = build_model("Random Forest", {"max_features": None})
    assert model.max_features is None


def test_lightgbm_grid_and_model_parameters():
    evaluation = {"metrics": {"F1": 0.8}, "confusion_matrix": [[4, 1], [2, 3]]}
    with patch("ml.grid_search.train_model", return_value=SimpleNamespace(evaluation=evaluation)) as train:
        table = run_lgbm_grid(pd.DataFrame(), "Machine failure", ["DUI"], ["Type"])
    assert train.call_count == len(table) == 2187
    assert set(table[list(LGBM_GRID)].itertuples(index=False, name=None)) == set(product(*LGBM_GRID.values()))
    assert all(call.args[2] == "LightGBM" for call in train.call_args_list)
    assert all(call.args[4:6] == (["DUI"], ["Type"]) for call in train.call_args_list)
    for values in product(*LGBM_GRID.values()):
        params = dict(zip(LGBM_GRID, values))
        model = build_model("LightGBM", params)
        aliases = {"feature_fraction": "colsample_bytree", "bagging_fraction": "subsample"}
        assert all(model.get_params()[aliases.get(key, key)] == value for key, value in params.items())
        assert model.subsample_freq == 1
    model = build_model("LightGBM", {"max_depth": -1})
    assert model.max_depth == -1


def test_xgboost_grid():
    evaluation = {"metrics": {"F1": 0.8}, "confusion_matrix": [[4, 1], [2, 3]]}
    with patch("ml.grid_search.train_model", return_value=SimpleNamespace(evaluation=evaluation)) as train:
        table = run_xgb_grid(pd.DataFrame(), "Machine failure", ["DUI"], ["Product ID", "Type"])
    assert train.call_count == len(table) == 6561
    assert set(table[list(XGB_GRID)].itertuples(index=False, name=None)) == set(product(*XGB_GRID.values()))
    assert all(call.args[2] == "XGBoost" for call in train.call_args_list)
    assert all(call.args[4:6] == (["DUI"], ["Product ID", "Type"]) for call in train.call_args_list)
    model = build_model("XGBoost", {key: values[-1] for key, values in XGB_GRID.items()})
    assert all(model.get_params()[key] == values[-1] for key, values in XGB_GRID.items())


def test_selected_lightgbm_parameters():
    from ui.ml_page import BEST_LGBM_PARAMS
    from ml.models import resolve_params
    from ml.training import train_model
    params = resolve_params("LightGBM", BEST_LGBM_PARAMS)
    assert params["colsample_bytree"] == 1.0
    assert params["subsample"] == 1.0
    assert params["n_estimators"] == 500
    assert params["learning_rate"] == 0.1
    assert params["num_leaves"] == 63
    assert params["max_depth"] == 10
    assert params["min_child_samples"] == 10
    frame = pd.DataFrame({"x": range(100), "Machine failure": [0, 1] * 50})
    result = train_model(frame, "Machine failure", "LightGBM", params)
    assert result.params == params
    assert result.pipeline.named_steps["model"].subsample_freq == 1
    assert 0 <= result.evaluation["metrics"]["F1"] <= 1
