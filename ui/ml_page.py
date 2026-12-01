from hashlib import sha256
from io import BytesIO
from math import prod
from pathlib import Path
import json
import pandas as pd
import streamlit as st
from ml.models import MODEL_PARAMS, resolve_params
from ml.training import train_model
from ml.grid_search import RF_GRID, LGBM_GRID, XGB_GRID, run_rf_grid, run_lgbm_grid, run_xgb_grid
from ml.explainability import explain_model, waterfall_png
from state import set_dataset


FIXED_TARGET = "Machine failure"
PROJECT_DATASET = Path(__file__).resolve().parents[1] / "data" / "ai4i2020.csv"
FIXED_DROP_COLS = ["UDI", "TWF", "HDF", "PWF", "OSF", "RNF"]
FIXED_CATEGORICAL_COLS = ["Product ID", "Type"]
BEST_LGBM_PARAMS = {
    "n_estimators": 500, "learning_rate": 0.1, "num_leaves": 63,
    "max_depth": 10, "min_child_samples": 10,
    "feature_fraction": 1.0, "bagging_fraction": 1.0,
}
BEST_LGBM_REPORTED_METRICS = {
    "ROC-AUC": 0.9708, "Accuracy": 0.9905, "Precision": 0.9455,
    "Recall": 0.7647, "F1": 0.8455,
}


def parameter_inputs(model_name):
    modes = ["最佳參數", "預設參數", "手動調參"] if model_name == "LightGBM" else ["預設參數", "手動調參"]
    manual = st.radio("超參數模式", modes, horizontal=True, key=f"parameter_mode_{model_name}")
    if manual == "最佳參數":
        st.json(BEST_LGBM_PARAMS)
        return resolve_params(model_name, BEST_LGBM_PARAMS)
    if manual == "預設參數":
        params = resolve_params(model_name)
        with st.expander("查看預設超參數"):
            st.json(params)
        return params
    params = {}
    columns = st.columns(3)
    specs = MODEL_PARAMS[model_name]
    if model_name == "LightGBM":
        fields = ["n_estimators", "learning_rate", "num_leaves", "max_depth",
                  "min_child_samples", "feature_fraction", "bagging_fraction"]
        aliases = {"feature_fraction": "colsample_bytree", "bagging_fraction": "subsample"}
        specs = {name: specs[aliases.get(name, name)] for name in fields}
    for idx, (name, spec) in enumerate(specs.items()):
        kind, default, *limits = spec
        key = f"param_{model_name}_{name}"
        label = name
        if name == "max_depth" and model_name != "XGBoost":
            label += "（-1 或 0 = 不限制）" if model_name == "LightGBM" else "（0 = 不限制）"
        with columns[idx % 3]:
            if kind == "select":
                params[name] = st.selectbox(label, limits[0], key=key,
                                           format_func=lambda x: "全部特徵" if x is None else str(x))
            else:
                params[name] = st.number_input(
                    label, min_value=limits[0], max_value=limits[1], value=default,
                    step=1 if kind == "int" else 0.001,
                    format="%d" if kind == "int" else "%.3f", key=key,
                )
    return params


def render_results(workspace):
    result = workspace.result
    if result is None:
        return
    if "UDI" in result.X_test.columns:
        st.warning("此為仍包含 UDI 的舊模型結果，請重新訓練以排除 UDI，並重新計算 SHAP。")
    st.divider()
    st.subheader(f"最近一次訓練結果：{result.model_name}")
    st.caption(f"目標：{result.target}｜訓練 {result.train_rows} 筆｜測試 {len(result.X_test)} 筆｜正類別：1")
    st.caption("以下呈現已完成的訓練結果；修改上方設定後，需重新訓練才會更新。")
    for col, (name, value) in zip(st.columns(5), result.evaluation["metrics"].items()):
        col.metric(name, f"{value:.4f}")
    with st.expander("實際訓練設定與分類報告"):
        st.json(result.summary())
        st.text(result.evaluation["report"])
    st.write("混淆矩陣（列為實際類別，欄為預測類別）")
    st.dataframe(pd.DataFrame(result.evaluation["confusion_matrix"],
                              index=["實際 0", "實際 1"], columns=["預測 0", "預測 1"]))
    st.download_button("下載評估 JSON", json.dumps(result.summary(), ensure_ascii=False, indent=2),
                       file_name="model_evaluation.json", mime="application/json")
    st.subheader("SHAP 模型解釋")
    st.caption("最多使用 200 筆測試資料計算，類別特徵會以編碼後欄位呈現。")
    if result.explanation is None and st.button("計算 SHAP"):
        try:
            with st.spinner("計算 SHAP 中…"), workspace.lock:
                explain_model(result)
        except Exception as error:
            st.error(f"SHAP 計算失敗（訓練結果仍保留）：{error}")
    explanation = result.explanation
    if explanation is None:
        return
    st.caption(f"解釋 {len(explanation.data)} 筆｜尺度：{explanation.scale}｜正類別：1；不同尺度不可直接比較。")
    st.dataframe(explanation.importance.head(10), hide_index=True)
    st.download_button("下載特徵重要性 CSV", explanation.importance.to_csv(index=False).encode("utf-8-sig"),
                       file_name="shap_importance.csv", mime="text/csv")
    sample_idx = st.selectbox("選擇解釋樣本（測試子集位置）", range(len(explanation.data)),
                              key=f"sample_{result.run_id}")
    st.caption(f"原始資料索引：{explanation.data.index[sample_idx]}")
    try:
        png = waterfall_png(explanation, sample_idx)
        st.image(png)
        st.download_button("下載 Waterfall 圖", png, file_name=f"shap_sample_{sample_idx}.png", mime="image/png")
        table = explanation.sample_table(sample_idx)
        st.dataframe(table.head(10), hide_index=True)
        st.download_button("下載單筆 SHAP CSV", table.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"shap_sample_{sample_idx}.csv", mime="text/csv")
    except Exception as error:
        st.error(f"無法繪製 SHAP：{error}")


def render_ml_page():
    workspace = st.session_state.workspace
    if workspace.dataset is None and PROJECT_DATASET.is_file():
        try:
            content = PROJECT_DATASET.read_bytes()
            df = pd.read_csv(BytesIO(content))
            if df.empty or len(df.columns) < 2 or FIXED_TARGET not in df.columns:
                raise ValueError(f"專案資料集須包含 {FIXED_TARGET} 與至少一個特徵，且不可為空。")
            set_dataset(st.session_state, df, sha256(content).hexdigest(), "專案資料集：data/ai4i2020.csv")
        except Exception as error:
            st.error(f"專案資料集讀取失敗：{error}")
    if workspace.dataset is None:
        st.info("請將資料集放在專案的 data/ai4i2020.csv，然後重新整理頁面以自動載入。")
        return
    df = workspace.dataset
    st.caption(f"目前資料：{workspace.dataset_name}｜{len(df)} 筆 × {len(df.columns)} 欄；更換資料會清除舊模型與對話。")
    st.subheader("DataSet 前 100 筆資訊")
    st.dataframe(df.head(100), hide_index=True)
    st.subheader("最佳模型與參數組合")
    st.caption("目前指定的最佳模型：LightGBM")
    st.dataframe(pd.DataFrame([{"模型": "LightGBM", **BEST_LGBM_PARAMS}]), hide_index=True)
    st.caption("最佳組合評估指標（使用者提供的結果截圖）")
    for col, (name, value) in zip(st.columns(5), BEST_LGBM_REPORTED_METRICS.items()):
        col.metric(name, f"{value:.4f}")
    st.info("可切換至「任務二」，點擊「輸出SHAP值」查看 Waterfall 與 SHAP 值。")
    workspace.selection = {
        "target": FIXED_TARGET,
        "drop_cols": [col for col in FIXED_DROP_COLS if col in df.columns],
        "categorical_cols": [col for col in FIXED_CATEGORICAL_COLS if col in df.columns],
        "test_size": 0.2, "model_name": "LightGBM",
        "params": resolve_params("LightGBM", BEST_LGBM_PARAMS),
    }
