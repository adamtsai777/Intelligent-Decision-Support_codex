import streamlit as st
import pandas as pd
import json
from config import get_api_key, ATP_MODEL, MISTRAL_MODEL
from ml.explainability import explain_model, waterfall_png
from ml.training import train_model
from ui.ml_page import BEST_LGBM_PARAMS, FIXED_TARGET, FIXED_DROP_COLS, FIXED_CATEGORICAL_COLS
from ml.models import resolve_params


def message_markdown(message):
    """Render user-facing text without exposing provider content blocks."""
    display_text = message.additional_kwargs.get("display_text")
    if display_text is not None:
        return display_text
    if isinstance(message.content, str):
        return message.content
    return "\n\n".join(
        block if isinstance(block, str) else block["text"]
        for block in message.content
        if isinstance(block, str) or (
            isinstance(block, dict) and block.get("type") == "text"
            and isinstance(block.get("text"), str) and not block.get("thought")
        )
    )


def waterfall_prompt_context(result):
    explanation = result.explanation
    values = pd.DataFrame(explanation.values, columns=explanation.data.columns, index=explanation.data.index)
    first = int(values.abs().sum(axis=1).reset_index(drop=True).sort_values(ascending=False, kind="stable").index[0])
    return {
        "run_id": result.run_id, "model": result.model_name, "params": result.params,
        "positive_class": 1, "scale": explanation.scale, "base_value": explanation.base_value,
        "selection": "任務二 Waterfall 顯示的單筆樣本；依 SHAP 絕對值總和取排名第一筆，不是故障機率排名。",
        "waterfall_sample_index": str(explanation.data.index[first]),
        "waterfall_features": explanation.sample_table(first).query("shap_value != 0").to_dict("records"),
        "waterfall_output": float(explanation.base_value + explanation.values[first].sum()),
        "note": "僅提供此 Waterfall 的單筆特徵貢獻，省略的貢獻皆為 0；不包含其他樣本的 SHAP 值。SHAP 不代表因果關係。",
    }


def render_agent_page():
    workspace = st.session_state.workspace
    st.subheader("SHAP 模型解釋")
    st.caption("使用 LightGBM 最佳參數，排除 UDI 與故障類型欄位；SHAP 值僅顯示影響強度排名前 50 筆。")
    if st.button("輸出SHAP值", key="task2_export_shap"):
        if workspace.dataset is None:
            st.warning("尚未載入專案資料集，請確認 data/ai4i2020.csv 存在。")
        else:
            try:
                with st.spinner("訓練最佳模型並計算 SHAP 值中…"), workspace.lock:
                    params = resolve_params("LightGBM", BEST_LGBM_PARAMS)
                    result = workspace.result
                    if result is None or result.model_name != "LightGBM" or result.params != params or "UDI" in result.X_test.columns:
                        df = workspace.dataset
                        workspace.result = train_model(
                            df, FIXED_TARGET, "LightGBM", params,
                            [col for col in FIXED_DROP_COLS if col in df.columns],
                            [col for col in FIXED_CATEGORICAL_COLS if col in df.columns], 0.2,
                        )
                    explain_model(workspace.result)
                    st.session_state.task2_shap_run = workspace.result.run_id
            except Exception as error:
                st.error(f"SHAP 計算失敗：{error}")
    result = workspace.result
    if result is not None and st.session_state.get("task2_shap_run") == result.run_id and result.explanation is not None:
        explanation = result.explanation
        values = pd.DataFrame(explanation.values, columns=explanation.data.columns, index=explanation.data.index)
        impact = values.abs().sum(axis=1)
        ranked_positions = impact.reset_index(drop=True).sort_values(ascending=False, kind="stable").index[:50]
        key_values = values.iloc[ranked_positions]
        st.caption(f"{result.model_name}｜正類別：1｜尺度：{explanation.scale}｜測試資料最多 200 筆｜基準值：{explanation.base_value:.6f}")
        st.subheader("Waterfall")
        sample_idx = int(ranked_positions[0])
        try:
            png = waterfall_png(explanation, sample_idx)
            st.image(png)
        except Exception as error:
            st.error(f"Waterfall 圖產生失敗：{error}")
        st.subheader("SHAP 值")
        st.caption(f"從 {len(values)} 筆固定抽樣的測試資料中，依 SHAP 絕對值總和由大到小顯示前 {len(key_values)} 筆；Waterfall 顯示排名第一筆。此排序代表特徵影響強度，不代表故障機率。")
        st.dataframe(key_values.head(50))
        st.info("可切換至「任務三」進行 Waterfall 分析。")


def render_chat_page():
    provider = "ATP"
    api_key = get_api_key(provider)
    model_name = MISTRAL_MODEL if provider == "Mistral" else None
    if provider == "ATP":
        model_name = ATP_MODEL
        st.caption(f"ATP 模型：{model_name}")
    context = (provider, model_name)
    if st.session_state.get("agent_provider_context", context) != context:
        st.session_state.agent_messages = []
    st.session_state.agent_provider_context = context
    if st.button("清除對話紀錄"):
        st.session_state.agent_messages = []
    for message in st.session_state.agent_messages:
        if message.type in ("human", "ai") and message.content:
            with st.chat_message("user" if message.type == "human" else "assistant"):
                st.markdown(message_markdown(message))
        elif message.type == "tool":
            with st.expander(f"工具結果：{message.name}"):
                st.text(message.content)
    if not api_key:
        st.info(f"設定 {provider.upper()}_API_KEY 後即可使用 Agent；機器學習功能可獨立使用。")
    with st.form("agent_form", clear_on_submit=True):
        role = "製造業分析助理"
        prompt = st.text_area("問題或分析需求", placeholder="可留白，將自動以現場主管看得懂的白話解讀 Waterfall；也可補充想了解的問題。")
        submitted = st.form_submit_button("送出", disabled=not api_key or not model_name)
    if not submitted:
        return
    result = st.session_state.workspace.result
    if result is None or result.explanation is None or st.session_state.get("task2_shap_run") != result.run_id:
        st.warning("請先在任務二按「輸出SHAP值」，再送出分析。")
        return
    try:
        from agent.providers import create_chat_model
        from agent.prompts import WATERFALL_SYSTEM_PROMPT
        from langchain_core.messages import HumanMessage, SystemMessage
        prompt = prompt.strip() or "請解讀任務二的 Waterfall，並提出製造品質分析與改善建議。"
        display_prompt = prompt
        prompt += "\n\n以下僅為任務二目前顯示的 Waterfall 單筆數值，請以此為分析依據。\n"
        prompt += json.dumps(waterfall_prompt_context(result), ensure_ascii=False, separators=(",", ":"))
        model = create_chat_model(provider, api_key, model_name)
        messages = [*st.session_state.agent_messages, HumanMessage(content=prompt, additional_kwargs={"display_text": display_prompt})]
        system = WATERFALL_SYSTEM_PROMPT
        # Keep the visible conversation, but send only this request so old bulk
        # SHAP payloads are never included in subsequent analyses.
        with st.spinner("Waterfall 解析中，請稍候…"):
            response = model.invoke([SystemMessage(content=system), messages[-1]])
        st.session_state.agent_messages = [*messages, response]
        st.rerun()
    except Exception as error:
        detail = str(error).replace(api_key, "[REDACTED]") if api_key else str(error)
        if "timed out" in detail.lower() or "timeout" in detail.lower():
            st.error("模型回覆逾時，尚未取得完整解析結果。請稍後重新送出；目前模型與 SHAP 資料仍保留。")
        else:
            st.error(f"Agent 執行失敗：{detail}")
