from langchain_core.messages import AIMessage, HumanMessage
from ui.agent_page import message_markdown


def test_waterfall_context_has_only_displayed_sample():
    from types import SimpleNamespace
    import numpy as np
    import pandas as pd
    from ml.explainability import ExplanationResult
    from ui.agent_page import waterfall_prompt_context
    explanation = ExplanationResult(
        np.array([[1., 0.], [-3., 2.]]), 0.5,
        pd.DataFrame([[2., 0.], [4., 1.]], columns=["a", "b"], index=[10, 20]),
        pd.DataFrame(), "log-odds",
    )
    result = SimpleNamespace(explanation=explanation, run_id="test", model_name="LightGBM", params={})
    context = waterfall_prompt_context(result)
    assert "shap_values" not in context
    assert context["waterfall_sample_index"] == "20"
    assert context["waterfall_output"] == -0.5
    assert {row["feature"] for row in context["waterfall_features"]} == {"a", "b"}


def test_gemini_text_blocks_render_as_markdown():
    message = AIMessage(content=[
        {"type": "text", "text": "## 分析摘要\n\n- 重點一"},
        {"type": "reasoning", "reasoning": "internal"},
        {"type": "text", "text": "### 改善建議\n\n檢查刀具。"},
    ])
    assert message_markdown(message) == "## 分析摘要\n\n- 重點一\n\n### 改善建議\n\n檢查刀具。"


def test_plain_text_and_user_prompt_display():
    assert message_markdown(AIMessage(content="**重點**")) == "**重點**"
    message = HumanMessage(content="問題和 SHAP 數據", additional_kwargs={"display_text": "請分析"})
    assert message_markdown(message) == "請分析"
