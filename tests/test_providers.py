from unittest.mock import patch
import httpx
import pytest
from agent.providers import list_atp_models, create_chat_model


def test_discovery_and_redacted_errors():
    with patch("agent.providers.httpx.get", return_value=httpx.Response(200, json={"data": [{"id": "b"}, {"id": "a"}, {"id": "a"}]})):
        assert list_atp_models("secret") == ["a", "b"]
    with patch("agent.providers.httpx.get", return_value=httpx.Response(401, text="secret")):
        with pytest.raises(ValueError, match="HTTP 401") as error:
            list_atp_models("secret")
        assert "secret" not in str(error.value)


def test_atp_uses_chat_completions():
    model = create_chat_model("ATP", "test-only", "claude-haiku-4-5")
    assert model.openai_api_base == "https://api.atptoken.ai/v1"
    assert model.use_responses_api is False
    assert model.model_name == "claude-haiku-4-5"


def test_atp_gemini_uses_native_transport():
    model = create_chat_model("ATP", "test-only", "gemini-4-neon")
    assert model.model == "gemini-4-neon"
    assert model.base_url == "https://api.atptoken.ai"
    assert model.vertexai is False
    assert model.timeout == 300
    assert model.max_output_tokens == 4096


def test_atp_ui_uses_fixed_model_without_network():
    from config import ATP_MODEL
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    with patch("ui.agent_page.get_api_key", return_value="test-only"):
        app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run(timeout=30)
        assert not app.exception
        assert any(ATP_MODEL in caption.value for caption in app.caption)
        assert not any(s.label in ("ATP 模型", "LLM 供應商") for s in app.selectbox)
