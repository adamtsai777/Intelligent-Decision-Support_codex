from unittest.mock import patch
from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest
from state import Workspace

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_project_dataset_loads_without_upload(tmp_path):
    dataset_path = tmp_path / "dataset.csv"
    pd.DataFrame({"x": range(20), "Machine failure": [0, 1] * 10}).to_csv(dataset_path, index=False)
    with patch("ui.ml_page.PROJECT_DATASET", dataset_path), patch("ui.agent_page.get_api_key", return_value=None):
        app = AppTest.from_file(APP_PATH).run(timeout=30)
        assert not app.exception
        workspace = app.session_state["workspace"]
        assert not any(widget.key == "dataset_upload" for widget in app.file_uploader)
        assert len(workspace.dataset) == 20
        assert workspace.selection["target"] == "Machine failure"
        assert workspace.dataset_name == "專案資料集：data/ai4i2020.csv"


def test_missing_secrets_falls_back_to_environment():
    import os
    from config import get_api_key
    from streamlit.errors import StreamlitSecretNotFoundError
    with patch("streamlit.secrets") as secrets, patch.dict(os.environ, {"MISTRAL_API_KEY": "test-only"}):
        secrets.get.side_effect = StreamlitSecretNotFoundError("missing")
        assert get_api_key() == "test-only"


def test_no_api_key_does_not_block_ml():
    with patch("ui.agent_page.get_api_key", return_value=None):
        app = AppTest.from_file(APP_PATH).run(timeout=30)
        assert not app.exception
        assert len(app.tabs) == 3
        assert any(button.label == "輸出SHAP值" for button in app.tabs[1].button)
        assert not app.tabs[1].text_area
        assert not app.tabs[1].file_uploader


def test_task_one_only_shows_dataset_best_parameters_and_metrics():
    with patch("ui.agent_page.get_api_key", return_value=None):
        app = AppTest.from_file(APP_PATH)
        app.session_state["workspace"] = Workspace(
            dataset=pd.DataFrame({"x": list(range(80)), "Machine failure": [0, 1] * 40,
                                  "Product ID": ["P1", "P2"] * 40, "Type": ["L", "M"] * 40,
                                  "UDI": list(range(80)),
                                  **{col: [0] * 80 for col in ["TWF", "HDF", "PWF", "OSF", "RNF"]}}),
            dataset_id="fixture", dataset_name="fixture.csv",
        )
        app.run(timeout=30)
        assert not any(x.label == "目標欄位" for x in app.selectbox)
        assert not app.multiselect
        assert not app.exception
        assert len(app.tabs[0].dataframe) == 2
        assert len(app.tabs[0].metric) == 5
        assert not app.tabs[0].button
        assert not app.tabs[0].selectbox
        assert not app.tabs[0].slider
        assert not app.tabs[0].radio
        assert app.session_state["workspace"].selection["model_name"] == "LightGBM"
