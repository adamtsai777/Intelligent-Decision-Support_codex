import streamlit as st

from state import init_state
from ui.ml_page import render_ml_page
from ui.agent_page import render_agent_page, render_chat_page

st.set_page_config(page_title="ML 分析與 AI Agent", page_icon="🤖", layout="wide")
st.markdown("""
<style>
[data-testid="stTabs"] [data-baseweb="tab"] {
    min-height: 52px;
}
[data-testid="stTabs"] [data-baseweb="tab"] p {
    font-size: 20px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)
init_state(st.session_state)
st.title("基於可解釋性AI與大語言模型之製造品質異常智慧決策支援系統")
ml_tab, agent_tab, task_three_tab = st.tabs(["任務一", "任務二", "任務三"])
with ml_tab:
    render_ml_page()
with agent_tab:
    render_agent_page()
with task_three_tab:
    render_chat_page()
