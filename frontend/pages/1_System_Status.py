"""System Status page for the Autobot Streamlit frontend.

Displays backend connectivity status and application information.
This page is reachable via sidebar navigation in M3.1.
"""

from __future__ import annotations

import streamlit as st
from services.api_client import (
    APIClient,
    APIClientError,
    APIConnectionError,
    APITimeoutError,
)
from state import get_access_token, initialize_session_state, is_authenticated
from utils.config import AppConfig

initialize_session_state()

st.set_page_config(
    page_title="System Status — Autobot",
    page_icon="📊",
    layout="wide",
)

st.title("📊 System Status")

config = AppConfig.from_env()

col1, col2 = st.columns(2)
with col1:
    st.metric("Application", "Autobot")
    st.metric("Frontend Status", "Running")
with col2:
    st.metric("Backend URL", config.api_base_url)
    st.metric("Authenticated", "Yes" if is_authenticated() else "No")

st.divider()
st.subheader("Backend Health")

try:
    client = APIClient.from_config(config, bearer_token=get_access_token())
    try:
        response = client.health()
        st.success(f"Backend reachable (HTTP {response.status_code})")
        st.json(response.json())
    finally:
        client.close()
except APIConnectionError as exc:
    st.error(f"Cannot reach backend: {exc}")
    st.caption(
        "Ensure the FastAPI backend is running on the configured URL. "
        "See frontend/README.md for startup instructions."
    )
except APITimeoutError as exc:
    st.warning(f"Backend request timed out: {exc}")
except APIClientError as exc:
    st.error(f"Backend returned an error: {exc}")
