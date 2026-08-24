"""Streamlit entry point for the dissertation demonstration dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

PAGES_DIR = Path(__file__).parent / "pages"

st.set_page_config(
    page_title="Adversarial Defense Framework",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

with st.sidebar:
    st.markdown(
        """
        <div style="margin-bottom: 1rem;">
            <span style="display:inline-block;background:#1e3a8a;color:#fff;
            padding:0.3rem 0.65rem;border-radius:999px;font-size:0.68rem;
            font-weight:700;letter-spacing:0.04em;text-transform:uppercase;">
            M.Tech Dissertation</span>
            <p style="margin:0.55rem 0 0 0;font-size:0.82rem;color:#cbd5e1;line-height:1.4;">
            Satya Priya Padala<br>2024CS05011</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### Demo Settings")
    st.session_state["presentation_mode"] = st.toggle(
        "Presentation Mode",
        value=st.session_state.get("presentation_mode", False),
        help="Larger fonts, full-width layout, and hidden technical details for viva presentation.",
    )

pages = [
    st.Page(str(PAGES_DIR / "home.py"), title="Home", icon="🏠", default=True),
    st.Page(str(PAGES_DIR / "upload_image.py"), title="Upload Image", icon="📤"),
    st.Page(str(PAGES_DIR / "attack_simulator.py"), title="Attack Simulator", icon="⚔️"),
    st.Page(str(PAGES_DIR / "model_comparison.py"), title="Model Comparison", icon="📊"),
    st.Page(str(PAGES_DIR / "experiment_history.py"), title="Experiment History", icon="🗂️"),
    st.Page(str(PAGES_DIR / "training_metrics.py"), title="Training Metrics", icon="📈"),
    st.Page(str(PAGES_DIR / "adaptive_beta.py"), title="Adaptive β Analysis", icon="🎛️"),
    st.Page(str(PAGES_DIR / "about.py"), title="About", icon="ℹ️"),
]

pg = st.navigation(pages, position="sidebar")
pg.run()
