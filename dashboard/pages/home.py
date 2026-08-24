"""Home page — project overview and available models."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from dashboard.components.architecture_diagram import render_system_architecture_diagram
from dashboard.components.model_cards import render_model_grid
from dashboard.components.page_header import render_page_header
from dashboard.components.styles import inject_global_styles
from dashboard.data.dummy_models import get_available_models
from dashboard.utils.presentation import is_presentation_mode

inject_global_styles(presentation_mode=is_presentation_mode())

render_page_header(
    "Home",
    "Overview of the adversarial defense research pipeline, trained models, and interactive demonstration modules.",
)

st.markdown(
    '<div class="info-banner">Use <strong>Upload Image</strong> for live inference, '
    '<strong>Attack Simulator</strong> for adversarial demonstrations, and '
    '<strong>Experiment History</strong> to explore saved results.</div>',
    unsafe_allow_html=True,
)

st.markdown('<p class="section-label">System Architecture</p>', unsafe_allow_html=True)
render_system_architecture_diagram()

left, right = st.columns(2, gap="large")

with left:
    st.markdown('<p class="section-label">Pipeline Highlights</p>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="panel-card">
            <div class="metric-row"><span>Dataset</span><span>CIFAR-10</span></div>
            <div class="metric-row"><span>Model</span><span>ResNet18 (CIFAR-adapted)</span></div>
            <div class="metric-row"><span>Attacks</span><span>FGSM · PGD</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with right:
    st.markdown('<p class="section-label">&nbsp;</p>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="panel-card">
            <div class="metric-row"><span>Defenses</span><span>Fixed-β & Adaptive β TRADES</span></div>
            <div class="metric-row"><span>Evaluation</span><span>Clean · FGSM · PGD-20×5</span></div>
            <div class="metric-row"><span>Dashboard</span><span>Live inference & attack demo</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown('<p class="section-label">Available Models</p>', unsafe_allow_html=True)
models = get_available_models()
if models:
    render_model_grid(models, columns=3)
else:
    st.warning("No trained checkpoints were found. Metrics will appear once experiment artifacts are available.")
