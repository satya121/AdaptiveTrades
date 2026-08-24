"""Reusable model card rendering for the dashboard."""

from __future__ import annotations

import streamlit as st

from dashboard.data.dummy_models import ModelMetrics


def render_model_card(model: ModelMetrics) -> None:
    display_name = model["name"]
    if model["subtitle"]:
        display_name = f'{model["name"]}<br><span style="font-size:0.82rem;color:#64748b;">{model["subtitle"]}</span>'

    st.markdown(
        f"""
        <div class="model-card">
            <span class="metric-pill">{model["badge"]}</span>
            <h3>{display_name}</h3>
            <div class="metric-row"><span>Clean Accuracy</span><span>{model["clean_accuracy"]}</span></div>
            <div class="metric-row"><span>PGD Accuracy</span><span>{model["pgd_accuracy"]}</span></div>
            <div class="metric-row"><span>FGSM Accuracy</span><span>{model["fgsm_accuracy"]}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_model_grid(models: list[ModelMetrics], columns: int = 3) -> None:
    rows = [models[i : i + columns] for i in range(0, len(models), columns)]
    for row in rows:
        cols = st.columns(columns, gap="medium")
        for col, model in zip(cols, row):
            with col:
                render_model_card(model)
        if len(row) < columns:
            break
