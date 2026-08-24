"""Adaptive beta Analysis page — controller visualization from experiment history."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from dashboard.components.inference_display import render_adaptive_beta_section
from dashboard.components.page_header import render_page_header
from dashboard.components.styles import inject_global_styles
from dashboard.services.checkpoint_loader import get_model_definitions, resolve_checkpoint_path
from dashboard.services.experiment_reader import get_experiment_report
from dashboard.utils.formatting import NA, format_beta
from dashboard.utils.presentation import is_presentation_mode

inject_global_styles(presentation_mode=is_presentation_mode())

render_page_header(
    "Adaptive β Analysis",
    "Controller behaviour, target ratio, and beta trajectory across epochs.",
)

adaptive_definitions = [d for d in get_model_definitions() if d.training_method == "Adaptive β"]
labels = [d.display_name for d in adaptive_definitions]
selected = st.selectbox("Adaptive run", labels)
definition = next(d for d in adaptive_definitions if d.display_name == selected)
checkpoint_path = resolve_checkpoint_path(definition)

if not checkpoint_path.is_file():
    st.error("Checkpoint not found for the selected adaptive run.")
    st.stop()

report = get_experiment_report(
    model_name=definition.display_name,
    checkpoint_path=checkpoint_path,
)
training = report.training_report or {}
controller = training.get("controller", {})
last_epoch = training.get("last_epoch", {})

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Initial beta", report.initial_beta)
c2.metric("Final beta", report.final_beta)
c3.metric("Target r_eff", report.target_ratio)
c4.metric("Final r_eff EMA", format_beta(last_epoch.get("r_eff_ema")))
c5.metric("Final error", format_beta(last_epoch.get("controller_error")))

st.markdown("##### Controller parameters")
controller_rows = [
    ("beta_mode", controller.get("beta_mode", NA)),
    ("target_strategy", controller.get("target_strategy", NA)),
    ("target_ratio", controller.get("target_ratio", NA)),
    ("initial_beta", controller.get("initial_beta", NA)),
    ("beta_min", controller.get("beta_min", NA)),
    ("beta_max", controller.get("beta_max", NA)),
    ("ema_alpha", controller.get("ema_alpha", NA)),
    ("controller_gain", controller.get("controller_gain", NA)),
    ("max_beta_delta", controller.get("max_beta_delta", NA)),
    ("warmup_epochs", controller.get("warmup_epochs", NA)),
]
st.code("\n".join(f"{key}: {value}" for key, value in controller_rows), language="yaml")

left, right = st.columns(2, gap="large")
with left:
    render_adaptive_beta_section(report.adaptive_summary)
with right:
    st.markdown("##### Effective robustness ratio")
    r_eff_history = training.get("r_eff_history") or []
    r_eff_ema_history = training.get("r_eff_ema_history") or []
    if r_eff_history:
        ratio_df = pd.DataFrame(
            {
                "r_eff": r_eff_history,
                "r_eff_ema": r_eff_ema_history or [NA] * len(r_eff_history),
                "target_ratio": [controller.get("target_ratio")] * len(r_eff_history),
            },
            index=list(range(1, len(r_eff_history) + 1)),
        )
        st.line_chart(ratio_df)
    else:
        st.info("r_eff history unavailable in the saved experiment JSON.")

epoch_log = training.get("epoch_summaries") or []
if epoch_log:
    preview = epoch_log[-7:]
    preview_df = pd.DataFrame(preview)
    display_cols = [col for col in ("epoch", "beta", "r_eff", "r_eff_ema", "delta_beta") if col in preview_df.columns]
    st.markdown("##### Recent epoch log")
    st.dataframe(preview_df[display_cols], use_container_width=True, hide_index=True)
