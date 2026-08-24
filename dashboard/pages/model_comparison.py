"""Model Comparison page — robustness metrics across trained models."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from dashboard.components.page_header import render_page_header
from dashboard.components.styles import inject_global_styles
from dashboard.services.experiment_reader import list_dashboard_experiment_reports
from dashboard.utils.formatting import NA
from dashboard.utils.presentation import is_presentation_mode

inject_global_styles(presentation_mode=is_presentation_mode())

render_page_header(
    "Model Comparison",
    "Compare clean and robust accuracy across all trained TRADES defense models.",
)

reports = list_dashboard_experiment_reports()
if not reports:
    st.warning("No experiment reports were found. Run robustness evaluation to populate this page.")
    st.stop()

rows = []
for report in reports:
    rows.append(
        {
            "Model": report.model_name,
            "Type": "Adaptive β" if "Adaptive" in report.training_strategy else "Fixed β",
            "Clean": report.clean_accuracy,
            "FGSM": report.fgsm_accuracy,
            "PGD-20×5": report.pgd_accuracy,
            "Robust Proxy": report.robust_proxy,
            "Final β": report.final_beta,
        }
    )

df = pd.DataFrame(rows)
st.dataframe(df, use_container_width=True, hide_index=True)

chart_rows = []
for report in reports:
    if report.clean_accuracy == NA or report.pgd_accuracy == NA:
        continue
    chart_rows.append(
        {
            "Model": report.model_name,
            "Clean (%)": float(report.clean_accuracy.rstrip("%")),
            "PGD-20×5 (%)": float(report.pgd_accuracy.rstrip("%")),
        }
    )

if chart_rows:
    st.markdown("##### Clean vs PGD Robustness")
    chart_df = pd.DataFrame(chart_rows).set_index("Model")
    st.bar_chart(chart_df, horizontal=True, sort=False)
else:
    st.info("Chart unavailable until clean and PGD metrics are present in experiment JSON files.")
