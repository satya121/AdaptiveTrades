"""Training Metrics page — training analysis from experiment JSON files."""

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
from dashboard.services.checkpoint_loader import get_model_definitions, resolve_checkpoint_path
from dashboard.services.experiment_reader import get_experiment_report
from dashboard.utils.formatting import NA, format_beta
from dashboard.utils.presentation import is_presentation_mode

inject_global_styles(presentation_mode=is_presentation_mode())

render_page_header(
    "Training Metrics",
    "Training statistics loaded from saved TRADES experiment JSON files.",
)

fixed_definitions = [d for d in get_model_definitions() if d.training_method == "Fixed β"]
adaptive_definitions = [d for d in get_model_definitions() if d.training_method == "Adaptive β"]

tab_fixed, tab_adaptive, tab_proxy = st.tabs(
    ["Fixed-beta TRADES", "Adaptive beta runs", "Robust proxy"]
)


def _load_report(definition):
    checkpoint_path = resolve_checkpoint_path(definition)
    if not checkpoint_path.is_file():
        return None
    return get_experiment_report(
        model_name=definition.display_name,
        checkpoint_path=checkpoint_path,
    )


with tab_fixed:
    labels = [d.display_name for d in fixed_definitions]
    selected = st.selectbox("Fixed beta experiment", labels, key="fixed_training_select")
    definition = next(d for d in fixed_definitions if d.display_name == selected)
    report = _load_report(definition)

    if report is None or report.training_report is None:
        st.warning("Training JSON not available for this experiment.")
    else:
        training = report.training_report
        last_epoch = training.get("last_epoch", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best epoch", report.training_epoch)
        c2.metric("Clean test", report.best_clean_accuracy)
        c3.metric("CE loss (final)", format_beta(last_epoch.get("natural_ce_loss")))
        c4.metric("KL loss (final)", format_beta(last_epoch.get("robust_kl_loss")))

        history = training.get("epoch_summaries") or []
        if history:
            history_df = pd.DataFrame(history)
            if "epoch" in history_df.columns:
                chart_cols = [
                    column
                    for column in ("total_loss", "natural_ce_loss", "robust_kl_loss", "clean_test_accuracy")
                    if column in history_df.columns
                ]
                if chart_cols:
                    st.line_chart(history_df.set_index("epoch")[chart_cols])
        else:
            st.info("Detailed epoch history is unavailable in the saved training JSON for this run.")

with tab_adaptive:
    labels = [d.display_name for d in adaptive_definitions]
    selected = st.selectbox("Adaptive experiment", labels, key="adaptive_training_select")
    definition = next(d for d in adaptive_definitions if d.display_name == selected)
    report = _load_report(definition)

    if report is None or report.adaptive_summary is None:
        st.warning("Adaptive training JSON not available for this experiment.")
    else:
        summary = report.adaptive_summary
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Final beta", summary.final_beta)
        c2.metric("Mean beta", summary.mean_beta)
        c3.metric("Max beta", summary.peak_beta)
        c4.metric("Best proxy", report.best_robust_accuracy)

        chart_df = pd.DataFrame({"Beta": summary.beta_history}, index=summary.epochs)
        st.line_chart(chart_df)

        training = report.training_report or {}
        r_eff_history = training.get("r_eff_history") or []
        if r_eff_history:
            r_eff_df = pd.DataFrame(
                {
                    "r_eff": r_eff_history,
                    "target_ratio": [float(training.get("controller", {}).get("target_ratio", 0))] * len(r_eff_history),
                },
                index=list(range(1, len(r_eff_history) + 1)),
            )
            st.line_chart(r_eff_df)

with tab_proxy:
    st.markdown(
        "Robust proxy evaluation uses a fixed 1,000-image subset (seed=42) every 5 epochs "
        "for checkpoint selection only."
    )
    proxy_rows = []
    for definition in get_model_definitions():
        report = _load_report(definition)
        if report is None:
            continue
        proxy_rows.append(
            {
                "Model": report.model_name,
                "Best Proxy": report.best_robust_accuracy,
                "Best Clean": report.best_clean_accuracy,
                "Best Epoch": report.training_epoch,
            }
        )

    if proxy_rows:
        st.dataframe(pd.DataFrame(proxy_rows), use_container_width=True, hide_index=True)
    else:
        st.info("Proxy metrics unavailable.")
