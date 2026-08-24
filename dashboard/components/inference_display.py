"""Reusable inference and experiment display components."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.services.experiment_reader import AdaptiveBetaSummary, ExperimentReport
from dashboard.services.image_info import ImageInformation
from dashboard.services.model_about import ModelAboutInfo
from dashboard.services.model_comparison import ComparisonRow, successful_rows
from dashboard.services.performance_stats import PerformanceSnapshot
from dashboard.services.prediction_explanation import PredictionExplanation
from dashboard.services.predictor import PredictionResult
from dashboard.utils.presentation import display_checkpoint, show_technical_details


def render_section_header(title: str, subtitle: str | None = None) -> None:
    st.markdown(f'<p class="section-label">{title}</p>', unsafe_allow_html=True)
    if subtitle:
        st.caption(subtitle)


def render_image_information(info: ImageInformation) -> None:
    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    st.markdown("**Image Information**")
    rows = [
        ("File name", info.file_name),
        ("File type", info.file_type),
        ("Resolution", info.resolution),
        ("Original dimensions", info.original_dimensions),
        ("Model input", info.model_input_dimensions),
        ("Resize operation", info.resize_operation),
        ("Normalization", "CIFAR-10 Mean / Std"),
        ("Preprocessing", info.preprocessing),
    ]
    for label, value in rows:
        st.markdown(
            f'<div class="metric-row"><span>{label}</span><span>{value}</span></div>',
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)


def render_prediction_card(prediction: PredictionResult) -> None:
    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted Class", prediction.predicted_class.title())
    c2.metric("Confidence", f"{prediction.confidence_percent:.2f}%")
    c3.metric("Inference Time", f"{prediction.inference_time_ms:.2f} ms")
    if show_technical_details():
        c4.metric("Checkpoint", display_checkpoint(prediction.checkpoint_name))
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("**Top 5 Classes**")
    for rank, class_name in enumerate(prediction.top5_classes, start=1):
        st.write(f"{rank}. {class_name.title()}")

    probability_df = pd.DataFrame(
        {
            "Probability (%)": [prob * 100.0 for prob in prediction.top5_probabilities],
        },
        index=[name.title() for name in prediction.top5_classes],
    )
    st.bar_chart(probability_df, horizontal=True)


def render_prediction_explanation(explanation: PredictionExplanation) -> None:
    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    st.markdown("**Prediction Explanation**")
    st.markdown(f"**Prediction:** {explanation.predicted_class}")
    st.markdown(f"**Confidence:** {explanation.confidence_text}")
    st.markdown(f"**Reason:** {explanation.reason}")
    st.markdown("**Top competing classes:**")
    for class_name in explanation.competing_classes:
        st.markdown(f"- {class_name}")
    st.markdown("</div>", unsafe_allow_html=True)


def render_performance_dashboard(snapshot: PerformanceSnapshot) -> None:
    render_section_header("Performance Dashboard")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Inference Time", snapshot.inference_time)
    c2.metric("Device", snapshot.device)
    c3.metric("Model Size", snapshot.model_size)
    c4.metric("Checkpoint Loaded", snapshot.checkpoint_loaded)
    c5.metric("Prediction Time", snapshot.prediction_time)
    c6.metric("Memory Usage", snapshot.memory_usage)


def render_experiment_metrics(experiment: ExperimentReport) -> None:
    render_section_header("Live Experiment Metrics")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Clean Accuracy", experiment.clean_accuracy)
    c2.metric("FGSM Accuracy", experiment.fgsm_accuracy)
    c3.metric("PGD Accuracy", experiment.pgd_accuracy)
    c4.metric("Robust Proxy", experiment.robust_proxy)
    c5.metric("Training Epoch", experiment.training_epoch)

    c6, c7, c8, c9, c10 = st.columns(5)
    c6.metric("Final Beta", experiment.final_beta)
    c7.metric("Mean Beta", experiment.mean_beta)
    c8.metric("Maximum Beta", experiment.max_beta)
    c9.metric("Training Time", experiment.training_time)
    if show_technical_details():
        c10.metric("Checkpoint Name", experiment.checkpoint_name)


def render_training_summary_card(experiment: ExperimentReport) -> None:
    render_section_header("Training Summary")
    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    rows = [
        ("Model Name", experiment.model_name),
        ("Training Strategy", experiment.training_strategy),
        ("Initial Beta", experiment.initial_beta),
        ("Final Beta", experiment.final_beta),
        ("Target Ratio", experiment.target_ratio),
        ("Controller Status", experiment.controller_status),
        ("Best Epoch", experiment.training_epoch),
        ("Best Robust Accuracy", experiment.best_robust_accuracy),
        ("Best Clean Accuracy", experiment.best_clean_accuracy),
        ("Saved Checkpoint", display_checkpoint(experiment.saved_checkpoint) if show_technical_details() else "Available"),
    ]
    for label, value in rows:
        st.markdown(
            f'<div class="metric-row"><span>{label}</span><span>{value}</span></div>',
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)


def render_adaptive_beta_section(summary: AdaptiveBetaSummary | None) -> None:
    render_section_header("Adaptive Beta Evolution")
    if summary is None or not summary.is_adaptive:
        st.info("This model uses a constant beta throughout training.")
        return

    chart_df = pd.DataFrame(
        {"Beta": summary.beta_history},
        index=summary.epochs,
    )
    st.line_chart(chart_df)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Initial β", summary.initial_beta)
    c2.metric("Peak β", summary.peak_beta)
    c3.metric("Final β", summary.final_beta)
    c4.metric("Mean β", summary.mean_beta)
    c5.metric("First β Update", f"Epoch {summary.first_update_epoch}")

    st.caption(
        f"Peak β reached at epoch {summary.peak_epoch}. "
        "Beta trajectory is loaded from the training experiment history."
    )


def render_model_about(info: ModelAboutInfo) -> None:
    with st.expander("About Selected Model", expanded=False):
        rows = [
            ("Architecture", info.architecture),
            ("Dataset", info.dataset),
            ("Training Method", info.training_method),
            ("Fixed / Adaptive Beta", info.beta_mode),
            ("Loss Function", info.loss_function),
            ("Attack used during training", info.training_attack),
            ("Attack used during evaluation", info.evaluation_attack),
        ]
        if show_technical_details():
            rows.append(("Checkpoint path", info.checkpoint_path))
        for label, value in rows:
            st.markdown(f"**{label}**")
            st.write(value)


def _style_comparison_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    confidences = (
        df["Confidence"]
        .str.replace("%", "", regex=False)
        .replace("—", "nan")
        .astype(float)
    )
    valid = confidences.dropna()
    if valid.empty:
        return df

    max_idx = valid.idxmax()
    min_idx = valid.idxmin()

    def highlight(row: pd.Series) -> list[str]:
        styles = [""] * len(row)
        if row.name == max_idx:
            styles = ["background-color: #dcfce7; color: #166534;"] * len(row)
        elif row.name == min_idx and max_idx != min_idx:
            styles = ["background-color: #fee2e2; color: #991b1b;"] * len(row)
        return styles

    return df.style.apply(highlight, axis=1)


def render_compare_all_models(rows: list[ComparisonRow]) -> None:
    if not rows:
        st.warning("No comparison results are available.")
        return

    errors = [row for row in rows if row.error]
    for row in errors:
        st.warning(f"{row.model}: {row.error}")

    successful = successful_rows(rows)
    if not successful:
        return

    table_df = pd.DataFrame(
        [
            {
                "Model": row.model,
                "Prediction": row.prediction,
                "Confidence": row.confidence_text,
                "Inference Time": row.inference_time_text,
                "Top Probability": row.top_probability_text,
                **(
                    {"Checkpoint Name": row.checkpoint_name}
                    if show_technical_details()
                    else {}
                ),
            }
            for row in successful
        ]
    )
    st.dataframe(_style_comparison_dataframe(table_df), use_container_width=True, hide_index=True)

    render_section_header("Confidence Comparison")
    chart_df = pd.DataFrame(
        {"Confidence (%)": [row.confidence for row in successful]},
        index=[row.model for row in successful],
    )
    st.bar_chart(chart_df, horizontal=True, sort=False)
