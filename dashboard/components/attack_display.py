"""Attack simulator UI components."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from PIL import Image

from dashboard.services.adversarial_attack import AttackGenerationResult
from dashboard.services.experiment_reader import ExperimentReport
from dashboard.services.predictor import PredictionResult
from dashboard.services.robustness_comparison import (
    RobustnessComparisonRow,
    least_robust_model,
    most_robust_model,
    successful_rows,
)
from dashboard.services.robustness_scoring import RobustnessScore
from dashboard.utils.presentation import is_presentation_mode, show_technical_details
from dashboard.utils.tensor_viz import PerturbationStats


def _render_prediction_card(title: str, image: Image.Image, prediction: PredictionResult) -> None:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown(f'<p class="panel-card-title">{title}</p>', unsafe_allow_html=True)
    st.image(image, use_container_width=True)
    c1, c2 = st.columns(2)
    c1.metric("Prediction", prediction.predicted_class.title())
    c2.metric("Confidence", f"{prediction.confidence_percent:.2f}%")
    with st.expander("Top 5 classes", expanded=False):
        for rank, class_name in enumerate(prediction.top5_classes, start=1):
            st.write(f"{rank}. {class_name.title()} · {prediction.top5_probabilities[rank - 1] * 100:.1f}%")
    st.markdown("</div>", unsafe_allow_html=True)


def render_before_after_cards(
    attack_result: AttackGenerationResult,
    score: RobustnessScore,
) -> None:
    """Render side-by-side original vs adversarial prediction cards."""
    left, right = st.columns(2, gap="large")
    with left:
        _render_prediction_card("Original Image", attack_result.clean_image, attack_result.clean_prediction)
    with right:
        _render_prediction_card("Adversarial Image", attack_result.adv_image, attack_result.adv_prediction)

    changed_text = "YES" if score.prediction_changed else "NO"
    pill_class = "changed-yes" if score.prediction_changed else "changed-no"
    st.markdown(
        f"""
        <div class="attack-summary-bar">
            <strong>Attack Result</strong><br>
            Prediction Changed: <span class="{pill_class}">{changed_text}</span> &nbsp;|&nbsp;
            Confidence Drop: <strong>{score.confidence_drop_percent:.2f}%</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_perturbation_visualization(
    attack_result: AttackGenerationResult,
    heatmap: Image.Image,
    stats: PerturbationStats,
) -> None:
    """Render original, perturbation heatmap, and adversarial image."""
    st.markdown("**Image Difference Visualization**")
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown("**Original**")
        st.image(attack_result.clean_image, use_container_width=True)
    with c2:
        st.markdown("**Perturbation (Difference Heatmap)**")
        st.image(heatmap, use_container_width=True)
    with c3:
        st.markdown("**Adversarial Image**")
        st.image(attack_result.adv_image, use_container_width=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("Maximum Pixel Change", f"{stats.max_pixel_change:.6f}")
    m2.metric("Average Perturbation", f"{stats.average_perturbation:.6f}")
    m3.metric("L∞ Norm", f"{stats.linf_norm:.6f}")


def render_attack_statistics(attack_result: AttackGenerationResult) -> None:
    """Display attack parameters and runtime."""
    st.markdown("**Attack Statistics**")
    params = attack_result.parameters
    if attack_result.attack_type == "FGSM":
        st.write(f"FGSM ε = {params.get('epsilon', '—')}")
    elif attack_result.attack_type == "PGD":
        st.write(
            f"PGD ε = {params.get('epsilon', '—')} | "
            f"α = {params.get('alpha', '—')} | "
            f"steps = {params.get('steps', '—')}"
        )
    else:
        st.write("No attack applied.")
    st.metric("Attack Runtime", f"{attack_result.attack_runtime_ms:.2f} ms")


def render_robustness_score(score: RobustnessScore) -> None:
    """Display robustness metrics and score gauge."""
    st.markdown("**Robustness Score**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Confidence Drop (%)", f"{score.confidence_drop_percent:.2f}")
    c2.metric("Prediction Stability", f"{score.prediction_stability:.0f}")
    c3.metric("Attack Resistance", f"{score.attack_resistance:.1f}")
    st.progress(score.robustness_score / 100.0, text=f"Robustness Score: {score.robustness_score:.1f} / 100")


def _style_robustness_table(df: pd.DataFrame) -> pd.DataFrame:
    if "Robustness Score" not in df.columns or df.empty:
        return df
    scores = df["Robustness Score"].astype(float)
    max_idx = scores.idxmax()
    min_idx = scores.idxmin()

    def highlight(row: pd.Series) -> list[str]:
        if row.name == max_idx:
            return ["background-color: #dcfce7; color: #166534;"] * len(row)
        if row.name == min_idx and max_idx != min_idx:
            return ["background-color: #fee2e2; color: #991b1b;"] * len(row)
        return [""] * len(row)

    return df.style.apply(highlight, axis=1)


def render_robustness_comparison_table(rows: list[RobustnessComparisonRow]) -> None:
    """Render all-model before/after attack comparison."""
    st.markdown("**Robustness Comparison (All Models)**")
    errors = [row for row in rows if row.error]
    for row in errors:
        st.warning(f"{row.model}: {row.error}")

    valid = successful_rows(rows)
    if not valid:
        st.info("No comparison results available.")
        return

    most = most_robust_model(rows)
    least = least_robust_model(rows)
    if most:
        st.success(f"Most Robust Model: **{most}**")
    if least and least != most:
        st.error(f"Least Robust Model: **{least}**")

    table_df = pd.DataFrame(
        [
            {
                "Model": row.model,
                "Prediction Before Attack": row.prediction_before,
                "Prediction After Attack": row.prediction_after,
                "Confidence Drop": row.confidence_drop_text,
                "Prediction Changed": row.prediction_changed_text,
                "Inference Time": row.inference_time_text,
                "Robustness Score": f"{row.robustness_score:.1f}",
            }
            for row in valid
        ]
    )
    st.dataframe(_style_robustness_table(table_df), use_container_width=True, hide_index=True)


def render_adaptive_controller_insights(experiment: ExperimentReport) -> None:
    """Show adaptive beta insights for adaptive models."""
    st.markdown("**Adaptive Controller Insights**")
    summary = experiment.adaptive_summary
    if summary is None or not summary.is_adaptive:
        st.info("The selected model uses a fixed beta throughout training.")
        return

    chart_df = pd.DataFrame({"Beta": summary.beta_history}, index=summary.epochs)
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Beta Curve**")
        st.line_chart(chart_df)
    with right:
        st.markdown("**Training Accuracy**")
        training = experiment.training_report or {}
        summaries = training.get("epoch_summaries") or []
        if summaries:
            acc_df = pd.DataFrame(
                {
                    "Clean Test": [row.get("clean_test_accuracy") for row in summaries],
                    "Robust Proxy": [row.get("robust_proxy_accuracy") for row in summaries],
                },
                index=[row.get("epoch") for row in summaries],
            )
            st.line_chart(acc_df)
        else:
            st.info("Training accuracy history unavailable.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Final β", summary.final_beta)
    c2.metric("Peak β", summary.peak_beta)
    c3.metric("Mean β", summary.mean_beta)
    c4.metric("First β Update", f"Epoch {summary.first_update_epoch}")

    st.markdown(
        "**Controller Decision Summary:** "
        f"The adaptive controller started at β={summary.initial_beta}, responded to the effective "
        f"robustness ratio during training, and settled near β={summary.final_beta}. "
        f"The peak value β={summary.peak_beta} occurred around epoch {summary.peak_epoch}. "
        "This behaviour reflects the CE-APβ controller balancing clean accuracy and robustness."
    )


def render_attack_evaluation_report(
    attack_result: AttackGenerationResult,
    score: RobustnessScore,
    comparison_rows: list[RobustnessComparisonRow] | None,
) -> None:
    """Render the dissertation-style attack evaluation report."""
    from dashboard.services.attack_report import build_attack_evaluation_report, report_to_markdown

    report = build_attack_evaluation_report(attack_result, score, comparison_rows)
    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    st.markdown("**Attack Evaluation Report**")
    st.markdown(
        f"""
        **Model:** {attack_result.clean_prediction.model_name}

        **Attack:** {attack_result.attack_type}
        """
    )
    if attack_result.attack_type != "None":
        from dashboard.services.attack_report import format_epsilon_fraction

        epsilon_text = format_epsilon_fraction(float(attack_result.parameters.get("epsilon", 0.0)))
        st.markdown(f"- Epsilon: `{epsilon_text}`")
        if attack_result.attack_type == "PGD":
            st.markdown(
                f"- Steps: `{attack_result.parameters.get('steps', '—')}` | "
                f"Restarts: `{attack_result.parameters.get('restarts', 1)}`"
            )
    st.markdown(f"- Runtime: `{attack_result.attack_runtime_ms:.0f} ms`")

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Original Image**")
        st.write(f"Prediction: **{attack_result.clean_prediction.predicted_class.title()}**")
        st.write(f"Confidence: **{attack_result.clean_prediction.confidence_percent:.2f}%**")
    with col2:
        st.markdown("**Adversarial Image**")
        st.write(f"Prediction: **{attack_result.adv_prediction.predicted_class.title()}**")
        st.write(f"Confidence: **{attack_result.adv_prediction.confidence_percent:.2f}%**")

    changed_icon = "✅" if not score.prediction_changed else "❌"
    changed_text = "YES" if score.prediction_changed else "NO"
    st.markdown(
        f"**Prediction Changed:** {changed_text} {changed_icon}  \n"
        f"**Confidence Drop:** {score.confidence_drop_percent:.2f}%  \n"
        f"**Robustness Score:** {score.robustness_score:.1f} / 100"
    )

    if comparison_rows:
        st.markdown("**Cross Model Comparison**")
        from dashboard.services.attack_report import short_model_label

        for row in successful_rows(comparison_rows):
            st.write(f"- **{short_model_label(row.model)}:** {row.prediction_before} → {row.prediction_after}")

    st.markdown("---")
    st.markdown("**Conclusion**")
    st.info(report.conclusion)
    st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("View full report text", expanded=False):
        st.markdown(report_to_markdown(report))


def render_export_section(
    attack_result: AttackGenerationResult,
    score: RobustnessScore,
    comparison_rows: list[RobustnessComparisonRow] | None,
) -> None:
    """Render CSV/PDF export buttons."""
    if not show_technical_details() and is_presentation_mode():
        st.caption("Export remains available in presentation mode.")

    from dashboard.services.export_results import (
        export_attack_report_pdf,
        export_attack_report_text,
        export_comparison_csv,
        export_predictions_csv,
    )

    st.markdown("**Export Results**")
    c1, c2, c3, c4 = st.columns(4)
    prediction_csv = export_predictions_csv(
        attack_result.clean_prediction,
        attack_result.adv_prediction,
        score,
    )
    c1.download_button(
        "Download Predictions (CSV)",
        data=prediction_csv,
        file_name="attack_predictions.csv",
        mime="text/csv",
        use_container_width=True,
    )

    if comparison_rows:
        comparison_csv = export_comparison_csv(comparison_rows)
        c2.download_button(
            "Download Comparison (CSV)",
            data=comparison_csv,
            file_name="robustness_comparison.csv",
            mime="text/csv",
            use_container_width=True,
        )

    pdf_bytes = export_attack_report_pdf(attack_result, score, comparison_rows)
    if pdf_bytes:
        c3.download_button(
            "Download Report (PDF)",
            data=pdf_bytes,
            file_name="attack_evaluation_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    else:
        c3.info("PDF unavailable")

    report_text = export_attack_report_text(attack_result, score, comparison_rows)
    c4.download_button(
        "Download Report (TXT)",
        data=report_text,
        file_name="attack_evaluation_report.txt",
        mime="text/plain",
        use_container_width=True,
    )
