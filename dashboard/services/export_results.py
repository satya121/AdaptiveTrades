"""Export dashboard results to CSV and PDF."""

from __future__ import annotations

import io
from datetime import datetime, timezone

import pandas as pd

from dashboard.services.adversarial_attack import AttackGenerationResult
from dashboard.services.attack_report import build_attack_evaluation_report
from dashboard.services.predictor import PredictionResult
from dashboard.services.robustness_comparison import RobustnessComparisonRow
from dashboard.services.robustness_scoring import RobustnessScore


def export_predictions_csv(
    clean_prediction: PredictionResult,
    adv_prediction: PredictionResult,
    score: RobustnessScore,
) -> bytes:
    """Export before/after predictions and robustness score as CSV."""
    rows = [
        {
            "Phase": "Clean",
            "Model": clean_prediction.model_name,
            "Prediction": clean_prediction.predicted_class,
            "Confidence (%)": clean_prediction.confidence_percent,
            "Inference Time (ms)": clean_prediction.inference_time_ms,
        },
        {
            "Phase": "Adversarial",
            "Model": adv_prediction.model_name,
            "Prediction": adv_prediction.predicted_class,
            "Confidence (%)": adv_prediction.confidence_percent,
            "Inference Time (ms)": adv_prediction.inference_time_ms,
        },
        {
            "Phase": "Summary",
            "Model": clean_prediction.model_name,
            "Prediction": "Prediction Changed" if score.prediction_changed else "Stable",
            "Confidence (%)": score.confidence_drop_percent,
            "Inference Time (ms)": score.robustness_score,
        },
    ]
    buffer = io.StringIO()
    pd.DataFrame(rows).to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def export_comparison_csv(rows: list[RobustnessComparisonRow]) -> bytes:
    """Export cross-model robustness comparison as CSV."""
    data = [
        {
            "Model": row.model,
            "Prediction Before": row.prediction_before,
            "Prediction After": row.prediction_after,
            "Confidence Drop (%)": row.confidence_drop_text,
            "Prediction Changed": row.prediction_changed_text,
            "Robustness Score": f"{row.robustness_score:.2f}",
            "Inference Time": row.inference_time_text,
        }
        for row in rows
        if row.error is None
    ]
    buffer = io.StringIO()
    pd.DataFrame(data).to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def export_experiment_table_csv(df: pd.DataFrame) -> bytes:
    """Export experiment history table as CSV."""
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def export_attack_report_text(
    attack_result: AttackGenerationResult,
    score: RobustnessScore,
    comparison_rows: list[RobustnessComparisonRow] | None = None,
) -> bytes:
    """Export the formatted attack evaluation report as plain text."""
    report = build_attack_evaluation_report(attack_result, score, comparison_rows)
    divider = "-" * 47
    text = "\n".join(
        [
            divider,
            report.title,
            divider,
            "",
            report.body,
            "",
            divider,
            "Conclusion",
            divider,
            "",
            report.conclusion,
            "",
        ]
    )
    return text.encode("utf-8")


def export_attack_report_pdf(
    attack_result: AttackGenerationResult,
    score: RobustnessScore,
    comparison_rows: list[RobustnessComparisonRow] | None = None,
) -> bytes | None:
    """Generate a PDF attack evaluation report using matplotlib."""
    try:
        from matplotlib.backends.backend_pdf import PdfPages
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    report = build_attack_evaluation_report(attack_result, score, comparison_rows)
    buffer = io.BytesIO()
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    with PdfPages(buffer) as pdf:
        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis("off")
        content = "\n".join(
            [
                report.title,
                f"Generated: {timestamp}",
                "",
                report.body,
                "",
                "Conclusion",
                "",
                report.conclusion,
            ]
        )
        ax.text(0.05, 0.95, content, va="top", fontsize=10, family="monospace")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    buffer.seek(0)
    return buffer.read()
