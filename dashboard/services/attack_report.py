"""Formatted attack evaluation report for dashboard display and export."""

from __future__ import annotations

from dataclasses import dataclass

from dashboard.services.adversarial_attack import AttackGenerationResult
from dashboard.services.robustness_comparison import RobustnessComparisonRow, successful_rows
from dashboard.services.robustness_scoring import RobustnessScore


@dataclass
class AttackEvaluationReport:
    """Structured attack evaluation report."""

    title: str
    body: str
    conclusion: str


def format_epsilon_fraction(epsilon: float) -> str:
    """Format epsilon as a readable pixel-space fraction (e.g. 8/255)."""
    numerator = max(1, round(epsilon * 255))
    return f"{numerator}/255"


def short_model_label(model_name: str) -> str:
    """Compact label for cross-model comparison lines."""
    if "β=1" in model_name or "β=1.0" in model_name:
        return "β=1"
    if "β=6" in model_name and "Adaptive" not in model_name:
        return "β=6"
    if "β=10" in model_name:
        return "β=10"
    if "β₀ = 6" in model_name or "β0=6" in model_name:
        return "Adaptive β6"
    if "β₀ = 4" in model_name or "β0=4" in model_name:
        return "Adaptive β4"
    return model_name


def build_attack_conclusion(
    attack_result: AttackGenerationResult,
    score: RobustnessScore,
) -> str:
    """Generate a readable conclusion for the selected model."""
    model_name = attack_result.clean_prediction.model_name
    attack_name = attack_result.attack_type
    drop = score.confidence_drop_percent

    if attack_result.attack_type == "None":
        return "No attack was applied. The model prediction reflects clean inference only."

    if not score.prediction_changed:
        return (
            f"The selected {model_name} model resisted the {attack_name} attack successfully.\n\n"
            f"Although confidence reduced by {drop:.2f}%, the predicted class remained unchanged, "
            "demonstrating stable adversarial robustness."
        )

    before = attack_result.clean_prediction.predicted_class.title()
    after = attack_result.adv_prediction.predicted_class.title()
    return (
        f"The {attack_name} attack changed the prediction for {model_name} from {before} to {after}.\n\n"
        f"Confidence dropped by {drop:.2f}%, indicating limited stability under this attack setting. "
        "Compare other defense models in the cross-model section to assess relative robustness."
    )


def build_attack_evaluation_report(
    attack_result: AttackGenerationResult,
    score: RobustnessScore,
    comparison_rows: list[RobustnessComparisonRow] | None = None,
) -> AttackEvaluationReport:
    """Build the full attack evaluation report text."""
    model_name = attack_result.clean_prediction.model_name
    params = attack_result.parameters
    epsilon_text = format_epsilon_fraction(float(params.get("epsilon", 0.0)))

    attack_lines = [f"Attack      : {attack_result.attack_type}"]
    if attack_result.attack_type != "None":
        attack_lines.append(f"Epsilon     : {epsilon_text}")
    if attack_result.attack_type == "PGD":
        attack_lines.append(f"Steps       : {params.get('steps', '—')}")
        attack_lines.append(f"Restarts    : {params.get('restarts', 1)}")
    attack_lines.append(f"Runtime     : {attack_result.attack_runtime_ms:.0f} ms")

    changed_icon = "❌" if score.prediction_changed else "✅"
    changed_text = "YES" if score.prediction_changed else "NO"

    comparison_lines: list[str] = []
    if comparison_rows:
        for row in successful_rows(comparison_rows):
            comparison_lines.append(
                f"{short_model_label(row.model)}\n"
                f"{row.prediction_before} → {row.prediction_after}"
            )
    else:
        comparison_lines.append("Run cross-model prediction to populate this section.")

    body = "\n".join(
        [
            "Attack Evaluation Report",
            "",
            "Model",
            model_name,
            "",
            "Attack",
            *attack_lines,
            "",
            "Prediction Comparison",
            "",
            "Original Image",
            "",
            "Prediction",
            attack_result.clean_prediction.predicted_class.title(),
            "Confidence",
            f"{attack_result.clean_prediction.confidence_percent:.2f}%",
            "",
            "↓",
            "",
            "Adversarial Image",
            "",
            "Prediction",
            attack_result.adv_prediction.predicted_class.title(),
            "Confidence",
            f"{attack_result.adv_prediction.confidence_percent:.2f}%",
            "",
            "Attack Result",
            "",
            f"Prediction Changed      : {changed_text} {changed_icon}",
            f"Confidence Drop         : {score.confidence_drop_percent:.2f}%",
            "",
            f"Robustness Score        : {score.robustness_score:.1f} / 100",
            "",
            "Cross Model Comparison",
            "",
            *comparison_lines,
        ]
    )

    conclusion = build_attack_conclusion(attack_result, score)
    return AttackEvaluationReport(
        title="Attack Evaluation Report",
        body=body,
        conclusion=conclusion,
    )


def report_to_markdown(report: AttackEvaluationReport) -> str:
    """Convert the report to markdown for Streamlit display."""
    sections = [
        f"## {report.title}",
        "",
        "```text",
        report.body,
        "```",
        "",
        "### Conclusion",
        "",
        report.conclusion,
    ]
    return "\n".join(sections)
