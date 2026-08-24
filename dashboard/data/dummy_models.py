"""Model catalog loaded from experiment JSON artifacts."""

from __future__ import annotations

from typing import TypedDict

from dashboard.services.experiment_reader import list_dashboard_experiment_reports
from dashboard.utils.formatting import NA


class ModelMetrics(TypedDict):
    name: str
    subtitle: str
    clean_accuracy: str
    pgd_accuracy: str
    fgsm_accuracy: str
    badge: str


def _subtitle_for_name(name: str) -> str:
    if "Adaptive" in name:
        if "β₀ = 4" in name:
            return "β₀=4, target=0.23"
        return "β₀=6, target=0.23"
    if "β=6" in name:
        return "Best fixed-β PGD robustness (reference)"
    return "Fixed-β TRADES defense"


def get_available_models() -> list[ModelMetrics]:
    """Build the home-page model cards from experiment reports."""
    models: list[ModelMetrics] = []
    for report in list_dashboard_experiment_reports():
        badge = "Adaptive" if "Adaptive" in report.training_strategy else "Fixed β"
        models.append(
            {
                "name": report.model_name,
                "subtitle": _subtitle_for_name(report.model_name),
                "clean_accuracy": report.clean_accuracy if report.clean_accuracy != NA else NA,
                "pgd_accuracy": report.pgd_accuracy if report.pgd_accuracy != NA else NA,
                "fgsm_accuracy": report.fgsm_accuracy if report.fgsm_accuracy != NA else NA,
                "badge": badge,
            }
        )
    return models


# Backward-compatible alias used by older imports.
AVAILABLE_MODELS = get_available_models()
