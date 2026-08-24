"""Read evaluation metrics for dashboard model metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from dashboard.services.experiment_reader import ExperimentReport, get_experiment_report
from dashboard.utils.formatting import NA

METRIC_UNAVAILABLE = NA


def get_model_metrics(checkpoint_path: Path, checkpoint_metadata: dict[str, Any]) -> ExperimentReport:
    """Backward-compatible helper returning experiment metrics for a checkpoint."""
    model_name = checkpoint_path.name
    return get_experiment_report(
        model_name=model_name,
        checkpoint_path=checkpoint_path,
        checkpoint_metadata=checkpoint_metadata,
    )

