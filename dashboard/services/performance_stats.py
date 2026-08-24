"""Runtime performance statistics for dashboard inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from dashboard.services.checkpoint_loader import LoadedModel
from dashboard.services.predictor import PredictionResult
from dashboard.utils.formatting import NA, format_number


@dataclass
class PerformanceSnapshot:
    """Performance metrics displayed after prediction."""

    inference_time: str
    device: str
    model_size: str
    checkpoint_loaded: str
    prediction_time: str
    memory_usage: str


def _format_model_size(checkpoint_path: Path) -> str:
    if not checkpoint_path.is_file():
        return NA
    size_mb = checkpoint_path.stat().st_size / (1024 * 1024)
    return f"{size_mb:.1f} MB"


def _format_memory_usage() -> str:
    try:
        import psutil

        process = psutil.Process()
        memory_mb = process.memory_info().rss / (1024 * 1024)
        return f"{memory_mb:.1f} MB"
    except Exception:
        pass

    if torch.backends.mps.is_available():
        return NA
    if torch.cuda.is_available():
        try:
            allocated = torch.cuda.memory_allocated() / (1024 * 1024)
            return f"{allocated:.1f} MB (CUDA allocated)"
        except Exception:
            return NA
    return NA


def build_performance_snapshot(
    loaded_model: LoadedModel,
    prediction: PredictionResult,
) -> PerformanceSnapshot:
    """Collect runtime performance information for the selected model."""
    return PerformanceSnapshot(
        inference_time=f"{format_number(prediction.inference_time_ms)} ms",
        device=str(loaded_model.device),
        model_size=_format_model_size(loaded_model.checkpoint_path),
        checkpoint_loaded=loaded_model.definition.display_name,
        prediction_time=f"{format_number(prediction.inference_time_ms)} ms",
        memory_usage=_format_memory_usage(),
    )
