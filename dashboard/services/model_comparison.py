"""Run inference across all dashboard models."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from dashboard.services.checkpoint_loader import (
    CheckpointLoadError,
    CheckpointNotFoundError,
    get_model_definitions,
)
from dashboard.services.predictor import InferenceError, PredictionResult, predict_image


@dataclass
class ComparisonRow:
    """One row in the all-models comparison table."""

    model: str
    prediction: str
    confidence: float
    confidence_text: str
    inference_time_ms: float
    inference_time_text: str
    top_probability: float
    top_probability_text: str
    checkpoint_name: str
    model_key: str
    error: str | None = None


def predict_all_models(image: Image.Image) -> list[ComparisonRow]:
    """Run inference with every supported checkpoint on the same image."""
    rows: list[ComparisonRow] = []

    for definition in get_model_definitions():
        try:
            result = predict_image(definition.key, image)
            rows.append(
                ComparisonRow(
                    model=result.model_name,
                    prediction=result.predicted_class.title(),
                    confidence=result.confidence_percent,
                    confidence_text=f"{result.confidence_percent:.2f}%",
                    inference_time_ms=result.inference_time_ms,
                    inference_time_text=f"{result.inference_time_ms:.2f} ms",
                    top_probability=result.top5_probabilities[0] * 100.0,
                    top_probability_text=f"{result.top5_probabilities[0] * 100.0:.2f}%",
                    checkpoint_name=result.checkpoint_name,
                    model_key=definition.key,
                )
            )
        except CheckpointNotFoundError as exc:
            rows.append(_error_row(definition.display_name, definition.checkpoint_name, definition.key, str(exc)))
        except (CheckpointLoadError, InferenceError):
            rows.append(
                _error_row(
                    definition.display_name,
                    definition.checkpoint_name,
                    definition.key,
                    "Inference failed for this checkpoint.",
                )
            )
        except Exception:
            rows.append(
                _error_row(
                    definition.display_name,
                    definition.checkpoint_name,
                    definition.key,
                    "Unexpected inference error.",
                )
            )

    return rows


def _error_row(model: str, checkpoint_name: str, model_key: str, message: str) -> ComparisonRow:
    return ComparisonRow(
        model=model,
        prediction="—",
        confidence=0.0,
        confidence_text="—",
        inference_time_ms=0.0,
        inference_time_text="—",
        top_probability=0.0,
        top_probability_text="—",
        checkpoint_name=checkpoint_name,
        model_key=model_key,
        error=message,
    )


def comparison_to_dataframe_rows(rows: list[ComparisonRow]) -> list[dict[str, str]]:
    """Convert comparison rows to plain dicts for display."""
    return [
        {
            "Model": row.model,
            "Prediction": row.prediction,
            "Confidence": row.confidence_text,
            "Inference Time": row.inference_time_text,
            "Top Probability": row.top_probability_text,
            "Checkpoint Name": row.checkpoint_name,
        }
        for row in rows
    ]


def successful_rows(rows: list[ComparisonRow]) -> list[ComparisonRow]:
    """Return only rows without inference errors."""
    return [row for row in rows if row.error is None]
