"""Cross-model robustness comparison under adversarial attack."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from dashboard.services.checkpoint_loader import (
    CheckpointLoadError,
    CheckpointNotFoundError,
    get_model_definitions,
)
from dashboard.services.predictor import InferenceError, predict_image


@dataclass
class RobustnessComparisonRow:
    """Before/after attack comparison for one model."""

    model: str
    model_key: str
    prediction_before: str
    prediction_after: str
    confidence_before: float
    confidence_after: float
    confidence_drop: float
    confidence_drop_text: str
    prediction_changed: bool
    prediction_changed_text: str
    inference_time_ms: float
    inference_time_text: str
    robustness_score: float
    error: str | None = None


def compare_all_models_under_attack(
    original_image: Image.Image,
    adversarial_image: Image.Image,
) -> list[RobustnessComparisonRow]:
    """Run all models on clean and adversarial images."""
    rows: list[RobustnessComparisonRow] = []

    for definition in get_model_definitions():
        try:
            before = predict_image(definition.key, original_image)
            after = predict_image(definition.key, adversarial_image)
            confidence_drop = max(0.0, before.confidence_percent - after.confidence_percent)
            changed = before.predicted_index != after.predicted_index
            score = max(0.0, min(100.0, (0.0 if changed else 100.0) * 0.45 + max(0.0, 100.0 - confidence_drop) * 0.55))
            rows.append(
                RobustnessComparisonRow(
                    model=definition.display_name,
                    model_key=definition.key,
                    prediction_before=before.predicted_class.title(),
                    prediction_after=after.predicted_class.title(),
                    confidence_before=before.confidence_percent,
                    confidence_after=after.confidence_percent,
                    confidence_drop=confidence_drop,
                    confidence_drop_text=f"{confidence_drop:.2f}%",
                    prediction_changed=changed,
                    prediction_changed_text="YES" if changed else "NO",
                    inference_time_ms=before.inference_time_ms + after.inference_time_ms,
                    inference_time_text=f"{before.inference_time_ms + after.inference_time_ms:.2f} ms",
                    robustness_score=score,
                )
            )
        except CheckpointNotFoundError as exc:
            rows.append(_error_row(definition.display_name, definition.key, str(exc)))
        except (CheckpointLoadError, InferenceError):
            rows.append(_error_row(definition.display_name, definition.key, "Inference failed."))
        except Exception:
            rows.append(_error_row(definition.display_name, definition.key, "Unexpected error."))

    return rows


def _error_row(model: str, model_key: str, message: str) -> RobustnessComparisonRow:
    return RobustnessComparisonRow(
        model=model,
        model_key=model_key,
        prediction_before="—",
        prediction_after="—",
        confidence_before=0.0,
        confidence_after=0.0,
        confidence_drop=0.0,
        confidence_drop_text="—",
        prediction_changed=False,
        prediction_changed_text="—",
        inference_time_ms=0.0,
        inference_time_text="—",
        robustness_score=0.0,
        error=message,
    )


def successful_rows(rows: list[RobustnessComparisonRow]) -> list[RobustnessComparisonRow]:
    return [row for row in rows if row.error is None]


def most_robust_model(rows: list[RobustnessComparisonRow]) -> str | None:
    valid = successful_rows(rows)
    if not valid:
        return None
    return max(valid, key=lambda row: row.robustness_score).model


def least_robust_model(rows: list[RobustnessComparisonRow]) -> str | None:
    valid = successful_rows(rows)
    if not valid:
        return None
    return min(valid, key=lambda row: row.robustness_score).model
