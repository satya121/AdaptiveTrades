"""Robustness scoring for adversarial attack demonstrations."""

from __future__ import annotations

from dataclasses import dataclass

from dashboard.services.predictor import PredictionResult


@dataclass
class RobustnessScore:
    """Simple robustness metrics for a single model under attack."""

    confidence_drop_percent: float
    prediction_stability: float
    attack_resistance: float
    robustness_score: float
    prediction_changed: bool


def compute_robustness_score(
    clean_prediction: PredictionResult,
    adv_prediction: PredictionResult,
) -> RobustnessScore:
    """Compute confidence drop, stability, and a 0–100 robustness score."""
    confidence_drop = max(0.0, clean_prediction.confidence_percent - adv_prediction.confidence_percent)
    prediction_changed = clean_prediction.predicted_index != adv_prediction.predicted_index
    prediction_stability = 0.0 if prediction_changed else 100.0
    attack_resistance = max(0.0, min(100.0, 100.0 - confidence_drop))
    robustness_score = max(
        0.0,
        min(100.0, (prediction_stability * 0.45) + (attack_resistance * 0.55)),
    )
    return RobustnessScore(
        confidence_drop_percent=confidence_drop,
        prediction_stability=prediction_stability,
        attack_resistance=attack_resistance,
        robustness_score=robustness_score,
        prediction_changed=prediction_changed,
    )
