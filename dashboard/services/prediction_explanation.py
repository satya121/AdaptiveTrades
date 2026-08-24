"""Descriptive prediction explanations for the dashboard."""

from __future__ import annotations

from dataclasses import dataclass

from dashboard.services.predictor import PredictionResult

CLASS_DESCRIPTIONS: dict[str, str] = {
    "airplane": "fuselage shape, wings, tail section, and sky-oriented silhouette",
    "automobile": "wheel arches, body panels, windows, and road-vehicle proportions",
    "bird": "body shape, beak structure, feather texture, and overall avian silhouette",
    "cat": "pointed ears, whisker region, compact body, and feline facial structure",
    "deer": "slender legs, antler-like head region, elongated body, and grazing posture",
    "dog": "snout shape, ear placement, fur texture, and canine body proportions",
    "frog": "rounded body, smooth skin texture, squat posture, and amphibian outline",
    "horse": "elongated head, muscular body, leg structure, and equine proportions",
    "ship": "hull shape, deck structure, water-level silhouette, and maritime outline",
    "truck": "boxy cargo area, cab section, wheel base, and heavy-vehicle proportions",
}


@dataclass
class PredictionExplanation:
    """Human-readable explanation for a prediction."""

    predicted_class: str
    confidence_text: str
    reason: str
    competing_classes: list[str]


def build_prediction_explanation(result: PredictionResult) -> PredictionExplanation:
    """Create a descriptive explanation without attribution methods such as Grad-CAM."""
    predicted = result.predicted_class.lower()
    traits = CLASS_DESCRIPTIONS.get(predicted, "general object shape, texture, and color patterns")
    reason = (
        f"The uploaded image contains visual characteristics commonly associated with the "
        f"CIFAR-10 **{predicted.title()}** class, including {traits}."
    )

    competing = [
        class_name.title()
        for class_name in result.top5_classes[1:5]
    ]

    return PredictionExplanation(
        predicted_class=predicted.title(),
        confidence_text=f"{result.confidence_percent:.1f}%",
        reason=reason,
        competing_classes=competing,
    )
