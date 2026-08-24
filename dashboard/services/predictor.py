"""Single-image inference for the dashboard."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from PIL import Image

from dashboard.services.checkpoint_loader import CheckpointLoadError, LoadedModel, load_model
from dashboard.services.preprocessing import InvalidImageError, preprocess_image
from dashboard.utils.class_names import get_class_name
from dashboard.utils.timing import measure_inference_time


class InferenceError(RuntimeError):
    """Raised when model inference fails."""


@dataclass
class PredictionResult:
    """Structured prediction output for the upload page."""

    model_name: str
    checkpoint_name: str
    predicted_class: str
    predicted_index: int
    confidence_percent: float
    top5_classes: list[str]
    top5_probabilities: list[float]
    inference_time_ms: float


def predict_tensor(
    model_key: str,
    input_tensor: torch.Tensor,
    *,
    loaded: LoadedModel | None = None,
) -> PredictionResult:
    """Run inference on a preprocessed tensor batch of shape (1, 3, H, W)."""
    if loaded is None:
        loaded = load_model(model_key)

    tensor = input_tensor.to(loaded.device)
    try:
        with torch.no_grad():
            with measure_inference_time() as elapsed_ms:
                logits = loaded.model(tensor)
            probabilities = F.softmax(logits, dim=1).squeeze(0)
    except Exception as exc:
        raise InferenceError("Inference failed while running the selected model.") from exc

    confidence, predicted_index = torch.max(probabilities, dim=0)
    top5_probabilities, top5_indices = torch.topk(probabilities, k=5)
    top5_classes = [get_class_name(int(index)) for index in top5_indices.tolist()]
    top5_probs = [float(value) for value in top5_probabilities.tolist()]

    return PredictionResult(
        model_name=loaded.definition.display_name,
        checkpoint_name=loaded.definition.checkpoint_name,
        predicted_class=get_class_name(int(predicted_index.item())),
        predicted_index=int(predicted_index.item()),
        confidence_percent=float(confidence.item()) * 100.0,
        top5_classes=top5_classes,
        top5_probabilities=top5_probs,
        inference_time_ms=float(elapsed_ms[0]),
    )


def predict_image(model_key: str, image: Image.Image) -> PredictionResult:
    """Run inference on a single uploaded image using the selected checkpoint."""
    try:
        loaded = load_model(model_key)
    except (FileNotFoundError, CheckpointLoadError) as exc:
        raise

    input_tensor = preprocess_image(image).to(loaded.device)
    return predict_tensor(model_key, input_tensor, loaded=loaded)
