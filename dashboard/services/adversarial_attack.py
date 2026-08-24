"""Adversarial attack generation for the dashboard (wraps existing attack modules)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch
from PIL import Image

from attacks.fgsm import fgsm_attack
from attacks.pgd import pgd_attack
from dashboard.services.checkpoint_loader import load_model
from dashboard.services.predictor import InferenceError, PredictionResult, predict_image, predict_tensor
from dashboard.services.preprocessing import get_normalization_stats, preprocess_image
from dashboard.utils.timing import measure_inference_time

AttackType = Literal["none", "fgsm", "pgd"]


@dataclass
class AttackParameters:
    """User-selected attack configuration."""

    attack_type: AttackType
    epsilon: float
    alpha: float
    steps: int
    random_start: bool = True
    restarts: int = 1


@dataclass
class AttackGenerationResult:
    """Output of adversarial example generation."""

    attack_type: str
    parameters: dict[str, Any]
    attack_runtime_ms: float
    attack_label_index: int
    clean_tensor: torch.Tensor
    adv_tensor: torch.Tensor
    clean_prediction: PredictionResult
    adv_prediction: PredictionResult
    clean_image: Image.Image
    adv_image: Image.Image


def _build_attack_params(config: AttackParameters) -> dict[str, Any]:
    if config.attack_type == "fgsm":
        return {"epsilon": config.epsilon}
    if config.attack_type == "pgd":
        return {
            "epsilon": config.epsilon,
            "alpha": config.alpha,
            "steps": config.steps,
            "random_start": config.random_start,
            "restarts": config.restarts,
        }
    return {}


def generate_adversarial_example(
    model_key: str,
    image: Image.Image,
    attack: AttackParameters,
) -> AttackGenerationResult:
    """Generate an adversarial example and run before/after predictions."""
    loaded = load_model(model_key)
    mean_list = list(get_normalization_stats()[0])
    std_list = list(get_normalization_stats()[1])

    clean_tensor = preprocess_image(image).to(loaded.device)
    clean_prediction = predict_tensor(model_key, clean_tensor, loaded=loaded)
    attack_label = torch.tensor([clean_prediction.predicted_index], device=loaded.device)

    if attack.attack_type == "none":
        adv_tensor = clean_tensor.clone()
        attack_runtime_ms = 0.0
    else:
        try:
            with measure_inference_time() as elapsed_ms:
                if attack.attack_type == "fgsm":
                    adv_tensor = fgsm_attack(
                        loaded.model,
                        clean_tensor,
                        attack_label,
                        attack.epsilon,
                        mean_list,
                        std_list,
                    )
                else:
                    adv_tensor = pgd_attack(
                        loaded.model,
                        clean_tensor,
                        attack_label,
                        attack.epsilon,
                        attack.alpha,
                        attack.steps,
                        mean_list,
                        std_list,
                        random_start=attack.random_start,
                        num_restarts=attack.restarts,
                    )
            attack_runtime_ms = float(elapsed_ms[0])
        except Exception as exc:
            raise InferenceError("Adversarial attack generation failed.") from exc

    adv_prediction = predict_tensor(model_key, adv_tensor, loaded=loaded)

    from dashboard.utils.tensor_viz import tensor_to_pil

    clean_pil = tensor_to_pil(clean_tensor, mean_list, std_list)
    adv_pil = tensor_to_pil(adv_tensor, mean_list, std_list)

    return AttackGenerationResult(
        attack_type=attack.attack_type.upper() if attack.attack_type != "none" else "None",
        parameters=_build_attack_params(attack),
        attack_runtime_ms=attack_runtime_ms,
        attack_label_index=clean_prediction.predicted_index,
        clean_tensor=clean_tensor,
        adv_tensor=adv_tensor,
        clean_prediction=clean_prediction,
        adv_prediction=adv_prediction,
        clean_image=clean_pil,
        adv_image=adv_pil,
    )
