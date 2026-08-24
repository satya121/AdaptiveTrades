"""Static model information for the About Selected Model section."""

from __future__ import annotations

from dataclasses import dataclass

from dashboard.services.checkpoint_loader import LoadedModel
from dashboard.services.experiment_reader import ExperimentReport
from dashboard.utils.formatting import NA
from utils.config_loader import load_config


@dataclass
class ModelAboutInfo:
    """Static and configuration-backed model details."""

    architecture: str
    dataset: str
    training_method: str
    beta_mode: str
    loss_function: str
    training_attack: str
    evaluation_attack: str
    checkpoint_path: str


def build_model_about_info(
    loaded_model: LoadedModel,
    experiment: ExperimentReport,
) -> ModelAboutInfo:
    """Build the About Selected Model content from config and experiment data."""
    config = load_config()
    training_attack = config["training_attack"]
    evaluation_attack = config["evaluation_attack"]

    training_attack_text = (
        f"PGD (ε={training_attack['pgd_epsilon']}, α={training_attack['pgd_alpha']}, "
        f"steps={training_attack['pgd_steps']}, restarts={training_attack['pgd_restarts']})"
    )
    evaluation_attack_text = (
        f"FGSM (ε={evaluation_attack['fgsm_epsilon']}); "
        f"PGD-20×5 (ε={evaluation_attack['pgd_epsilon']}, α={evaluation_attack['pgd_alpha']}, "
        f"steps={evaluation_attack['pgd_steps']}, restarts={evaluation_attack['pgd_restarts']})"
    )

    defense_config = loaded_model.checkpoint_metadata.get("defense_config") or {}
    beta_mode_value = defense_config.get("beta_mode", "fixed")
    if beta_mode_value == "adaptive":
        beta_mode = f"Adaptive β (β₀={experiment.initial_beta}, target={experiment.target_ratio})"
    else:
        beta_value = defense_config.get("beta", NA)
        beta_mode = f"Fixed β = {beta_value}"

    return ModelAboutInfo(
        architecture="ResNet18 (CIFAR-adapted: 3×3 stem, no early max-pool)",
        dataset="CIFAR-10 (10 classes, 32×32 RGB)",
        training_method=experiment.training_strategy,
        beta_mode=beta_mode,
        loss_function="TRADES: natural cross-entropy + β-weighted KL divergence to adversarial logits",
        training_attack=training_attack_text,
        evaluation_attack=evaluation_attack_text,
        checkpoint_path=experiment.checkpoint_path,
    )
