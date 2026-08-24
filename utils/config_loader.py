"""Configuration loading and validation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from utils.helpers import get_project_root, resolve_path

logger = logging.getLogger(__name__)

REQUIRED_SECTIONS = (
    "seed",
    "device",
    "paths",
    "data",
    "model",
    "training",
    "attack",
    "training_attack",
    "evaluation_attack",
    "detection",
    "defense",
    "evaluation",
)

_BASE_ATTACK_KEYS = ("pgd_epsilon", "pgd_alpha", "pgd_steps", "random_start", "pgd_restarts")


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the YAML configuration file.

    Args:
        config_path: Path to config.yaml. Defaults to config/config.yaml
            relative to the project root.

    Returns:
        Configuration dictionary with resolved absolute paths under ``paths``.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If required sections are missing.
    """
    root = get_project_root()

    if config_path is None:
        config_path = root / "config" / "config.yaml"
    else:
        config_path = Path(config_path)
        if not config_path.is_absolute():
            config_path = root / config_path

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config: dict[str, Any] = yaml.safe_load(file)

    _validate_config(config)
    config["paths"] = _resolve_paths(config["paths"], root)

    logger.info("Loaded configuration from %s", config_path)
    return config


def _validate_config(config: dict[str, Any]) -> None:
    """Validate that required top-level keys exist."""
    missing = [key for key in REQUIRED_SECTIONS if key not in config]
    if missing:
        raise ValueError(f"Missing required config sections: {missing}")

    _validate_baseline_attack(config["attack"])
    _validate_training_attack(config["training_attack"])
    _validate_evaluation_attack(config["evaluation_attack"])
    _validate_defense(config["defense"])


def _validate_pgd_fields(section: dict[str, Any], section_name: str) -> None:
    """Validate PGD-specific fields shared across attack config sections."""
    missing = [key for key in _BASE_ATTACK_KEYS if key not in section]
    if missing:
        raise ValueError(f"Missing required keys in {section_name}: {missing}")

    if not isinstance(section["random_start"], bool):
        raise ValueError(f"{section_name}.random_start must be a boolean")

    restarts = section["pgd_restarts"]
    if not isinstance(restarts, int) or restarts < 1:
        raise ValueError(f"{section_name}.pgd_restarts must be an integer >= 1")


def _validate_baseline_attack(section: dict[str, Any]) -> None:
    """Validate verified baseline attack configuration."""
    if "fgsm_epsilon" not in section:
        raise ValueError("Missing required key in attack: fgsm_epsilon")
    _validate_pgd_fields(section, "attack")


def _validate_training_attack(section: dict[str, Any]) -> None:
    """Validate defense-training attack configuration."""
    _validate_pgd_fields(section, "training_attack")


def _validate_evaluation_attack(section: dict[str, Any]) -> None:
    """Validate research-grade evaluation attack configuration."""
    if "fgsm_epsilon" not in section:
        raise ValueError("Missing required key in evaluation_attack: fgsm_epsilon")
    _validate_pgd_fields(section, "evaluation_attack")


def _validate_defense(section: dict[str, Any]) -> None:
    """Validate defense configuration prepared for Phase 2."""
    if "methods" not in section:
        raise ValueError("Missing required key in defense: methods")

    for method in ("adversarial_training", "trades"):
        if method not in section:
            raise ValueError(f"Missing required defense subsection: {method}")

    at_cfg = section["adversarial_training"]
    for key in (
        "epochs",
        "lr",
        "weight_decay",
        "init_checkpoint",
        "checkpoint_name",
        "checkpoint_name_last",
        "log_every",
        "eval_every",
        "robust_proxy_every",
        "robust_proxy_samples",
        "scheduler",
    ):
        if key not in at_cfg:
            raise ValueError(f"Missing required key in defense.adversarial_training: {key}")

    scheduler = at_cfg["scheduler"]
    if not isinstance(scheduler, dict):
        raise ValueError("defense.adversarial_training.scheduler must be a mapping")
    if "enabled" not in scheduler:
        raise ValueError("Missing required key in defense.adversarial_training.scheduler: enabled")
    if scheduler.get("enabled"):
        for key in ("type", "step_size", "gamma"):
            if key not in scheduler:
                raise ValueError(f"Missing required key in defense.adversarial_training.scheduler: {key}")

    trades_cfg = section["trades"]
    for key in (
        "epochs",
        "lr",
        "weight_decay",
        "beta_mode",
        "beta_values",
        "init_checkpoint",
        "checkpoint_name_template",
        "checkpoint_name_last_template",
        "log_every",
        "eval_every",
        "robust_proxy_every",
        "robust_proxy_samples",
        "scheduler",
        "adaptive",
    ):
        if key not in trades_cfg:
            raise ValueError(f"Missing required key in defense.trades: {key}")

    beta_mode = trades_cfg["beta_mode"]
    if beta_mode not in ("fixed", "adaptive"):
        raise ValueError("defense.trades.beta_mode must be 'fixed' or 'adaptive'")

    if not isinstance(trades_cfg["beta_values"], list) or not trades_cfg["beta_values"]:
        raise ValueError("defense.trades.beta_values must be a non-empty list")

    adaptive_cfg = trades_cfg["adaptive"]
    if not isinstance(adaptive_cfg, dict):
        raise ValueError("defense.trades.adaptive must be a mapping")
    for key in (
        "initial_beta",
        "beta_min",
        "beta_max",
        "ema_alpha",
        "controller_gain",
        "max_beta_delta",
        "warmup_epochs",
        "target_strategy",
        "target_ratio",
        "derived_target_ratio",
        "checkpoint_name",
        "checkpoint_name_last",
    ):
        if key not in adaptive_cfg:
            raise ValueError(f"Missing required key in defense.trades.adaptive: {key}")

    target_strategy = adaptive_cfg["target_strategy"]
    if target_strategy not in ("manual", "derived"):
        raise ValueError("defense.trades.adaptive.target_strategy must be 'manual' or 'derived'")

    if adaptive_cfg["beta_min"] > adaptive_cfg["beta_max"]:
        raise ValueError("defense.trades.adaptive.beta_min must be <= beta_max")

    initial_beta = adaptive_cfg["initial_beta"]
    if not (adaptive_cfg["beta_min"] <= initial_beta <= adaptive_cfg["beta_max"]):
        raise ValueError("defense.trades.adaptive.initial_beta must lie within [beta_min, beta_max]")

    scheduler = trades_cfg["scheduler"]
    if not isinstance(scheduler, dict):
        raise ValueError("defense.trades.scheduler must be a mapping")
    if "enabled" not in scheduler:
        raise ValueError("Missing required key in defense.trades.scheduler: enabled")
    if scheduler.get("enabled"):
        for key in ("type", "step_size", "gamma"):
            if key not in scheduler:
                raise ValueError(f"Missing required key in defense.trades.scheduler: {key}")


def _resolve_paths(paths: dict[str, str], root: Path) -> dict[str, Path]:
    """Convert relative path strings to absolute Path objects."""
    return {name: resolve_path(value, base=root) for name, value in paths.items()}
