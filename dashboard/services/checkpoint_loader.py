"""Lazy checkpoint loading with caching for dashboard inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import streamlit as st
import torch
from torch.nn import Module

from models.checkpoint import load_checkpoint
from models.resnet18 import build_resnet18
from utils.config_loader import load_config
from utils.device import get_device


class CheckpointNotFoundError(FileNotFoundError):
    """Raised when a mapped checkpoint file does not exist."""


class CheckpointLoadError(RuntimeError):
    """Raised when checkpoint weights cannot be loaded."""


@dataclass(frozen=True)
class ModelDefinition:
    """Dashboard model option mapped to a single checkpoint."""

    key: str
    display_name: str
    checkpoint_name: str
    training_method: str
    beta_summary: str


MODEL_DEFINITIONS: tuple[ModelDefinition, ...] = (
    ModelDefinition(
        key="trades_beta1",
        display_name="TRADES β=1",
        checkpoint_name="resnet18_trades_beta1.0.pth",
        training_method="Fixed β",
        beta_summary="Fixed β = 1",
    ),
    ModelDefinition(
        key="trades_beta6",
        display_name="TRADES β=6",
        checkpoint_name="resnet18_trades_beta6.0.pth",
        training_method="Fixed β",
        beta_summary="Fixed β = 6",
    ),
    ModelDefinition(
        key="trades_beta10",
        display_name="TRADES β=10",
        checkpoint_name="resnet18_trades_beta10.0.pth",
        training_method="Fixed β",
        beta_summary="Fixed β = 10",
    ),
    ModelDefinition(
        key="adaptive_beta6_target023",
        display_name="Adaptive β (β₀ = 6, target = 0.23)",
        checkpoint_name="resnet18_trades_adaptive_target023_best.pth",
        training_method="Adaptive β",
        beta_summary="β₀ = 6\nTarget = 0.23",
    ),
    ModelDefinition(
        key="adaptive_beta4_target023",
        display_name="Adaptive β (β₀ = 4, target = 0.23)",
        checkpoint_name="resnet18_trades_adaptive_beta4_target023_best.pth",
        training_method="Adaptive β",
        beta_summary="β₀ = 4\nTarget = 0.23",
    ),
)


@dataclass
class LoadedModel:
    """Cached model bundle returned to the UI layer."""

    definition: ModelDefinition
    model: Module
    device: torch.device
    checkpoint_path: Path
    checkpoint_metadata: dict[str, Any]


def get_model_definitions() -> tuple[ModelDefinition, ...]:
    """Return supported dashboard model options."""
    return MODEL_DEFINITIONS


def get_model_definition(model_key: str) -> ModelDefinition:
    """Look up a model definition by internal key."""
    for definition in MODEL_DEFINITIONS:
        if definition.key == model_key:
            return definition
    raise KeyError(f"Unknown model key: {model_key}")


def resolve_checkpoint_path(definition: ModelDefinition) -> Path:
    """Resolve the absolute checkpoint path for a model definition."""
    config = load_config()
    checkpoints_dir = Path(config["paths"]["checkpoints"])
    return checkpoints_dir / definition.checkpoint_name


@st.cache_resource(show_spinner="Loading model checkpoint…")
def _load_model_cached(
    model_key: str,
    checkpoint_path_str: str,
    device_str: str,
) -> tuple[Module, dict[str, Any]]:
    """Load and cache model weights for a given checkpoint."""
    device = torch.device(device_str)
    model = build_resnet18(num_classes=10)
    model.to(device)
    metadata = load_checkpoint(model, checkpoint_path_str, device)
    model.eval()
    return model, metadata


def load_model(model_key: str) -> LoadedModel:
    """Load a model lazily, reusing cached weights on subsequent calls."""
    definition = get_model_definition(model_key)
    checkpoint_path = resolve_checkpoint_path(definition)

    if not checkpoint_path.is_file():
        raise CheckpointNotFoundError(
            f"Checkpoint not found for {definition.display_name}: {checkpoint_path}"
        )

    device = get_device("auto")
    try:
        model, metadata = _load_model_cached(
            model_key=model_key,
            checkpoint_path_str=str(checkpoint_path),
            device_str=str(device),
        )
    except Exception as exc:
        raise CheckpointLoadError(
            f"Failed to load checkpoint for {definition.display_name}."
        ) from exc

    return LoadedModel(
        definition=definition,
        model=model,
        device=device,
        checkpoint_path=checkpoint_path,
        checkpoint_metadata=metadata,
    )


def format_beta_information(metadata: dict[str, Any], definition: ModelDefinition) -> str:
    """Build beta information text from checkpoint metadata when available."""
    defense_config = metadata.get("defense_config") or {}
    beta_mode = defense_config.get("beta_mode", "fixed")

    if beta_mode == "adaptive":
        initial_beta = defense_config.get("initial_beta")
        target_ratio = defense_config.get("target_ratio")
        if initial_beta is not None and target_ratio is not None:
            return f"β₀ = {initial_beta:g}\nTarget = {target_ratio:g}"
        return definition.beta_summary

    beta_value = defense_config.get("beta")
    if beta_value is not None:
        return f"Fixed β = {beta_value:g}"
    return definition.beta_summary
