"""Save and load model checkpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch.nn import Module


def save_checkpoint(
    model: Module,
    path: str | Path,
    epoch: int,
    accuracy: float,
    *,
    defense_method: str | None = None,
    defense_config: dict[str, Any] | None = None,
    training_attack: dict[str, Any] | None = None,
    seed: int | None = None,
) -> None:
    """Save model weights and optional experiment metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "accuracy": accuracy,
    }

    if defense_method is not None:
        payload["defense_method"] = defense_method
    if defense_config is not None:
        payload["defense_config"] = defense_config
    if training_attack is not None:
        payload["training_attack"] = training_attack
    if seed is not None:
        payload["seed"] = seed

    payload["timestamp"] = datetime.now(timezone.utc).isoformat()

    torch.save(payload, path)


def load_checkpoint(model: Module, path: str | Path, device: torch.device) -> dict:
    """Load weights into a model and return saved metadata."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint
