"""Tensor visualization helpers for adversarial attack demos."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from data.transforms import denormalize


@dataclass
class PerturbationStats:
    """Statistics for the adversarial perturbation."""

    max_pixel_change: float
    average_perturbation: float
    linf_norm: float


def tensor_to_pil(
    tensor: torch.Tensor,
    mean: list[float],
    std: list[float],
    *,
    scale: int = 8,
) -> Image.Image:
    """Convert a normalized CIFAR-sized tensor to an upscaled PIL image."""
    pixel = denormalize(tensor.detach().cpu(), mean, std).squeeze(0)
    array = (pixel.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
    image = Image.fromarray(array, mode="RGB")
    if scale > 1:
        image = image.resize((array.shape[1] * scale, array.shape[0] * scale), Image.Resampling.NEAREST)
    return image


def perturbation_heatmap(
    clean_tensor: torch.Tensor,
    adv_tensor: torch.Tensor,
    mean: list[float],
    std: list[float],
    *,
    amplify: float = 10.0,
    scale: int = 8,
) -> Image.Image:
    """Build a visible perturbation heatmap from clean and adversarial tensors."""
    clean = denormalize(clean_tensor.detach().cpu(), mean, std).squeeze(0)
    adv = denormalize(adv_tensor.detach().cpu(), mean, std).squeeze(0)
    diff = adv - clean
    magnitude = diff.abs().mean(dim=0, keepdim=True).repeat(3, 1, 1)
    max_val = float(magnitude.max().item())
    if max_val > 0:
        normalized = magnitude / max_val
    else:
        normalized = magnitude
    heatmap = torch.clamp(normalized * amplify, 0.0, 1.0)
    array = (heatmap.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    image = Image.fromarray(array, mode="RGB")
    if scale > 1:
        image = image.resize((array.shape[1] * scale, array.shape[0] * scale), Image.Resampling.NEAREST)
    return image


def compute_perturbation_stats(
    clean_tensor: torch.Tensor,
    adv_tensor: torch.Tensor,
    mean: list[float],
    std: list[float],
) -> PerturbationStats:
    """Compute perturbation statistics in pixel space."""
    clean = denormalize(clean_tensor.detach().cpu(), mean, std).squeeze(0)
    adv = denormalize(adv_tensor.detach().cpu(), mean, std).squeeze(0)
    diff = (adv - clean).abs()
    max_change = float(diff.max().item())
    average = float(diff.mean().item())
    return PerturbationStats(
        max_pixel_change=max_change,
        average_perturbation=average,
        linf_norm=max_change,
    )
