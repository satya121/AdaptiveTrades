"""Clamp adversarial images to valid CIFAR-10 pixel range."""

import torch


def scaled_epsilon(epsilon: float, std: list[float], device: torch.device) -> torch.Tensor:
    """Convert pixel-space epsilon to normalized space (per channel)."""
    return (epsilon / torch.tensor(std, device=device)).view(1, 3, 1, 1)


def clamp_perturbation(adv: torch.Tensor, orig: torch.Tensor, epsilon: torch.Tensor) -> torch.Tensor:
    """Keep perturbation within L-inf epsilon ball."""
    delta = torch.clamp(adv - orig, min=-epsilon, max=epsilon)
    return orig + delta


def clamp_valid_range(images: torch.Tensor, mean: list[float], std: list[float]) -> torch.Tensor:
    """Clip to [0, 1] in pixel space, then re-normalize."""
    from data.transforms import denormalize, normalize

    pixel = denormalize(images, mean, std)
    pixel = torch.clamp(pixel, 0.0, 1.0)
    return normalize(pixel, mean, std)
