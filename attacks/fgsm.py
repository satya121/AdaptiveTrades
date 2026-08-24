"""FGSM attack."""

import torch
import torch.nn.functional as F

from attacks.utils import clamp_valid_range, scaled_epsilon


def fgsm_attack(
    model,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    mean: list[float],
    std: list[float],
) -> torch.Tensor:
    """Fast Gradient Sign Method attack."""
    model.eval()
    images = images.clone().detach().requires_grad_(True)

    outputs = model(images)
    loss = F.cross_entropy(outputs, labels)
    model.zero_grad()
    loss.backward()

    eps = scaled_epsilon(epsilon, std, images.device)
    adv = images + eps * images.grad.sign()
    adv = clamp_valid_range(adv, mean, std)

    return adv.detach()
