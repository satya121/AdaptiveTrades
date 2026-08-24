"""PGD attack."""

import torch
import torch.nn.functional as F

from attacks.utils import clamp_perturbation, clamp_valid_range, scaled_epsilon


def _pgd_single_restart(
    model,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: torch.Tensor,
    step_size: torch.Tensor,
    steps: int,
    mean: list[float],
    std: list[float],
    random_start: bool,
) -> torch.Tensor:
    """Run one PGD trajectory."""
    adv = images.clone().detach()

    if random_start:
        adv = adv + torch.empty_like(adv).uniform_(-1.0, 1.0) * eps
        adv = clamp_perturbation(adv, images, eps)
        adv = clamp_valid_range(adv, mean, std)

    for _ in range(steps):
        adv.requires_grad = True
        outputs = model(adv)
        loss = F.cross_entropy(outputs, labels)
        model.zero_grad()
        loss.backward()

        adv = adv + step_size * adv.grad.sign()
        adv = clamp_perturbation(adv, images, eps)
        adv = clamp_valid_range(adv, mean, std)
        adv = adv.detach()

    return adv


def pgd_attack(
    model,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    alpha: float,
    steps: int,
    mean: list[float],
    std: list[float],
    random_start: bool = False,
    num_restarts: int = 1,
) -> torch.Tensor:
    """Projected Gradient Descent attack with optional random start and restarts."""
    model.eval()
    eps = scaled_epsilon(epsilon, std, images.device)
    step_size = scaled_epsilon(alpha, std, images.device)

    if num_restarts < 1:
        raise ValueError(f"num_restarts must be >= 1, got {num_restarts}")

    if num_restarts == 1 and not random_start:
        return _pgd_single_restart(
            model, images, labels, eps, step_size, steps, mean, std, random_start=False
        )

    best_adv: torch.Tensor | None = None
    best_loss: torch.Tensor | None = None

    for _ in range(num_restarts):
        adv = _pgd_single_restart(
            model, images, labels, eps, step_size, steps, mean, std, random_start=random_start
        )

        with torch.no_grad():
            per_sample_loss = F.cross_entropy(model(adv), labels, reduction="none")

        if best_adv is None:
            best_adv = adv
            best_loss = per_sample_loss
            continue

        worse = per_sample_loss > best_loss
        best_adv = torch.where(worse.view(-1, 1, 1, 1), adv, best_adv)
        best_loss = torch.where(worse, per_sample_loss, best_loss)

    return best_adv
