"""Image transforms for CIFAR-10."""

from __future__ import annotations

from typing import Sequence

import torch
from torchvision import transforms

CIFAR10_CLASSES: list[str] = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def get_train_transforms(
    mean: Sequence[float],
    std: Sequence[float],
) -> transforms.Compose:
    """Build training transforms with light augmentation.

    Args:
        mean: Per-channel mean for normalization.
        std: Per-channel standard deviation for normalization.

    Returns:
        Composed transform pipeline for training.
    """
    return transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def get_test_transforms(
    mean: Sequence[float],
    std: Sequence[float],
) -> transforms.Compose:
    """Build test/evaluation transforms (no augmentation).

    Args:
        mean: Per-channel mean for normalization.
        std: Per-channel standard deviation for normalization.

    Returns:
        Composed transform pipeline for testing.
    """
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def denormalize(
    tensor: torch.Tensor,
    mean: Sequence[float],
    std: Sequence[float],
) -> torch.Tensor:
    """Reverse normalization for visualization.

    Args:
        tensor: Normalized image tensor of shape (C, H, W) or (B, C, H, W).
        mean: Per-channel mean used during normalization.
        std: Per-channel standard deviation used during normalization.

    Returns:
        Denormalized tensor clipped to [0, 1].
    """
    mean_tensor = torch.tensor(mean, dtype=tensor.dtype, device=tensor.device)
    std_tensor = torch.tensor(std, dtype=tensor.dtype, device=tensor.device)

    if tensor.dim() == 3:
        mean_tensor = mean_tensor.view(3, 1, 1)
        std_tensor = std_tensor.view(3, 1, 1)
    else:
        mean_tensor = mean_tensor.view(1, 3, 1, 1)
        std_tensor = std_tensor.view(1, 3, 1, 1)

    return torch.clamp(tensor * std_tensor + mean_tensor, 0.0, 1.0)


def normalize(
    tensor: torch.Tensor,
    mean: Sequence[float],
    std: Sequence[float],
) -> torch.Tensor:
    """Normalize pixel values in [0, 1] to model input space."""
    mean_tensor = torch.tensor(mean, dtype=tensor.dtype, device=tensor.device)
    std_tensor = torch.tensor(std, dtype=tensor.dtype, device=tensor.device)

    if tensor.dim() == 3:
        mean_tensor = mean_tensor.view(3, 1, 1)
        std_tensor = std_tensor.view(3, 1, 1)
    else:
        mean_tensor = mean_tensor.view(1, 3, 1, 1)
        std_tensor = std_tensor.view(1, 3, 1, 1)

    return (tensor - mean_tensor) / std_tensor
