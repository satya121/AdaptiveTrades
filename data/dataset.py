"""CIFAR-10 dataset loading."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from urllib.error import URLError

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from data.download import ensure_cifar10_ready
from data.transforms import (
    CIFAR10_CLASSES,
    denormalize,
    get_test_transforms,
    get_train_transforms,
)
from utils.helpers import ensure_dir

logger = logging.getLogger(__name__)


def get_dataloaders(config: dict[str, Any]) -> tuple[DataLoader, DataLoader]:
    """Create CIFAR-10 train and test DataLoaders.

    Args:
        config: Full project configuration dictionary.

    Returns:
        Tuple of (train_loader, test_loader).

    Raises:
        ValueError: If an unsupported dataset name is specified.
    """
    data_cfg = config["data"]
    dataset_name = data_cfg.get("dataset", "cifar10").lower()

    if dataset_name != "cifar10":
        raise ValueError(f"Unsupported dataset: {dataset_name}. Only 'cifar10' is supported.")

    data_dir = Path(config["paths"]["data"])
    ensure_dir(data_dir)
    ensure_cifar10_ready(data_dir)

    norm = data_cfg["normalization"]
    mean = norm["mean"]
    std = norm["std"]

    train_dataset = _load_cifar10_split(data_dir, train=True, transform=get_train_transforms(mean, std))
    test_dataset = _load_cifar10_split(data_dir, train=False, transform=get_test_transforms(mean, std))

    loader_kwargs = _build_loader_kwargs(data_cfg, config.get("device", "auto"))

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    logger.info(
        "CIFAR-10 loaded — train: %d samples, test: %d samples",
        len(train_dataset),
        len(test_dataset),
    )
    return train_loader, test_loader


def _load_cifar10_split(
    data_dir: Path,
    train: bool,
    transform: Any,
) -> CIFAR10:
    """Load one CIFAR-10 split, downloading if needed.

    Args:
        data_dir: Root directory for dataset files.
        train: True for training split, False for test split.
        transform: Torchvision transform pipeline.

    Returns:
        CIFAR10 dataset instance.

    Raises:
        RuntimeError: If download fails (e.g. SSL certificate issues on macOS).
    """
    split_name = "train" if train else "test"
    try:
        return CIFAR10(
            root=str(data_dir),
            train=train,
            download=False,
            transform=transform,
        )
    except (URLError, RuntimeError) as exc:
        raise RuntimeError(
            f"Failed to load CIFAR-10 {split_name} split from {data_dir}. "
            "Try deleting the data folder and re-running verification."
        ) from exc


def _build_loader_kwargs(data_cfg: dict[str, Any], device_pref: str) -> dict[str, Any]:
    """Build DataLoader keyword arguments from config.

    Args:
        data_cfg: Data section from config.
        device_pref: Device preference string.

    Returns:
        Keyword arguments for DataLoader.
    """
    use_pin_memory = device_pref == "cuda" or (
        device_pref == "auto" and torch.cuda.is_available()
    )

    return {
        "batch_size": data_cfg["batch_size"],
        "num_workers": data_cfg.get("num_workers", 0),
        "pin_memory": use_pin_memory,
    }


def get_class_names() -> list[str]:
    """Return CIFAR-10 class names.

    Returns:
        List of 10 class name strings.
    """
    return CIFAR10_CLASSES.copy()


def verify_data_loading(config: dict[str, Any], save_samples: bool = True) -> dict[str, Any]:
    """Verify that CIFAR-10 loads correctly and batches have expected shapes.

    Args:
        config: Full project configuration dictionary.
        save_samples: If True, save a sample image grid to outputs/graphs/.

    Returns:
        Dictionary summarizing verification results.
    """
    train_loader, test_loader = get_dataloaders(config)

    train_batch = next(iter(train_loader))
    test_batch = next(iter(test_loader))

    train_images, train_labels = train_batch
    test_images, test_labels = test_batch

    results = {
        "dataset": config["data"]["dataset"],
        "num_classes": len(CIFAR10_CLASSES),
        "class_names": CIFAR10_CLASSES,
        "train_samples": len(train_loader.dataset),
        "test_samples": len(test_loader.dataset),
        "batch_size": config["data"]["batch_size"],
        "train_batch_shape": list(train_images.shape),
        "test_batch_shape": list(test_images.shape),
        "train_label_range": [int(train_labels.min()), int(train_labels.max())],
        "test_label_range": [int(test_labels.min()), int(test_labels.max())],
        "sample_train_labels": [CIFAR10_CLASSES[i] for i in train_labels[:5].tolist()],
    }

    logger.info("Data verification passed.")
    logger.info("Train samples: %d | Test samples: %d", results["train_samples"], results["test_samples"])
    logger.info("Train batch shape: %s", results["train_batch_shape"])
    logger.info("Test batch shape: %s", results["test_batch_shape"])
    logger.info("Sample train labels: %s", results["sample_train_labels"])

    if save_samples:
        sample_path = _save_sample_grid(
            images=train_images,
            labels=train_labels,
            mean=config["data"]["normalization"]["mean"],
            std=config["data"]["normalization"]["std"],
            output_dir=config["paths"]["graphs"],
        )
        results["sample_grid_path"] = str(sample_path)
        logger.info("Sample grid saved to %s", sample_path)

    return results


def _save_sample_grid(
    images: torch.Tensor,
    labels: torch.Tensor,
    mean: list[float],
    std: list[float],
    output_dir: str | Path,
    num_samples: int = 16,
) -> Path:
    """Save a grid of denormalized sample images for visual inspection.

    Args:
        images: Batch of normalized images (B, C, H, W).
        labels: Batch of integer labels.
        mean: Normalization mean.
        std: Normalization std.
        output_dir: Directory to save the PNG.
        num_samples: Number of images to include in the grid.

    Returns:
        Path to the saved image file.
    """
    import matplotlib.pyplot as plt

    ensure_dir(output_dir)
    output_path = Path(output_dir) / "cifar10_sample_grid.png"

    num_samples = min(num_samples, images.size(0))
    samples = denormalize(images[:num_samples], mean, std)

    cols = 4
    rows = (num_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(8, 2 * rows))
    axes = axes.flatten() if num_samples > 1 else [axes]

    for idx in range(len(axes)):
        ax = axes[idx]
        if idx < num_samples:
            img = samples[idx].permute(1, 2, 0).cpu().numpy()
            ax.imshow(img)
            ax.set_title(CIFAR10_CLASSES[labels[idx].item()], fontsize=9)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return output_path
