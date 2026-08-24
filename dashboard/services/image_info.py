"""Uploaded image metadata for the dashboard."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from dashboard.services.preprocessing import CIFAR_IMAGE_SIZE, get_normalization_stats


@dataclass
class ImageInformation:
    """Metadata shown beside the uploaded image preview."""

    file_name: str
    file_type: str
    resolution: str
    original_dimensions: str
    model_input_dimensions: str
    resize_operation: str
    normalization: str
    preprocessing: str


def get_image_information(image: Image.Image, filename: str) -> ImageInformation:
    """Build descriptive metadata for an uploaded image."""
    extension = Path(filename).suffix.lower().lstrip(".") or "unknown"
    width, height = image.size
    original = f"{width} × {height}"
    target_w, target_h = CIFAR_IMAGE_SIZE

    if (width, height) == CIFAR_IMAGE_SIZE:
        resize_text = "No resize required (already 32 × 32)"
    else:
        resize_text = f"Bilinear resize from {original} to {target_w} × {target_h}"

    mean, std = get_normalization_stats()
    mean_text = ", ".join(f"{value:.4f}" for value in mean)
    std_text = ", ".join(f"{value:.4f}" for value in std)

    return ImageInformation(
        file_name=filename,
        file_type=extension.upper(),
        resolution=original,
        original_dimensions=original,
        model_input_dimensions=f"{target_w} × {target_h}",
        resize_operation=resize_text,
        normalization=f"Mean [{mean_text}] / Std [{std_text}]",
        preprocessing="Resize → ToTensor → Normalize (evaluation pipeline)",
    )
