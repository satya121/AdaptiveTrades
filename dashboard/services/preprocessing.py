"""Image preprocessing for dashboard inference."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from data.transforms import get_test_transforms
from utils.config_loader import load_config

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
CIFAR_IMAGE_SIZE = (32, 32)


class UnsupportedImageFormatError(ValueError):
    """Raised when an uploaded file has an unsupported extension."""


class InvalidImageError(ValueError):
    """Raised when an uploaded file cannot be decoded as an image."""


def build_inference_transform(mean: Sequence[float], std: Sequence[float]) -> transforms.Compose:
    """Build the evaluation transform pipeline with optional resize for uploads.

    Uses the same ``get_test_transforms`` pipeline as evaluation, prefixed with
    a resize to CIFAR-10 resolution for non-native image sizes.
    """
    evaluation_transform = get_test_transforms(mean, std)
    return transforms.Compose(
        [
            transforms.Resize(CIFAR_IMAGE_SIZE),
            evaluation_transform,
        ]
    )


def get_normalization_stats() -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Load dataset mean and std from project configuration."""
    config = load_config()
    normalization = config["data"]["normalization"]
    mean = tuple(float(value) for value in normalization["mean"])
    std = tuple(float(value) for value in normalization["std"])
    return mean, std


def validate_upload_filename(filename: str) -> None:
    """Validate that the uploaded filename uses a supported image extension."""
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedImageFormatError(
            f"Unsupported image format '{extension or 'unknown'}'. "
            f"Supported formats: {supported}."
        )


def load_uploaded_image(file_bytes: bytes, filename: str) -> Image.Image:
    """Decode uploaded bytes into an RGB PIL image."""
    validate_upload_filename(filename)
    try:
        image = Image.open(BytesIO(file_bytes))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise InvalidImageError("The uploaded file could not be read as a valid image.") from exc

    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


def preprocess_image(image: Image.Image) -> torch.Tensor:
    """Apply evaluation-compatible transforms and return a batch tensor."""
    mean, std = get_normalization_stats()
    transform = build_inference_transform(mean, std)
    tensor = transform(image)
    return tensor.unsqueeze(0)
