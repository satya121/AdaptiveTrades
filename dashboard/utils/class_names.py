"""CIFAR-10 class labels for dashboard inference."""

from __future__ import annotations

from data.transforms import CIFAR10_CLASSES

__all__ = ["CIFAR10_CLASSES", "get_class_name"]


def get_class_name(class_index: int) -> str:
    """Return the human-readable CIFAR-10 label for an index."""
    if class_index < 0 or class_index >= len(CIFAR10_CLASSES):
        raise IndexError(f"Class index out of range: {class_index}")
    return CIFAR10_CLASSES[class_index]
