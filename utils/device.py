"""Device selection for PyTorch (MPS / CUDA / CPU)."""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


def get_device(preference: str = "auto") -> torch.device:
    """Select the best available compute device.

    On Apple Silicon (M1/M2/M3), ``auto`` prefers MPS when available.

    Args:
        preference: Device preference — ``auto``, ``mps``, ``cuda``, or ``cpu``.

    Returns:
        torch.device for computation.

    Raises:
        ValueError: If an unsupported device string is provided.
    """
    preference = preference.lower().strip()

    if preference == "auto":
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    elif preference == "mps":
        if not torch.backends.mps.is_available():
            logger.warning("MPS requested but not available. Falling back to CPU.")
            device = torch.device("cpu")
        else:
            device = torch.device("mps")
    elif preference == "cuda":
        if not torch.cuda.is_available():
            logger.warning("CUDA requested but not available. Falling back to CPU.")
            device = torch.device("cpu")
        else:
            device = torch.device("cuda")
    elif preference == "cpu":
        device = torch.device("cpu")
    else:
        raise ValueError(f"Unsupported device: {preference}. Use auto, mps, cuda, or cpu.")

    logger.info("Using device: %s", device)
    return device
