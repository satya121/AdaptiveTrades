"""Timing helpers for dashboard inference."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator


@contextmanager
def measure_inference_time() -> Iterator[list[float]]:
    """Measure elapsed wall time in milliseconds.

    Yields:
        A one-element list that will contain elapsed milliseconds after the block.
    """
    elapsed_ms: list[float] = [0.0]
    start = time.perf_counter()
    try:
        yield elapsed_ms
    finally:
        elapsed_ms[0] = (time.perf_counter() - start) * 1000.0
