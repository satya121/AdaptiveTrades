"""Formatting helpers for dashboard display."""

from __future__ import annotations

from typing import Any

NA = "N/A"


def format_percent(value: Any, *, digits: int = 2) -> str:
    """Format a numeric value as a percentage string."""
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}%"
    return NA


def format_seconds(value: Any) -> str:
    """Format seconds into a human-readable duration."""
    if not isinstance(value, (int, float)):
        return NA
    total = float(value)
    hours = int(total // 3600)
    minutes = int((total % 3600) // 60)
    seconds = int(total % 60)
    if hours:
        return f"{hours}h {minutes}m {seconds}s"
    if minutes:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


def format_beta(value: Any) -> str:
    """Format beta values for display."""
    if isinstance(value, (int, float)):
        return f"{float(value):.4g}"
    return NA


def format_number(value: Any, *, digits: int = 2) -> str:
    """Format a generic numeric value."""
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    return NA
