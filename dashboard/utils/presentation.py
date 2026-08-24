"""Presentation mode helpers for dissertation viva display."""

from __future__ import annotations

import streamlit as st


def is_presentation_mode() -> bool:
    """Return whether presentation mode is enabled in the sidebar."""
    return bool(st.session_state.get("presentation_mode", False))


def show_technical_details() -> bool:
    """Return True when developer or checkpoint details should be visible."""
    return not is_presentation_mode()


def display_checkpoint(value: str) -> str:
    """Hide checkpoint paths in presentation mode."""
    if is_presentation_mode():
        return "Hidden in presentation mode"
    return value
