"""Consistent page headers across the dissertation dashboard."""

from __future__ import annotations

import streamlit as st

PROJECT_NAME = "Detection and Defense Framework Against Adversarial Attacks"
PROJECT_BADGE = "M.Tech Dissertation Research Dashboard"
AUTHOR_NAME = "Satya Priya Padala"
AUTHOR_ROLL = "2024CS05011"


def render_page_header(page_title: str, page_subtitle: str | None = None) -> None:
    """Render project name as main heading and page title below."""
    subtitle_html = ""
    if page_subtitle:
        subtitle_html = f'<p class="page-subtitle">{page_subtitle}</p>'

    st.markdown(
        f"""
        <div class="page-header">
            <div class="page-header-top">
                <span class="project-badge">{PROJECT_BADGE}</span>
                <span class="author-badge">{AUTHOR_NAME} · {AUTHOR_ROLL}</span>
            </div>
            <h1 class="project-title">{PROJECT_NAME}</h1>
            <h2 class="page-title">{page_title}</h2>
            {subtitle_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
