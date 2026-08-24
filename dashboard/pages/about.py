"""About page — project information."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from dashboard.components.page_header import render_page_header
from dashboard.components.styles import inject_global_styles
from dashboard.utils.presentation import is_presentation_mode

inject_global_styles(presentation_mode=is_presentation_mode())

render_page_header(
    "About Project",
    "Research overview, methodology, and dissertation context for this adversarial defense framework.",
)

st.markdown(
    """
    ### Overview

    This M.Tech dissertation implements a complete pipeline for studying adversarial robustness
    on **CIFAR-10** using **ResNet18**:

    1. **Baseline training** — natural (non-adversarial) classifier
    2. **Attack generation** — FGSM and PGD adversarial examples
    3. **Detection** — Mahalanobis distance-based adversarial detection
    4. **Defense** — PGD adversarial training and TRADES (fixed and adaptive beta)
    5. **Evaluation** — clean, FGSM, and PGD-20x5 robustness on the full test set

    ### Adaptive beta contribution

    Fixed TRADES requires hand-tuned beta. This project adds an **adaptive beta controller** that
    adjusts the robustness weight each epoch based on the effective robustness ratio r_eff,
    calibrated from fixed-beta experiments.

    ### Demonstration UI status

    | Feature | Status |
    |---------|--------|
    | Home and model cards | Skeleton |
    | Image upload and prediction | Not implemented |
    | Live metrics from JSON | Not implemented |
    | Training / beta plots | Placeholder |

    ### Tech stack

    - Python, PyTorch, Torchvision
    - Streamlit dashboard
    - CIFAR-10, ResNet18, FGSM, PGD, TRADES

    ### Author

    M.Tech Dissertation Project — Adversarial Defense Framework
    """
)

st.markdown("---")
st.markdown(
    "**Repository layout:** `config/`, `models/`, `attacks/`, `detection/`, "
    "`defense/`, `evaluation/`, `dashboard/`"
)
