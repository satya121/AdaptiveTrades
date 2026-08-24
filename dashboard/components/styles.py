"""Shared Streamlit CSS for the dissertation dashboard."""

from __future__ import annotations

import streamlit as st


def inject_global_styles(*, presentation_mode: bool = False) -> None:
    presentation_css = ""
    if presentation_mode:
        presentation_css = """
        .block-container {
            max-width: 100% !important;
            padding-left: 2rem;
            padding-right: 2rem;
        }
        .hero-title { font-size: 2.8rem !important; }
        .hero-subtitle { font-size: 1.25rem !important; }
        .section-label { font-size: 0.95rem !important; }
        div[data-testid="stMetricValue"] {
            font-size: 2rem !important;
        }
        .result-card, .model-card, .info-card {
            box-shadow: 0 12px 32px rgba(37, 99, 235, 0.10);
        }
        """

    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 3.25rem;
            padding-bottom: 2rem;
            max-width: 1200px;
        }
        [data-testid="stHeader"] {
            background: rgba(255, 255, 255, 0.95);
        }
        section.main > div {
            padding-top: 0.5rem;
        }
        div[data-testid="stHtml"] iframe {
            width: 100% !important;
            min-height: 380px;
            border: none;
        }
        """
        + presentation_css
        + """
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f172a 0%, #111827 100%);
        }
        [data-testid="stSidebar"] * {
            color: #e5e7eb !important;
        }
        .hero-title {
            font-size: 2.2rem;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 0.25rem;
        }
        .hero-subtitle {
            font-size: 1.05rem;
            color: #475569;
            margin-bottom: 1.5rem;
        }
        .section-label {
            font-size: 0.78rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #64748b;
            font-weight: 700;
            margin-bottom: 0.75rem;
        }
        .model-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: 1.1rem 1.2rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
            height: 100%;
        }
        .model-card h3 {
            margin: 0 0 0.2rem 0;
            font-size: 1.05rem;
            color: #0f172a;
        }
        .model-card p {
            margin: 0 0 0.9rem 0;
            color: #64748b;
            font-size: 0.88rem;
        }
        .metric-pill {
            display: inline-block;
            background: #eff6ff;
            color: #1d4ed8;
            border-radius: 999px;
            padding: 0.15rem 0.55rem;
            font-size: 0.72rem;
            font-weight: 600;
            margin-bottom: 0.75rem;
        }
        .metric-row {
            display: flex;
            justify-content: space-between;
            padding: 0.35rem 0;
            border-bottom: 1px solid #f1f5f9;
            font-size: 0.9rem;
        }
        .metric-row:last-child { border-bottom: none; }
        .metric-row span:first-child { color: #64748b; }
        .metric-row span:last-child { color: #0f172a; font-weight: 600; }
        .placeholder-box {
            border: 2px dashed #cbd5e1;
            border-radius: 16px;
            background: #f8fafc;
            min-height: 220px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #64748b;
            text-align: center;
            padding: 1.5rem;
        }
        .info-banner {
            background: #f8fafc;
            border-left: 4px solid #2563eb;
            padding: 0.9rem 1rem;
            border-radius: 8px;
            color: #334155;
            margin-bottom: 1rem;
        }
        .result-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: 1.2rem 1.3rem;
            box-shadow: 0 10px 30px rgba(37, 99, 235, 0.08);
            margin-bottom: 1rem;
        }
        .info-card {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: 1rem 1.1rem;
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.05);
            margin-top: 0.75rem;
        }
        .success-pill {
            display: inline-block;
            background: #dcfce7;
            color: #166534;
            border-radius: 999px;
            padding: 0.2rem 0.65rem;
            font-size: 0.75rem;
            font-weight: 700;
        }
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 0.75rem 0.9rem;
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.04);
        }
        div[data-testid="stMetric"] label {
            color: #64748b !important;
            font-size: 0.78rem !important;
        }
        div[data-testid="stMetricValue"] {
            color: #0f172a !important;
            font-weight: 700 !important;
        }
        .changed-yes {
            display: inline-block;
            background: #fee2e2;
            color: #991b1b;
            border-radius: 999px;
            padding: 0.25rem 0.75rem;
            font-weight: 700;
            margin-left: 0.5rem;
        }
        .changed-no {
            display: inline-block;
            background: #dcfce7;
            color: #166534;
            border-radius: 999px;
            padding: 0.25rem 0.75rem;
            font-weight: 700;
            margin-left: 0.5rem;
        }
        .page-header {
            margin-top: 0.5rem;
            margin-bottom: 1.75rem;
            padding-top: 0.35rem;
            padding-bottom: 1rem;
            border-bottom: 1px solid #e2e8f0;
        }
        .page-header-top {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.65rem;
            margin-bottom: 0.85rem;
        }
        .project-badge {
            display: inline-block;
            background: #eff6ff;
            color: #1d4ed8;
            border: 1px solid #bfdbfe;
            border-radius: 999px;
            padding: 0.35rem 0.9rem;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            line-height: 1.2;
        }
        .author-badge {
            display: inline-block;
            background: #f8fafc;
            color: #334155;
            border: 1px solid #e2e8f0;
            border-radius: 999px;
            padding: 0.35rem 0.9rem;
            font-size: 0.78rem;
            font-weight: 600;
            line-height: 1.2;
        }
        .project-title {
            font-size: 1.65rem;
            font-weight: 800;
            color: #0f172a;
            line-height: 1.25;
            margin: 0 0 0.55rem 0;
        }
        .page-title {
            font-size: 1.25rem;
            font-weight: 700;
            color: #2563eb;
            margin: 0 0 0.35rem 0;
        }
        .page-subtitle {
            font-size: 0.98rem;
            color: #64748b;
            margin: 0;
            line-height: 1.5;
        }
        .panel-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05);
            margin-bottom: 1rem;
        }
        .panel-card-title {
            font-size: 0.78rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #64748b;
            font-weight: 700;
            margin-bottom: 0.85rem;
        }
        .step-badge {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 1.55rem;
            height: 1.55rem;
            border-radius: 999px;
            background: #2563eb;
            color: #ffffff;
            font-size: 0.78rem;
            font-weight: 700;
            margin-right: 0.45rem;
        }
        .architecture-wrap {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: 0.75rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05);
        }
        .architecture-wrap svg {
            width: 100%;
            height: auto;
            display: block;
        }
        .attack-summary-bar {
            background: linear-gradient(90deg, #eff6ff 0%, #f8fafc 100%);
            border: 1px solid #bfdbfe;
            border-radius: 14px;
            padding: 0.85rem 1rem;
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
