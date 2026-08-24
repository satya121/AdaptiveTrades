"""Experiment History page — browse all saved experiment JSON files."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from dashboard.components.page_header import render_page_header
from dashboard.components.styles import inject_global_styles
from dashboard.services.experiment_explorer import load_experiment_records, records_to_dataframe
from dashboard.services.export_results import export_experiment_table_csv
from dashboard.utils.presentation import is_presentation_mode, show_technical_details

inject_global_styles(presentation_mode=is_presentation_mode())

render_page_header(
    "Experiment History",
    "Browse, filter, and export all saved training and evaluation experiments.",
)

records = load_experiment_records()
if not records:
    st.warning("No experiment JSON files were found under outputs/experiments/runs.")
    st.stop()

df = records_to_dataframe(records)

filter_col1, filter_col2, filter_col3 = st.columns(3)
strategies = sorted(df["Training Strategy"].unique().tolist())
selected_strategies = filter_col1.multiselect(
    "Filter by training strategy",
    options=strategies,
    default=strategies,
)
sort_column = filter_col2.selectbox(
    "Sort by",
    options=[
        "Experiment Name",
        "Clean Accuracy",
        "PGD Accuracy",
        "FGSM Accuracy",
        "Best Epoch",
        "Training Time",
    ],
    index=2,
)
sort_ascending = filter_col3.toggle("Ascending order", value=False)

filtered = df[df["Training Strategy"].isin(selected_strategies)].copy()
if not show_technical_details():
    filtered = filtered.drop(columns=["Source File"], errors="ignore")


def _numeric_sort_column(column_name: str) -> pd.Series:
    if column_name not in filtered.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(filtered[column_name].astype(str).str.rstrip("%"), errors="coerce")


if sort_column in {"Clean Accuracy", "PGD Accuracy", "FGSM Accuracy"}:
    filtered = filtered.assign(_sort_key=_numeric_sort_column(sort_column))
    filtered = filtered.sort_values(by="_sort_key", ascending=sort_ascending, na_position="last")
    filtered = filtered.drop(columns=["_sort_key"], errors="ignore")
else:
    filtered = filtered.sort_values(by=sort_column, ascending=sort_ascending, na_position="last")

st.dataframe(filtered, use_container_width=True, hide_index=True)

export_df = filtered if show_technical_details() else filtered
csv_bytes = export_experiment_table_csv(export_df)
st.download_button(
    "Export Experiment Table (CSV)",
    data=csv_bytes,
    file_name="experiment_history.csv",
    mime="text/csv",
)
