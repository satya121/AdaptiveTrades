"""Experiment history explorer for dashboard."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from dashboard.services.checkpoint_loader import get_model_definitions, resolve_checkpoint_path
from dashboard.utils.formatting import NA, format_percent, format_seconds
from utils.config_loader import load_config
from utils.helpers import resolve_path


@dataclass
class ExperimentRecord:
    """One experiment entry for the history explorer."""

    experiment_name: str
    source_file: str
    training_strategy: str
    initial_beta: str
    target_ratio: str
    best_epoch: str
    clean_accuracy: str
    pgd_accuracy: str
    fgsm_accuracy: str
    training_time: str
    clean_accuracy_value: float | None
    pgd_accuracy_value: float | None


def _runs_directory() -> Path:
    config = load_config()
    return resolve_path(config["paths"]["experiments"] / "runs")


def _checkpoint_key(value: str | Path) -> str:
    return Path(value).name


def _robustness_index() -> dict[str, dict[str, Any]]:
    indexed: dict[str, tuple[str, dict[str, Any]]] = {}
    runs_dir = _runs_directory()
    if not runs_dir.is_dir():
        return {}

    for path in runs_dir.glob("robustness_*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        checkpoint = payload.get("checkpoint")
        if not checkpoint:
            continue
        key = _checkpoint_key(checkpoint)
        timestamp = str(payload.get("timestamp", path.stem))
        existing = indexed.get(key)
        if existing is None or timestamp > existing[0]:
            indexed[key] = (timestamp, payload)
    return {key: payload for key, (_, payload) in indexed.items()}


def _parse_percent(value: str) -> float | None:
    if value == NA or not isinstance(value, str) or not value.endswith("%"):
        return None
    try:
        return float(value.rstrip("%"))
    except ValueError:
        return None


def _training_strategy(payload: dict[str, Any]) -> str:
    beta_mode = payload.get("beta_mode") or payload.get("controller", {}).get("beta_mode")
    if beta_mode == "adaptive":
        return "Adaptive β TRADES"
    return "Fixed β TRADES"


def _experiment_name(path: Path, payload: dict[str, Any]) -> str:
    if path.name.startswith("trades_"):
        return path.stem.replace("_", " ").replace("beta", "β")
    if path.name.startswith("robustness_"):
        model_type = payload.get("model_type", "model")
        return f"Robustness eval — {model_type} ({path.stem.split('_')[-1]})"
    return path.stem


def load_experiment_records() -> list[ExperimentRecord]:
    """Load all dashboard-relevant experiment JSON records."""
    records: list[ExperimentRecord] = []
    seen_checkpoints: set[str] = set()
    robustness = _robustness_index()

    definition_by_checkpoint = {
        resolve_checkpoint_path(defn).name: defn.display_name for defn in get_model_definitions()
    }

    runs_dir = _runs_directory()
    if runs_dir.is_dir():
        for path in sorted(runs_dir.glob("trades_*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue

            checkpoint = payload.get("best_checkpoint")
            checkpoint_name = _checkpoint_key(checkpoint) if checkpoint else path.stem
            seen_checkpoints.add(checkpoint_name)
            robust = robustness.get(checkpoint_name, {})

            clean = format_percent(payload.get("best_clean_test_accuracy"))
            if robust:
                clean = format_percent(robust.get("clean", {}).get("accuracy", clean))
                fgsm = format_percent(robust.get("fgsm", {}).get("adversarial_accuracy"))
                pgd = format_percent(robust.get("pgd", {}).get("adversarial_accuracy"))
            else:
                fgsm = NA
                pgd = NA

            display_name = definition_by_checkpoint.get(checkpoint_name, _experiment_name(path, payload))
            records.append(
                ExperimentRecord(
                    experiment_name=display_name,
                    source_file=path.name,
                    training_strategy=_training_strategy(payload),
                    initial_beta=str(payload.get("controller", {}).get("initial_beta", payload.get("beta", NA))),
                    target_ratio=str(payload.get("controller", {}).get("target_ratio", NA)),
                    best_epoch=str(payload.get("best_epoch", NA)),
                    clean_accuracy=clean,
                    pgd_accuracy=pgd,
                    fgsm_accuracy=fgsm,
                    training_time=format_seconds(payload.get("total_training_seconds")),
                    clean_accuracy_value=_parse_percent(clean),
                    pgd_accuracy_value=_parse_percent(pgd),
                )
            )

    return records


def records_to_dataframe(records: list[ExperimentRecord]) -> pd.DataFrame:
    """Convert experiment records to a sortable dataframe."""
    return pd.DataFrame(
        [
            {
                "Experiment Name": record.experiment_name,
                "Training Strategy": record.training_strategy,
                "Initial Beta": record.initial_beta,
                "Target Ratio": record.target_ratio,
                "Best Epoch": record.best_epoch,
                "Clean Accuracy": record.clean_accuracy,
                "PGD Accuracy": record.pgd_accuracy,
                "FGSM Accuracy": record.fgsm_accuracy,
                "Training Time": record.training_time,
                "Source File": record.source_file,
            }
            for record in records
        ]
    )
