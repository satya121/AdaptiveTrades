"""Load training and evaluation experiment artifacts for the dashboard."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dashboard.utils.formatting import NA, format_beta, format_percent, format_seconds
from utils.config_loader import load_config
from utils.helpers import get_project_root, resolve_path


@dataclass
class AdaptiveBetaSummary:
    """Adaptive beta trajectory summary."""

    initial_beta: str
    peak_beta: str
    final_beta: str
    mean_beta: str
    first_update_epoch: str
    peak_epoch: str
    is_adaptive: bool
    beta_history: list[float]
    epochs: list[int]


@dataclass
class ExperimentReport:
    """Combined training and robustness metrics for one checkpoint."""

    model_name: str
    checkpoint_name: str
    checkpoint_path: str
    training_strategy: str
    clean_accuracy: str
    fgsm_accuracy: str
    pgd_accuracy: str
    robust_proxy: str
    training_epoch: str
    final_beta: str
    mean_beta: str
    max_beta: str
    training_time: str
    initial_beta: str
    target_ratio: str
    controller_status: str
    best_robust_accuracy: str
    best_clean_accuracy: str
    saved_checkpoint: str
    adaptive_summary: AdaptiveBetaSummary | None
    training_report: dict[str, Any] | None
    robustness_report: dict[str, Any] | None


def _runs_directory() -> Path:
    config = load_config()
    return resolve_path(config["paths"]["experiments"] / "runs")


def _checkpoint_key(value: str | Path) -> str:
    return Path(value).name


def _load_training_reports() -> dict[str, dict[str, Any]]:
    runs_dir = _runs_directory()
    indexed: dict[str, dict[str, Any]] = {}
    if not runs_dir.is_dir():
        return indexed

    for report_path in runs_dir.glob("trades_*.json"):
        try:
            with report_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue

        checkpoint = payload.get("best_checkpoint")
        if not checkpoint:
            continue
        indexed[_checkpoint_key(checkpoint)] = payload
    return indexed


def _load_robustness_reports() -> dict[str, dict[str, Any]]:
    runs_dir = _runs_directory()
    indexed: dict[str, tuple[str, dict[str, Any]]] = {}
    if not runs_dir.is_dir():
        return {}

    for report_path in runs_dir.glob("robustness_trades_*.json"):
        try:
            with report_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue

        checkpoint = payload.get("checkpoint")
        if not checkpoint:
            continue

        key = _checkpoint_key(checkpoint)
        timestamp = str(payload.get("timestamp", ""))
        existing = indexed.get(key)
        if existing is None or timestamp > existing[0]:
            indexed[key] = (timestamp, payload)

    return {key: payload for key, (_, payload) in indexed.items()}


def _relative_checkpoint_path(checkpoint_path: Path) -> str:
    try:
        return str(checkpoint_path.relative_to(get_project_root()))
    except ValueError:
        return str(checkpoint_path)


def _compute_adaptive_summary(report: dict[str, Any] | None) -> AdaptiveBetaSummary | None:
    if report is None:
        return None

    beta_mode = report.get("beta_mode") or report.get("controller", {}).get("beta_mode")
    if beta_mode != "adaptive":
        return None

    history = report.get("beta_history") or []
    if not history:
        return None

    warmup_epochs = int(report.get("controller", {}).get("warmup_epochs", 5))
    initial = float(history[0])
    final = float(history[-1])
    peak = max(float(value) for value in history)
    peak_epoch = history.index(peak) + 1
    mean_value = sum(float(value) for value in history) / len(history)

    first_update_epoch: int | None = None
    for index, value in enumerate(history):
        epoch = index + 1
        if epoch > warmup_epochs and abs(float(value) - initial) > 1e-6:
            first_update_epoch = epoch
            break

    return AdaptiveBetaSummary(
        initial_beta=format_beta(initial),
        peak_beta=format_beta(peak),
        final_beta=format_beta(final),
        mean_beta=format_beta(mean_value),
        first_update_epoch=str(first_update_epoch) if first_update_epoch else NA,
        peak_epoch=str(peak_epoch),
        is_adaptive=True,
        beta_history=[float(value) for value in history],
        epochs=list(range(1, len(history) + 1)),
    )


def get_experiment_report(
    *,
    model_name: str,
    checkpoint_path: Path,
    checkpoint_metadata: dict[str, Any] | None = None,
) -> ExperimentReport:
    """Build a combined experiment report for a checkpoint."""
    training_reports = _load_training_reports()
    robustness_reports = _load_robustness_reports()

    checkpoint_name = checkpoint_path.name
    training = training_reports.get(checkpoint_name)
    robustness = robustness_reports.get(checkpoint_name)
    defense_config = (checkpoint_metadata or {}).get("defense_config") or {}

    beta_mode = None
    if training is not None:
        beta_mode = training.get("beta_mode") or training.get("controller", {}).get("beta_mode")
    if beta_mode is None:
        beta_mode = defense_config.get("beta_mode", "fixed")

    is_adaptive = beta_mode == "adaptive"
    training_strategy = "Adaptive β TRADES" if is_adaptive else "Fixed β TRADES"
    controller_status = "Active (adaptive controller)" if is_adaptive else "N/A (fixed beta)"

    clean_accuracy = NA
    fgsm_accuracy = NA
    pgd_accuracy = NA
    if robustness is not None:
        clean_accuracy = format_percent(robustness.get("clean", {}).get("accuracy"))
        fgsm_accuracy = format_percent(robustness.get("fgsm", {}).get("adversarial_accuracy"))
        pgd_accuracy = format_percent(robustness.get("pgd", {}).get("adversarial_accuracy"))

    robust_proxy = NA
    best_robust_accuracy = NA
    best_clean_accuracy = NA
    training_epoch = NA
    training_time = NA
    final_beta = NA
    mean_beta = NA
    max_beta = NA
    initial_beta = NA
    target_ratio = NA

    if training is not None:
        robust_proxy = format_percent(training.get("best_robust_proxy_accuracy"))
        best_robust_accuracy = format_percent(training.get("best_robust_proxy_accuracy"))
        best_clean_accuracy = format_percent(training.get("best_clean_test_accuracy"))
        training_epoch = str(training.get("best_epoch", NA))
        training_time = format_seconds(training.get("total_training_seconds"))
        final_beta = format_beta(training.get("beta"))
        initial_beta = format_beta(training.get("controller", {}).get("initial_beta", training.get("beta")))
        target_ratio = format_beta(training.get("controller", {}).get("target_ratio"))

        history = training.get("beta_history") or []
        if history:
            mean_beta = format_beta(sum(float(v) for v in history) / len(history))
            max_beta = format_beta(max(float(v) for v in history))
        elif training.get("beta") is not None:
            mean_beta = format_beta(training.get("beta"))
            max_beta = format_beta(training.get("beta"))

    if final_beta == NA and defense_config.get("beta") is not None:
        final_beta = format_beta(defense_config.get("beta"))
    if initial_beta == NA and defense_config.get("initial_beta") is not None:
        initial_beta = format_beta(defense_config.get("initial_beta"))
    elif initial_beta == NA and defense_config.get("beta") is not None:
        initial_beta = format_beta(defense_config.get("beta"))
    if target_ratio == NA and defense_config.get("target_ratio") is not None:
        target_ratio = format_beta(defense_config.get("target_ratio"))

    if training_epoch == NA and checkpoint_metadata is not None:
        epoch = checkpoint_metadata.get("epoch")
        if epoch is not None:
            training_epoch = str(epoch)

    adaptive_summary = _compute_adaptive_summary(training)

    return ExperimentReport(
        model_name=model_name,
        checkpoint_name=checkpoint_name,
        checkpoint_path=_relative_checkpoint_path(checkpoint_path),
        training_strategy=training_strategy,
        clean_accuracy=clean_accuracy,
        fgsm_accuracy=fgsm_accuracy,
        pgd_accuracy=pgd_accuracy,
        robust_proxy=robust_proxy,
        training_epoch=training_epoch,
        final_beta=final_beta,
        mean_beta=mean_beta,
        max_beta=max_beta,
        training_time=training_time,
        initial_beta=initial_beta,
        target_ratio=target_ratio if is_adaptive else NA,
        controller_status=controller_status,
        best_robust_accuracy=best_robust_accuracy,
        best_clean_accuracy=best_clean_accuracy,
        saved_checkpoint=checkpoint_name,
        adaptive_summary=adaptive_summary,
        training_report=training,
        robustness_report=robustness,
    )


def list_dashboard_experiment_reports() -> list[ExperimentReport]:
    """Return experiment reports for all dashboard-supported checkpoints."""
    from dashboard.services.checkpoint_loader import get_model_definitions, resolve_checkpoint_path

    reports: list[ExperimentReport] = []
    for definition in get_model_definitions():
        checkpoint_path = resolve_checkpoint_path(definition)
        if not checkpoint_path.is_file():
            continue
        reports.append(
            get_experiment_report(
                model_name=definition.display_name,
                checkpoint_path=checkpoint_path,
            )
        )
    return reports
