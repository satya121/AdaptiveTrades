"""Adaptive beta controller for TRADES training."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

_DENOM_EPS = 1e-8


@dataclass
class AdaptiveBetaUpdate:
    """Result of one epoch-end adaptive beta update."""

    epoch: int
    beta_before: float
    beta_after: float
    delta_beta: float
    avg_ce: float
    avg_kl: float
    r_eff: float | None
    r_eff_ema: float | None
    target_ratio: float
    error: float | None
    clamped: bool
    skipped: bool
    skip_reason: str | None = None


def compute_r_eff(avg_ce: float, avg_kl: float, beta: float) -> float | None:
    """Compute effective robustness ratio for the TRADES objective."""
    denominator = avg_ce + beta * avg_kl
    if not math.isfinite(denominator) or denominator <= _DENOM_EPS:
        return None
    if not math.isfinite(avg_ce) or not math.isfinite(avg_kl):
        return None
    r_eff = (beta * avg_kl) / denominator
    if not math.isfinite(r_eff):
        return None
    return r_eff


def resolve_target_ratio(adaptive_cfg: dict[str, Any]) -> float:
    """Resolve controller target from configuration."""
    strategy = adaptive_cfg["target_strategy"]
    if strategy == "manual":
        target = adaptive_cfg.get("target_ratio")
        if target is None:
            raise ValueError("adaptive.target_ratio is required when target_strategy=manual")
        return float(target)
    if strategy == "derived":
        target = adaptive_cfg.get("derived_target_ratio")
        if target is None:
            raise ValueError(
                "adaptive.derived_target_ratio is required when target_strategy=derived"
            )
        return float(target)
    raise ValueError(f"Unsupported target_strategy: {strategy!r}")


class TradesAdaptiveBetaController:
    """Epoch-level adaptive beta controller for TRADES."""

    def __init__(self, adaptive_cfg: dict[str, Any]) -> None:
        self.initial_beta = float(adaptive_cfg["initial_beta"])
        self.beta_min = float(adaptive_cfg["beta_min"])
        self.beta_max = float(adaptive_cfg["beta_max"])
        self.ema_alpha = float(adaptive_cfg["ema_alpha"])
        self.controller_gain = float(adaptive_cfg["controller_gain"])
        self.max_beta_delta = float(adaptive_cfg["max_beta_delta"])
        self.warmup_epochs = int(adaptive_cfg["warmup_epochs"])
        self.target_strategy = adaptive_cfg["target_strategy"]
        self.target_ratio = resolve_target_ratio(adaptive_cfg)

        self.current_beta = self.initial_beta
        self.r_eff_ema: float | None = None

        self.beta_history: list[float] = [self.initial_beta]
        self.r_eff_history: list[float | None] = []
        self.ema_history: list[float | None] = []
        self.target_history: list[float] = []
        self.ce_history: list[float] = []
        self.kl_history: list[float] = []
        self.delta_beta_history: list[float] = []

    @property
    def beta(self) -> float:
        return self.current_beta

    def _update_ema(self, r_eff: float) -> float:
        if self.r_eff_ema is None:
            self.r_eff_ema = r_eff
        else:
            self.r_eff_ema = (
                self.ema_alpha * r_eff + (1.0 - self.ema_alpha) * self.r_eff_ema
            )
        return self.r_eff_ema

    def update_after_epoch(self, epoch: int, avg_ce: float, avg_kl: float) -> AdaptiveBetaUpdate:
        """Update controller state once per epoch using epoch-average losses."""
        beta_before = self.current_beta
        clamped = False
        skipped = False
        skip_reason: str | None = None

        if not math.isfinite(avg_ce) or not math.isfinite(avg_kl):
            skipped = True
            skip_reason = "non-finite CE or KL"
            logger.warning(
                "Adaptive beta update skipped at epoch %d: %s (CE=%s, KL=%s)",
                epoch,
                skip_reason,
                avg_ce,
                avg_kl,
            )
            update = AdaptiveBetaUpdate(
                epoch=epoch,
                beta_before=beta_before,
                beta_after=beta_before,
                delta_beta=0.0,
                avg_ce=avg_ce,
                avg_kl=avg_kl,
                r_eff=None,
                r_eff_ema=self.r_eff_ema,
                target_ratio=self.target_ratio,
                error=None,
                clamped=False,
                skipped=True,
                skip_reason=skip_reason,
            )
            self._record_history(update)
            return update

        r_eff = compute_r_eff(avg_ce, avg_kl, beta_before)
        if r_eff is None:
            skipped = True
            skip_reason = "invalid r_eff denominator"
            logger.warning(
                "Adaptive beta update skipped at epoch %d: %s (CE=%.6f, KL=%.6f, beta=%.4f)",
                epoch,
                skip_reason,
                avg_ce,
                avg_kl,
                beta_before,
            )
            update = AdaptiveBetaUpdate(
                epoch=epoch,
                beta_before=beta_before,
                beta_after=beta_before,
                delta_beta=0.0,
                avg_ce=avg_ce,
                avg_kl=avg_kl,
                r_eff=None,
                r_eff_ema=self.r_eff_ema,
                target_ratio=self.target_ratio,
                error=None,
                clamped=False,
                skipped=True,
                skip_reason=skip_reason,
            )
            self._record_history(update)
            return update

        r_eff_ema = self._update_ema(r_eff)
        error = self.target_ratio - r_eff_ema

        beta_after = beta_before
        delta_beta = 0.0

        if epoch > self.warmup_epochs:
            desired_beta = beta_before + self.controller_gain * error
            raw_delta = desired_beta - beta_before
            delta_beta = max(-self.max_beta_delta, min(self.max_beta_delta, raw_delta))
            if abs(delta_beta - raw_delta) > 1e-12:
                clamped = True

            proposed_beta = beta_before + delta_beta
            if proposed_beta < self.beta_min:
                proposed_beta = self.beta_min
                clamped = True
            elif proposed_beta > self.beta_max:
                proposed_beta = self.beta_max
                clamped = True

            if not math.isfinite(proposed_beta):
                skipped = True
                skip_reason = "proposed beta is non-finite"
                logger.warning(
                    "Adaptive beta update skipped at epoch %d: %s; restoring beta=%.4f",
                    epoch,
                    skip_reason,
                    beta_before,
                )
                proposed_beta = beta_before
                delta_beta = 0.0
            else:
                beta_after = proposed_beta
                self.current_beta = beta_after
        else:
            skip_reason = "warmup"

        update = AdaptiveBetaUpdate(
            epoch=epoch,
            beta_before=beta_before,
            beta_after=beta_after,
            delta_beta=delta_beta,
            avg_ce=avg_ce,
            avg_kl=avg_kl,
            r_eff=r_eff,
            r_eff_ema=r_eff_ema,
            target_ratio=self.target_ratio,
            error=error,
            clamped=clamped,
            skipped=skipped,
            skip_reason=skip_reason,
        )
        self._record_history(update)
        return update

    def _record_history(self, update: AdaptiveBetaUpdate) -> None:
        self.ce_history.append(update.avg_ce)
        self.kl_history.append(update.avg_kl)
        self.r_eff_history.append(update.r_eff)
        self.ema_history.append(update.r_eff_ema)
        self.target_history.append(update.target_ratio)
        self.delta_beta_history.append(update.delta_beta)
        self.beta_history.append(update.beta_after)

    def controller_config(self) -> dict[str, Any]:
        """Return controller configuration for experiment metadata."""
        return {
            "beta_mode": "adaptive",
            "initial_beta": self.initial_beta,
            "beta_min": self.beta_min,
            "beta_max": self.beta_max,
            "ema_alpha": self.ema_alpha,
            "controller_gain": self.controller_gain,
            "max_beta_delta": self.max_beta_delta,
            "warmup_epochs": self.warmup_epochs,
            "target_strategy": self.target_strategy,
            "target_ratio": self.target_ratio,
        }

    def experiment_history(self) -> dict[str, Any]:
        """Return per-epoch histories for experiment JSON."""
        return {
            "beta_history": [round(value, 6) for value in self.beta_history],
            "r_eff_history": [
                round(value, 6) if value is not None else None for value in self.r_eff_history
            ],
            "ema_history": [
                round(value, 6) if value is not None else None for value in self.ema_history
            ],
            "target_history": [round(value, 6) for value in self.target_history],
            "ce_history": [round(value, 6) for value in self.ce_history],
            "kl_history": [round(value, 6) for value in self.kl_history],
            "delta_beta_history": [round(value, 6) for value in self.delta_beta_history],
        }
