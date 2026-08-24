"""TRADES defense (Zhang et al., ICML 2019).

Reference: https://github.com/yaodongyu/TRADES/blob/master/trades.py

KL direction (inner and outer):
    KL( softmax(f(x)) || softmax(f(x_adv)) )

PyTorch:
    F.kl_div(log_softmax(f(x_adv)), softmax(f(x)), reduction=...)

Model mode (reference-faithful):
    model.eval() during adversarial generation
    model.train() during outer TRADES loss optimization
"""

from __future__ import annotations

import copy
import logging
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from attacks.utils import clamp_perturbation, clamp_valid_range, scaled_epsilon
from defense.adversarial_training import (
    _build_scheduler,
    _current_lr,
    build_robust_proxy_subset,
    evaluate_robust_proxy,
)
from defense.trades_adaptive import TradesAdaptiveBetaController
from models.checkpoint import save_checkpoint
from models.trainer import evaluate

logger = logging.getLogger(__name__)


def trades_kl_loss(
    logits_natural: torch.Tensor,
    logits_adv: torch.Tensor,
    reduction: str = "batchmean",
) -> torch.Tensor:
    """KL(softmax(natural) || softmax(adv)) — matches official TRADES trades.py."""
    return F.kl_div(
        F.log_softmax(logits_adv, dim=1),
        F.softmax(logits_natural, dim=1),
        reduction=reduction,
    )


def _snapshot_parameters(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: param.detach().clone() for name, param in model.named_parameters()}


def _max_parameter_difference(
    before: dict[str, torch.Tensor],
    after: dict[str, torch.Tensor],
) -> float:
    max_diff = 0.0
    for name in before:
        diff = (before[name] - after[name]).abs().max().item()
        max_diff = max(max_diff, diff)
    return max_diff


def _generate_trades_adversarial(
    model: nn.Module,
    x_natural: torch.Tensor,
    training_attack: dict,
    mean: list[float],
    std: list[float],
) -> torch.Tensor:
    """KL-maximizing PGD for TRADES inner loop (does not use attacks/pgd.py).

    Reference-distribution note:
        Official TRADES recomputes model(x_natural) at each inner step.
        We compute the clean reference once under eval/no_grad and keep the
        detached distribution fixed across inner iterations. Under eval-mode
        with frozen model parameters during inner maximization, this is
        mathematically equivalent to the reference for ResNet18 BatchNorm
        behavior — not line-for-line identical.
    """
    was_training = model.training
    model.eval()

    eps = scaled_epsilon(training_attack["pgd_epsilon"], std, x_natural.device)
    step_size = scaled_epsilon(training_attack["pgd_alpha"], std, x_natural.device)
    steps = training_attack["pgd_steps"]
    x_base = x_natural.detach()

    with torch.no_grad():
        logits_ref = model(x_base)
        probs_ref = F.softmax(logits_ref, dim=1).detach()

    x_adv = x_base.clone()
    if training_attack["random_start"]:
        x_adv = x_adv + torch.empty_like(x_adv).uniform_(-1.0, 1.0) * eps
        x_adv = clamp_perturbation(x_adv, x_base, eps)
        x_adv = clamp_valid_range(x_adv, mean, std)

    for _ in range(steps):
        x_adv = x_adv.detach()
        x_adv.requires_grad_(True)

        with torch.enable_grad():
            logits_adv = model(x_adv)
            loss_kl = trades_kl_loss(logits_ref, logits_adv, reduction="sum")

        grad = torch.autograd.grad(loss_kl, [x_adv], retain_graph=False)[0]
        x_adv = x_adv.detach() + step_size * grad.sign()
        x_adv = clamp_perturbation(x_adv, x_base, eps)
        x_adv = clamp_valid_range(x_adv, mean, std)

    if was_training:
        model.train()
    else:
        model.eval()

    return x_adv.detach()


def compute_trades_losses(
    model: nn.Module,
    x_natural: torch.Tensor,
    y: torch.Tensor,
    x_adv: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute natural CE, robust KL, and total TRADES loss."""
    logits_natural = model(x_natural)
    logits_adv = model(x_adv.detach())

    natural_loss = F.cross_entropy(logits_natural, y)
    robust_loss = trades_kl_loss(logits_natural, logits_adv, reduction="batchmean")
    total_loss = natural_loss + beta * robust_loss
    return natural_loss, robust_loss, total_loss


def train_trades_batch(
    model: nn.Module,
    x_natural: torch.Tensor,
    y: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    training_attack: dict,
    mean: list[float],
    std: list[float],
    beta: float,
) -> tuple[float, float, float, float]:
    """Run one TRADES training batch. Returns ce, kl, total loss, clean acc."""
    x_adv = _generate_trades_adversarial(model, x_natural, training_attack, mean, std)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    natural_loss, robust_loss, total_loss = compute_trades_losses(
        model, x_natural, y, x_adv, beta
    )
    total_loss.backward()
    optimizer.step()

    with torch.no_grad():
        clean_acc = (model(x_natural).argmax(1) == y).float().mean().item() * 100.0

    return (
        natural_loss.item(),
        robust_loss.item(),
        total_loss.item(),
        clean_acc,
    )


def _limit_loader(loader: DataLoader, max_batches: int | None) -> DataLoader:
    if max_batches is None:
        return loader

    class LimitedLoader:
        def __init__(self, base_loader: DataLoader, limit: int):
            self.base_loader = base_loader
            self.batch_size = base_loader.batch_size
            self.limit = limit

        def __iter__(self):
            for batch_idx, batch in enumerate(self.base_loader):
                if batch_idx >= self.limit:
                    break
                yield batch

        def __len__(self):
            return min(self.limit, len(self.base_loader))

    return LimitedLoader(loader, max_batches)  # type: ignore[return-value]


def train_trades_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    training_attack: dict,
    mean: list[float],
    std: list[float],
    beta: float,
    epoch: int,
    total_epochs: int,
    log_every: int = 100,
) -> tuple[float, float, float, float]:
    """Train one TRADES epoch. Returns avg total, ce, kl losses and clean acc."""
    model.train()
    total_sum = 0.0
    ce_sum = 0.0
    kl_sum = 0.0
    correct = 0
    total = 0
    num_batches = len(loader)

    logger.info("Epoch %d/%d — TRADES training (%d batches, beta=%.1f)...", epoch, total_epochs, num_batches, beta)

    for batch_idx, (images, labels) in enumerate(loader, start=1):
        images, labels = images.to(device), labels.to(device)

        ce_loss, kl_loss, batch_total, clean_acc = train_trades_batch(
            model,
            images,
            labels,
            optimizer,
            training_attack,
            mean,
            std,
            beta,
        )

        batch_size = labels.size(0)
        total_sum += batch_total * batch_size
        ce_sum += ce_loss * batch_size
        kl_sum += kl_loss * batch_size
        correct += int(clean_acc / 100.0 * batch_size)
        total += batch_size

        if batch_idx % log_every == 0 or batch_idx == num_batches:
            logger.info(
                "  batch %d/%d | total: %.4f | ce: %.4f | kl: %.4f | clean acc: %.2f%%",
                batch_idx,
                num_batches,
                total_sum / total,
                ce_sum / total,
                kl_sum / total,
                100.0 * correct / total,
            )

    return total_sum / total, ce_sum / total, kl_sum / total, 100.0 * correct / total


def _format_beta(beta: float) -> str:
    """Format beta for checkpoint filenames (e.g. 6.0 -> '6.0')."""
    return f"{beta:.1f}"


def _checkpoint_name(template: str, beta: float) -> str:
    return template.format(beta=_format_beta(beta))


def _save_trades_checkpoint(
    model: nn.Module,
    path: str | Path,
    epoch: int,
    clean_test_accuracy: float,
    defense_cfg: dict,
    training_attack: dict,
    seed: int,
    beta: float,
    robust_proxy_accuracy: float | None,
    adaptive_metadata: dict | None = None,
) -> None:
    defense_config = {
        "beta": beta,
        "epochs": defense_cfg["epochs"],
        "lr": defense_cfg["lr"],
        "weight_decay": defense_cfg["weight_decay"],
        "scheduler": copy.deepcopy(defense_cfg["scheduler"]),
        "clean_test_accuracy": round(clean_test_accuracy, 2),
        "robust_proxy_accuracy": (
            round(robust_proxy_accuracy, 2) if robust_proxy_accuracy is not None else None
        ),
        "robust_proxy_samples": defense_cfg["robust_proxy_samples"],
        "robust_proxy_every": defense_cfg["robust_proxy_every"],
        "selection_metric": "robust_proxy",
    }
    if adaptive_metadata is not None:
        defense_config.update(adaptive_metadata)

    save_checkpoint(
        model,
        path,
        epoch,
        clean_test_accuracy,
        defense_method="trades",
        defense_config=defense_config,
        training_attack=copy.deepcopy(training_attack),
        seed=seed,
    )


def _log_adaptive_beta_update(
    epoch: int,
    total_epochs: int,
    lr: float,
    total_loss: float,
    update,
    clean_train_acc: float,
    clean_test_acc: float,
    robust_proxy_acc: float | None,
    epoch_elapsed: float,
) -> None:
    proxy_text = f"{robust_proxy_acc:.2f}%" if robust_proxy_acc is not None else "n/a"
    r_eff_text = f"{update.r_eff:.4f}" if update.r_eff is not None else "n/a"
    ema_text = f"{update.r_eff_ema:.4f}" if update.r_eff_ema is not None else "n/a"
    error_text = f"{update.error:.4f}" if update.error is not None else "n/a"
    logger.info(
        "Epoch %d/%d adaptive summary | lr: %.6f | total: %.4f | beta: %.4f -> %.4f | "
        "delta_beta: %+.4f | ce: %.4f | kl: %.4f | r_eff: %s | r_eff_ema: %s | target: %.4f | "
        "error: %s | clamped: %s | skipped: %s | clean train: %.2f%% | clean test: %.2f%% | "
        "robust proxy: %s | epoch time: %.1fs",
        epoch,
        total_epochs,
        lr,
        total_loss,
        update.beta_before,
        update.beta_after,
        update.delta_beta,
        update.avg_ce,
        update.avg_kl,
        r_eff_text,
        ema_text,
        update.target_ratio,
        error_text,
        update.clamped,
        update.skipped,
        clean_train_acc,
        clean_test_acc,
        proxy_text,
        epoch_elapsed,
    )
    if update.skip_reason:
        logger.info("  adaptive beta skip reason: %s", update.skip_reason)


def train_trades_model(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    defense_cfg: dict,
    training_attack: dict,
    mean: list[float],
    std: list[float],
    beta: float,
    checkpoint_path: str | Path,
    checkpoint_last_path: str | Path,
    seed: int,
    max_batches: int | None = None,
) -> dict:
    """Run full TRADES training and save best/last checkpoints."""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=defense_cfg["lr"],
        weight_decay=defense_cfg["weight_decay"],
    )
    scheduler = _build_scheduler(optimizer, defense_cfg["scheduler"])

    beta_mode = defense_cfg.get("beta_mode", "fixed")
    adaptive_controller: TradesAdaptiveBetaController | None = None
    if beta_mode == "adaptive":
        adaptive_controller = TradesAdaptiveBetaController(defense_cfg["adaptive"])
        current_beta = adaptive_controller.beta
        logger.info(
            "Adaptive beta mode enabled | initial_beta=%.4f target=%.4f strategy=%s",
            adaptive_controller.initial_beta,
            adaptive_controller.target_ratio,
            adaptive_controller.target_strategy,
        )
    else:
        current_beta = beta

    proxy_images, proxy_labels = build_robust_proxy_subset(
        test_loader,
        defense_cfg["robust_proxy_samples"],
        seed,
        device,
    )

    train_loader = _limit_loader(train_loader, max_batches)

    best_path = Path(checkpoint_path)
    last_path = Path(checkpoint_last_path)
    log_every = defense_cfg.get("log_every", 100)
    robust_proxy_every = defense_cfg["robust_proxy_every"]
    batch_size = train_loader.batch_size

    best_robust_proxy = -1.0
    best_clean_tiebreak = -1.0
    best_epoch = 0
    last_summary: dict = {}

    train_start = time.perf_counter()
    if beta_mode == "adaptive":
        logger.info("Starting TRADES training on %s (adaptive beta)", device)
    else:
        logger.info("Starting TRADES training on %s (beta=%.1f)", device, beta)
    logger.info("Robust proxy subset: %d fixed test samples (seed=%d)", len(proxy_labels), seed)

    epoch_summaries: list[dict] = []

    for epoch in range(1, defense_cfg["epochs"] + 1):
        epoch_start = time.perf_counter()
        lr = _current_lr(optimizer)

        total_loss, ce_loss, kl_loss, clean_train_acc = train_trades_epoch(
            model,
            train_loader,
            optimizer,
            device,
            training_attack,
            mean,
            std,
            current_beta,
            epoch,
            defense_cfg["epochs"],
            log_every=log_every,
        )

        logger.info("Epoch %d/%d — evaluating clean test accuracy...", epoch, defense_cfg["epochs"])
        _, clean_test_acc = evaluate(model, test_loader, criterion, device)

        robust_proxy_acc: float | None = None
        if epoch % robust_proxy_every == 0:
            logger.info("Epoch %d/%d — evaluating robust proxy...", epoch, defense_cfg["epochs"])
            proxy_start = time.perf_counter()
            robust_proxy_acc = evaluate_robust_proxy(
                model,
                proxy_images,
                proxy_labels,
                training_attack,
                mean,
                std,
                batch_size=batch_size,
            )
            proxy_elapsed = time.perf_counter() - proxy_start
            logger.info("Robust proxy accuracy: %.2f%% (%.1fs)", robust_proxy_acc, proxy_elapsed)

            is_better = robust_proxy_acc > best_robust_proxy or (
                robust_proxy_acc == best_robust_proxy and clean_test_acc > best_clean_tiebreak
            )
            if is_better:
                best_robust_proxy = robust_proxy_acc
                best_clean_tiebreak = clean_test_acc
                best_epoch = epoch
                checkpoint_beta = current_beta
                adaptive_metadata = None
                if adaptive_controller is not None:
                    adaptive_metadata = {
                        **adaptive_controller.controller_config(),
                        "current_beta": round(checkpoint_beta, 6),
                        "beta_history": [
                            round(value, 6) for value in adaptive_controller.beta_history
                        ],
                    }
                _save_trades_checkpoint(
                    model,
                    best_path,
                    epoch,
                    clean_test_acc,
                    defense_cfg,
                    training_attack,
                    seed,
                    checkpoint_beta,
                    robust_proxy_acc,
                    adaptive_metadata=adaptive_metadata,
                )
                logger.info(
                    "  -> new best checkpoint saved (robust proxy %.2f%%, clean %.2f%%)",
                    robust_proxy_acc,
                    clean_test_acc,
                )

        if scheduler is not None:
            scheduler.step()

        adaptive_update = None
        if adaptive_controller is not None:
            adaptive_update = adaptive_controller.update_after_epoch(epoch, ce_loss, kl_loss)
            current_beta = adaptive_controller.beta

        next_lr = _current_lr(optimizer)
        epoch_elapsed = time.perf_counter() - epoch_start

        if adaptive_update is not None:
            _log_adaptive_beta_update(
                epoch,
                defense_cfg["epochs"],
                lr,
                total_loss,
                adaptive_update,
                clean_train_acc,
                clean_test_acc,
                robust_proxy_acc,
                epoch_elapsed,
            )
        else:
            logger.info(
                "Epoch %d/%d summary | lr: %.6f | total: %.4f | ce: %.4f | kl: %.4f | "
                "clean train: %.2f%% | clean test: %.2f%% | robust proxy: %s | epoch time: %.1fs",
                epoch,
                defense_cfg["epochs"],
                lr,
                total_loss,
                ce_loss,
                kl_loss,
                clean_train_acc,
                clean_test_acc,
                f"{robust_proxy_acc:.2f}%" if robust_proxy_acc is not None else "n/a",
                epoch_elapsed,
            )
        logger.info("Next epoch learning rate: %.6f", next_lr)

        last_summary = {
            "epoch": epoch,
            "beta": round(current_beta, 6),
            "learning_rate": lr,
            "total_loss": round(total_loss, 4),
            "natural_ce_loss": round(ce_loss, 4),
            "robust_kl_loss": round(kl_loss, 4),
            "clean_train_accuracy": round(clean_train_acc, 2),
            "clean_test_accuracy": round(clean_test_acc, 2),
            "robust_proxy_accuracy": (
                round(robust_proxy_acc, 2) if robust_proxy_acc is not None else None
            ),
            "epoch_seconds": round(epoch_elapsed, 1),
        }
        if adaptive_update is not None:
            last_summary.update(
                {
                    "beta_before": round(adaptive_update.beta_before, 6),
                    "beta_after": round(adaptive_update.beta_after, 6),
                    "delta_beta": round(adaptive_update.delta_beta, 6),
                    "r_eff": round(adaptive_update.r_eff, 6)
                    if adaptive_update.r_eff is not None
                    else None,
                    "r_eff_ema": round(adaptive_update.r_eff_ema, 6)
                    if adaptive_update.r_eff_ema is not None
                    else None,
                    "target_ratio": round(adaptive_update.target_ratio, 6),
                    "controller_error": round(adaptive_update.error, 6)
                    if adaptive_update.error is not None
                    else None,
                    "clamped": adaptive_update.clamped,
                    "skipped": adaptive_update.skipped,
                    "skip_reason": adaptive_update.skip_reason,
                }
            )
        epoch_summaries.append(last_summary)

    final_beta = current_beta if adaptive_controller is not None else beta
    final_adaptive_metadata = None
    if adaptive_controller is not None:
        final_adaptive_metadata = {
            **adaptive_controller.controller_config(),
            "current_beta": round(final_beta, 6),
            "beta_history": [round(value, 6) for value in adaptive_controller.beta_history],
        }

    _save_trades_checkpoint(
        model,
        last_path,
        defense_cfg["epochs"],
        last_summary.get("clean_test_accuracy", 0.0),
        defense_cfg,
        training_attack,
        seed,
        final_beta,
        last_summary.get("robust_proxy_accuracy"),
        adaptive_metadata=final_adaptive_metadata,
    )
    logger.info("Final epoch checkpoint saved to %s", last_path)

    total_elapsed = time.perf_counter() - train_start
    summary = {
        "defense_method": "trades",
        "beta": round(final_beta, 6) if adaptive_controller is not None else beta,
        "best_epoch": best_epoch,
        "best_robust_proxy_accuracy": round(best_robust_proxy, 2) if best_epoch else None,
        "best_clean_test_accuracy": round(best_clean_tiebreak, 2) if best_epoch else None,
        "best_checkpoint": str(best_path) if best_epoch else None,
        "last_checkpoint": str(last_path),
        "total_training_seconds": round(total_elapsed, 1),
        "last_epoch": last_summary,
    }
    if adaptive_controller is not None:
        summary.update(
            {
                "beta_mode": "adaptive",
                "controller": adaptive_controller.controller_config(),
                **adaptive_controller.experiment_history(),
                "epoch_summaries": epoch_summaries,
            }
        )
    else:
        summary["beta_mode"] = "fixed"
    logger.info(
        "TRADES training finished in %.1fs. Best robust proxy: %s at epoch %d",
        total_elapsed,
        f"{best_robust_proxy:.2f}%" if best_epoch else "n/a",
        best_epoch,
    )
    return summary
