"""Standard Madry-style PGD adversarial training."""

from __future__ import annotations

import copy
import logging
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from attacks.pgd import pgd_attack
from models.checkpoint import save_checkpoint
from models.trainer import evaluate

logger = logging.getLogger(__name__)


def build_robust_proxy_subset(
    test_loader: DataLoader,
    num_samples: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a fixed test subset selected deterministically by seed."""
    all_images: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    for images, labels in test_loader:
        all_images.append(images)
        all_labels.append(labels)

    images = torch.cat(all_images)
    labels = torch.cat(all_labels)

    if num_samples > len(images):
        raise ValueError(
            f"robust_proxy_samples ({num_samples}) exceeds test set size ({len(images)})"
        )

    generator = torch.Generator()
    generator.manual_seed(seed)
    indices = torch.randperm(len(images), generator=generator)[:num_samples]

    return images[indices].to(device), labels[indices].to(device)


def evaluate_robust_proxy(
    model: nn.Module,
    proxy_images: torch.Tensor,
    proxy_labels: torch.Tensor,
    training_attack: dict,
    mean: list[float],
    std: list[float],
    batch_size: int = 128,
) -> float:
    """Cheap PGD robust-proxy accuracy on a fixed subset (checkpoint selection only)."""
    model.eval()
    correct = 0
    total = 0

    for start in range(0, len(proxy_labels), batch_size):
        images = proxy_images[start : start + batch_size]
        labels = proxy_labels[start : start + batch_size]

        adv = pgd_attack(
            model,
            images,
            labels,
            training_attack["pgd_epsilon"],
            training_attack["pgd_alpha"],
            training_attack["pgd_steps"],
            mean,
            std,
            random_start=training_attack["random_start"],
            num_restarts=training_attack["pgd_restarts"],
        )
        with torch.no_grad():
            preds = model(adv).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += len(labels)

    return 100.0 * correct / total


def train_adversarial_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    training_attack: dict,
    mean: list[float],
    std: list[float],
    epoch: int,
    total_epochs: int,
    log_every: int = 100,
) -> tuple[float, float]:
    """Train one epoch on PGD adversarial batches. Returns avg loss and accuracy."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    num_batches = len(loader)

    logger.info("Epoch %d/%d — adversarial training (%d batches)...", epoch, total_epochs, num_batches)

    for batch_idx, (images, labels) in enumerate(loader, start=1):
        images, labels = images.to(device), labels.to(device)

        adv_images = pgd_attack(
            model,
            images,
            labels,
            training_attack["pgd_epsilon"],
            training_attack["pgd_alpha"],
            training_attack["pgd_steps"],
            mean,
            std,
            random_start=training_attack["random_start"],
            num_restarts=training_attack["pgd_restarts"],
        )

        model.train()
        model.zero_grad(set_to_none=True)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(adv_images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

        if batch_idx % log_every == 0 or batch_idx == num_batches:
            running_loss = total_loss / total
            running_acc = 100.0 * correct / total
            logger.info(
                "  batch %d/%d | adv loss: %.4f | adv acc: %.2f%%",
                batch_idx,
                num_batches,
                running_loss,
                running_acc,
            )

    return total_loss / total, 100.0 * correct / total


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_cfg: dict,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Create optimizer scheduler from config."""
    if not scheduler_cfg.get("enabled", False):
        return None

    sched_type = scheduler_cfg.get("type", "step")
    if sched_type != "step":
        raise ValueError(f"Unsupported scheduler type: {sched_type}")

    return torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=scheduler_cfg["step_size"],
        gamma=scheduler_cfg["gamma"],
    )


def _current_lr(optimizer: torch.optim.Optimizer) -> float:
    """Return the current learning rate of the first param group."""
    return optimizer.param_groups[0]["lr"]


def _save_at_checkpoint(
    model: nn.Module,
    path: str | Path,
    epoch: int,
    clean_test_accuracy: float,
    defense_cfg: dict,
    training_attack: dict,
    seed: int,
    robust_proxy_accuracy: float | None,
) -> None:
    """Save adversarial-training checkpoint with metadata."""
    defense_config = {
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

    save_checkpoint(
        model,
        path,
        epoch,
        clean_test_accuracy,
        defense_method="adversarial_training",
        defense_config=defense_config,
        training_attack=copy.deepcopy(training_attack),
        seed=seed,
    )


def train_adversarial_model(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    defense_cfg: dict,
    training_attack: dict,
    mean: list[float],
    std: list[float],
    checkpoint_path: str | Path,
    checkpoint_last_path: str | Path,
    seed: int,
) -> dict:
    """Run full PGD adversarial training and save best/last checkpoints."""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=defense_cfg["lr"],
        weight_decay=defense_cfg["weight_decay"],
    )
    scheduler = _build_scheduler(optimizer, defense_cfg["scheduler"])

    proxy_images, proxy_labels = build_robust_proxy_subset(
        test_loader,
        defense_cfg["robust_proxy_samples"],
        seed,
        device,
    )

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
    logger.info("Starting PGD adversarial training on %s", device)
    logger.info("Robust proxy subset: %d fixed test samples (seed=%d)", len(proxy_labels), seed)

    for epoch in range(1, defense_cfg["epochs"] + 1):
        epoch_start = time.perf_counter()
        lr = _current_lr(optimizer)

        adv_loss, adv_acc = train_adversarial_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            training_attack,
            mean,
            std,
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
                _save_at_checkpoint(
                    model,
                    best_path,
                    epoch,
                    clean_test_acc,
                    defense_cfg,
                    training_attack,
                    seed,
                    robust_proxy_acc,
                )
                logger.info(
                    "  -> new best checkpoint saved (robust proxy %.2f%%, clean %.2f%%)",
                    robust_proxy_acc,
                    clean_test_acc,
                )

        if scheduler is not None:
            scheduler.step()

        next_lr = _current_lr(optimizer)
        epoch_elapsed = time.perf_counter() - epoch_start
        logger.info(
            "Epoch %d/%d summary | lr: %.6f | adv loss: %.4f | adv acc: %.2f%% | "
            "clean test: %.2f%% | robust proxy: %s | epoch time: %.1fs",
            epoch,
            defense_cfg["epochs"],
            lr,
            adv_loss,
            adv_acc,
            clean_test_acc,
            f"{robust_proxy_acc:.2f}%" if robust_proxy_acc is not None else "n/a",
            epoch_elapsed,
        )
        logger.info("Next epoch learning rate: %.6f", next_lr)

        last_summary = {
            "epoch": epoch,
            "learning_rate": lr,
            "adversarial_loss": round(adv_loss, 4),
            "adversarial_accuracy": round(adv_acc, 2),
            "clean_test_accuracy": round(clean_test_acc, 2),
            "robust_proxy_accuracy": (
                round(robust_proxy_acc, 2) if robust_proxy_acc is not None else None
            ),
            "epoch_seconds": round(epoch_elapsed, 1),
        }

    _save_at_checkpoint(
        model,
        last_path,
        defense_cfg["epochs"],
        last_summary.get("clean_test_accuracy", 0.0),
        defense_cfg,
        training_attack,
        seed,
        last_summary.get("robust_proxy_accuracy"),
    )
    logger.info("Final epoch checkpoint saved to %s", last_path)

    total_elapsed = time.perf_counter() - train_start
    summary = {
        "defense_method": "adversarial_training",
        "best_epoch": best_epoch,
        "best_robust_proxy_accuracy": round(best_robust_proxy, 2) if best_epoch else None,
        "best_clean_test_accuracy": round(best_clean_tiebreak, 2) if best_epoch else None,
        "best_checkpoint": str(best_path) if best_epoch else None,
        "last_checkpoint": str(last_path),
        "total_training_seconds": round(total_elapsed, 1),
        "last_epoch": last_summary,
    }
    logger.info(
        "Adversarial training finished in %.1fs. Best robust proxy: %s at epoch %d",
        total_elapsed,
        f"{best_robust_proxy:.2f}%" if best_epoch else "n/a",
        best_epoch,
    )
    return summary
