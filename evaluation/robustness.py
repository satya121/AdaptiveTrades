"""Independent robustness evaluation using evaluation_attack configuration."""

from __future__ import annotations

import copy
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from attacks.fgsm import fgsm_attack
from attacks.pgd import pgd_attack
from evaluation.evaluator import get_predictions
from evaluation.metrics import attack_success_rate, compute_metrics

logger = logging.getLogger(__name__)

ASR_DEFINITION = "fooled_among_clean_correct"


def infer_model_type(checkpoint_meta: dict, checkpoint_path: Path) -> str:
    """Infer model type from checkpoint metadata or filename."""
    defense_method = checkpoint_meta.get("defense_method")
    if defense_method == "adversarial_training":
        return "adversarial_training"
    if defense_method == "trades":
        return "trades"

    name = checkpoint_path.name.lower()
    if "at" in name and "natural" not in name:
        return "adversarial_training"
    if "trades" in name:
        return "trades"
    return "natural"


def _limit_loader(loader: DataLoader, max_batches: int | None) -> DataLoader:
    """Wrap loader to process at most max_batches (verification only)."""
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


def _snapshot_parameters(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Copy model parameters for immutability checks."""
    return {name: param.detach().clone() for name, param in model.named_parameters()}


def _max_parameter_difference(
    before: dict[str, torch.Tensor],
    after: dict[str, torch.Tensor],
) -> float:
    """Return max absolute difference across all model parameters."""
    max_diff = 0.0
    for name in before:
        diff = (before[name] - after[name]).abs().max().item()
        max_diff = max(max_diff, diff)
    return max_diff


def _evaluate_attack(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    attack_name: str,
    eval_attack_cfg: dict,
    mean: list[float],
    std: list[float],
    clean_preds: torch.Tensor,
    all_labels: torch.Tensor,
    num_classes: int,
) -> dict:
    """Run one attack on the loader and compute metrics."""
    model.eval()
    adv_preds_list: list[torch.Tensor] = []
    offset = 0

    logger.info("Running %s robustness evaluation...", attack_name.upper())

    for batch_idx, (images, labels) in enumerate(loader, start=1):
        images = images.to(device)
        labels = labels.to(device)

        if attack_name == "fgsm":
            adv_images = fgsm_attack(
                model,
                images,
                labels,
                eval_attack_cfg["fgsm_epsilon"],
                mean,
                std,
            )
        elif attack_name == "pgd":
            adv_images = pgd_attack(
                model,
                images,
                labels,
                eval_attack_cfg["pgd_epsilon"],
                eval_attack_cfg["pgd_alpha"],
                eval_attack_cfg["pgd_steps"],
                mean,
                std,
                random_start=eval_attack_cfg["random_start"],
                num_restarts=eval_attack_cfg["pgd_restarts"],
            )
        else:
            raise ValueError(f"Unknown attack: {attack_name}")

        with torch.no_grad():
            batch_adv_preds = model(adv_images).argmax(dim=1).cpu()

        adv_preds_list.append(batch_adv_preds)
        offset += len(labels)

        if batch_idx % 10 == 0 or batch_idx == len(loader):
            logger.info("  %s batch %d/%d", attack_name.upper(), batch_idx, len(loader))

    adv_preds = torch.cat(adv_preds_list)
    labels_np = all_labels.numpy()
    adv_preds_np = adv_preds.numpy()
    clean_preds_np = clean_preds.numpy()

    metrics = compute_metrics(labels_np, adv_preds_np, num_classes)
    asr = attack_success_rate(clean_preds_np, adv_preds_np, labels_np)

    return {
        "adversarial_accuracy": metrics["accuracy"],
        "asr": asr,
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
    }


def evaluate_robustness(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    eval_attack_cfg: dict,
    mean: list[float],
    std: list[float],
    num_classes: int = 10,
    max_batches: int | None = None,
) -> dict:
    """Evaluate clean, FGSM, and PGD robustness on a checkpoint."""
    loader = _limit_loader(test_loader, max_batches)
    evaluation_scope = "full_test_set" if max_batches is None else "subset"

    params_before = _snapshot_parameters(model)
    eval_start = time.perf_counter()

    logger.info("Evaluating clean accuracy (%s)...", evaluation_scope)
    clean_preds, all_labels = get_predictions(model, loader, device)
    num_test_samples = len(all_labels)
    clean_metrics = compute_metrics(all_labels.numpy(), clean_preds.numpy(), num_classes)

    fgsm_metrics = _evaluate_attack(
        model,
        loader,
        device,
        "fgsm",
        eval_attack_cfg,
        mean,
        std,
        clean_preds,
        all_labels,
        num_classes,
    )

    pgd_metrics = _evaluate_attack(
        model,
        loader,
        device,
        "pgd",
        eval_attack_cfg,
        mean,
        std,
        clean_preds,
        all_labels,
        num_classes,
    )

    max_param_diff = _max_parameter_difference(params_before, _snapshot_parameters(model))
    evaluation_seconds = round(time.perf_counter() - eval_start, 1)

    return {
        "evaluation_attack": {
            "fgsm_epsilon": eval_attack_cfg["fgsm_epsilon"],
            "pgd_epsilon": eval_attack_cfg["pgd_epsilon"],
            "pgd_alpha": eval_attack_cfg["pgd_alpha"],
            "pgd_steps": eval_attack_cfg["pgd_steps"],
            "pgd_restarts": eval_attack_cfg["pgd_restarts"],
            "random_start": eval_attack_cfg["random_start"],
        },
        "asr_definition": ASR_DEFINITION,
        "evaluation_scope": evaluation_scope,
        "clean": {
            "accuracy": clean_metrics["accuracy"],
            "precision": clean_metrics["precision"],
            "recall": clean_metrics["recall"],
            "f1": clean_metrics["f1"],
        },
        "fgsm": fgsm_metrics,
        "pgd": pgd_metrics,
        "num_test_samples": num_test_samples,
        "evaluation_seconds": evaluation_seconds,
        "max_parameter_difference": max_param_diff,
    }


def evaluate_pgd_variant(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    eval_attack_cfg: dict,
    mean: list[float],
    std: list[float],
    pgd_steps: int,
    pgd_restarts: int,
    clean_preds: torch.Tensor,
    all_labels: torch.Tensor,
    num_classes: int = 10,
) -> float:
    """Run PGD with overridden steps/restarts and return adversarial accuracy."""
    variant_cfg = copy.deepcopy(eval_attack_cfg)
    variant_cfg["pgd_steps"] = pgd_steps
    variant_cfg["pgd_restarts"] = pgd_restarts

    metrics = _evaluate_attack(
        model,
        loader,
        device,
        "pgd",
        variant_cfg,
        mean,
        std,
        clean_preds,
        all_labels,
        num_classes,
    )
    return metrics["adversarial_accuracy"]


def build_robustness_result(
    checkpoint_path: Path,
    checkpoint_meta: dict,
    robustness: dict,
    device: torch.device,
) -> dict:
    """Attach checkpoint metadata to a robustness evaluation result."""
    model_type = infer_model_type(checkpoint_meta, checkpoint_path)

    checkpoint_metadata = {
        "defense_method": checkpoint_meta.get("defense_method"),
        "clean_test_accuracy_at_save": checkpoint_meta.get("accuracy"),
    }
    defense_config = checkpoint_meta.get("defense_config")
    if isinstance(defense_config, dict) and "robust_proxy_accuracy" in defense_config:
        checkpoint_metadata["robust_proxy_accuracy_at_save"] = defense_config["robust_proxy_accuracy"]

    return {
        "checkpoint": str(checkpoint_path.resolve()),
        "model_type": model_type,
        "checkpoint_epoch": checkpoint_meta.get("epoch"),
        "checkpoint_metadata": checkpoint_metadata,
        "device": str(device),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **robustness,
    }


def save_robustness_result(result: dict, output_dir: Path, model_type: str) -> Path:
    """Save timestamped robustness JSON without overwriting prior runs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"robustness_{model_type}_{stamp}.json"
    path = output_dir / filename

    import json

    with path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    return path


def build_comparison_table(results: list[dict]) -> dict:
    """Build structured comparison across evaluated checkpoints."""
    rows = []
    for result in results:
        rows.append(
            {
                "model_type": result["model_type"],
                "checkpoint": result["checkpoint"],
                "evaluation_scope": result["evaluation_scope"],
                "clean_accuracy": result["clean"]["accuracy"],
                "fgsm_adversarial_accuracy": result["fgsm"]["adversarial_accuracy"],
                "fgsm_asr": result["fgsm"]["asr"],
                "pgd_adversarial_accuracy": result["pgd"]["adversarial_accuracy"],
                "pgd_asr": result["pgd"]["asr"],
                "evaluation_seconds": result["evaluation_seconds"],
            }
        )

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "evaluation_attack": results[0]["evaluation_attack"] if results else {},
        "asr_definition": ASR_DEFINITION,
        "models": rows,
    }


def print_comparison_table(comparison: dict) -> None:
    """Print a concise comparison table to the console."""
    header = (
        f"{'Model':<18} {'Clean Acc':>10} {'FGSM Acc':>10} {'FGSM ASR':>10} "
        f"{'PGD Acc':>10} {'PGD ASR':>10} {'Time(s)':>10}"
    )
    print(header)
    print("-" * len(header))

    labels = {
        "natural": "Natural",
        "adversarial_training": "PGD-AT",
        "trades": "TRADES",
        "unknown": "Unknown",
    }

    for row in comparison["models"]:
        name = labels.get(row["model_type"], row["model_type"])
        print(
            f"{name:<18} "
            f"{row['clean_accuracy']:>9.2f}% "
            f"{row['fgsm_adversarial_accuracy']:>9.2f}% "
            f"{row['fgsm_asr']:>9.2f}% "
            f"{row['pgd_adversarial_accuracy']:>9.2f}% "
            f"{row['pgd_asr']:>9.2f}% "
            f"{row['evaluation_seconds']:>10.1f}"
        )
