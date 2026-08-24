"""Independent robustness evaluation for saved checkpoints."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import get_dataloaders
from evaluation.evaluator import get_predictions
from evaluation.robustness import (
    _limit_loader,
    build_comparison_table,
    build_robustness_result,
    evaluate_pgd_variant,
    evaluate_robustness,
    print_comparison_table,
    save_robustness_result,
)
from models.checkpoint import load_checkpoint
from models.resnet18 import build_resnet18
from utils.config_loader import load_config
from utils.device import get_device
from utils.helpers import ensure_dir, save_json
from utils.logger import setup_logger
from utils.seed import set_seed


def _run_attack_strength_verification(
    checkpoint_path: Path,
    config: dict,
    device,
    logger,
    max_batches: int,
) -> dict:
    """Compare PGD variants on a subset to verify attack strength ordering."""
    eval_attack_cfg = config["evaluation_attack"]
    mean = config["data"]["normalization"]["mean"]
    std = config["data"]["normalization"]["std"]

    _, test_loader = get_dataloaders(config)
    loader = _limit_loader(test_loader, max_batches)

    model = build_resnet18(config["model"]["num_classes"])
    load_checkpoint(model, checkpoint_path, device)
    model = model.to(device)

    clean_preds, all_labels = get_predictions(model, loader, device)

    pgd_20x1 = evaluate_pgd_variant(
        model, loader, device, eval_attack_cfg, mean, std,
        pgd_steps=20, pgd_restarts=1, clean_preds=clean_preds, all_labels=all_labels,
    )
    pgd_20x5 = evaluate_pgd_variant(
        model, loader, device, eval_attack_cfg, mean, std,
        pgd_steps=20, pgd_restarts=5, clean_preds=clean_preds, all_labels=all_labels,
    )
    pgd_10x1 = evaluate_pgd_variant(
        model, loader, device, eval_attack_cfg, mean, std,
        pgd_steps=10, pgd_restarts=1, clean_preds=clean_preds, all_labels=all_labels,
    )

    multi_restart_ok = pgd_20x5 <= pgd_20x1
    logger.info(
        "Attack strength check: PGD-20x1=%.2f%%, PGD-20x5=%.2f%% (multi-restart OK=%s)",
        pgd_20x1, pgd_20x5, multi_restart_ok,
    )
    logger.info(
        "Sanity check: PGD-10x1=%.2f%%, PGD-20x1=%.2f%% (lower/equal expected, not strict)",
        pgd_10x1, pgd_20x1,
    )

    return {
        "checkpoint": str(checkpoint_path.resolve()),
        "pgd_20x1_adversarial_accuracy": pgd_20x1,
        "pgd_20x5_adversarial_accuracy": pgd_20x5,
        "pgd_10x1_adversarial_accuracy": pgd_10x1,
        "multi_restart_at_least_as_strong": multi_restart_ok,
        "pgd_20_not_higher_than_pgd_10": pgd_20x1 <= pgd_10x1,
    }


def _evaluate_checkpoint(
    checkpoint_path: Path,
    config: dict,
    device,
    logger,
    max_batches: int | None,
) -> dict:
    """Load one checkpoint and run robustness evaluation."""
    eval_attack_cfg = config["evaluation_attack"]
    mean = config["data"]["normalization"]["mean"]
    std = config["data"]["normalization"]["std"]

    _, test_loader = get_dataloaders(config)
    model = build_resnet18(config["model"]["num_classes"])
    checkpoint_meta = load_checkpoint(model, checkpoint_path, device)
    model = model.to(device)

    logger.info(
        "Loaded checkpoint: %s (epoch %s, saved acc %.2f%%)",
        checkpoint_path,
        checkpoint_meta.get("epoch"),
        checkpoint_meta.get("accuracy"),
    )

    robustness = evaluate_robustness(
        model=model,
        test_loader=test_loader,
        device=device,
        eval_attack_cfg=eval_attack_cfg,
        mean=mean,
        std=std,
        num_classes=config["model"]["num_classes"],
        max_batches=max_batches,
    )

    result = build_robustness_result(checkpoint_path, checkpoint_meta, robustness, device)
    output_dir = ensure_dir(config["paths"]["experiments"]) / "runs"
    saved_path = save_robustness_result(result, output_dir, result["model_type"])
    logger.info("Robustness result saved to %s", saved_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate checkpoint robustness")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--checkpoint", default=None, help="Evaluate a single checkpoint")
    parser.add_argument(
        "--compare-default",
        action="store_true",
        help="Evaluate natural baseline and PGD-AT checkpoints",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Verification only: limit number of test batches",
    )
    args = parser.parse_args()

    if not args.checkpoint and not args.compare_default:
        parser.error("Provide --checkpoint or --compare-default")

    config = load_config(args.config)

    log_cfg = config.get("logging", {})
    logger = setup_logger(
        name="evaluate_robustness",
        log_dir=config["paths"]["logs"],
        level=log_cfg.get("level", "INFO"),
        console=log_cfg.get("console", True),
        file_logging=log_cfg.get("file", True),
    )

    set_seed(config["seed"])
    device = get_device(config["device"])

    if sys.platform == "darwin":
        config["data"]["num_workers"] = 0

    if args.max_batches is not None:
        logger.warning(
            "Subset verification mode: max_batches=%d (NOT a final dissertation result)",
            args.max_batches,
        )

    checkpoint_dir = config["paths"]["checkpoints"]
    results = []

    if args.compare_default:
        checkpoints = [
            checkpoint_dir / config["training"]["checkpoint_name"],
            checkpoint_dir / config["defense"]["adversarial_training"]["checkpoint_name"],
        ]
    else:
        checkpoints = [Path(args.checkpoint)]

    for checkpoint_path in checkpoints:
        if not checkpoint_path.exists():
            logger.error("Checkpoint not found: %s", checkpoint_path)
            sys.exit(1)
        results.append(
            _evaluate_checkpoint(checkpoint_path, config, device, logger, args.max_batches)
        )

    if len(results) > 1:
        comparison = build_comparison_table(results)
        output_dir = ensure_dir(config["paths"]["experiments"]) / "runs"
        from datetime import datetime, timezone

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        comparison_path = output_dir / f"robustness_comparison_{stamp}.json"
        save_json(comparison, comparison_path)
        logger.info("Comparison saved to %s", comparison_path)
        print()
        print_comparison_table(comparison)

    if args.max_batches is not None:
        verify_checkpoint = checkpoints[0]
        strength = _run_attack_strength_verification(
            verify_checkpoint, config, device, logger, args.max_batches
        )
        print()
        print("Attack strength verification (natural checkpoint):")
        print(f"  PGD-20x1 adv acc: {strength['pgd_20x1_adversarial_accuracy']:.2f}%")
        print(f"  PGD-20x5 adv acc: {strength['pgd_20x5_adversarial_accuracy']:.2f}%")
        print(f"  PGD-10x1 adv acc: {strength['pgd_10x1_adversarial_accuracy']:.2f}%")
        print(f"  Multi-restart at least as strong: {strength['multi_restart_at_least_as_strong']}")
        print(f"  PGD-20 <= PGD-10 (sanity, not strict): {strength['pgd_20_not_higher_than_pgd_10']}")


if __name__ == "__main__":
    main()
