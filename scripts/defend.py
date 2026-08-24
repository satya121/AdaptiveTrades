"""Train defense models (PGD-AT and TRADES)."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import get_dataloaders
from defense.adversarial_training import train_adversarial_model
from defense.trades import _checkpoint_name, _format_beta, train_trades_model
from models.checkpoint import load_checkpoint
from models.resnet18 import build_resnet18
from utils.config_loader import load_config
from utils.device import get_device
from utils.helpers import ensure_dir, save_json
from utils.logger import setup_logger
from utils.seed import set_seed

PROTECTED_CHECKPOINTS = {
    "resnet18_cifar10.pth",
    "resnet18_at.pth",
    "resnet18_at_last.pth",
    "resnet18_trades_beta1.0.pth",
    "resnet18_trades_beta1.0_last.pth",
    "resnet18_trades_beta6.0.pth",
    "resnet18_trades_beta6.0_last.pth",
    "resnet18_trades_beta10.0.pth",
    "resnet18_trades_beta10.0_last.pth",
    "resnet18_trades_adaptive_best.pth",
    "resnet18_trades_adaptive_last.pth",
    "resnet18_trades_adaptive_target023_best.pth",
    "resnet18_trades_adaptive_target023_last.pth",
}


def _assert_safe_checkpoint(path: Path) -> None:
    if path.name in PROTECTED_CHECKPOINTS:
        raise SystemExit(f"Refusing to overwrite protected checkpoint: {path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train defense models")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument(
        "--method",
        default="adversarial_training",
        choices=["adversarial_training", "trades"],
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=None,
        help="TRADES beta value (required when method=trades and beta_mode=fixed)",
    )
    parser.add_argument(
        "--beta-mode",
        choices=["fixed", "adaptive"],
        default=None,
        help="TRADES beta mode override (defaults to config defense.trades.beta_mode)",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Verification only: limit training batches per epoch",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    log_cfg = config.get("logging", {})
    logger = setup_logger(
        name="defend",
        log_dir=config["paths"]["logs"],
        level=log_cfg.get("level", "INFO"),
        console=log_cfg.get("console", True),
        file_logging=log_cfg.get("file", True),
    )

    set_seed(config["seed"])
    device = get_device(config["device"])

    if sys.platform == "darwin":
        config["data"]["num_workers"] = 0

    training_attack = config["training_attack"]
    mean = config["data"]["normalization"]["mean"]
    std = config["data"]["normalization"]["std"]
    checkpoint_dir = ensure_dir(config["paths"]["checkpoints"])

    train_loader, test_loader = get_dataloaders(config)
    model = build_resnet18(config["model"]["num_classes"])

    if args.method == "adversarial_training":
        defense_cfg = config["defense"]["adversarial_training"]
        best_path = checkpoint_dir / defense_cfg["checkpoint_name"]
        last_path = checkpoint_dir / defense_cfg["checkpoint_name_last"]
        _assert_safe_checkpoint(best_path)
        _assert_safe_checkpoint(last_path)

        logger.info("Device: %s", device)
        logger.info("Defense method: adversarial_training")
        logger.info("Best checkpoint: %s", best_path)
        logger.info("Last checkpoint: %s", last_path)

        init_checkpoint = defense_cfg.get("init_checkpoint")
        if init_checkpoint:
            init_path = Path(init_checkpoint)
            if not init_path.is_absolute():
                init_path = checkpoint_dir / init_path
            logger.info("Warm-starting from %s", init_path)
            load_checkpoint(model, init_path, device)
        else:
            logger.info("Training from scratch (no init checkpoint).")

        summary = train_adversarial_model(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            defense_cfg=defense_cfg,
            training_attack=training_attack,
            mean=mean,
            std=std,
            checkpoint_path=best_path,
            checkpoint_last_path=last_path,
            seed=config["seed"],
        )
        results_dir = ensure_dir(config["paths"]["experiments"]) / "runs"
        result_file = results_dir / f"adversarial_training_{summary.get('best_epoch', 0)}.json"
        save_json(summary, result_file)
        logger.info("Training summary saved to %s", result_file)
        return

    # TRADES
    defense_cfg = config["defense"]["trades"]
    beta_mode = args.beta_mode or defense_cfg.get("beta_mode", "fixed")
    defense_cfg = dict(defense_cfg)
    defense_cfg["beta_mode"] = beta_mode

    if beta_mode == "fixed":
        if args.beta is None:
            raise SystemExit("--beta is required when --method trades and beta_mode=fixed")

        allowed_betas = defense_cfg["beta_values"]
        if args.beta not in allowed_betas:
            raise SystemExit(f"--beta must be one of {allowed_betas}, got {args.beta}")

        if args.max_batches is not None:
            logger.warning(
                "Subset verification mode: max_batches=%d (NOT a full training run)",
                args.max_batches,
            )

        best_path = checkpoint_dir / _checkpoint_name(
            defense_cfg["checkpoint_name_template"], args.beta
        )
        last_path = checkpoint_dir / _checkpoint_name(
            defense_cfg["checkpoint_name_last_template"], args.beta
        )
        _assert_safe_checkpoint(best_path)
        _assert_safe_checkpoint(last_path)

        logger.info("Device: %s", device)
        logger.info("Defense method: trades")
        logger.info("Beta mode: fixed")
        logger.info("Beta: %.1f", args.beta)
        logger.info("Best checkpoint: %s", best_path)
        logger.info("Last checkpoint: %s", last_path)

        init_checkpoint = defense_cfg.get("init_checkpoint")
        if init_checkpoint:
            init_path = Path(init_checkpoint)
            if not init_path.is_absolute():
                init_path = checkpoint_dir / init_path
            logger.info("Warm-starting from %s", init_path)
            load_checkpoint(model, init_path, device)
        else:
            logger.info("Training from scratch (no init checkpoint).")

        summary = train_trades_model(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            defense_cfg=defense_cfg,
            training_attack=training_attack,
            mean=mean,
            std=std,
            beta=args.beta,
            checkpoint_path=best_path,
            checkpoint_last_path=last_path,
            seed=config["seed"],
            max_batches=args.max_batches,
        )

        results_dir = ensure_dir(config["paths"]["experiments"]) / "runs"
        result_file = results_dir / (
            f"trades_beta{_format_beta(args.beta)}_{summary.get('best_epoch', 0)}.json"
        )
        save_json(summary, result_file)
        logger.info("Training summary saved to %s", result_file)
        return

    # Adaptive TRADES
    if args.beta is not None:
        logger.warning(
            "Ignoring --beta=%.1f in adaptive mode; using adaptive.initial_beta from config",
            args.beta,
        )

    adaptive_cfg = defense_cfg["adaptive"]
    best_path = checkpoint_dir / adaptive_cfg["checkpoint_name"]
    last_path = checkpoint_dir / adaptive_cfg["checkpoint_name_last"]
    _assert_safe_checkpoint(best_path)
    _assert_safe_checkpoint(last_path)

    if args.max_batches is not None:
        logger.warning(
            "Subset verification mode: max_batches=%d (NOT a full training run)",
            args.max_batches,
        )

    logger.info("Device: %s", device)
    logger.info("Defense method: trades")
    logger.info("Beta mode: adaptive")
    logger.info("Initial beta: %.1f", adaptive_cfg["initial_beta"])
    logger.info("Target strategy: %s", adaptive_cfg["target_strategy"])
    logger.info("Best checkpoint: %s", best_path)
    logger.info("Last checkpoint: %s", last_path)

    init_checkpoint = defense_cfg.get("init_checkpoint")
    if init_checkpoint:
        init_path = Path(init_checkpoint)
        if not init_path.is_absolute():
            init_path = checkpoint_dir / init_path
        logger.info("Warm-starting from %s", init_path)
        load_checkpoint(model, init_path, device)
    else:
        logger.info("Training from scratch (no init checkpoint).")

    summary = train_trades_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        defense_cfg=defense_cfg,
        training_attack=training_attack,
        mean=mean,
        std=std,
        beta=float(adaptive_cfg["initial_beta"]),
        checkpoint_path=best_path,
        checkpoint_last_path=last_path,
        seed=config["seed"],
        max_batches=args.max_batches,
    )

    results_dir = ensure_dir(config["paths"]["experiments"]) / "runs"
    summary_prefix = "trades_adaptive"
    if "beta4_target023" in adaptive_cfg["checkpoint_name"]:
        summary_prefix = "trades_adaptive_beta4_target023"
    elif "target023" in adaptive_cfg["checkpoint_name"]:
        summary_prefix = "trades_adaptive_target023"
    result_file = results_dir / f"{summary_prefix}_{summary.get('best_epoch', 0)}.json"
    save_json(summary, result_file)
    logger.info("Training summary saved to %s", result_file)


if __name__ == "__main__":
    main()
