"""Evaluate trained model on CIFAR-10 test set."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import get_dataloaders
from data.transforms import CIFAR10_CLASSES
from evaluation.evaluator import evaluate_model
from evaluation.visualization import plot_confusion_matrix
from models.checkpoint import load_checkpoint
from models.resnet18 import build_resnet18
from utils.config_loader import load_config
from utils.device import get_device
from utils.helpers import ensure_dir, save_json
from utils.logger import setup_logger
from utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate model on CIFAR-10")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--checkpoint", default=None, help="Override checkpoint path")
    args = parser.parse_args()

    config = load_config(args.config)

    log_cfg = config.get("logging", {})
    logger = setup_logger(
        name="evaluate",
        log_dir=config["paths"]["logs"],
        level=log_cfg.get("level", "INFO"),
        console=log_cfg.get("console", True),
        file_logging=log_cfg.get("file", True),
    )

    set_seed(config["seed"])
    device = get_device(config["device"])

    if sys.platform == "darwin":
        config["data"]["num_workers"] = 0

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else (
        config["paths"]["checkpoints"] / config["training"]["checkpoint_name"]
    )

    if not checkpoint_path.exists():
        logger.error("Checkpoint not found: %s", checkpoint_path)
        logger.error("Run training first: python scripts/train.py")
        sys.exit(1)

    _, test_loader = get_dataloaders(config)

    num_classes = config["model"]["num_classes"]
    model = build_resnet18(num_classes=num_classes)
    checkpoint = load_checkpoint(model, checkpoint_path, device)
    model = model.to(device)

    logger.info("Loaded checkpoint: %s (epoch %s, acc %.2f%%)", checkpoint_path, checkpoint.get("epoch"), checkpoint.get("accuracy"))

    metrics = evaluate_model(model, test_loader, device, num_classes)

    # save results
    results_dir = ensure_dir(config["paths"]["results"])
    graphs_dir = ensure_dir(config["paths"]["graphs"])

    result_file = results_dir / "baseline.json"
    save_json(
        {
            "checkpoint": str(checkpoint_path),
            "epoch": checkpoint.get("epoch"),
            "metrics": metrics,
        },
        result_file,
    )
    logger.info("Results saved to %s", result_file)

    cm_path = graphs_dir / "confusion_matrix_baseline.png"
    plot_confusion_matrix(metrics["confusion_matrix"], CIFAR10_CLASSES, cm_path, title="Baseline — Confusion Matrix")
    logger.info("Confusion matrix saved to %s", cm_path)


if __name__ == "__main__":
    main()
