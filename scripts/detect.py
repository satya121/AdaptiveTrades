"""Run adversarial detection on clean and attacked CIFAR-10 test samples."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import get_dataloaders
from detection.run_detection import run_detection
from evaluation.visualization import plot_detection_scores
from models.checkpoint import load_checkpoint
from models.resnet18 import build_resnet18
from utils.config_loader import load_config
from utils.device import get_device
from utils.helpers import ensure_dir, save_json
from utils.logger import setup_logger
from utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect adversarial samples")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    config = load_config(args.config)

    log_cfg = config.get("logging", {})
    logger = setup_logger(
        name="detect",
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

    train_loader, test_loader = get_dataloaders(config)
    mean = config["data"]["normalization"]["mean"]
    std = config["data"]["normalization"]["std"]

    model = build_resnet18(num_classes=config["model"]["num_classes"])
    load_checkpoint(model, checkpoint_path, device)
    model = model.to(device)
    logger.info("Loaded checkpoint: %s", checkpoint_path)

    results = run_detection(
        model,
        train_loader,
        test_loader,
        device,
        mean,
        std,
        config["attack"],
        config["detection"],
    )

    results["checkpoint"] = str(checkpoint_path)
    result_file = ensure_dir(config["paths"]["results"]) / "detection_results.json"
    save_json(results, result_file)
    logger.info("Detection results saved to %s", result_file)

    graph_path = ensure_dir(config["paths"]["graphs"]) / "detection_scores.png"
    plot_detection_scores(results, graph_path)
    logger.info("Detection plot saved to %s", graph_path)


if __name__ == "__main__":
    main()
