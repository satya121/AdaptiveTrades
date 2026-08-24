"""Train ResNet18 on CIFAR-10."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import get_dataloaders
from models.resnet18 import build_resnet18
from models.trainer import train_model
from utils.config_loader import load_config
from utils.device import get_device
from utils.helpers import ensure_dir
from utils.logger import setup_logger
from utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ResNet18 on CIFAR-10")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)

    log_cfg = config.get("logging", {})
    logger = setup_logger(
        name="train",
        log_dir=config["paths"]["logs"],
        level=log_cfg.get("level", "INFO"),
        console=log_cfg.get("console", True),
        file_logging=log_cfg.get("file", True),
    )

    set_seed(config["seed"])
    device = get_device(config["device"])

    if sys.platform == "darwin":
        config["data"]["num_workers"] = 0

    train_cfg = config["training"]
    checkpoint_dir = ensure_dir(config["paths"]["checkpoints"])
    checkpoint_path = checkpoint_dir / train_cfg["checkpoint_name"]

    logger.info("Device: %s", device)
    logger.info("Batch size: %d", config["data"]["batch_size"])
    logger.info("Epochs: %d | LR: %s | Weight decay: %s", train_cfg["epochs"], train_cfg["lr"], train_cfg["weight_decay"])
    logger.info("Checkpoint: %s", checkpoint_path)

    logger.info("Loading CIFAR-10...")
    train_loader, test_loader = get_dataloaders(config)

    num_classes = config["model"]["num_classes"]
    model = build_resnet18(num_classes=num_classes)
    logger.info("Model: ResNet18 (%d classes)", num_classes)

    best_acc = train_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        epochs=train_cfg["epochs"],
        lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"],
        checkpoint_path=str(checkpoint_path),
    )

    logger.info("Training finished. Best test accuracy: %.2f%%", best_acc)
    logger.info("Checkpoint saved at %s", checkpoint_path)


if __name__ == "__main__":
    main()
