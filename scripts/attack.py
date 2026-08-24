"""Run FGSM and PGD attacks against the trained model."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from attacks.run_attacks import run_attack
from data.dataset import get_dataloaders
from data.transforms import CIFAR10_CLASSES
from evaluation.visualization import plot_confusion_matrix
from models.checkpoint import load_checkpoint
from models.resnet18 import build_resnet18
from utils.config_loader import load_config
from utils.device import get_device
from utils.helpers import ensure_dir, save_json
from utils.logger import setup_logger
from utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run adversarial attacks")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    config = load_config(args.config)

    log_cfg = config.get("logging", {})
    logger = setup_logger(
        name="attack",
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
        sys.exit(1)

    _, test_loader = get_dataloaders(config)
    mean = config["data"]["normalization"]["mean"]
    std = config["data"]["normalization"]["std"]
    attack_cfg = config["attack"]
    num_classes = config["model"]["num_classes"]

    model = build_resnet18(num_classes=num_classes)
    load_checkpoint(model, checkpoint_path, device)
    model = model.to(device)
    logger.info("Loaded checkpoint: %s", checkpoint_path)

    results = {"checkpoint": str(checkpoint_path), "attacks": {}}

    for attack_name in ("fgsm", "pgd"):
        metrics = run_attack(
            model, test_loader, device, attack_name, mean, std, attack_cfg, num_classes
        )
        results["attacks"][attack_name] = metrics

        cm_path = ensure_dir(config["paths"]["graphs"]) / f"confusion_matrix_{attack_name}.png"
        plot_confusion_matrix(
            metrics["confusion_matrix"],
            CIFAR10_CLASSES,
            cm_path,
            title=f"{attack_name.upper()} Attack — Confusion Matrix",
        )
        logger.info("Confusion matrix saved to %s", cm_path)

    result_file = ensure_dir(config["paths"]["results"]) / "attack_results.json"
    save_json(results, result_file)
    logger.info("Attack results saved to %s", result_file)


if __name__ == "__main__":
    main()
