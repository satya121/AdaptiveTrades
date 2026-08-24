"""Save sample adversarial images for visual inspection."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from attacks.fgsm import fgsm_attack
from attacks.pgd import pgd_attack
from data.dataset import get_dataloaders
from data.transforms import CIFAR10_CLASSES
from evaluation.visualization import plot_adversarial_samples
from models.checkpoint import load_checkpoint
from models.resnet18 import build_resnet18
from utils.config_loader import load_config
from utils.device import get_device
from utils.helpers import ensure_dir
from utils.logger import setup_logger
from utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Save adversarial image samples")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--num-samples", type=int, default=6)
    args = parser.parse_args()

    config = load_config(args.config)
    logger = setup_logger("save_adv_samples", config["paths"]["logs"])
    set_seed(config["seed"])
    device = get_device(config["device"])

    if sys.platform == "darwin":
        config["data"]["num_workers"] = 0

    _, test_loader = get_dataloaders(config)
    mean = config["data"]["normalization"]["mean"]
    std = config["data"]["normalization"]["std"]
    attack_cfg = config["attack"]

    checkpoint_path = config["paths"]["checkpoints"] / config["training"]["checkpoint_name"]
    model = build_resnet18(config["model"]["num_classes"])
    load_checkpoint(model, checkpoint_path, device)
    model = model.to(device)

    images, labels = next(iter(test_loader))
    images, labels = images.to(device), labels.to(device)

    logger.info("Generating FGSM and PGD samples...")
    fgsm_imgs = fgsm_attack(model, images, labels, attack_cfg["fgsm_epsilon"], mean, std)
    pgd_imgs = pgd_attack(
        model, images, labels,
        attack_cfg["pgd_epsilon"], attack_cfg["pgd_alpha"], attack_cfg["pgd_steps"],
        mean, std,
    )

    out_dir = ensure_dir(config["paths"]["adversarial_samples"])
    save_path = out_dir / "clean_vs_adversarial.png"

    plot_adversarial_samples(
        images.cpu(), fgsm_imgs.cpu(), pgd_imgs.cpu(), labels.cpu(),
        CIFAR10_CLASSES, mean, std, save_path, num_samples=args.num_samples,
    )

    logger.info("Saved to %s", save_path)
    logger.info("Rows: Clean | FGSM | FGSM noise | PGD | PGD noise")
    logger.info("Noise rows are amplified 10x so perturbation is visible")


if __name__ == "__main__":
    main()
