"""Run FGSM and PGD attacks and evaluate impact."""

import logging

import torch
from torch.utils.data import DataLoader

from attacks.fgsm import fgsm_attack
from attacks.pgd import pgd_attack
from evaluation.metrics import attack_success_rate, compute_metrics

logger = logging.getLogger(__name__)


@torch.no_grad()
def _predict(model, images):
    return model(images).argmax(dim=1)


def run_attack(
    model,
    test_loader: DataLoader,
    device: torch.device,
    attack_name: str,
    mean: list[float],
    std: list[float],
    attack_cfg: dict,
    num_classes: int = 10,
) -> dict:
    """Run one attack on the full test set and return metrics."""
    clean_preds = []
    adv_preds = []
    all_labels = []

    logger.info("Running %s attack...", attack_name.upper())

    for batch_idx, (images, labels) in enumerate(test_loader, start=1):
        images, labels = images.to(device), labels.to(device)

        clean_p = _predict(model, images)

        if attack_name == "fgsm":
            adv_images = fgsm_attack(model, images, labels, attack_cfg["fgsm_epsilon"], mean, std)
        elif attack_name == "pgd":
            adv_images = pgd_attack(
                model,
                images,
                labels,
                attack_cfg["pgd_epsilon"],
                attack_cfg["pgd_alpha"],
                attack_cfg["pgd_steps"],
                mean,
                std,
            )
        else:
            raise ValueError(f"Unknown attack: {attack_name}")

        adv_p = _predict(model, adv_images)

        clean_preds.append(clean_p.cpu())
        adv_preds.append(adv_p.cpu())
        all_labels.append(labels.cpu())

        if batch_idx % 20 == 0 or batch_idx == len(test_loader):
            logger.info("  batch %d/%d", batch_idx, len(test_loader))

    clean_preds = torch.cat(clean_preds)
    adv_preds = torch.cat(adv_preds)
    all_labels = torch.cat(all_labels)

    metrics = compute_metrics(all_labels.numpy(), adv_preds.numpy(), num_classes)
    metrics["asr"] = attack_success_rate(clean_preds.numpy(), adv_preds.numpy(), all_labels.numpy())
    metrics["clean_accuracy"] = round(100.0 * (clean_preds == all_labels).float().mean().item(), 2)

    logger.info(
        "%s | clean acc: %.2f%% | adv acc: %.2f%% | ASR: %.2f%%",
        attack_name.upper(),
        metrics["clean_accuracy"],
        metrics["accuracy"],
        metrics["asr"],
    )

    return metrics
