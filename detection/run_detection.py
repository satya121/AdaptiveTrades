"""Run adversarial detection on clean and attacked test samples."""

from __future__ import annotations

import logging

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from attacks.fgsm import fgsm_attack
from attacks.pgd import pgd_attack
from detection.detector import MahalanobisDetector, score_loader
from evaluation.metrics import compute_detection_metrics

logger = logging.getLogger(__name__)


def _build_adv_loader(
    model,
    test_loader: DataLoader,
    device: torch.device,
    attack_name: str,
    mean: list[float],
    std: list[float],
    attack_cfg: dict,
) -> DataLoader:
    """Generate adversarial images for the full test set."""
    adv_images: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []

    for images, batch_labels in test_loader:
        images = images.to(device)
        batch_labels = batch_labels.to(device)

        if attack_name == "fgsm":
            adv = fgsm_attack(model, images, batch_labels, attack_cfg["fgsm_epsilon"], mean, std)
        elif attack_name == "pgd":
            adv = pgd_attack(
                model,
                images,
                batch_labels,
                attack_cfg["pgd_epsilon"],
                attack_cfg["pgd_alpha"],
                attack_cfg["pgd_steps"],
                mean,
                std,
            )
        else:
            raise ValueError(f"Unknown attack: {attack_name}")

        adv_images.append(adv.cpu())
        labels.append(batch_labels.cpu())

    dataset = TensorDataset(torch.cat(adv_images), torch.cat(labels))
    return DataLoader(dataset, batch_size=test_loader.batch_size, shuffle=False)


def run_detection(
    model,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    mean: list[float],
    std: list[float],
    attack_cfg: dict,
    detection_cfg: dict,
) -> dict:
    """Fit detector and evaluate on clean + FGSM + PGD test samples."""
    detector = MahalanobisDetector(
        num_classes=10,
        reg=detection_cfg.get("covariance_reg", 1e-3),
    )
    detector.fit(
        model,
        train_loader,
        device,
        max_samples=detection_cfg.get("train_samples", 5000),
    )

    logger.info("Scoring clean test samples...")
    clean_scores = score_loader(model, test_loader, detector, device)
    threshold = detector.find_threshold(clean_scores, detection_cfg.get("target_fpr", 0.05))
    logger.info("Detection threshold: %.4f (target FPR=%.1f%%)", threshold, detection_cfg.get("target_fpr", 0.05) * 100)

    results = {
        "method": detection_cfg.get("method", "mahalanobis"),
        "threshold": round(threshold, 6),
        "target_fpr": detection_cfg.get("target_fpr", 0.05),
        "train_samples": detection_cfg.get("train_samples", 5000),
        "attacks": {},
    }

    for attack_name in ("fgsm", "pgd"):
        logger.info("Generating %s adversarial test samples for detection...", attack_name.upper())
        adv_loader = _build_adv_loader(model, test_loader, device, attack_name, mean, std, attack_cfg)
        adv_scores = score_loader(model, adv_loader, detector, device)

        y_true = np.concatenate(
            [np.zeros(len(clean_scores), dtype=np.int64), np.ones(len(adv_scores), dtype=np.int64)]
        )
        all_scores = np.concatenate([clean_scores, adv_scores])
        y_pred = detector.predict(all_scores, threshold)

        metrics = compute_detection_metrics(y_true, y_pred, all_scores)
        metrics["clean_score_mean"] = round(float(clean_scores.mean()), 4)
        metrics["adv_score_mean"] = round(float(adv_scores.mean()), 4)

        results["attacks"][attack_name] = metrics
        logger.info(
            "%s detection | TPR: %.2f%% | FPR: %.2f%% | AUC: %.4f | F1: %.4f",
            attack_name.upper(),
            metrics["tpr"],
            metrics["fpr"],
            metrics.get("auc", 0.0),
            metrics["f1"],
        )

    return results
