"""Run model evaluation on a test set."""

import logging

import torch
from torch.utils.data import DataLoader

from evaluation.metrics import compute_metrics

logger = logging.getLogger(__name__)


@torch.no_grad()
def get_predictions(model, loader: DataLoader, device: torch.device):
    """Run model and collect all predictions and labels."""
    model.eval()
    all_preds = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1).cpu()

        all_preds.append(preds)
        all_labels.append(labels)

    return torch.cat(all_preds), torch.cat(all_labels)


def evaluate_model(model, test_loader: DataLoader, device: torch.device, num_classes: int = 10) -> dict:
    """Evaluate model and return metrics dict."""
    logger.info("Running evaluation on test set...")
    preds, labels = get_predictions(model, test_loader, device)
    metrics = compute_metrics(labels.numpy(), preds.numpy(), num_classes)

    logger.info("Accuracy: %.2f%%", metrics["accuracy"])
    logger.info("Precision: %.4f | Recall: %.4f | F1: %.4f", metrics["precision"], metrics["recall"], metrics["f1"])

    return metrics
