"""Training loop for image classification."""

import logging

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.checkpoint import save_checkpoint

logger = logging.getLogger(__name__)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    log_every: int = 100,
) -> tuple[float, float]:
    """Train for one epoch. Returns average loss and accuracy."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    num_batches = len(loader)

    logger.info("Epoch %d/%d — training (%d batches)...", epoch, total_epochs, num_batches)

    for batch_idx, (images, labels) in enumerate(loader, start=1):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

        if batch_idx % log_every == 0 or batch_idx == num_batches:
            running_loss = total_loss / total
            running_acc = 100.0 * correct / total
            logger.info(
                "  batch %d/%d | loss: %.4f | acc: %.2f%%",
                batch_idx,
                num_batches,
                running_loss,
                running_acc,
            )

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate on a dataloader. Returns average loss and accuracy."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    checkpoint_path: str,
) -> float:
    """Train the model and save the best checkpoint."""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_acc = 0.0
    logger.info("Starting training on %s", device)

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, epochs
        )

        logger.info("Epoch %d/%d — evaluating on test set...", epoch, epochs)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        logger.info(
            "Epoch %d/%d summary | train: loss %.4f, acc %.2f%% | test: loss %.4f, acc %.2f%%",
            epoch,
            epochs,
            train_loss,
            train_acc,
            test_loss,
            test_acc,
        )

        if test_acc > best_acc:
            best_acc = test_acc
            save_checkpoint(model, checkpoint_path, epoch, test_acc)
            logger.info("  -> new best model saved (%.2f%%)", test_acc)

    logger.info("Done. Best test accuracy: %.2f%%", best_acc)
    return best_acc
