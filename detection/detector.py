"""Mahalanobis-distance adversarial detector."""

from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


def extract_features(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Extract penultimate-layer features from ResNet18."""
    model.eval()
    with torch.no_grad():
        x = model.conv1(images)
        x = model.bn1(x)
        x = model.relu(x)
        x = model.layer1(x)
        x = model.layer2(x)
        x = model.layer3(x)
        x = model.layer4(x)
        x = model.avgpool(x)
        return torch.flatten(x, 1)


class MahalanobisDetector:
    """Detect adversarial samples using class-conditional feature statistics."""

    def __init__(self, num_classes: int = 10, reg: float = 1e-3) -> None:
        self.num_classes = num_classes
        self.reg = reg
        self.class_means: np.ndarray | None = None
        self.precision: np.ndarray | None = None

    def fit(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        device: torch.device,
        max_samples: int = 5000,
    ) -> None:
        """Fit class means and shared covariance on clean training features."""
        model.eval()
        features_list: list[np.ndarray] = []
        labels_list: list[np.ndarray] = []
        collected = 0

        logger.info("Fitting Mahalanobis detector on up to %d clean train samples...", max_samples)

        for images, labels in train_loader:
            if collected >= max_samples:
                break

            images = images.to(device)
            batch_features = extract_features(model, images).cpu().numpy()
            batch_labels = labels.numpy()

            remaining = max_samples - collected
            if len(batch_labels) > remaining:
                batch_features = batch_features[:remaining]
                batch_labels = batch_labels[:remaining]

            features_list.append(batch_features)
            labels_list.append(batch_labels)
            collected += len(batch_labels)

        features = np.concatenate(features_list, axis=0)
        labels = np.concatenate(labels_list, axis=0)

        feat_dim = features.shape[1]
        self.class_means = np.zeros((self.num_classes, feat_dim), dtype=np.float64)

        for cls in range(self.num_classes):
            cls_features = features[labels == cls]
            if len(cls_features) == 0:
                raise RuntimeError(f"No training samples found for class {cls}")
            self.class_means[cls] = cls_features.mean(axis=0)

        centered = features - self.class_means[labels]
        cov = (centered.T @ centered) / len(features)
        cov += self.reg * np.eye(feat_dim)
        self.precision = np.linalg.inv(cov)

        logger.info("Detector fitted on %d samples (%d-D features).", len(features), feat_dim)

    def score(self, model: nn.Module, images: torch.Tensor, device: torch.device) -> np.ndarray:
        """Return Mahalanobis distance (min over classes) for each image."""
        if self.class_means is None or self.precision is None:
            raise RuntimeError("Detector is not fitted. Call fit() first.")

        features = extract_features(model, images.to(device)).cpu().numpy()
        distances = np.empty(len(features), dtype=np.float64)

        for idx, feat in enumerate(features):
            class_dists = []
            for cls in range(self.num_classes):
                delta = feat - self.class_means[cls]
                dist = float(delta @ self.precision @ delta)
                class_dists.append(dist)
            distances[idx] = min(class_dists)

        return distances

    @staticmethod
    def find_threshold(clean_scores: np.ndarray, target_fpr: float) -> float:
        """Pick a threshold that flags ``target_fpr`` fraction of clean samples."""
        clean_scores = np.sort(clean_scores)
        idx = min(int(len(clean_scores) * (1.0 - target_fpr)), len(clean_scores) - 1)
        return float(clean_scores[idx])

    def predict(self, scores: np.ndarray, threshold: float) -> np.ndarray:
        """Predict 1 for adversarial (score above threshold), 0 for clean."""
        return (scores > threshold).astype(np.int64)


def score_loader(
    model: nn.Module,
    data_loader: DataLoader,
    detector: MahalanobisDetector,
    device: torch.device,
) -> np.ndarray:
    """Compute detector scores for every batch in a loader."""
    scores: list[np.ndarray] = []

    for images, _ in data_loader:
        batch_scores = detector.score(model, images, device)
        scores.append(batch_scores)

    return np.concatenate(scores)
