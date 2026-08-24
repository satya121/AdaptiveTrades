"""Classification metrics."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def compute_metrics(y_true, y_pred, num_classes: int = 10) -> dict:
    """Compute accuracy, precision, recall, F1, and confusion matrix."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    return {
        "accuracy": round(100.0 * accuracy_score(y_true, y_pred), 2),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(num_classes))
        ).tolist(),
    }


def compute_detection_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray | None = None,
) -> dict:
    """Compute binary detection metrics (clean=0, adversarial=1)."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    tpr = round(100.0 * tp / (tp + fn), 2) if (tp + fn) else 0.0
    fpr = round(100.0 * fp / (fp + tn), 2) if (fp + tn) else 0.0
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )

    metrics = {
        "accuracy": round(100.0 * (tp + tn) / len(y_true), 2),
        "tpr": tpr,
        "fpr": fpr,
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }

    if scores is not None:
        from sklearn.metrics import roc_auc_score

        scores = np.array(scores)
        try:
            metrics["auc"] = round(float(roc_auc_score(y_true, scores)), 4)
        except ValueError:
            metrics["auc"] = 0.0

    return metrics


def attack_success_rate(clean_preds, adv_preds, labels) -> float:
    """Compute ASR — how often the attack changed a correct prediction to wrong."""
    clean_preds = np.array(clean_preds)
    adv_preds = np.array(adv_preds)
    labels = np.array(labels)

    correctly_classified = clean_preds == labels
    if correctly_classified.sum() == 0:
        return 0.0

    fooled = (adv_preds != labels) & correctly_classified
    return round(100.0 * fooled.sum() / correctly_classified.sum(), 2)
