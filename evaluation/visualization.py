"""Plot evaluation results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_confusion_matrix(
    cm: list | np.ndarray,
    class_names: list[str],
    save_path: str | Path,
    title: str = "Confusion Matrix",
) -> None:
    """Save a confusion matrix heatmap as PNG."""
    cm = np.array(cm)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title(title)
    plt.colorbar(im, ax=ax)

    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _upscale_for_display(img: np.ndarray, scale: int = 4) -> np.ndarray:
    """Upscale tiny CIFAR images so pixels stay sharp (no blur)."""
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float()
    t = F.interpolate(t, scale_factor=scale, mode="nearest")
    return t.squeeze(0).permute(1, 2, 0).numpy()


def plot_adversarial_samples(
    clean_images,
    fgsm_images,
    pgd_images,
    labels,
    class_names: list[str],
    mean: list[float],
    std: list[float],
    save_path: str | Path,
    num_samples: int = 6,
    scale: int = 6,
) -> None:
    """Save clean vs FGSM vs PGD comparison grid."""
    from data.transforms import denormalize

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    num_samples = min(num_samples, clean_images.size(0))
    clean = denormalize(clean_images[:num_samples], mean, std)
    fgsm = denormalize(fgsm_images[:num_samples], mean, std)
    pgd = denormalize(pgd_images[:num_samples], mean, std)

    # show noise clearly: (adv - clean) amplified
    fgsm_noise = torch.clamp((fgsm - clean) * 10 + 0.5, 0, 1)
    pgd_noise = torch.clamp((pgd - clean) * 10 + 0.5, 0, 1)

    row_titles = ["Clean", "FGSM", "FGSM noise (×10)", "PGD", "PGD noise (×10)"]
    rows = [clean, fgsm, fgsm_noise, pgd, pgd_noise]

    fig, axes = plt.subplots(len(rows), num_samples, figsize=(2.2 * num_samples, 2.2 * len(rows)))

    if num_samples == 1:
        axes = axes.reshape(len(rows), 1)

    for row_idx, (row_images, row_title) in enumerate(zip(rows, row_titles)):
        for col_idx in range(num_samples):
            ax = axes[row_idx, col_idx]
            img = row_images[col_idx].permute(1, 2, 0).cpu().numpy()
            img = _upscale_for_display(img, scale=scale)
            ax.imshow(img, interpolation="nearest")
            ax.axis("off")
            ax.set_aspect("equal")
            if row_idx == 0:
                label = class_names[labels[col_idx].item()]
                ax.set_title(label, fontsize=10, fontweight="bold")
            if col_idx == 0:
                ax.text(
                    -0.15, 0.5, row_title, transform=ax.transAxes,
                    fontsize=10, va="center", ha="right", rotation=90,
                )

    fig.suptitle(
        f"Clean vs Adversarial (CIFAR-10 is 32×32 — shown at {scale}× size)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_detection_scores(results: dict, save_path: str | Path) -> None:
    """Bar chart of detection TPR/FPR/AUC for FGSM and PGD."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    attacks = results.get("attacks", {})
    if not attacks:
        return

    labels = []
    tpr_vals = []
    fpr_vals = []
    auc_vals = []

    for attack_name in ("fgsm", "pgd"):
        if attack_name not in attacks:
            continue
        metrics = attacks[attack_name]
        labels.append(attack_name.upper())
        tpr_vals.append(metrics["tpr"])
        fpr_vals.append(metrics["fpr"])
        auc_vals.append(metrics.get("auc", 0.0) * 100)

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width, tpr_vals, width, label="TPR (%)")
    ax.bar(x, fpr_vals, width, label="FPR (%)")
    ax.bar(x + width, auc_vals, width, label="AUC (×100)")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score")
    ax.set_title("Adversarial Detection Performance")
    ax.legend()
    ax.set_ylim(0, 105)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
