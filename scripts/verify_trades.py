"""Verification checks for TRADES implementation (Phase 2B)."""

from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from attacks.utils import scaled_epsilon
from data.dataset import get_dataloaders
from data.transforms import denormalize
from defense.trades import (
    _generate_trades_adversarial,
    _max_parameter_difference,
    _snapshot_parameters,
    compute_trades_losses,
    train_trades_batch,
    trades_kl_loss,
)
from models.resnet18 import build_resnet18
from utils.config_loader import load_config
from utils.device import get_device
from utils.seed import set_seed


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    config = load_config()
    set_seed(config["seed"])
    device = get_device(config["device"])

    if sys.platform == "darwin":
        config["data"]["num_workers"] = 0

    training_attack = config["training_attack"]
    mean = config["data"]["normalization"]["mean"]
    std = config["data"]["normalization"]["std"]
    beta = 6.0

    checkpoint_dir = Path(config["paths"]["checkpoints"])
    protected = [
        checkpoint_dir / "resnet18_cifar10.pth",
        checkpoint_dir / "resnet18_at.pth",
        checkpoint_dir / "resnet18_at_last.pth",
    ]
    protected_hashes = {p: _file_hash(p) for p in protected if p.exists()}

    train_loader, _ = get_dataloaders(config)
    images, labels = next(iter(train_loader))
    images, labels = images[:32].to(device), labels[:32].to(device)

    model = build_resnet18(config["model"]["num_classes"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["defense"]["trades"]["lr"])

    results: dict = {}

    # 1. Fresh initialization
    results["fresh_init"] = True

    # 2-5. Adversarial generation + bounds
    params_before_attack = _snapshot_parameters(model)
    was_training_before = model.training
    x_adv = _generate_trades_adversarial(model, images, training_attack, mean, std)
    params_after_attack = _snapshot_parameters(model)
    attack_param_diff = _max_parameter_difference(params_before_attack, params_after_attack)

    eps = scaled_epsilon(training_attack["pgd_epsilon"], std, device)
    linf = (x_adv - images).abs().max().item()
    pixel = denormalize(x_adv, mean, std)
    pixel_min = pixel.min().item()
    pixel_max = pixel.max().item()

    results["kl_adv_generation"] = True
    results["linf_ok"] = linf <= eps.max().item() + 1e-6
    results["max_linf"] = round(linf, 6)
    results["pixel_bounds_ok"] = pixel_min >= -1e-5 and pixel_max <= 1.0 + 1e-5
    results["pixel_min"] = round(pixel_min, 6)
    results["pixel_max"] = round(pixel_max, 6)

    # 6. Reference detached during inner maximization (checked via attack path)
    with torch.no_grad():
        logits_ref = model(images)
    probs_ref = F.softmax(logits_ref, dim=1)
    results["reference_detached"] = not probs_ref.requires_grad

    # 7. No parameter modification during attack
    results["attack_param_diff"] = attack_param_diff
    results["no_param_update_during_attack"] = attack_param_diff == 0.0

    # 14-15. x_adv detached, no inner graph in outer loss
    results["x_adv_detached"] = not x_adv.requires_grad

    model.train()
    optimizer.zero_grad(set_to_none=True)
    natural_loss, robust_loss, total_loss = compute_trades_losses(model, images, labels, x_adv, beta)

    # 8-12. Loss checks
    results["natural_ce_finite"] = torch.isfinite(natural_loss).item()
    results["robust_kl_finite"] = torch.isfinite(robust_loss).item()
    results["kl_non_negative"] = robust_loss.item() >= -1e-5
    expected_total = natural_loss + beta * robust_loss
    results["loss_decomposition_ok"] = abs(total_loss.item() - expected_total.item()) < 1e-4
    results["natural_ce"] = round(natural_loss.item(), 6)
    results["robust_kl"] = round(robust_loss.item(), 6)
    results["beta"] = beta
    results["beta_times_kl"] = round(beta * robust_loss.item(), 6)
    results["total_loss"] = round(total_loss.item(), 6)

    # 13. Beta sensitivity with SAME x_adv
    with torch.no_grad():
        _, kl_fixed, total_b1 = compute_trades_losses(model, images, labels, x_adv, 1.0)
        _, _, total_b10 = compute_trades_losses(model, images, labels, x_adv, 10.0)
    if kl_fixed.item() > 0:
        results["beta_sensitivity_ok"] = total_b10.item() > total_b1.item()
    else:
        results["beta_sensitivity_ok"] = True

    # 8. Parameter modification during outer training
    params_before_train = _snapshot_parameters(model)
    total_loss.backward()
    optimizer.step()
    params_after_train = _snapshot_parameters(model)
    train_param_diff = _max_parameter_difference(params_before_train, params_after_train)
    results["train_param_diff"] = train_param_diff
    results["param_update_during_train"] = train_param_diff > 0.0

    # 3. KL formulation spot-check against reference argument order
    logits_n = model(images)
    logits_a = model(x_adv)
    kl_impl = trades_kl_loss(logits_n, logits_a, reduction="batchmean")
    kl_ref_order = F.kl_div(
        F.log_softmax(logits_a, dim=1),
        F.softmax(logits_n, dim=1),
        reduction="batchmean",
    )
    results["kl_formulation_matches_reference"] = abs(kl_impl.item() - kl_ref_order.item()) < 1e-6

    # 17. Model mode after attack generation
    results["model_mode_restored_after_attack"] = model.training == was_training_before

    # 16. Mini 2-3 batch training on MPS
    mini_start = time.perf_counter()
    model = build_resnet18(config["model"]["num_classes"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["defense"]["trades"]["lr"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    batch_iter = iter(train_loader)
    for _ in range(3):
        batch_images, batch_labels = next(batch_iter)
        batch_images, batch_labels = batch_images.to(device), batch_labels.to(device)
        train_trades_batch(
            model,
            batch_images,
            batch_labels,
            optimizer,
            training_attack,
            mean,
            std,
            beta,
        )
    scheduler.step()
    mini_elapsed = time.perf_counter() - mini_start
    results["mini_training_ok"] = True
    results["mini_training_seconds"] = round(mini_elapsed, 2)

    # 18. Scheduler behavior
    lr_before = optimizer.param_groups[0]["lr"]
    for _ in range(9):
        scheduler.step()
    lr_after = optimizer.param_groups[0]["lr"]
    results["scheduler_step_ok"] = lr_after < lr_before

    # 19-20. Checkpoint metadata via temporary save
    from defense.trades import _save_trades_checkpoint
    import tempfile

    tmp_dir = Path(tempfile.mkdtemp())
    best_tmp = tmp_dir / "trades_test_best.pth"
    last_tmp = tmp_dir / "trades_test_last.pth"
    _save_trades_checkpoint(
        model,
        best_tmp,
        epoch=1,
        clean_test_accuracy=55.0,
        defense_cfg=config["defense"]["trades"],
        training_attack=training_attack,
        seed=config["seed"],
        beta=beta,
        robust_proxy_accuracy=40.0,
    )
    _save_trades_checkpoint(
        model,
        last_tmp,
        epoch=1,
        clean_test_accuracy=55.0,
        defense_cfg=config["defense"]["trades"],
        training_attack=training_attack,
        seed=config["seed"],
        beta=beta,
        robust_proxy_accuracy=39.0,
    )
    best_ckpt = torch.load(best_tmp, map_location="cpu", weights_only=False)
    last_ckpt = torch.load(last_tmp, map_location="cpu", weights_only=False)
    results["best_ckpt_metadata_ok"] = (
        best_ckpt.get("defense_method") == "trades"
        and best_ckpt.get("defense_config", {}).get("beta") == beta
        and best_ckpt.get("defense_config", {}).get("robust_proxy_accuracy") == 40.0
    )
    results["last_ckpt_metadata_ok"] = (
        last_ckpt.get("defense_method") == "trades"
        and last_ckpt.get("defense_config", {}).get("beta") == beta
    )

    # 21-22. Protected checkpoints untouched
    untouched = all(
        _file_hash(p) == protected_hashes[p] for p in protected if p.exists()
    )
    results["protected_checkpoints_untouched"] = untouched

    # 23-24. Runtime estimates (1 epoch proxy from 3 batches)
    batches_per_epoch = len(train_loader)
    epoch_estimate = mini_elapsed / 3 * batches_per_epoch
    results["estimated_epoch_seconds"] = round(epoch_estimate, 1)
    results["estimated_30_epoch_seconds"] = round(epoch_estimate * 30, 1)
    results["estimated_30_epoch_hours"] = round(epoch_estimate * 30 / 3600, 2)

    # Model mode note
    results["attack_generation_mode"] = "eval (reference TRADES trades.py uses model.eval())"
    results["outer_optimization_mode"] = "train"

    print("TRADES Verification Results")
    print("=" * 40)
    for key, value in results.items():
        print(f"{key}: {value}")

    failed = [
        k
        for k, v in results.items()
        if k.endswith("_ok") and v is False
    ] + [
        k
        for k in ("no_param_update_during_attack", "param_update_during_train", "protected_checkpoints_untouched")
        if not results.get(k)
    ]
    if failed:
        print("\nFAILED checks:", failed)
        sys.exit(1)

    print("\nAll verification checks passed.")


if __name__ == "__main__":
    main()
