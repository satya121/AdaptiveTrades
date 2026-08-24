"""Step 2.5 — Verify CIFAR-10 data loading."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import verify_data_loading
from utils.config_loader import load_config
from utils.helpers import ensure_dir, save_json
from utils.logger import setup_logger
from utils.seed import set_seed


def main() -> None:
    """Run data loading verification and save a summary report."""
    parser = argparse.ArgumentParser(description="Verify CIFAR-10 data loading")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--no-save-samples",
        action="store_true",
        help="Skip saving sample image grid",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    log_cfg = config.get("logging", {})
    logger = setup_logger(
        name="verify_data",
        log_dir=config["paths"]["logs"],
        level=log_cfg.get("level", "INFO"),
        console=log_cfg.get("console", True),
        file_logging=log_cfg.get("file", True),
    )

    set_seed(config["seed"])
    ensure_dir(config["paths"]["results"])
    ensure_dir(config["paths"]["graphs"])

    # macOS: avoid multiprocessing issues in DataLoader during verification
    if sys.platform == "darwin":
        config["data"]["num_workers"] = 0

    logger.info("Starting data loading verification (Step 2.5)...")

    try:
        results = verify_data_loading(config, save_samples=not args.no_save_samples)
    except RuntimeError as exc:
        logger.error("%s", exc)
        sys.exit(1)

    report_path = Path(config["paths"]["results"]) / "data_verification.json"
    save_json(results, report_path)

    logger.info("Verification report saved to %s", report_path)
    logger.info("Data module is ready. Next step: implement models (Step 3).")


if __name__ == "__main__":
    main()
