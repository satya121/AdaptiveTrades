"""Entry point for the adversarial defense framework."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on the Python path when running as a script.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config_loader import load_config
from utils.device import get_device
from utils.helpers import ensure_dir
from utils.logger import setup_logger
from utils.seed import set_seed


def main() -> None:
    """Load configuration and verify project setup."""
    parser = argparse.ArgumentParser(
        description="Adversarial Defense Framework — Detection and Defense Against Adversarial Attacks"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file (default: config/config.yaml)",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    log_cfg = config.get("logging", {})
    logger = setup_logger(
        name="main",
        log_dir=config["paths"]["logs"],
        level=log_cfg.get("level", "INFO"),
        console=log_cfg.get("console", True),
        file_logging=log_cfg.get("file", True),
    )

    set_seed(config["seed"])
    device = get_device(config["device"])

    for path in config["paths"].values():
        ensure_dir(path)

    logger.info("Project scaffold verified successfully.")
    logger.info("Device: %s", device)
    logger.info("Config sections: %s", ", ".join(config.keys()))
    logger.info("Next step: implement the data module (Step 2).")


if __name__ == "__main__":
    main()
