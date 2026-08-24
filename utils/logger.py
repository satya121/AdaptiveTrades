"""Logging setup for the project."""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from utils.helpers import ensure_dir

_CONFIGURED = False


def setup_logger(
    name: str,
    log_dir: str | Path,
    level: str = "INFO",
    console: bool = True,
    file_logging: bool = True,
) -> logging.Logger:
    """Configure and return a logger instance.

    Also configures the root logger on first call so logs from all
    project modules (e.g. ``data.download``) appear in the console.

    Args:
        name: Logger name (typically module or script name).
        log_dir: Directory where log files are stored.
        level: Logging level string (DEBUG, INFO, WARNING, ERROR).
        console: Whether to log to stdout.
        file_logging: Whether to log to a rotating file.

    Returns:
        Configured logger instance.
    """
    global _CONFIGURED

    log_level = getattr(logging, level.upper(), logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    if not _CONFIGURED:
        root.setLevel(log_level)

        if console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(log_level)
            console_handler.setFormatter(formatter)
            root.addHandler(console_handler)

        if file_logging:
            log_path = ensure_dir(log_dir)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file = log_path / f"project_{timestamp}.log"

            file_handler = RotatingFileHandler(
                log_file,
                maxBytes=5 * 1024 * 1024,
                backupCount=3,
                encoding="utf-8",
            )
            file_handler.setLevel(log_level)
            file_handler.setFormatter(formatter)
            root.addHandler(file_handler)

        _CONFIGURED = True

    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    return logger
