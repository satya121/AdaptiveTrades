"""General helper functions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def get_project_root() -> Path:
    """Return the project root directory (adversarial-defense/).

    Returns:
        Path to the project root.
    """
    return Path(__file__).resolve().parent.parent


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if it does not exist.

    Args:
        path: Directory path to create.

    Returns:
        Resolved Path object.
    """
    resolved = Path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def resolve_path(relative_path: str | Path, base: Path | None = None) -> Path:
    """Resolve a path relative to the project root.

    Args:
        relative_path: Path relative to project root.
        base: Optional base directory. Defaults to project root.

    Returns:
        Absolute resolved path.
    """
    root = base or get_project_root()
    return (root / relative_path).resolve()


def save_json(data: dict[str, Any], filepath: str | Path) -> None:
    """Save a dictionary to a JSON file.

    Args:
        data: Dictionary to serialize.
        filepath: Output file path.
    """
    path = Path(filepath)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def load_json(filepath: str | Path) -> dict[str, Any]:
    """Load a JSON file into a dictionary.

    Args:
        filepath: Path to the JSON file.

    Returns:
        Parsed dictionary.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    with Path(filepath).open("r", encoding="utf-8") as file:
        return json.load(file)
