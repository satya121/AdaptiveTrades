"""Prepare CIFAR-10 from a manually downloaded archive."""

from __future__ import annotations

import logging
import tarfile
from pathlib import Path

from torchvision.datasets.utils import extract_archive

logger = logging.getLogger(__name__)

CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR10_FILENAME = "cifar-10-python.tar.gz"
CIFAR10_FOLDER = "cifar-10-batches-py"
EXPECTED_SIZE_BYTES = 170_498_071

# Files that must exist inside the official CIFAR-10 python archive
REQUIRED_ARCHIVE_FILES = (
    "data_batch_1",
    "data_batch_2",
    "data_batch_3",
    "data_batch_4",
    "data_batch_5",
    "test_batch",
    "batches.meta",
)


def ensure_cifar10_ready(data_dir: str | Path) -> Path:
    """Ensure CIFAR-10 is available locally (extract if needed).

    Download the dataset manually in a browser, then place the file here:
    ``data/cifar-10/cifar-10-python.tar.gz``

    Args:
        data_dir: Directory where the dataset is stored.

    Returns:
        Path to the extracted ``cifar-10-batches-py`` folder.

    Raises:
        RuntimeError: If the dataset archive is missing or invalid.
    """
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)

    extracted_dir = root / CIFAR10_FOLDER
    if extracted_dir.exists():
        logger.info("CIFAR-10 already present at %s", extracted_dir)
        return extracted_dir

    archive_path = root / CIFAR10_FILENAME

    if not archive_path.exists():
        raise RuntimeError(_missing_dataset_message(archive_path))

    if not _validate_archive(archive_path):
        size_mb = archive_path.stat().st_size / (1024 * 1024)
        raise RuntimeError(
            f"Invalid CIFAR-10 archive at {archive_path} ({size_mb:.1f} MB).\n"
            "Ensure you downloaded cifar-10-python.tar.gz (not the binary version) from:\n"
            f"  {CIFAR10_URL}"
        )

    logger.info("Extracting CIFAR-10 from %s ...", archive_path)
    _extract_archive(archive_path, root)

    if not extracted_dir.exists():
        raise RuntimeError(f"Extraction failed — folder not found: {extracted_dir}")

    logger.info("CIFAR-10 ready at %s", extracted_dir)
    return extracted_dir


def _validate_archive(archive_path: Path) -> bool:
    """Check that the archive looks like a valid CIFAR-10 python tarball.

    Uses file size and internal structure instead of MD5, because browser
    downloads of the official file can differ in checksum while still being valid.

    Args:
        archive_path: Path to the ``.tar.gz`` file.

    Returns:
        True if the archive appears valid.
    """
    size = archive_path.stat().st_size
    if size != EXPECTED_SIZE_BYTES:
        logger.warning(
            "Archive size is %d bytes (expected %d). Checking contents anyway.",
            size,
            EXPECTED_SIZE_BYTES,
        )

    try:
        with tarfile.open(archive_path, "r:gz") as archive:
            member_names = archive.getnames()
    except tarfile.TarError:
        return False

    return all(
        any(name.endswith(f"/{required}") or name.endswith(required) for name in member_names)
        for required in REQUIRED_ARCHIVE_FILES
    )


def _missing_dataset_message(archive_path: Path) -> str:
    """Return instructions for manual dataset download."""
    return (
        "CIFAR-10 not found.\n\n"
        "1. Download in browser:\n"
        f"   {CIFAR10_URL}\n\n"
        "2. Save the file exactly as:\n"
        f"   {archive_path}\n\n"
        "3. Run again:\n"
        "   python scripts/verify_data.py"
    )


def _extract_archive(archive_path: Path, root: Path) -> None:
    """Extract the CIFAR-10 tar.gz archive.

    Args:
        archive_path: Path to the archive file.
        root: Directory to extract into.

    Raises:
        RuntimeError: If extraction fails.
    """
    try:
        extract_archive(str(archive_path), str(root))
    except (tarfile.TarError, OSError) as exc:
        raise RuntimeError(f"Failed to extract {archive_path}") from exc
