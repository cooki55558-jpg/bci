
#!/usr/bin/env python3
"""Download BCI Competition IV Datasets 2a and 2b via MOABB.

Run from the bci_project/ directory:
    python scripts/download_data.py

MOABB fetches data from the BNCI Horizon 2020 repository — no account
registration is required.  Downloaded files are cached under ``data/``
(configured in config.yaml) so re-running is a no-op if the files already
exist.

Exit codes:
    0 — both datasets present (newly downloaded or already cached)
    1 — at least one dataset could not be located after download
"""

import logging
import sys
from pathlib import Path

# Allow running as a script without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from bci_project.config import get_config
from bci_project.data.download import download_dataset_2a, download_dataset_2b, verify_downloads
from bci_project.utils import setup_logging, log_package_versions


def main() -> int:
    cfg = get_config()
    logger = setup_logging(cfg["project"]["log_level"])

    logger.info("=" * 60)
    logger.info("BCI Competition IV Dataset Download")
    logger.info("=" * 60)
    log_package_versions(logger, ["mne", "moabb", "numpy", "scipy"])

    data_dir = cfg.data_root
    logger.info("Data directory: %s", data_dir)

    # Download — both calls skip already-cached files
    download_dataset_2a(data_dir)
    download_dataset_2b(data_dir)

    # Verify
    status = verify_downloads(data_dir)
    all_present = all(status.values())

    logger.info("-" * 40)
    for dataset, present in status.items():
        status_str = "✓ PRESENT" if present else "✗ MISSING"
        logger.info("Dataset %s: %s", dataset, status_str)
    logger.info("-" * 40)

    if not all_present:
        logger.error(
            "One or more datasets are missing after download attempt.  "
            "Check your internet connection and the MOABB/MNE logs above."
        )
        return 1

    logger.info("All datasets downloaded and verified.  Ready for Phase 1.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
