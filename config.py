
"""Central configuration loader.

All pipeline parameters are stored in config.yaml at the project root.
This module resolves paths and exposes a typed `Config` object so that
callers never read the YAML directly.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from bci_project import PROJECT_ROOT


def _load_yaml() -> dict[str, Any]:
    cfg_path = PROJECT_ROOT / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"config.yaml not found at {cfg_path}. "
            "This file is required — do not delete it."
        )
    with cfg_path.open() as f:
        return yaml.safe_load(f)


@dataclass
class Config:
    _raw: dict[str, Any] = field(repr=False)

    # Resolved paths — always absolute so callers don't re-resolve
    data_root: Path = field(init=False)
    figures_dir: Path = field(init=False)
    reports_dir: Path = field(init=False)

    # Seeds
    random_seed: int = field(init=False)

    def __post_init__(self) -> None:
        paths = self._raw["paths"]
        self.data_root = (PROJECT_ROOT / paths["data_root"]).resolve()
        self.figures_dir = (PROJECT_ROOT / paths["figures"]).resolve()
        self.reports_dir = (PROJECT_ROOT / paths["reports"]).resolve()

        # Create output dirs eagerly so downstream code never has to mkdir
        for d in (self.data_root, self.figures_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.random_seed = self._raw["project"]["random_seed"]
        self._seed_everything()

    def _seed_everything(self) -> None:
        """Pin random state in numpy and the standard library.

        Torch/TF seeding is intentionally omitted here; the model-training
        phase will handle it with the same seed constant from this config.
        """
        random.seed(self.random_seed)
        np.random.seed(self.random_seed)

    def __getitem__(self, key: str) -> Any:
        return self._raw[key]

    @classmethod
    def load(cls) -> "Config":
        return cls(_raw=_load_yaml())


# Module-level singleton — import and call load() explicitly so tests can
# override the YAML path before importing config
_instance: Config | None = None


def get_config() -> Config:
    global _instance
    if _instance is None:
        _instance = Config.load()
    return _instance
