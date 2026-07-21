
"""BCI Competition IV motor-imagery pipeline — Phases 1–4."""

from pathlib import Path

# Canonical root of the bci_project package tree; used by config loader
# __file__ lives at  bci_project/src/bci_project/__init__.py
# so .parent → src/bci_project/  .parent.parent → src/  .parent.parent.parent → bci_project/ root
PACKAGE_ROOT: Path = Path(__file__).parent          # …/src/bci_project
PROJECT_ROOT: Path = PACKAGE_ROOT.parent.parent     # …/bci_project/ (contains config.yaml)
