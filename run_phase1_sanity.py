#!/usr/bin/env python3
"""Minimal Phase 1 sanity check — loads one subject, prints shape summary.

Useful for quickly confirming that the loader and MOABB download are working
before running the full validate_pipeline.py script.

    python scripts/run_phase1_sanity.py --subject 1 --dataset 2a
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from bci_project.config import get_config
from bci_project.utils import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 quick sanity check")
    parser.add_argument("--subject", type=int, default=1, help="Subject ID (1–9)")
    parser.add_argument("--dataset", choices=["2a", "2b"], default="2a")
    args = parser.parse_args()

    cfg = get_config()
    setup_logging("INFO")

    if args.dataset == "2a":
        from bci_project.data.loader import Dataset2aLoader
        loader = Dataset2aLoader(data_dir=cfg.data_root)
        sessions = ["0train", "1test"]
    else:
        from bci_project.data.loader import Dataset2bLoader
        loader = Dataset2bLoader(data_dir=cfg.data_root)
        sessions = ["0train", "1train", "2train"]

    print(f"\nDataset {args.dataset} — Subject {args.subject}")
    print("-" * 50)

    for session in sessions:
        try:
            ds = loader.load_subject(args.subject, session)
            print(f"  Session {session}:")
            print(f"    Data shape:  {ds.data.shape}")
            print(f"    Labels:      {ds.labels.tolist()[:10]}... ({len(ds.labels)} total)")
            print(f"    Channels:    {ds.eeg_channel_names[:5]}... ({len(ds.eeg_channel_names)} total)")
            print(f"    Dropped:     {len(ds.dropped_trials)} trials")
        except Exception as exc:
            print(f"  Session {session}: ERROR — {exc}")

    print()


if __name__ == "__main__":
    main()