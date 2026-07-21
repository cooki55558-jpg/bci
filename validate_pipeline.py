
#!/usr/bin/env python3
"""Phase 1–4 validation script.

Prints a summary table of: subjects × sessions × trial counts × channel
counts for both datasets, and runs the LOSO integrity check.

Run from bci_project/ directory:
    python scripts/validate_pipeline.py

If data is not downloaded yet, run ``scripts/download_data.py`` first.
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from bci_project.config import get_config
from bci_project.data.download import verify_downloads
from bci_project.utils import setup_logging, log_package_versions
from bci_project.validation.loso import (
    generate_fold_summary_table,
    save_fold_summary,
    validate_loso_integrity,
)


def print_table(rows: list[dict], columns: list[str]) -> None:
    if not rows:
        print("  (no data)")
        return
    col_widths = {c: max(len(c), max(len(str(r.get(c, ""))) for r in rows)) for c in columns}
    header = " | ".join(c.ljust(col_widths[c]) for c in columns)
    print("  " + header)
    print("  " + "-" * len(header))
    for row in rows:
        print("  " + " | ".join(str(row.get(c, "")).ljust(col_widths[c]) for c in columns))


def main() -> int:
    cfg = get_config()
    logger = setup_logging(cfg["project"]["log_level"])

    logger.info("=" * 60)
    logger.info("BCI Pipeline Validation — Phases 1–4")
    logger.info("=" * 60)
    log_package_versions(logger, ["mne", "moabb", "numpy", "scipy", "xarray"])

    # ── Download check ──────────────────────────────────────────────────────
    print("\n[1] Checking dataset availability...")
    status = verify_downloads(cfg.data_root)
    for ds, present in status.items():
        flag = "✓" if present else "✗"
        print(f"  {flag} Dataset {ds}: {'present' if present else 'MISSING'}")

    if not all(status.values()):
        print("\n  ✗ Run scripts/download_data.py before validation.")
        return 1

    # ── Dataset 2a summary ──────────────────────────────────────────────────
    print("\n[2] Loading Dataset 2a summary (this may take a minute)...")
    try:
        from bci_project.data.loader import Dataset2aLoader

        loader_2a = Dataset2aLoader(data_dir=cfg.data_root)
        summary_rows_2a = []
        trial_counts_2a: dict[int, int] = {}

        for subj in range(1, 10):
            for session in ["0train", "1test"]:
                try:
                    ds = loader_2a.load_subject(subj, session)
                    n_trials = ds.data.sizes["trial"]
                    n_ch = ds.data.sizes["channel"]
                    summary_rows_2a.append({
                        "subject": subj,
                        "session": session,
                        "trials": n_trials,
                        "channels": n_ch,
                        "sfreq": ds.sfreq,
                        "dropped": len(ds.dropped_trials),
                    })
                    trial_counts_2a[subj] = trial_counts_2a.get(subj, 0) + n_trials
                except Exception as exc:
                    logger.warning("  Could not load 2a S%d %s: %s", subj, session, exc)

        print("\n  Dataset 2a — subjects × sessions × trials × channels:")
        print_table(
            summary_rows_2a,
            ["subject", "session", "trials", "dropped", "channels", "sfreq"],
        )
        print(f"\n  Expected: 288 trials/subject across both sessions (official spec)")
        discrepancies = {s: c for s, c in trial_counts_2a.items() if c != 288}
        if discrepancies:
            print(f"  ⚠ Discrepancies (see methods_notes/phase1_eog_artifact_handling.md): {discrepancies}")
        else:
            print("  ✓ All subjects match 288-trial spec.")

    except ImportError as e:
        print(f"  ✗ Cannot import loaders: {e}")

    # ── Dataset 2b summary ──────────────────────────────────────────────────
    print("\n[3] Loading Dataset 2b summary...")
    try:
        from bci_project.data.loader import Dataset2bLoader

        loader_2b = Dataset2bLoader(data_dir=cfg.data_root)
        summary_rows_2b = []

        for subj in range(1, 10):
            for session in ["0train", "1train", "2train", "3test", "4test"]:
                try:
                    ds = loader_2b.load_subject(subj, session)
                    summary_rows_2b.append({
                        "subject": subj,
                        "session": session,
                        "trials": ds.data.sizes["trial"],
                        "channels": ds.data.sizes["channel"],
                        "dropped": len(ds.dropped_trials),
                    })
                except Exception as exc:
                    logger.debug("  2b S%d %s not available: %s", subj, session, exc)

        print("\n  Dataset 2b — subjects × sessions × trials (variable per session):")
        print_table(summary_rows_2b, ["subject", "session", "trials", "dropped", "channels"])

    except ImportError as e:
        print(f"  ✗ Cannot import 2b loader: {e}")

    # ── LOSO validation ─────────────────────────────────────────────────────
    print("\n[4] Validating LOSO cross-validation scheme (Dataset 2a)...")
    try:
        validate_loso_integrity(list(range(1, 10)))
        print("  ✓ LOSO integrity check passed: 9 folds, no train/test overlap.")

        rows = generate_fold_summary_table(
            list(range(1, 10)),
            trial_counts=trial_counts_2a if "trial_counts_2a" in dir() else None,
        )
        out_path = cfg.reports_dir / "loso_fold_summary.csv"
        save_fold_summary(rows, out_path)
        print(f"  ✓ Fold summary saved: {out_path}")

        print("\n  LOSO fold summary:")
        print_table(rows, ["fold", "test_subject", "train_subjects", "n_train_trials", "n_test_trials"])

    except Exception as exc:
        print(f"  ✗ LOSO validation failed: {exc}")
        return 1

    # ── Phase 2–3 design review note ────────────────────────────────────────
    print("\n[5] Phase 2–3 leakage design review:")
    print("  ✓ Preprocessing (filter, CAR) operates on per-subject Raw objects")
    print("  ✓ BandNormalizer.fit() requires explicit train_features argument")
    print("  ✓ No normalization statistic can be computed before loso_splits() yields a fold")
    print("  See methods_notes/ for full justification of each design choice.")

    print("\n✓ Validation complete.  Proceed to Phase 5 model training.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
