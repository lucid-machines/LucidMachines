#!/usr/bin/env python3
"""Offline low-rank SVD compaction tool for DeltaNetCartridgeBank directories."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lucid_machines.model.memory_cpu import DeltaNetCartridgeBank


def main() -> None:
    parser = argparse.ArgumentParser(description="Compact a DeltaNetCartridgeBank into low-rank tensor factors.")
    parser.add_argument("--bank_dir", type=Path, required=True, help="Input cartridge bank directory")
    parser.add_argument("--rank", type=int, default=24, help="Maximum SVD rank per head matrix")
    parser.add_argument(
        "--min_energy",
        type=float,
        default=0.0,
        help="Optional cumulative spectral energy threshold in [0.0, 1.0] capped at --rank",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Optional destination bank directory (copies --bank_dir before compressing if set)",
    )
    args = parser.parse_args()

    src_dir = Path(args.bank_dir)
    if not (src_dir / "bank_meta.json").is_file():
        raise FileNotFoundError(f"Expected bank_meta.json inside {src_dir}")

    target_dir = src_dir
    if args.output_dir is not None and Path(args.output_dir).resolve() != src_dir.resolve():
        target_dir = Path(args.output_dir)
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.copytree(src_dir, target_dir)

    bank = DeltaNetCartridgeBank.load(target_dir)
    stats = bank.compress_bank(rank=int(args.rank), min_energy=float(args.min_energy), save_in_place=True)
    summary = {
        "bank_dir": str(target_dir),
        "rank": int(args.rank),
        "min_energy": float(args.min_energy),
        **stats,
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
