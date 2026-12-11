#!/usr/bin/env python3
"""CLI wrapper to export a Junkie v2 checkpoint to standalone Hugging Face format."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lucid_machines.export.junkie_hf_export import export_junkie_v2_to_huggingface  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Junkie v2 checkpoint to standalone Hugging Face Hub bundle.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to .pt Junkie v2 checkpoint.")
    parser.add_argument("--output_dir", type=Path, default=Path("release/hf_junkie_v2_1.5b"))
    parser.add_argument("--tokenizer", type=Path, default=Path("triune_tokenizer.json"))
    parser.add_argument("--memory_dir", type=Path, default=None)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=("float32", "float16", "bfloat16", "auto"))
    parser.add_argument(
        "--benchmarks_json",
        type=Path,
        nargs="*",
        default=[],
        help="Optional benchmark JSON paths to embed in Model Card YAML.",
    )
    parser.add_argument("--model_name", type=str, default="LucidMachines/Junkie-v2-1.5B")
    parser.add_argument("--no_tie_embeddings", action="store_true")
    args = parser.parse_args()

    out = export_junkie_v2_to_huggingface(
        args.checkpoint,
        args.output_dir,
        tokenizer_path=args.tokenizer if args.tokenizer.exists() else None,
        memory_dir=args.memory_dir,
        dtype=args.dtype,
        benchmarks_paths=list(args.benchmarks_json),
        model_name=args.model_name,
        tie_word_embeddings=not args.no_tie_embeddings,
    )
    print(f"Exported standalone Hugging Face Junkie v2 bundle to: {out}")


if __name__ == "__main__":
    main()
