#!/usr/bin/env python3
"""Compile local codebases, docs, or JSONL corpora into a Self-Study Neural Cartridge (.cartridge).

Optimizes ONLY the compact O(1) recurrent DeltaNet state tensors via programmatic Self-Study
QA/cloze/continuation gradient descent while 100% of Junkie's base weights remain frozen.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lucid_machines.data import load_tokenizer  # noqa: E402
from lucid_machines.inference import build_junkie_v2_from_checkpoint, safe_torch_load  # noqa: E402
from lucid_machines.kernels.dispatcher import set_turbo_mode  # noqa: E402
from lucid_machines.model.fp4 import convert_to_nvfp4  # noqa: E402
from lucid_machines.model.tensor_cartridge import compile_self_study_cartridge  # noqa: E402

_TEXT_EXTS: frozenset[str] = frozenset(
    {
        ".py",
        ".md",
        ".txt",
        ".rst",
        ".json",
        ".jsonl",
        ".toml",
        ".yaml",
        ".yml",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".rs",
        ".c",
        ".cpp",
        ".h",
        ".hpp",
        ".sh",
    }
)
_SKIP_DIRS: frozenset[str] = frozenset(
    {".git", "node_modules", "__pycache__", ".venv", "venv", "studio_env", "checkpoints", "dist", "build"}
)


def load_documents_from_source(source: Path, *, max_files: int = 256, max_chars_per_file: int = 16000) -> tuple[list[str], list[str]]:
    """Collect text documents and relative source labels from a file or directory."""
    src = Path(source)
    if not src.exists():
        raise FileNotFoundError(f"Source path not found: {src}")

    docs: list[str] = []
    labels: list[str] = []
    if src.is_file():
        if src.suffix.lower() == ".jsonl":
            with src.open("r", encoding="utf-8", errors="ignore") as fp:
                for idx, line in enumerate(fp):
                    if len(docs) >= max_files:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        txt = str(obj.get("text") or obj.get("content") or json.dumps(obj, ensure_ascii=False))
                    except Exception:
                        txt = line
                    if len(txt.strip()) >= 32:
                        docs.append(txt[:max_chars_per_file])
                        labels.append(f"{src.name}:{idx}")
        else:
            txt = src.read_text(encoding="utf-8", errors="ignore")[:max_chars_per_file]
            if txt.strip():
                docs.append(txt)
                labels.append(src.name)
        return docs, labels

    files: list[Path] = []
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        if any(part in _SKIP_DIRS for part in p.parts):
            continue
        if p.suffix.lower() in _TEXT_EXTS:
            files.append(p)
            if len(files) >= max_files:
                break

    for p in files:
        txt = p.read_text(encoding="utf-8", errors="ignore")[:max_chars_per_file]
        if len(txt.strip()) >= 32:
            rel = str(p.relative_to(src)).replace("\\", "/")
            docs.append(f"# File: {rel}\n{txt}")
            labels.append(rel)
    return docs, labels


def run_cartridge_cli(
    *,
    source: Path,
    out_path: Path,
    checkpoint: Path,
    tokenizer_path: Path = Path("triune_tokenizer.json"),
    steps: int = 50,
    lr: float = 5.0e-2,
    batch_size: int = 4,
    seq_len: int = 192,
    num_loops: int = 2,
    compress_rank: int = 24,
    nvfp4: bool = True,
    device_str: str = "auto",
) -> dict[str, Any]:
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device_str == "auto"
        else torch.device(device_str)
    )
    if device.type == "cuda":
        set_turbo_mode(True)

    docs, labels = load_documents_from_source(source)
    if not docs:
        raise ValueError(f"No readable code/text files found under {source}")

    tok = load_tokenizer(tokenizer_path)
    ckpt = safe_torch_load(checkpoint, mmap=True)

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = build_junkie_v2_from_checkpoint(ckpt, device=torch.device("cpu"), dtype=dtype, low_cpu_mem=True)
    del ckpt
    if nvfp4 and device.type == "cuda":
        for blk in model.loop_core:
            if hasattr(blk, "ffn") and hasattr(blk.ffn, "experts"):
                convert_to_nvfp4(blk.ffn.experts)
    model = model.to(device)

    cart, stats = compile_self_study_cartridge(
        model,
        tok,
        docs,
        steps=int(steps),
        lr=float(lr),
        batch_size=int(batch_size),
        seq_len=int(seq_len),
        num_loops=int(num_loops),
        compress_rank=int(compress_rank),
        preset=source.stem or "self_study",
        sources=labels[:64],
        device=device,
    )
    saved = cart.save(out_path)
    stats["cartridge_path"] = str(saved)
    return stats


def main() -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Compile a local folder/file into a Self-Study Neural Cartridge.")
    parser.add_argument("source", type=Path, help="Directory, source file, or JSONL corpus to absorb")
    parser.add_argument("--out", type=Path, required=True, help="Output .cartridge file path")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/junkie_v5_usable_rlvr/junkie_v4_best.pt"),
        help="Frozen Junkie v2/v5 checkpoint path",
    )
    parser.add_argument("--tokenizer", type=Path, default=Path("triune_tokenizer.json"))
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--lr", type=float, default=5.0e-2)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=192)
    parser.add_argument("--num_loops", type=int, default=2)
    parser.add_argument("--compress_rank", type=int, default=24)
    parser.add_argument("--nvfp4", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    stats = run_cartridge_cli(
        source=args.source,
        out_path=args.out,
        checkpoint=args.checkpoint,
        tokenizer_path=args.tokenizer,
        steps=args.steps,
        lr=args.lr,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        num_loops=args.num_loops,
        compress_rank=args.compress_rank,
        nvfp4=bool(args.nvfp4),
        device_str=args.device,
    )
    print(json.dumps(stats, indent=2), flush=True)
    return stats


if __name__ == "__main__":
    main()
