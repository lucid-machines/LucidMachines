#!/usr/bin/env python3
"""CLI tool to run Junkie v2 -> Junkie v2.1 zero-loss surgical upgrades on CPU or GPU."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lucid_machines.inference import build_junkie_v2_from_checkpoint  # noqa: E402
from lucid_machines.model.junkie_surgery import upgrade_junkie_v2_to_v2_1  # noqa: E402


def _load_calibration_tokens(shard_dir: Path, vocab_size: int, batch_size: int = 2, seq_len: int = 128) -> torch.Tensor:
    shards = sorted(shard_dir.glob("shard_*.bin")) if shard_dir.is_dir() else []
    if shards:
        arr = np.memmap(shards[0], dtype=np.uint16, mode="r")
        need = batch_size * seq_len
        if len(arr) >= need:
            t = torch.from_numpy(np.array(arr[:need], dtype=np.int64)).reshape(batch_size, seq_len)
            return t.clamp(min=0, max=vocab_size - 1)
    gen = torch.Generator(device="cpu").manual_seed(1337)
    return torch.randint(0, vocab_size, (batch_size, seq_len), generator=gen, dtype=torch.long)


def main() -> None:
    parser = argparse.ArgumentParser(description="Upgrade a Junkie v2 checkpoint in-place to Junkie v2.1.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/junkie_v2_1_upgraded/surgery_init.pt"))
    parser.add_argument("--calibration_dir", type=Path, default=Path("data/junkie_reasoning_2026"))
    parser.add_argument("--split_factor", type=int, default=4)
    parser.add_argument("--symmetry_noise", type=float, default=1e-4)
    parser.add_argument("--recycle_fraction", type=float, default=0.10)
    parser.add_argument("--recycle_noise", type=float, default=1e-3)
    parser.add_argument("--use_swiglu", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--swiglu_up_noise", type=float, default=1e-4)
    parser.add_argument("--use_delta_rule", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--coda_sdpa_alpha", type=float, default=0.25)
    parser.add_argument("--per_token_halting", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    try:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    except Exception:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    model = build_junkie_v2_from_checkpoint(ckpt, device=device, low_cpu_mem=True)
    cal_ids = _load_calibration_tokens(args.calibration_dir, model.vocab_size)
    upgraded, report = upgrade_junkie_v2_to_v2_1(
        model,
        calibration_ids=cal_ids,
        split_factor=args.split_factor,
        symmetry_noise=args.symmetry_noise,
        recycle_fraction=args.recycle_fraction,
        recycle_noise=args.recycle_noise,
        use_swiglu=args.use_swiglu,
        swiglu_up_noise=args.swiglu_up_noise,
        use_delta_rule=args.use_delta_rule,
        coda_sdpa_alpha=args.coda_sdpa_alpha,
        per_token_halting=args.per_token_halting,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.output.with_suffix(".pt.tmp")
    torch.save(
        {
            "model_state_dict": upgraded.state_dict(),
            "model_config": dict(upgraded.config.__dict__),
            "surgery_report": report,
        },
        tmp_out,
    )
    tmp_out.replace(args.output)
    print(f"Saved Junkie v2.1 upgraded checkpoint to: {args.output}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
