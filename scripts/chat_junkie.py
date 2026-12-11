#!/usr/bin/env python3
"""Interactive REPL & single-shot chat CLI for Junkie checkpoints + Memory-CPU + TIR."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Optional

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from heal_and_grpo_junkie_v2_1 import _pack_frozen_experts_nvfp4  # noqa: E402

from lucid_machines.chat import JunkieChatSession  # noqa: E402
from lucid_machines.data import load_tokenizer  # noqa: E402
from lucid_machines.inference import build_junkie_v2_from_checkpoint  # noqa: E402
from lucid_machines.kernels.dispatcher import set_turbo_mode  # noqa: E402
from lucid_machines.model.engram_memory import DeltaNetMemoryCartridge, HashEngramMemory  # noqa: E402
from lucid_machines.model.memory_cpu import DeltaNetCartridgeBank  # noqa: E402
from lucid_machines.runtime.capabilities import PrecisionCapabilities  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Junkie multi-turn chat CLI.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer_path", type=Path, default=Path("triune_tokenizer.json"))
    parser.add_argument("--memory_dir", type=Path, default=None)
    parser.add_argument("--cartridge_bank", type=Path, default=None)
    parser.add_argument("--nvfp4", action="store_true")
    parser.add_argument("--calm_logit_fusion", action="store_true")
    parser.add_argument("--calm_fusion_max_lambda", type=float, default=0.35)
    parser.add_argument("--memory_alpha", type=float, default=0.12)
    parser.add_argument("--use_tir", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num_loops", type=int, default=4)
    parser.add_argument("--adaptive_calm", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.15)
    parser.add_argument("--system_prompt", type=str, default=None)
    parser.add_argument("--prompt", type=str, default=None, help="Optional single-shot prompt (skips REPL)")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if device.type == "cuda":
        set_turbo_mode(True)
    caps = PrecisionCapabilities.detect(device)
    load_dtype = torch.bfloat16 if (device.type == "cuda" and caps.bf16_supported) else torch.float32

    try:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_junkie_v2_from_checkpoint(
        ckpt,
        device=(torch.device("cpu") if (args.nvfp4 and device.type == "cuda") else device),
        dtype=load_dtype,
        low_cpu_mem=True,
    )
    del ckpt
    gc.collect()
    if args.nvfp4 and device.type == "cuda":
        _pack_frozen_experts_nvfp4(model, device, max_trainable_plastic=0)
    model = model.to(device).eval()

    tok = load_tokenizer(args.tokenizer_path)
    mem: Optional[HashEngramMemory] = None
    cart: Optional[DeltaNetMemoryCartridge] = None
    bank: Optional[DeltaNetCartridgeBank] = None
    if args.memory_dir is not None and (Path(args.memory_dir) / "memory_meta.json").is_file():
        mem = HashEngramMemory.load(args.memory_dir)
        if (Path(args.memory_dir) / "cartridge.pt").is_file():
            cart = DeltaNetMemoryCartridge.load(Path(args.memory_dir) / "cartridge.pt")
    if args.cartridge_bank is not None and (Path(args.cartridge_bank) / "bank_meta.json").is_file():
        bank = DeltaNetCartridgeBank.load(args.cartridge_bank)

    kwargs = dict(
        device=device,
        memory=mem,
        cartridge=cart,
        cartridge_bank=bank,
        memory_alpha=float(args.memory_alpha),
        enable_calm_logit_fusion=bool(args.calm_logit_fusion),
        calm_fusion_max_lambda=float(args.calm_fusion_max_lambda),
        use_tir=bool(args.use_tir),
        num_loops=int(args.num_loops),
        adaptive_calm=bool(args.adaptive_calm),
    )
    if args.system_prompt is not None:
        kwargs["system_prompt"] = args.system_prompt
    session = JunkieChatSession(model, tok, **kwargs)

    if args.prompt is not None:
        res = session.reply(
            args.prompt,
            max_new_tokens=int(args.max_new_tokens),
            temperature=float(args.temperature),
            top_p=float(args.top_p),
            repetition_penalty=float(args.repetition_penalty),
        )
        print(res["reply"])
        return

    print("Junkie Chat REPL ready. Commands: /reset, /loops N, /tir on|off, /calm on|off, /history, /quit", flush=True)
    while True:
        try:
            line = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line == "/reset":
            session.reset()
            print("[History cleared]")
            continue
        if line == "/history":
            for m in session.history:
                print(f"{m['role']}: {m['content']}")
            continue
        if line.startswith("/loops "):
            try:
                session.num_loops = max(1, int(line.split(None, 1)[1]))
                print(f"[num_loops={session.num_loops}]")
            except Exception:
                print("[Usage: /loops 2|3|4]")
            continue
        if line.startswith("/tir "):
            session.use_tir = line.split(None, 1)[1].strip().lower() in ("on", "true", "1")
            print(f"[use_tir={session.use_tir}]")
            continue
        if line.startswith("/calm "):
            session.adaptive_calm = line.split(None, 1)[1].strip().lower() in ("on", "true", "1")
            print(f"[adaptive_calm={session.adaptive_calm}]")
            continue

        res = session.reply(
            line,
            max_new_tokens=int(args.max_new_tokens),
            temperature=float(args.temperature),
            top_p=float(args.top_p),
            repetition_penalty=float(args.repetition_penalty),
        )
        print(f"Junkie> {res['reply']}")


if __name__ == "__main__":
    main()
