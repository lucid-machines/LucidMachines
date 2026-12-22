#!/usr/bin/env python3
"""Zeroed-expert contribution & router health audit for Junkie v5 checkpoints.

Evaluates held-out cross-entropy loss on identical validation sequences with:
  1) routed_expert_scale = 1.0 (full 2.35B MoE)
  2) routed_expert_scale = 0.0 (routed experts zeroed; dense core only)
and logs per-layer MoE routing entropy, active/dead expert counts, and max load share.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from lucid_machines.inference import build_junkie_v2_from_checkpoint
from lucid_machines.kernels.dispatcher import set_turbo_mode


def _load_val_batches(shard_path: Path, *, num_batches: int, batch_size: int, seq_len: int) -> list[torch.Tensor]:
    arr = np.memmap(shard_path, dtype=np.uint16, mode="r")
    needed = num_batches * batch_size * (seq_len + 1)
    # Take from the tail of the shard so we test held-out tail tokens
    start = max(0, len(arr) - needed)
    flat = torch.from_numpy(np.array(arr[start : start + needed], dtype=np.int64))
    seqs = flat.view(num_batches, batch_size, seq_len + 1)
    return [seqs[i] for i in range(num_batches)]


def _evaluate_scale(
    model: torch.nn.Module,
    batches: list[torch.Tensor],
    *,
    scale: float,
    device: torch.device,
    collect_router: bool = False,
) -> dict[str, Any]:
    if hasattr(model, "set_routed_expert_scale"):
        model.set_routed_expert_scale(scale)

    moe_layers: list[tuple[str, torch.nn.Module]] = []
    router_counts: dict[str, torch.Tensor] = {}
    hooks = []

    if collect_router:
        for name, mod in model.named_modules():
            if hasattr(mod, "router") and hasattr(mod, "num_experts"):
                moe_layers.append((name, mod))
                router_counts[name] = torch.zeros(int(mod.num_experts), dtype=torch.long)

                def _make_hook(lname: str, n_exp: int, top_k: int):
                    def _hook(_m, _inp, out):
                        logits = out[0] if isinstance(out, tuple) else out
                        if isinstance(logits, torch.Tensor) and logits.shape[-1] == n_exp:
                            idx = torch.topk(logits.detach().float(), k=min(top_k, n_exp), dim=-1).indices.reshape(-1)
                            binc = torch.bincount(idx.cpu(), minlength=n_exp)
                            router_counts[lname] += binc
                    return _hook

                top_k = int(getattr(mod, "top_k", 2))
                hooks.append(mod.router.register_forward_hook(_make_hook(name, int(mod.num_experts), top_k)))

    total_nll = 0.0
    total_tokens = 0
    t0 = time.perf_counter()
    with torch.inference_mode():
        for seq in batches:
            inp = seq[:, :-1].to(device, non_blocking=True)
            tgt = seq[:, 1:].to(device, non_blocking=True)
            out = model(inp)
            logits = out.logits if hasattr(out, "logits") else (out[0] if isinstance(out, tuple) else out)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                tgt.reshape(-1),
                reduction="sum",
            )
            total_nll += float(loss.item())
            total_tokens += int(tgt.numel())

    for h in hooks:
        h.remove()

    mean_nll = total_nll / max(1, total_tokens)
    res: dict[str, Any] = {
        "routed_expert_scale": scale,
        "mean_loss": round(mean_nll, 5),
        "ppl": round(math.exp(min(mean_nll, 20.0)), 3),
        "tokens_evaluated": total_tokens,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    if collect_router and router_counts:
        per_layer = {}
        total_exp = 0
        total_dead = 0
        entropies = []
        max_shares = []
        for lname, cnt in router_counts.items():
            n_exp = int(cnt.numel())
            s = int(cnt.sum().item())
            dead = int((cnt == 0).sum().item())
            total_exp += n_exp
            total_dead += dead
            if s > 0:
                p = cnt.float() / float(s)
                nz = p[p > 0]
                ent = float(-(nz * nz.log()).sum().item())
                norm_ent = ent / max(1e-9, math.log(n_exp))
                max_share = float(p.max().item())
            else:
                norm_ent = 0.0
                max_share = 0.0
            entropies.append(norm_ent)
            max_shares.append(max_share)
            per_layer[lname] = {
                "num_experts": n_exp,
                "active_experts": n_exp - dead,
                "dead_experts": dead,
                "norm_entropy": round(norm_ent, 4),
                "max_load_share": round(max_share, 4),
                "uniform_share": round(1.0 / max(1, n_exp), 4),
            }
        res["router_summary"] = {
            "num_moe_layers": len(router_counts),
            "total_experts": total_exp,
            "active_experts": total_exp - total_dead,
            "dead_experts": total_dead,
            "dead_pct": round(100.0 * total_dead / max(1, total_exp), 2),
            "mean_norm_entropy": round(sum(entropies) / max(1, len(entropies)), 4),
            "mean_max_load_share": round(sum(max_shares) / max(1, len(max_shares)), 4),
        }
        res["per_layer_router"] = per_layer

    return res


def audit_checkpoint(ckpt_path: Path, batches: list[torch.Tensor], device: torch.device) -> dict[str, Any]:
    print(f"=== Auditing {ckpt_path} ===", flush=True)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model = build_junkie_v2_from_checkpoint(ckpt, device=device, dtype=torch.bfloat16, low_cpu_mem=True)
    model.eval()
    del ckpt

    full_res = _evaluate_scale(model, batches, scale=1.0, device=device, collect_router=True)
    zero_res = _evaluate_scale(model, batches, scale=0.0, device=device, collect_router=False)
    delta = round(full_res["mean_loss"] - zero_res["mean_loss"], 5)

    print(
        f"  full (scale=1.0): loss={full_res['mean_loss']:.5f} (ppl={full_res['ppl']:.2f})\n"
        f"  zero (scale=0.0): loss={zero_res['mean_loss']:.5f} (ppl={zero_res['ppl']:.2f})\n"
        f"  delta (full - zero): {delta:+.5f} nats "
        f"({'EXPERTS HELP' if delta < 0 else 'EXPERTS HURT/NO-OP'})",
        flush=True,
    )
    if "router_summary" in full_res:
        rs = full_res["router_summary"]
        print(
            f"  router: {rs['active_experts']}/{rs['total_experts']} active "
            f"({rs['dead_pct']}% dead), norm_entropy={rs['mean_norm_entropy']}, "
            f"max_share={rs['mean_max_load_share']}",
            flush=True,
        )

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "checkpoint": str(ckpt_path).replace("\\", "/"),
        "full_experts_1_0": full_res,
        "zeroed_experts_0_0": zero_res,
        "delta_full_minus_zero_nats": delta,
        "experts_improve_loss": bool(delta < 0.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=[
            "checkpoints/junkie_v5_usable_cpt/healed_best.pt",
            "checkpoints/junkie_v5_usable_rlvr/junkie_v4_best.pt",
        ],
    )
    parser.add_argument(
        "--shard",
        default="data/junkie_v2_shards/junkie_knowledge_2026/shard_0005.bin",
    )
    parser.add_argument("--batches", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--out_json", default="benchmarks/junkie_v5_expert_contribution_audit.json")
    args = parser.parse_args()

    set_turbo_mode(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shard_p = Path(args.shard)
    batches = _load_val_batches(shard_p, num_batches=args.batches, batch_size=args.batch_size, seq_len=args.seq_len)

    report: dict[str, Any] = {
        "shard": str(shard_p).replace("\\", "/"),
        "tokens_per_eval": args.batches * args.batch_size * args.seq_len,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "results": [],
    }
    for ckpt in args.checkpoints:
        p = Path(ckpt)
        if not p.is_file():
            print(f"[skip] missing {p}")
            continue
        report["results"].append(audit_checkpoint(p, batches, device))

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
