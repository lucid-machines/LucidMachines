#!/usr/bin/env python3
"""Measure routed MoE expert vs Dense FFN input activation singular-value spectra.

Reproduces benchmarks/aksa_activation_spectra.json (Section 2 of Aksa paper):
trains a 6L/8E VanillaMixtralMoE (top-2, d=256) and an otherwise identical
6L dense (E=1, top-1, d=256) model for 100 steps on FineWeb-Edu, then collects
centered gate_proj input activations over 16 batches and computes mean top-4
energy fraction, top-16 energy fraction, and effective rank exp(H).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from benchmark_optimizer_lr_sweep import VanillaMixtralMoE  # noqa: E402
from heal_and_grpo_junkie_v2_1 import _DomainBalancedShardSampler  # noqa: E402

from lucid_machines.optim import Aksa  # noqa: E402


def measure_spectra(
    model: VanillaMixtralMoE,
    sampler: _DomainBalancedShardSampler,
    device: torch.device,
    *,
    steps: int = 100,
    eval_batches: int = 16,
    batch_size: int = 4,
    vocab_size: int = 32000,
    seed: int = 42,
) -> dict[str, float | int]:
    torch.manual_seed(seed)
    opt = Aksa(
        model,
        lr=2e-3,
        rank=16,
        num_steer_dirs=4,
        tail_scale=0.5,
        use_muon=False,
        use_8bit_base=False,
        require_experts=False,
    )
    for _ in range(steps):
        xb, yb = sampler.sample_batch(batch_size, device)
        opt.zero_grad(set_to_none=True)
        h = model.token_embed(xb)
        for lyr in model.layers:
            h = lyr(h)
        h = model.final_norm(h)
        loss = torch.nn.functional.cross_entropy(model.final_head(h).reshape(-1, vocab_size), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    acts: dict[str, list[torch.Tensor]] = {}
    hooks = []
    for name, mod in model.named_modules():
        if name.endswith("gate_proj"):
            def _make(n: str):
                def _hk(_m, inp):
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    if x.shape[0] > 0:
                        acts.setdefault(n, []).append(x.cpu())
                return _hk
            hooks.append(mod.register_forward_pre_hook(_make(name)))

    model.eval()
    with torch.no_grad():
        for _ in range(eval_batches):
            xb, _ = sampler.sample_batch(batch_size, device)
            h = model.token_embed(xb)
            for lyr in model.layers:
                h = lyr(h)
    for hk in hooks:
        hk.remove()

    top4, top16, eranks = [], [], []
    for xs in acts.values():
        X = torch.cat(xs, dim=0)
        X = X - X.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(X)
        e = s.pow(2)
        tot = e.sum().clamp_min(1e-12)
        p = e / tot
        top4.append(float(e[:4].sum() / tot))
        top16.append(float(e[:16].sum() / tot))
        eranks.append(float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum())))

    return {
        "n_modules": len(top4),
        "top4_energy_mean": round(sum(top4) / len(top4), 4),
        "top16_energy_mean": round(sum(top16) / len(top16), 4),
        "effective_rank_mean": round(sum(eranks) / len(eranks), 2),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--shard_dirs", nargs="+", default=["data/junkie_v2_shards/junkie_stage1"])
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--eval_batches", type=int, default=16)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--num_layers", type=int, default=6)
    p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--num_experts", type=int, default=8)
    p.add_argument("--vocab_size", type=int, default=32000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, default=Path("benchmarks/aksa_activation_spectra.json"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sampler = _DomainBalancedShardSampler(
        args.shard_dirs,
        seq_len=args.seq_len,
        vocab_size=args.vocab_size,
        seed=args.seed,
        allow_synthetic_fallback=False,
    )
    moe = VanillaMixtralMoE(
        vocab_size=args.vocab_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        head_dim=args.hidden_dim // args.num_heads,
        num_experts=args.num_experts,
        top_k=2,
    ).to(device)
    r_moe = measure_spectra(
        moe, sampler, device, steps=args.steps, eval_batches=args.eval_batches,
        batch_size=args.batch_size, vocab_size=args.vocab_size, seed=args.seed,
    )
    del moe
    if device.type == "cuda":
        torch.cuda.empty_cache()

    dense = VanillaMixtralMoE(
        vocab_size=args.vocab_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        head_dim=args.hidden_dim // args.num_heads,
        num_experts=1,
        top_k=1,
    ).to(device)
    r_dense = measure_spectra(
        dense, sampler, device, steps=args.steps, eval_batches=args.eval_batches,
        batch_size=args.batch_size, vocab_size=args.vocab_size, seed=args.seed,
    )
    out = {"moe_6L_8E": r_moe, "dense_6L_1E": r_dense}
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
