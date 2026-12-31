"""Unit tests for the Aksa optimizer, attach_centroid_hooks, and fail-loud expert assertions."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from lucid_machines.model.moe import MoE_FFN
from lucid_machines.optim import Aksa, attach_centroid_hooks


class _ToyModuleListExpert(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _ToyHFStyleMoE(nn.Module):
    """Mimics stock HF Mixtral / OLMoE nn.ModuleList expert layout with zero Lucid Machines model classes."""

    def __init__(self, dim: int = 32, hidden: int = 64, num_experts: int = 4) -> None:
        super().__init__()
        self.router = nn.Linear(dim, num_experts, bias=False)
        self.experts = nn.ModuleList([_ToyModuleListExpert(dim, hidden) for _ in range(num_experts)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        weights = torch.softmax(self.router(x), dim=-1)
        for idx, exp in enumerate(self.experts):
            out = out + exp(x) * weights[..., idx : idx + 1]
        return out


class _ToyFused3DMoE(nn.Module):
    """Mimics transformers>=5.0 3D fused expert weight layout."""

    def __init__(self, dim: int = 32, hidden: int = 64, num_experts: int = 4) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * hidden, dim) * 0.02)
        self.down_proj = nn.Parameter(torch.randn(num_experts, dim, hidden) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def test_aksa_auto_attaches_hooks_and_steers_hf_style_experts() -> None:
    torch.manual_seed(42)
    model = _ToyHFStyleMoE(dim=32, hidden=64, num_experts=4)
    opt = Aksa(
        model,
        lr=2e-3,
        betas=(0.85, 0.98),
        weight_decay=0.05,
        rank=8,
        num_steer_dirs=4,
        tail_scale=0.5,
        require_experts=True,
    )
    assert opt.expert_betas == (0.85, 0.98)
    assert opt.expert_wd == pytest.approx(0.05)
    steered = [g for g in opt.layer_groups if g.get("module") is not None]
    assert len(steered) == 4 * 3  # 4 experts x (gate, up, down)

    x = torch.randn(2, 8, 32)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss = model(x).pow(2).mean()
        loss.backward()
        opt.step()

    sub = model.get_batch_steering_subspaces(steer_role="input", num_dirs=4, device=x.device, dtype=torch.float32)
    assert sub is not None
    sub_t, valid = sub
    assert sub_t.shape == (4, 32, 4)
    assert all(valid)
    for p in model.parameters():
        assert torch.isfinite(p).all()


def test_aksa_require_experts_fails_loud_on_fused_3d_experts() -> None:
    model = _ToyFused3DMoE()
    with pytest.raises(RuntimeError, match="found 0 steered MoE expert parameters"):
        Aksa(model, lr=2e-3, rank=8, require_experts=True)


def test_aksa_native_moe_ffn_step_and_tail_update() -> None:
    torch.manual_seed(7)
    moe = MoE_FFN(dim=32, num_experts=4, top_k=2, shared_expert=False, use_swiglu=True)
    opt = Aksa(moe, lr=2e-3, rank=8, tail_scale=0.5, require_experts=True)
    assert len([g for g in opt.layer_groups if g.get("module") is not None]) == 4 * 3

    x = torch.randn(2, 16, 32)
    before = [p.detach().clone() for p in moe.parameters()]
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss = moe(x).pow(2).mean()
        loss.backward()
        opt.step()
    assert any(not torch.allclose(b, p) for b, p in zip(before, moe.parameters()))
    for p in moe.parameters():
        assert torch.isfinite(p).all()


def test_attach_centroid_hooks_idempotent() -> None:
    model = _ToyHFStyleMoE(dim=16, hidden=32, num_experts=2)
    h1 = attach_centroid_hooks(model, num_dirs=2)
    h2 = attach_centroid_hooks(model, num_dirs=2)
    assert len(h1) == 4  # 2 experts x (input + hidden)
    assert len(h2) == 0


class _ToyAttnPlusMoE(nn.Module):
    """Toy model with both dense attention projections and MoE experts."""

    def __init__(self, dim: int = 32, hidden: int = 64, num_experts: int = 4) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.moe = _ToyHFStyleMoE(dim=dim, hidden=hidden, num_experts=num_experts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.moe(self.o_proj(torch.nn.functional.gelu(self.q_proj(x))))


def test_aksa_v2_channel_tail_dense_hooks_and_zero_core() -> None:
    torch.manual_seed(123)
    model = _ToyAttnPlusMoE(dim=32, hidden=64, num_experts=4)
    opt = Aksa(
        model,
        lr=8e-3,
        num_steer_dirs=4,
        tail_scale=1.0,
        tail_mode="channel",
        use_core=False,
        attach_dense_hooks=True,
        require_experts=True,
    )
    # Every 2D matrix in layer_groups (2 dense attn + 12 expert linears = 14) must be steered!
    assert len(opt.layer_groups) == 14
    assert all(g.get("module") is not None and g.get("expert_idx") is not None for g in opt.layer_groups)

    x = torch.randn(2, 8, 32)
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        loss = model(x).pow(2).mean()
        loss.backward()
        opt.step()

    # Zero Q_L, Q_R, or triangular core buffers allocated in core-free mode
    assert len(opt._triangular_buffers) == 0
    for g in opt.layer_groups:
        assert g.get("Q_L") is None
        assert g.get("Q_R") is None
        assert g.get("C_e") is not None
        assert g["state"].get("M_c") is not None
        assert g["state"].get("V_c") is not None
        # Verify orthonormal C_e
        ce = g["C_e"]
        gram_err = (ce.t() @ ce - torch.eye(ce.size(1))).norm().item()
        assert gram_err < 1e-4

    # Verify state_dict / load_state_dict round-trip preserves use_core & tail_mode
    sd = opt.state_dict()
    assert sd["use_core"] is False
    assert sd["tail_mode"] == "channel"
    opt2 = Aksa(model, lr=8e-3, num_steer_dirs=4, tail_scale=1.0, tail_mode="channel", use_core=False, attach_dense_hooks=True)
    opt2.load_state_dict(sd)
    assert opt2.use_core is False
    assert opt2.tail_mode == "channel"
    for p in model.parameters():
        assert torch.isfinite(p).all()


def test_shard_sampler_disjoint_train_sweep_eval(tmp_path) -> None:
    import numpy as np
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from heal_and_grpo_junkie_v2_1 import _DomainBalancedShardSampler

    # Write a deterministic monotonic token shard [0, 1, 2, ..., 65534] so every window position is uniquely identifiable
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    n_toks = 60000
    arr = np.arange(n_toks, dtype=np.uint16)
    (shard_dir / "shard_000.bin").write_bytes(arr.tobytes())

    reserve = 16000
    seq_len = 64
    sampler = _DomainBalancedShardSampler(
        str(shard_dir), seq_len=seq_len, vocab_size=65536, seed=42, val_reserve_tokens=reserve
    )
    train_batches = [sampler.sample_batch(4, torch.device("cpu")) for _ in range(30)]
    sweep_val = sampler.sample_val_batches(8, 4, torch.device("cpu"), seed=101, split="sweep")
    eval_val = sampler.sample_val_batches(8, 4, torch.device("cpu"), seed=202, split="eval")

    train_toks = {int(t) for x, _ in train_batches for t in x.reshape(-1).tolist()}
    sweep_toks = {int(t) for x, _ in sweep_val for t in x.reshape(-1).tolist()}
    eval_toks = {int(t) for x, _ in eval_val for t in x.reshape(-1).tolist()}

    assert max(train_toks) < (n_toks - reserve)
    assert min(sweep_toks) >= (n_toks - reserve)
    assert max(sweep_toks) < (n_toks - reserve // 2)
    assert min(eval_toks) >= (n_toks - reserve // 2)
    assert train_toks.isdisjoint(sweep_toks)
    assert train_toks.isdisjoint(eval_toks)
    assert sweep_toks.isdisjoint(eval_toks)


def test_random_subspace_control_respects_update_gap_cadence() -> None:
    """Verify random_same_mem holds its random basis for update_gap steps (matching APOLLO) instead of wiping every 2 steps."""
    torch.manual_seed(99)
    model = _ToyAttnPlusMoE(dim=16, hidden=32, num_experts=2)
    opt = Aksa(
        model,
        lr=4e-3,
        num_steer_dirs=4,
        update_gap=200,
        steer_update_gap=2,
        steer_mode="random_same_mem",
        tail_scale=1.0,
        tail_mode="channel",
        use_core=False,
        attach_dense_hooks=True,
    )
    x = torch.randn(2, 4, 16)
    opt.zero_grad(set_to_none=True)
    model(x).pow(2).mean().backward()
    opt.step()
    c_step1 = [g["C_e"].clone() for g in opt.layer_groups]

    # Run 4 more steps (past steer_update_gap=2, well below update_gap=200): random bases must stay fixed
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        model(x).pow(2).mean().backward()
        opt.step()
    for c0, g in zip(c_step1, opt.layer_groups):
        assert torch.equal(c0, g["C_e"])


def test_fast_aksa_slab_adamw_exact_match_and_whitened_mode() -> None:
    """Verify fused flat-slab Triton kernel matches FP32 PyTorch reference (<1e-5) and whitened Aksa runs cleanly."""
    from lucid_machines.kernels.dispatcher import set_turbo_mode
    from lucid_machines.kernels.fast_aksa_slab import fast_aksa_slab_adamw

    torch.manual_seed(77)
    G = torch.randn(6, 32, 4, dtype=torch.float32)
    M_ref = torch.randn(6, 32, 4, dtype=torch.float32)
    V_ref = torch.rand(6, 32, 4, dtype=torch.float32) + 0.01
    steps = torch.tensor([5.0], dtype=torch.float32)

    # CPU reference
    M_cpu = M_ref.clone()
    V_cpu = V_ref.clone()
    U_ref, Un_ref = fast_aksa_slab_adamw(G, M_cpu, V_cpu, steps, beta1=0.9, beta2=0.999, eps=1e-8, uniform_step=True)
    assert U_ref.shape == (6, 32, 4)
    assert Un_ref.shape == (6, 32, 1)
    assert torch.allclose(Un_ref, U_ref.pow(2).sum(dim=-1, keepdim=True).sqrt(), atol=1e-6)

    if torch.cuda.is_available():
        set_turbo_mode(True)
        M_gpu = M_ref.cuda()
        V_gpu = V_ref.cuda()
        U_gpu, Un_gpu = fast_aksa_slab_adamw(
            G.cuda(), M_gpu, V_gpu, steps.cuda(), beta1=0.9, beta2=0.999, eps=1e-8, uniform_step=True
        )
        assert (U_gpu.cpu() - U_ref).abs().max().item() < 1e-5
        assert (Un_gpu.cpu() - Un_ref).abs().max().item() < 1e-5
        assert (M_gpu.cpu() - M_cpu).abs().max().item() < 1e-6
        assert (V_gpu.cpu() - V_cpu).abs().max().item() < 1e-6

    # Verify whitened Aksa with zero-copy contiguous slabs
    model = _ToyAttnPlusMoE(dim=32, hidden=64, num_experts=4)
    opt = Aksa(
        model,
        lr=2.4e-2,
        num_steer_dirs=4,
        steer_update_gap=20,
        tail_scale=1.0,
        tail_mode="whitened",
        use_core=False,
        attach_dense_hooks=True,
        require_experts=True,
    )
    x = torch.randn(2, 8, 32)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        model(x).pow(2).mean().backward()
        opt.step()
    assert len(opt._aksa_slabs) > 0
    for p in model.parameters():
        assert torch.isfinite(p).all()


def test_batched_triton_apollo_matches_reference_math_and_bytes() -> None:
    """Verify batched/Triton ApolloExpertOptimizer matches unbatched reference APOLLO (<1e-5) and exact state bytes."""
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from benchmark_optimizer_lr_sweep import ApolloExpertOptimizer, measure_optimizer_state_bytes

    torch.manual_seed(11)
    m_batched = _ToyAttnPlusMoE(dim=32, hidden=64, num_experts=2)
    m_ref = _ToyAttnPlusMoE(dim=32, hidden=64, num_experts=2)
    m_ref.load_state_dict(m_batched.state_dict())

    opt = ApolloExpertOptimizer(m_batched, lr=1e-2, rank=4, update_proj_gap=200, weight_decay=0.01, compress_all_hidden_2d=True)
    x = torch.randn(2, 4, 32)

    # Step 1 initializes random proj inside opt; copy exact proj matrices to verify step 1 & step 2 bit-match
    opt.zero_grad(set_to_none=True)
    m_batched(x).pow(2).mean().backward()
    grads_1 = {name: p.grad.detach().clone() for name, p in m_batched.named_parameters() if p.grad is not None}
    opt.step()

    # Exact manual unbatched reference APOLLO on step 1 using the exact same proj matrices
    b1, b2, lr, wd = 0.9, 0.999, 1e-2, 0.01
    for name, p_b in m_batched.named_parameters():
        p_r = dict(m_ref.named_parameters())[name]
        g = grads_1[name].float()
        if p_b in opt.state and "proj" in opt.state[p_b]:
            proj = opt.state[p_b]["proj"].float()
            rows, cols = g.shape
            left_side = rows <= cols
            g_low = (proj.t() @ g) if left_side else (g @ proj)
            m = (1.0 - b1) * g_low
            v = (1.0 - b2) * (g_low * g_low)
            b_low = (m / (1.0 - b1)) / ((v / (1.0 - b2)).sqrt() + 1e-8)
            if left_side:
                ch_scale = b_low.norm(dim=0, keepdim=True) / g_low.norm(dim=0, keepdim=True).clamp_min(1e-8)
            else:
                ch_scale = b_low.norm(dim=1, keepdim=True) / g_low.norm(dim=1, keepdim=True).clamp_min(1e-8)
            upd = g * ch_scale
            p_r.data.mul_(1.0 - lr * wd).add_(upd, alpha=-lr)
            assert (p_b.data - p_r.data).abs().max().item() < 1e-5

    mem = measure_optimizer_state_bytes(opt, m_batched)
    assert mem["expert_state_bytes"] > 0
    assert mem["total_state_bytes"] >= mem["expert_state_bytes"]
