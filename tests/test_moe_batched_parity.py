"""Unit test for MoE batched BMM vs sequential execution parity.

Verifies:
1. Exact mathematical equivalence in forward outputs between sequential expert loop and batched BMM.
2. Non-zero biases on linear layers (b1 and b2) are preserved and correctly added.
3. Gradient equivalence (backward pass) on inputs, weights, and biases.
4. Seamless fallback when biases are None.
"""

import copy

import pytest
import torch
import torch.nn as nn

from lucid_machines.model.moe import MoE_FFN


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU testing")
def test_moe_batched_parity_with_biases():
    device = torch.device("cuda:0")
    torch.manual_seed(42)

    dim = 64
    num_experts = 4
    top_k = 2
    B, T = 2, 8

    # 1. Instantiate model with standard nn.Linear experts (which have bias=True)
    moe_batched = MoE_FFN(dim=dim, num_experts=num_experts, top_k=top_k, shared_expert=False).to(
        device=device, dtype=torch.float32
    )
    # Ensure biases are non-zero
    for e in moe_batched.experts:
        nn.init.uniform_(e[0].bias, 0.1, 1.0)
        nn.init.uniform_(e[2].bias, 0.1, 1.0)

    # 2. Deepcopy to create an identical model forced to run sequential path
    moe_seq = copy.deepcopy(moe_batched)

    # Inputs with requires_grad=True
    x_batched = torch.randn(B, T, dim, device=device, dtype=torch.float32, requires_grad=True)
    x_seq = x_batched.clone().detach().requires_grad_(True)

    # Forward batched
    moe_batched.train()
    out_batched = moe_batched(x_batched, update_stats=False)

    # Forward sequential: monkeypatch can_batch_bmm check by setting use_fp4 temporarily or patching
    moe_seq.train()
    # Force sequential path
    orig_modules = moe_seq.experts
    try:
        # Setting use_fp4 = True on moe_seq triggers the sequential fallback path without changing linear dtypes
        moe_seq.use_fp4 = True
        out_seq = moe_seq(x_seq, update_stats=False)
    finally:
        moe_seq.use_fp4 = False

    # Check forward output parity
    forward_diff = (out_batched - out_seq).abs().max().item()
    assert forward_diff < 1e-4, f"Forward outputs differ by {forward_diff:.2e}"

    # Backward parity
    loss_batched = out_batched.sum()
    loss_batched.backward()

    loss_seq = out_seq.sum()
    loss_seq.backward()

    # Check input gradients
    x_grad_diff = (x_batched.grad - x_seq.grad).abs().max().item()
    assert x_grad_diff < 1e-4, f"Input gradients differ by {x_grad_diff:.2e}"

    # Check weight and bias gradients for each expert
    for e_idx in range(num_experts):
        w1_diff = (moe_batched.experts[e_idx][0].weight.grad - moe_seq.experts[e_idx][0].weight.grad).abs().max().item()
        b1_diff = (moe_batched.experts[e_idx][0].bias.grad - moe_seq.experts[e_idx][0].bias.grad).abs().max().item()
        w2_diff = (moe_batched.experts[e_idx][2].weight.grad - moe_seq.experts[e_idx][2].weight.grad).abs().max().item()
        b2_diff = (moe_batched.experts[e_idx][2].bias.grad - moe_seq.experts[e_idx][2].bias.grad).abs().max().item()

        assert w1_diff < 1e-4, f"Expert {e_idx} W1 grad diff {w1_diff:.2e}"
        assert b1_diff < 1e-4, f"Expert {e_idx} b1 grad diff {b1_diff:.2e}"
        assert w2_diff < 1e-4, f"Expert {e_idx} W2 grad diff {w2_diff:.2e}"
        assert b2_diff < 1e-4, f"Expert {e_idx} b2 grad diff {b2_diff:.2e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU testing")
def test_moe_batched_parity_bias_none():
    device = torch.device("cuda:0")
    torch.manual_seed(42)

    dim = 64
    num_experts = 4
    top_k = 2
    B, T = 2, 8

    # Model with bias=None
    moe_batched = MoE_FFN(dim=dim, num_experts=num_experts, top_k=top_k, shared_expert=False).to(
        device=device, dtype=torch.float32
    )
    for e in moe_batched.experts:
        e[0].bias = None
        e[2].bias = None

    moe_seq = copy.deepcopy(moe_batched)

    x_batched = torch.randn(B, T, dim, device=device, dtype=torch.float32, requires_grad=True)
    x_seq = x_batched.clone().detach().requires_grad_(True)

    moe_batched.train()
    out_batched = moe_batched(x_batched, update_stats=False)

    moe_seq.train()
    moe_seq.use_fp4 = True
    out_seq = moe_seq(x_seq, update_stats=False)

    forward_diff = (out_batched - out_seq).abs().max().item()
    assert forward_diff < 1e-4, f"Forward outputs differ by {forward_diff:.2e} when bias=None"

    loss_batched = out_batched.sum()
    loss_batched.backward()

    loss_seq = out_seq.sum()
    loss_seq.backward()

    x_grad_diff = (x_batched.grad - x_seq.grad).abs().max().item()
    assert x_grad_diff < 1e-4, f"Input gradients differ by {x_grad_diff:.2e} when bias=None"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU testing")
def test_moe_mixed_bias_fallback():
    """Verifies that mixed bias configurations across experts safely fall back to sequential loop."""
    device = torch.device("cuda:0")
    torch.manual_seed(42)

    dim = 64
    num_experts = 4
    top_k = 2
    B, T = 2, 8

    # Create MoE where expert 0 has no bias but expert 1-3 have biases
    moe = MoE_FFN(dim=dim, num_experts=num_experts, top_k=top_k, shared_expert=False).to(
        device=device, dtype=torch.float32
    )
    moe.experts[0][0].bias = None

    x = torch.randn(B, T, dim, device=device, dtype=torch.float32, requires_grad=True)
    moe.train()
    out = moe(x, update_stats=False)
    assert out.shape == (B, T, dim)

    loss = out.sum()
    loss.backward()
    assert x.grad is not None
    assert moe.experts[1][0].bias.grad is not None
    print("✅ MoE mixed bias fallback handled cleanly!")


def test_swiglu_moe_vectorized_dispatch_capacity_and_subspace_parity():
    """Verifies SwiGLU vectorized training dispatch matches per-(k,e) capacity, gradients, and subspace updates."""
    import math

    import torch.nn.functional as F

    from lucid_machines.model.moe import MOE_CAPACITY_MULTIPLIER

    torch.manual_seed(17)
    dim = 32
    num_experts = 8
    top_k = 2
    B, T = 2, 16  # N_tok=32 -> capacity = ceil(32 / 8 * 1.25) = 5 (< N_tok, exercises dropping)

    moe = MoE_FFN(
        dim=dim,
        num_experts=num_experts,
        top_k=top_k,
        shared_expert=False,
        use_swiglu=True,
    ).to(dtype=torch.float32)
    # Bias router so expert 0 receives well over capacity=5 tokens
    with torch.no_grad():
        moe.router.weight.mul_(0.05)
        moe.router.bias.zero_()
        moe.router.bias[0] = 4.0
        moe.router.bias[1] = 2.0

    moe_ref = copy.deepcopy(moe)

    x = torch.randn(B, T, dim, dtype=torch.float32, requires_grad=True)
    x_ref = x.clone().detach().requires_grad_(True)

    moe.train()
    out = moe(x, update_stats=True)
    out.sum().backward()

    # Exact per-(k, e) capacity reference (with no weight/bias updates)
    moe_ref.train()
    N_tok = B * T
    flat_x = x_ref.reshape(N_tok, dim)
    bias_free_logits = moe_ref.router(x_ref)
    biased_logits = bias_free_logits + moe_ref.expert_bias
    temp = (1.0 - moe_ref._global_step.float() / 5000.0).clamp(min=0.1)
    gate_weights = F.softmax(bias_free_logits / temp, dim=-1)
    top_idx, selected_vals = moe_ref._select_top_k(biased_logits, gate_weights)
    flat_idx = top_idx.reshape(N_tok, top_k)
    flat_vals = selected_vals.reshape(N_tok, top_k)

    capacity = int(math.ceil(N_tok / num_experts * MOE_CAPACITY_MULTIPLIER))
    out_ref = torch.zeros_like(flat_x)
    ref_overflow = 0
    ref_accepted_counts = torch.zeros(num_experts, dtype=torch.long)
    ref_accepted_mask = torch.zeros((N_tok, top_k), dtype=torch.bool)
    for k in range(top_k):
        idx_k = flat_idx[:, k]
        val_k = flat_vals[:, k]
        for e in range(num_experts):
            indices = (idx_k == e).nonzero(as_tuple=True)[0]
            if indices.numel() == 0:
                continue
            dropped = indices.numel() - capacity
            if dropped > 0:
                scores = val_k[indices]
                keep = torch.argsort(scores, descending=True, stable=True)[:capacity]
                ref_overflow += dropped
                indices = indices[keep]
            ref_accepted_counts[e] += indices.numel()
            ref_accepted_mask[indices, k] = True
            y_e = moe_ref.experts[e](flat_x[indices])
            out_ref = out_ref.index_add(0, indices, y_e * val_k[indices].unsqueeze(-1))
    out_ref = out_ref.reshape(B, T, dim)
    out_ref.sum().backward()

    assert ref_overflow > 0, "Test setup must trigger capacity overflow"
    assert moe.overflow_counter == ref_overflow
    assert torch.equal(moe.last_accepted_counts, ref_accepted_counts)
    assert float((out - out_ref).abs().max().item()) < 1e-5
    assert float((x.grad - x_ref.grad).abs().max().item()) < 1e-5
    for e_idx in range(num_experts):
        for p_a, p_b in zip(moe.experts[e_idx].parameters(), moe_ref.experts[e_idx].parameters()):
            if p_b.grad is None:
                assert p_a.grad is None or float(p_a.grad.abs().max().item()) == 0.0
                continue
            assert p_a.grad is not None
            assert float((p_a.grad - p_b.grad).abs().max().item()) < 1e-5
    assert torch.isfinite(moe.last_input_subspace).all()
    assert torch.isfinite(moe.last_hidden_subspace).all()
    assert float(moe.last_input_subspace.abs().max().item()) > 0.0
    assert float(moe.last_hidden_subspace.abs().max().item()) > 0.0
