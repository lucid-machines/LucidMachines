"""End-to-end verification tests for full-repo kernel, caching, runtime, and API/CLI wiring."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from lucid_machines.api.srsm import SessionRecurrentStateManager
from lucid_machines.data.dynamic_tokenizer import DynamicTokenizer
from lucid_machines.data.tokenizer import load_tokenizer
from lucid_machines.kernels import (
    GGML_Q5_K,
    GGML_Q6_K,
    dispatcher,
    fast_fp8,
    fast_ggml,
    fast_nvfp4,
    fast_rope,
)
from lucid_machines.model import (
    JunkieV2Config,
    JunkieV2Transformer,
    MultiTokenPredictionHead,
)
from lucid_machines.model import fp8 as model_fp8
from lucid_machines.model.adapters import EarlyExitManager, WeightTiedExitProjection
from lucid_machines.model.moe import MoE_FFN
from lucid_machines.model.transmuter import calibrate_transmuted_exits, transmute_hf_to_triune
from lucid_machines.runtime.expert_pager import TieredMoEExpertPager
from lucid_machines.runtime.gguf_loader import _dequantize_ggml_torch_chunk


@pytest.fixture(autouse=True)
def restore_turbo_mode():
    enabled = dispatcher.is_turbo_mode_enabled()
    yield
    if dispatcher.is_turbo_mode_enabled() != enabled:
        dispatcher.set_turbo_mode(enabled)


def _has_cuda_triton() -> bool:
    return torch.cuda.is_available() and dispatcher.is_triton_available()


def _make_q5k_bytes(n: int, k: int, seed: int = 0) -> torch.Tensor:
    assert k % 256 == 0
    g = torch.Generator(device="cpu").manual_seed(seed)
    nb = k // 256
    buf = torch.randint(0, 256, (n, nb, 176), dtype=torch.uint8, generator=g)
    # Keep f16 d and dmin finite and small so dot products don't overflow
    d_bytes = torch.tensor([0x00, 0x20], dtype=torch.uint8)  # ~0.000488
    dmin_bytes = torch.tensor([0x00, 0x1C], dtype=torch.uint8)
    buf[:, :, 0:2] = d_bytes
    buf[:, :, 2:4] = dmin_bytes
    return buf.reshape(n, nb * 176)


def _make_q6k_bytes(n: int, k: int, seed: int = 1) -> torch.Tensor:
    assert k % 256 == 0
    g = torch.Generator(device="cpu").manual_seed(seed)
    nb = k // 256
    buf = torch.randint(0, 256, (n, nb, 210), dtype=torch.uint8, generator=g)
    d_bytes = torch.tensor([0x00, 0x20], dtype=torch.uint8)
    buf[:, :, 208:210] = d_bytes
    return buf.reshape(n, nb * 210)


def _ref_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    half = q.size(-1) // 2
    cos_b = cos.reshape(1, 1, q.size(2), half)
    sin_b = sin.reshape(1, 1, q.size(2), half)
    q1, q2 = q[..., :half], q[..., half:]
    k1, k2 = k[..., :half], k[..., half:]
    out_q = torch.cat([q1 * cos_b - q2 * sin_b, q1 * sin_b + q2 * cos_b], dim=-1)
    out_k = torch.cat([k1 * cos_b - k2 * sin_b, k1 * sin_b + k2 * cos_b], dim=-1)
    return out_q, out_k


@pytest.mark.skipif(not _has_cuda_triton(), reason="CUDA + Triton required")
@pytest.mark.parametrize("ggml_type,maker", [(GGML_Q5_K, _make_q5k_bytes), (GGML_Q6_K, _make_q6k_bytes)])
def test_fast_ggml_q5k_q6k_gemv_and_prefill_parity(ggml_type: int, maker) -> None:
    dispatcher.set_turbo_mode(True)
    n, k = 64, 512
    packed_cpu = maker(n, k)
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16) * 0.05
    layer = fast_ggml.GGMLQuantLinear(
        in_features=k,
        out_features=n,
        ggml_type=ggml_type, bias=True, dtype=torch.bfloat16,
    ).cuda()
    layer.packed_weight.copy_(packed_cpu)
    layer.bias.copy_(bias)
    ref_w = _dequantize_ggml_torch_chunk(
        packed_cpu.cuda().reshape(n * (k // 256), -1), ggml_type, torch.float32
    ).reshape(n, k)
    # Decode GEMV (m <= 8)
    x_dec = torch.randn(1, 3, k, device="cuda", dtype=torch.bfloat16)
    out_dec = layer(x_dec)
    ref_dec = F.linear(x_dec.float(), ref_w, bias.float())
    torch.testing.assert_close(out_dec.float(), ref_dec, rtol=3e-2, atol=2e-2)

    # Prefill path (m > 8)
    x_pre = torch.randn(1, 16, k, device="cuda", dtype=torch.bfloat16)
    out_pre = layer(x_pre)
    # Prefill materializes BF16 weights before GEMM, unlike fused FP32 GEMV.
    ref_pre = F.linear(x_pre, ref_w.to(x_pre.dtype), bias)
    torch.testing.assert_close(out_pre, ref_pre, rtol=0, atol=0)
    ref_fp32 = F.linear(x_pre.float(), ref_w, bias.float())
    torch.testing.assert_close(layer(x_pre.float()), ref_fp32, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not _has_cuda_triton(), reason="CUDA + Triton required")
def test_fast_nvfp4_in_register_hadamard_gemv_parity() -> None:
    dispatcher.set_turbo_mode(True)
    torch.manual_seed(42)
    base = nn.Linear(512, 256, bias=True, device="cuda", dtype=torch.bfloat16)
    layer = fast_nvfp4.NVFP4Linear.from_linear(base, hadamard=True)

    for m in (1, 4):
        x = torch.randn(m, 512, device="cuda", dtype=torch.bfloat16)
        out_fused = layer(x)
        # Reference: explicit fwht_16 + dequantize + linear
        xh = fast_nvfp4.fwht_16(x)
        wq = fast_nvfp4.nvfp4_dequantize(
            layer.packed_weight, layer.scale,
            dtype=torch.float32,
        )
        ref = F.linear(xh.float(), wq, layer.bias.float())
        torch.testing.assert_close(out_fused.float(), ref, rtol=4e-2, atol=4e-2)


@pytest.mark.skipif(not _has_cuda_triton(), reason="CUDA + Triton required")
def test_fast_rope_gqa_and_single_grad_backward() -> None:
    dispatcher.set_turbo_mode(True)
    torch.manual_seed(7)
    B, Hq, Hkv, T, D = 2, 8, 2, 16, 64
    q_ref = torch.randn(B, Hq, T, D, device="cuda", dtype=torch.float32, requires_grad=True)
    k_ref = torch.randn(B, Hkv, T, D, device="cuda", dtype=torch.float32, requires_grad=True)
    q = q_ref.detach().clone().requires_grad_(True)
    k = k_ref.detach().clone().requires_grad_(True)
    cos = torch.randn(T, D // 2, device="cuda", dtype=torch.float32)
    sin = torch.randn(T, D // 2, device="cuda", dtype=torch.float32)

    out_q, out_k = fast_rope(q, k, cos, sin)
    ref_q, ref_k = _ref_rope(q_ref, k_ref, cos, sin)
    torch.testing.assert_close(out_q, ref_q, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out_k, ref_k, rtol=1e-4, atol=1e-4)

    # Single-input backward (only q requires grad)
    q_only = q_ref.detach().clone().requires_grad_(True)
    k_no_grad = k_ref.detach().clone().requires_grad_(False)
    oq2, ok2 = fast_rope(q_only, k_no_grad, cos, sin)
    loss = (oq2.sum() + ok2.sum())
    loss.backward()
    assert q_only.grad is not None
    # Compare against reference single grad
    q_r2 = q_ref.detach().clone().requires_grad_(True)
    rq2, rk2 = _ref_rope(q_r2, k_ref.detach(), cos, sin)
    (rq2.sum() + rk2.sum()).backward()
    torch.testing.assert_close(q_only.grad, q_r2.grad, rtol=1e-4, atol=1e-4)


def test_srsm_recursive_offload_and_stage() -> None:
    srsm = SessionRecurrentStateManager(max_active_sessions=4, pin_memory=False)
    dev = torch.device("cpu")
    junkie_dict = {
        "kv": (torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8)),
        "gla_states": [torch.randn(1, 2, 8, 8)],
        "pos": 4,
    }
    srsm.update_session_cache("s_dict", junkie_dict, depth=3)
    got_dict, depth = srsm.get_session_cache("s_dict", dev)
    assert depth == 3
    assert got_dict["pos"] == 4
    torch.testing.assert_close(got_dict["kv"][0], junkie_dict["kv"][0])
    torch.testing.assert_close(got_dict["gla_states"][0], junkie_dict["gla_states"][0])

    triune_list = [(torch.randn(1, 2, 4), 2), None]
    srsm.update_session_cache("s_list", triune_list, depth=2)
    got_list, d2 = srsm.get_session_cache("s_list", dev)
    assert d2 == 2
    assert got_list[1] == (None, 0)
    torch.testing.assert_close(got_list[0][0], triune_list[0][0])


def test_dynamic_tokenizer_save_and_auto_load(tmp_path: Path) -> None:
    dt = DynamicTokenizer(dynamic_id_start=32000, _init_curated=True)
    save_path = tmp_path / "dyn_tok.json"
    sample = "hello world hello world"
    original = dt.encode(sample)
    dt.save_rules(save_path)
    loaded = load_tokenizer(save_path)
    assert isinstance(loaded, DynamicTokenizer)
    assert loaded.get_vocab_size() >= 32000
    assert callable(loaded.token_to_id)
    assert callable(loaded.id_to_token)
    assert callable(loaded.apply_chat_template)
    enc = loaded.encode(sample, allow_new_merges=False)
    assert enc.ids == original.ids
    assert loaded.decompress_tokens(enc.ids) == original.base_ids
    assert loaded.decode(enc.ids) == dt.decode(original.ids)


def test_mtp_export_and_junkie_v2_optional_mtp() -> None:
    assert MultiTokenPredictionHead is not None
    cfg = JunkieV2Config(
        vocab_size=128,
        hidden_dim=64,
        num_loop_layers=2,
        num_heads=4,
        head_dim=16,
        num_experts=4,
        top_k_experts=2,
        use_mtp=True,
        mtp_horizons=2,
    )
    model = JunkieV2Transformer(cfg)
    assert hasattr(model, "mtp_head")
    assert isinstance(model.mtp_head, MultiTokenPredictionHead)


def test_moe_and_junkie_expert_pager_parity(tmp_path: Path) -> None:
    torch.manual_seed(0)
    moe = MoE_FFN(dim=32, num_experts=4, top_k=2, shared_expert=False, use_swiglu=True)
    moe.eval()
    x = torch.randn(2, 5, 32)
    with torch.no_grad():
        y_res = moe(x)
        y_res_out = y_res[0] if isinstance(y_res, tuple) else y_res

    store_dir = tmp_path / "experts"
    moe.export_experts_to_store(store_dir, layer_idx=0)
    pager = TieredMoEExpertPager(
        store_dir=store_dir,
        max_gpu_experts=1,
        max_ram_experts=4,
        device=torch.device("cpu"),
    )
    moe.attach_expert_pager(pager, layer_idx=0)
    with torch.no_grad():
        y_paged = moe(x)
        y_paged_out = y_paged[0] if isinstance(y_paged, tuple) else y_paged
    torch.testing.assert_close(y_paged_out, y_res_out, rtol=1e-4, atol=1e-4)
    tel = pager.get_telemetry()
    assert tel["cold_hits"] >= 1
    moe.detach_expert_pager()

    cfg = JunkieV2Config(
        vocab_size=64,
        hidden_dim=32,
        num_loop_layers=2,
        num_heads=2,
        head_dim=16,
        num_experts=4,
        top_k_experts=2,
    )
    jm = JunkieV2Transformer(cfg)
    assert hasattr(jm, "enable_expert_paging")
    assert hasattr(jm, "disable_expert_paging")
    assert hasattr(jm, "pager_telemetry")


def test_early_exit_remove_hooks_and_transmuter_calibrate(monkeypatch) -> None:
    class _MiniLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                hidden_size=32,
                num_hidden_layers=4,
                vocab_size=64,
                max_position_embeddings=64,
                num_attentionum_heads=4,
            )
            self.emb = nn.Embedding(64, 32)
            self.model = SimpleNamespace(layers=nn.ModuleList([nn.Linear(32, 32) for _ in range(4)]))
            self.norm = nn.LayerNorm(32)
            self.lm_head = nn.Linear(32, 64, bias=False)

        def forward(self, input_ids, use_cache=False):
            h = self.emb(input_ids)
            for layer in self.model.layers:
                h = F.silu(layer(h))
            return SimpleNamespace(logits=self.lm_head(self.norm(h)))

    lm = _MiniLM()
    tokenizer = SimpleNamespace(encode=lambda text: [b % 64 for b in text.encode()])
    monkeypatch.setattr("lucid_machines.inference.load_model_for_inference",
                        lambda *a, **kw: (lm, tokenizer, {}, torch.device("cpu"), 0, 1))
    wrapped, *_ = transmute_hf_to_triune("fixture", reflex_ratio=0.25, rank=8, calibrate=False)
    mgr = wrapped._exit_manager
    assert isinstance(mgr, EarlyExitManager)
    assert isinstance(mgr.reflex_head, WeightTiedExitProjection)
    assert len(mgr._hook_handles) == 2
    with pytest.raises(ValueError, match="distinct"):
        calibrate_transmuted_exits(wrapped, tokenizer, texts=["same", "same"])
    flags = [p.requires_grad for p in wrapped.parameters()]
    cal = calibrate_transmuted_exits(wrapped, tokenizer, steps=2)
    assert flags == [p.requires_grad for p in wrapped.parameters()]
    assert wrapped.lm_head.weight.grad is None
    assert "calibrated" in cal and "reason" not in cal
    mgr.remove_hooks()
    assert len(mgr._hook_handles) == 0


@pytest.mark.skipif(not _has_cuda_triton(), reason="CUDA + Triton required")
def test_hf_cuda_graph_prefix_kv_cache_parity() -> None:
    transformers = pytest.importorskip("transformers")
    from lucid_machines.inference import _HFCUDAGraphDecodeRunner

    cfg = transformers.Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hiddenum_loop_layers=2,
        num_attentionum_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
    )
    model = transformers.Qwen3ForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    runner = _HFCUDAGraphDecodeRunner(model, device=torch.device("cuda"), max_cache_len=64, dtype=torch.bfloat16)

    prefix = [1, 5, 9, 13, 17, 21, 25, 29]
    prompt_a = torch.tensor([prefix + [33, 37]], device="cuda", dtype=torch.long)
    prompt_b = torch.tensor([prefix + [41, 45]], device="cuda", dtype=torch.long)

    with torch.inference_mode():
        ref_logits = model(input_ids=prompt_b, use_cache=False).logits[:, -1, :].float()
        _ = runner.prefill(prompt_a)
        assert runner.prefix_cache_hits == 0
        cached_logits = runner.prefill(prompt_b)[:, -1, :].float()
        assert runner.prefix_cache_hits == 1
        assert runner.last_prefix_reused >= len(prefix)
        torch.testing.assert_close(cached_logits, ref_logits, rtol=3e-2, atol=3e-2)
        repeated = runner.prefill(prompt_b)[:, -1, :].float()
        assert runner.last_prefix_reused == prompt_b.shape[1]
        torch.testing.assert_close(repeated, cached_logits, rtol=0, atol=0)
        runner.reset_prefix_cache()
        assert runner.last_prefix_reused == 0


def test_dispatcher_telemetry_and_fp8_delegation() -> None:
    tel = dispatcher.get_kernel_telemetry()
    for key in (
        "fast_nvfp4",
        "fast_ggml",
        "fast_fp8",
        "fast_bf16_sr",
        "fast_triangular",
        "fused_swiglu_moe",
    ):
        assert key in tel["kernels"]
    assert fast_fp8.FastFP8Linear is model_fp8.FP8Linear


def test_routes_and_cli_wiring_smoke(monkeypatch) -> None:
    from lucid_machines import cli
    from lucid_machines.api.server import create_app

    app = create_app()
    paths = set(app.openapi()["paths"])
    assert "/v1/models/calibrate_exits" in paths
    assert "/v1/models/distill" in paths
    assert "/v1/models/upgrade_to_triune" in paths
    assert "/v1/messages" in paths

    from scripts import chat

    seen = []
    monkeypatch.setattr(chat, "main", lambda argv: seen.append(chat.build_parser().parse_args(argv)))
    monkeypatch.setattr(sys, "argv", [
        "kcx", "chat", "--model", "test-model", "--ggml", "--expert-pager",
        "--expert-store", "weights", "--max-gpu-experts", "3", "--max-ram-experts", "7",
        "--dynamic-tokenizer", "rules.json", "--transmute",
    ])
    cli.main()
    args, = seen
    assert args.ggml and args.expert_pager and args.transmute
    assert args.dynamic_tokenizer == "rules.json"
    assert (args.expert_store, args.max_gpu_experts, args.max_ram_experts) == ("weights", 3, 7)
    assert cli.build_cli_parser().parse_args(["infer", "--transmute", "--calibrate"]).calibrate


def test_hf_tokenizer_adapter_forwards_enable_thinking_only_when_template_supports_it() -> None:
    from lucid_machines.inference import _HFInferenceTokenizerAdapter

    class _FakeHFTokenizer:
        def __init__(self, template: str):
            self.chat_template = template
            self.eos_token_id = 2
            self.pad_token_id = 0
            self.bos_token_id = 1
            self.calls: list[dict] = []

        def __len__(self) -> int:
            return 128

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
            self.calls.append({
                "messages": messages,
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
                "kwargs": kwargs,
            })
            return "formatted-prompt"

    raw = _FakeHFTokenizer("{% if enable_thinking %}think{% endif %}{{ messages[0]['content'] }}")
    tok = _HFInferenceTokenizerAdapter(raw)
    assert tok.apply_chat_template([{"role": "user", "content": "hi"}], enable_thinking=True) == "formatted-prompt"
    assert raw.calls[-1]["kwargs"] == {"enable_thinking": True}
    tok.apply_chat_template([{"role": "user", "content": "hi"}], enable_thinking=False)
    assert raw.calls[-1]["kwargs"] == {"enable_thinking": False}
    tok.apply_chat_template([{"role": "user", "content": "hi"}], enable_thinking=None)
    assert raw.calls[-1]["kwargs"] == {}

    plain_raw = _FakeHFTokenizer("{{ messages[0]['content'] }}")
    plain_tok = _HFInferenceTokenizerAdapter(plain_raw)
    plain_tok.apply_chat_template([{"role": "user", "content": "hi"}], enable_thinking=True)
    assert plain_raw.calls[-1]["kwargs"] == {}


def test_forward_generation_step_slices_prefill_logits_when_supported() -> None:
    from lucid_machines.inference import _forward_generation_step

    seen: list[object] = []

    class _FakeLogitsToKeep(nn.Module):
        def forward(self, input_ids, past_key_values=None, use_cache=True, logits_to_keep=None):
            seen.append(("logits_to_keep", logits_to_keep))
            return SimpleNamespace(logits=torch.zeros(input_ids.shape[0], 1, 8), past_key_values=None)

    model = _FakeLogitsToKeep()
    logits, cache = _forward_generation_step(model, torch.ones((1, 4), dtype=torch.long), None, None)
    assert seen[-1] == ("logits_to_keep", 1)
    assert logits.shape == (1, 1, 8) and cache is None
    _forward_generation_step(model, torch.ones((1, 1), dtype=torch.long), None, None)
    assert seen[-1] == ("logits_to_keep", None)

    class _FakeNumLogitsToKeep(nn.Module):
        def forward(self, input_ids, past_key_values=None, use_cache=True, num_logits_to_keep=None):
            seen.append(("num_logits_to_keep", num_logits_to_keep))
            return SimpleNamespace(logits=torch.zeros(input_ids.shape[0], 1, 8), past_key_values=None)

    _forward_generation_step(_FakeNumLogitsToKeep(), torch.ones((1, 3), dtype=torch.long), None, None)
    assert seen[-1] == ("num_logits_to_keep", 1)
