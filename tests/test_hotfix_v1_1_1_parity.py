"""Regression tests for v1.1.1 hotfix: adapter/export correctness, Anthropic /v1/messages, and CLI parity."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn

from lucid_machines.trainer.finetune import LoRAConfig, export_adapter, merge_adapter_checkpoint


class TestHotfixV111Parity(unittest.TestCase):
    def test_export_adapter_rejects_gguf_and_supports_safetensors_pt_peft(self) -> None:
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmp:
            ad_dir = Path(tmp) / "adapter"
            ad_dir.mkdir()
            weights = {"layer.lora_A": torch.randn(4, 8), "layer.lora_B": torch.zeros(8, 4)}
            save_file(weights, str(ad_dir / "adapter_model.safetensors"))
            (ad_dir / "adapter_config.json").write_text(
                json.dumps({"r": 4, "lora_alpha": 8.0, "target_modules": ["q_proj"]}),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                export_adapter(ad_dir, Path(tmp) / "bad.gguf", fmt="gguf")

            out_st = export_adapter(ad_dir, Path(tmp) / "ok.safetensors", fmt="safetensors")
            self.assertTrue(out_st.is_file())

            out_pt = export_adapter(ad_dir, Path(tmp) / "ok.pt", fmt="pt")
            self.assertTrue(out_pt.is_file())
            loaded_pt = torch.load(str(out_pt), map_location="cpu", weights_only=True)
            self.assertIn("layer.lora_A", loaded_pt)

            out_peft = export_adapter(ad_dir, Path(tmp) / "ok_peft", fmt="peft")
            self.assertTrue((out_peft / "adapter_config.json").is_file())
            self.assertTrue((out_peft / "adapter_model.safetensors").is_file())

    def test_merge_adapter_checkpoint_uses_from_pretrained_config(self) -> None:
        class _DummyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.q_proj = nn.Linear(8, 8)

        with tempfile.TemporaryDirectory() as tmp:
            ad_dir = Path(tmp) / "ad"
            ad_dir.mkdir()
            (ad_dir / "adapter_config.json").write_text(
                json.dumps({"r": 4, "lora_alpha": 12.0, "target_modules": ["q_proj"]}),
                encoding="utf-8",
            )
            ckpt = Path(tmp) / "base.pt"
            ckpt.write_bytes(b"placeholder")
            captured: dict[str, LoRAConfig] = {}

            def _fake_tuner(model, cfg, tokenizer=None, model_name_or_path=None):
                captured["cfg"] = cfg

                class _FakeT:
                    def load_adapter(self, p):
                        pass

                    def merge_and_unload(self):
                        pass

                return _FakeT()

            with (
                patch(
                    "lucid_machines.inference.load_checkpoint_model",
                    return_value=(_DummyModel(), None, {}, torch.device("cpu"), 0, 1),
                ),
                patch("lucid_machines.trainer.finetune.TriuneFineTuner", side_effect=_fake_tuner),
            ):
                out = merge_adapter_checkpoint(ad_dir, ckpt, output_path=Path(tmp) / "merged.pt")
            self.assertTrue(out.is_file())
            self.assertEqual(captured["cfg"].rank, 4)
            self.assertEqual(captured["cfg"].alpha, 12.0)

    def test_api_adapter_404_export_400_and_anthropic_messages(self) -> None:
        try:
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest("fastapi/httpx not installed")

        from lucid_machines.api.server import create_app

        app = create_app()
        client = TestClient(app)

        # Missing adapter path MUST return 404 (not silent success with random weights)
        r_missing = client.post(
            "/v1/finetune/adapter",
            json={"action": "attach", "path": "checkpoints/definitely_does_not_exist_12345"},
        )
        self.assertEqual(r_missing.status_code, 404)

        # Unsupported gguf adapter export MUST return 400
        with tempfile.TemporaryDirectory(dir="checkpoints") as tmp:
            ad_file = Path(tmp) / "adapter_model.safetensors"
            ad_file.write_bytes(b"dummy")
            rel = str(ad_file).replace("\\", "/")
            r_gguf = client.post(
                "/v1/finetune/export",
                json={"adapter_path": rel, "export_name": "test_bad_gguf", "format": "gguf"},
            )
            self.assertEqual(r_gguf.status_code, 400)

        # Anthropic /v1/messages non-streaming + SSE streaming
        fake_res = {
            "text": "Hello from Lucid!",
            "route": "REFLEX",
            "latency_ms": 12.0,
            "tokens_per_sec": 50.0,
            "tokens_count": 4,
            "vram_gb": 0.1,
            "weights_loaded": True,
        }
        from lucid_machines.api import routes as api_routes

        with patch.object(api_routes.pytorch_state, "generate_text", return_value=fake_res):
            r_msg = client.post(
                "/v1/messages",
                json={
                    "model": "lucid-local",
                    "system": "Be concise.",
                    "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
                    "max_tokens": 32,
                },
            )
            self.assertEqual(r_msg.status_code, 200)
            body = r_msg.json()
            self.assertEqual(body["type"], "message")
            self.assertEqual(body["role"], "assistant")
            self.assertEqual(body["content"][0]["text"], "Hello from Lucid!")

            r_stream = client.post(
                "/v1/messages",
                json={
                    "model": "lucid-local",
                    "messages": [{"role": "user", "content": "Hi"}],
                    "stream": True,
                    "max_tokens": 32,
                },
            )
            self.assertEqual(r_stream.status_code, 200)
            sse_txt = r_stream.text
            self.assertIn("event: message_start", sse_txt)
            self.assertIn("event: content_block_delta", sse_txt)
            self.assertIn("event: message_stop", sse_txt)

    def test_new_cli_commands_and_flags(self) -> None:
        r_conn = subprocess.run(
            [sys.executable, "-m", "lucid_machines.cli", "connect", "claude-code", "--json", "--port", "8765"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(r_conn.stdout)
        self.assertEqual(data["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8765")

        for sub in ("launch", "pull", "grpo"):
            r_h = subprocess.run(
                [sys.executable, "-m", "lucid_machines.cli", sub, "--help"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("usage:", r_h.stdout.lower())

        r_tr = subprocess.run(
            [sys.executable, "-m", "lucid_machines.cli", "transmute", "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--save", r_tr.stdout)

        r_ft = subprocess.run(
            [sys.executable, "-m", "lucid_machines.cli", "finetune", "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        for flag in (
            "--target-modules",
            "--dropout",
            "--weight-decay",
            "--use-8bit",
            "--no-mask-prompt",
            "--no-pack",
            "--merge",
        ):
            self.assertIn(flag, r_ft.stdout)

    def test_static_asset_cache_headers_and_root_no_store(self) -> None:
        try:
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest("fastapi/httpx not installed")

        from lucid_machines.api.server import create_app

        client = TestClient(create_app())
        r_root = client.get("/")
        self.assertEqual(r_root.status_code, 200)
        self.assertIn("no-store", r_root.headers.get("cache-control", ""))

        r_js = client.get("/app.js?v=1.1.1")
        self.assertEqual(r_js.status_code, 200)
        self.assertIn("immutable", r_js.headers.get("cache-control", ""))

    def test_patch_hf_model_fast_kernels_rmsnorm_and_swiglu(self) -> None:
        from lucid_machines.inference import patch_hf_model_fast_kernels

        class LlamaRMSNorm(nn.Module):
            def __init__(self, dim: int, eps: float = 1e-6) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.ones(dim))
                self.eps = eps

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                var = x.float().pow(2).mean(-1, keepdim=True)
                return (x.float() * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight

        class LlamaMLP(nn.Module):
            def __init__(self, dim: int, hid: int) -> None:
                super().__init__()
                self.gate_proj = nn.Linear(dim, hid, bias=False)
                self.up_proj = nn.Linear(dim, hid, bias=False)
                self.down_proj = nn.Linear(hid, dim, bias=False)
                self.act_fn = nn.SiLU()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

        class _TinyHF(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.norm = LlamaRMSNorm(16)
                self.mlp = LlamaMLP(16, 32)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.mlp(self.norm(x))

        torch.manual_seed(0)
        m = _TinyHF()
        x = torch.randn(2, 4, 16, requires_grad=True)
        y_ref = m(x)
        patch_hf_model_fast_kernels(m, for_training=True)
        self.assertTrue(getattr(m.norm, "_lm_rms_fused", False))
        self.assertTrue(getattr(m.mlp, "_lm_swiglu_fused", False))
        y_fast = m(x)
        self.assertTrue(torch.allclose(y_ref, y_fast, atol=1e-5))
        y_fast.sum().backward()
        self.assertIsNotNone(m.norm.weight.grad)
        self.assertIsNotNone(m.mlp.gate_proj.weight.grad)

    def test_sft_sequence_packing_reduces_padding_and_keeps_masks(self) -> None:
        from lucid_machines.trainer.finetune import TriuneFineTuner

        class _CharTok:
            eos_token_id = 1
            pad_token_id = 0

            def encode(self, text: str) -> list[int]:
                return [max(2, ord(c) % 60) for c in text]

        class _Tiny(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = nn.Linear(4, 4)

        tuner = TriuneFineTuner(_Tiny(), LoRAConfig(rank=2, alpha=4.0))
        recs = [
            {"prompt": "hi", "completion": "yo"},
            {"prompt": "a", "completion": "bc"},
            {"prompt": "ok", "completion": "yes"},
        ]
        tok = _CharTok()
        inp_unp, lbl_unp = tuner._build_training_examples(recs, tok, seq_len=128, mask_prompt_tokens=True, pack_sequences=False)
        inp_pck, lbl_pck = tuner._build_training_examples(recs, tok, seq_len=128, mask_prompt_tokens=True, pack_sequences=True)
        self.assertEqual(len(inp_unp), 3)
        self.assertEqual(len(inp_pck), 1)
        self.assertTrue((lbl_pck[0] == -100).any().item())
        self.assertTrue((lbl_pck[0] != -100).any().item())

    def test_disk_streaming_resident_layers_and_fp8_eval(self) -> None:
        from lucid_machines.model.fp8 import FP8Linear
        from lucid_machines.runtime.disk_streaming import DiskNVFP4StreamingEngine

        with tempfile.TemporaryDirectory() as tmp:
            class _Toy(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(3)])

            eng = DiskNVFP4StreamingEngine(
                _Toy(),
                tmp,
                {"layer_prefix": "layers", "layer_files": ["0.st", "1.st", "2.st"], "quantized_layer_modules": [[], [], []]},
                torch.device("cpu"),
                resident_gpu_layers=1,
            )
            self.assertEqual(eng._resident_layers, {0})
            eng._staged_gpu[0] = {}
            eng._release_layer(0)
            self.assertIn(0, eng._staged_gpu)

        layer = FP8Linear(16, 16, bias=True)
        layer.eval()
        with torch.no_grad():
            x = torch.randn(4, 16)
            y_fp8 = layer(x)
            y_ref = torch.nn.functional.linear(x, layer.weight.to(x.dtype), layer.bias.to(x.dtype))
        self.assertTrue(torch.isfinite(y_fp8).all().item())
        self.assertLess((y_fp8 - y_ref).abs().mean().item(), 0.25)

    def test_fast_ggml_q8_0_q4_0_q4_k_gemv_exact_parity(self) -> None:
        from lucid_machines.kernels.fast_ggml import (
            GGML_Q4_0,
            GGML_Q4_K,
            GGML_Q8_0,
            GGML_TRITON_BLOCK_META,
            GGMLQuantLinear,
        )
        from lucid_machines.runtime.gguf_loader import _dequantize_ggml_torch_chunk

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(7)
        n_out = 64
        k_in = 512

        for g_type in (GGML_Q8_0, GGML_Q4_0, GGML_Q4_K):
            blk_elems, blk_bytes = GGML_TRITON_BLOCK_META[g_type]
            n_blocks_row = k_in // blk_elems
            raw_blocks = torch.randint(0, 256, (n_out * n_blocks_row, blk_bytes), dtype=torch.uint8)
            # Keep fp16 scale headers finite and well-scaled
            scale_d = torch.linspace(0.02, 0.15, n_out * n_blocks_row, dtype=torch.float16)
            raw_blocks[:, :2] = scale_d.view(torch.uint8).view(-1, 2)
            if g_type == GGML_Q4_K:
                scale_dmin = torch.linspace(0.005, 0.05, n_out * n_blocks_row, dtype=torch.float16)
                raw_blocks[:, 2:4] = scale_dmin.view(torch.uint8).view(-1, 2)

            packed_2d = raw_blocks.reshape(n_out, n_blocks_row * blk_bytes).to(device)
            bias = torch.randn(n_out, device=device, dtype=torch.float32)

            mod = GGMLQuantLinear(k_in, n_out, g_type, bias=True, dtype=torch.float32).to(device)
            mod.set_packed_bytes(packed_2d, device=device)
            mod.bias = nn.Parameter(bias, requires_grad=False)

            w_ref = _dequantize_ggml_torch_chunk(raw_blocks.to(device), g_type, torch.float32).reshape(n_out, k_in)
            for m_bs in (1, 4, 16):
                x = torch.randn(m_bs, k_in, device=device, dtype=torch.float32)
                y_fast = mod(x)
                y_ref = torch.nn.functional.linear(x, w_ref, bias)
                self.assertEqual(y_fast.shape, (m_bs, n_out))
                self.assertTrue(
                    torch.allclose(y_fast, y_ref, atol=5e-3, rtol=1e-3),
                    f"GGML type={g_type} M={m_bs} max_err={(y_fast - y_ref).abs().max().item()}",
                )

    def test_nvfp4_fused_bwd_dx_exact_parity(self) -> None:
        from lucid_machines.kernels.dispatcher import is_triton_available
        from lucid_machines.kernels.fast_nvfp4 import (
            NVFP4Linear,
            fwht_16,
            nvfp4_backward_dx,
            nvfp4_dequantize,
            nvfp4_quantize,
        )

        if not (torch.cuda.is_available() and is_triton_available()):
            self.skipTest("CUDA + Triton required for fused NVFP4 backward kernel test")

        torch.manual_seed(11)
        n_out, k_in = 128, 256
        for dtype in (torch.float32, torch.bfloat16):
            w = torch.randn(n_out, k_in, device="cuda", dtype=dtype) * 0.2
            packed, scale = nvfp4_quantize(w)
            w_deq = nvfp4_dequantize(packed, scale, dtype=dtype)
            for m_bs in (16, 96):
                dy = torch.randn(m_bs, n_out, device="cuda", dtype=dtype)
                for hadamard in (False, True):
                    dx_fast = nvfp4_backward_dx(dy, packed, scale, hadamard=hadamard)
                    dx_ref = dy @ w_deq
                    if hadamard:
                        dx_ref = fwht_16(dx_ref)
                    atol = 2e-4 if dtype == torch.float32 else 0.15
                    rtol = 1e-3 if dtype == torch.float32 else 5e-2
                    self.assertTrue(
                        torch.allclose(dx_fast, dx_ref, atol=atol, rtol=rtol),
                        f"dtype={dtype} M={m_bs} had={hadamard} max_err={(dx_fast - dx_ref).abs().max().item()}",
                    )

        lin = NVFP4Linear.from_linear(nn.Linear(k_in, n_out, bias=True).to(device="cuda", dtype=torch.bfloat16))
        x = torch.randn(2, 12, k_in, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        y = lin(x)
        y.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all().item())

    def test_tiered_moe_expert_pager_hot_warm_cold_lifecycle(self) -> None:
        from lucid_machines.runtime.expert_pager import TieredMoEExpertPager

        torch.manual_seed(3)
        states = {
            (0, i): {"w1": torch.randn(8, 4), "w2": torch.randn(4, 8)}
            for i in range(4)
        }
        with tempfile.TemporaryDirectory() as tmp:
            TieredMoEExpertPager.save_expert_store(tmp, states)
            pager = TieredMoEExpertPager(tmp, device="cpu", max_gpu_experts=2, max_ram_experts=1)

            e0 = pager.fetch_expert(0, 0)
            self.assertTrue(torch.allclose(e0["w1"], states[(0, 0)]["w1"]))
            pager.fetch_expert(0, 1)  # Hot: [0, 1]
            pager.fetch_expert(0, 0)  # Hot hit -> Hot: [1, 0]
            pager.fetch_expert(0, 2)  # Cold -> evicts 1 to Warm -> Hot: [0, 2], Warm: [1]
            e1 = pager.fetch_expert(0, 1)  # Warm hit -> evicts 0 to Warm -> Hot: [2, 1], Warm: [0]
            self.assertTrue(torch.allclose(e1["w2"], states[(0, 1)]["w2"]))
            pager.fetch_expert(0, 3)  # Cold -> evicts 2 to Warm, evicts 0 from Warm -> Hot: [1, 3], Warm: [2]

            tel = pager.get_telemetry()
            self.assertEqual(tel["hot_hits"], 1)
            self.assertEqual(tel["warm_hits"], 1)
            self.assertEqual(tel["cold_hits"], 4)
            self.assertEqual(tel["hot_evictions"], 3)
            self.assertEqual(tel["warm_evictions"], 1)
            self.assertEqual(tel["hot_count"], 2)
            self.assertEqual(tel["warm_count"], 1)
            self.assertEqual(tel["cold_count"], 4)

            pager.prefetch_experts(0, [0])
            self.assertEqual(pager.get_telemetry()["prefetches_queued"], 1)
            fetched = pager.fetch_experts(0, [0, 3])
            self.assertTrue(torch.allclose(fetched[0]["w1"], states[(0, 0)]["w1"]))
            self.assertTrue(torch.allclose(fetched[3]["w1"], states[(0, 3)]["w1"]))


if __name__ == "__main__":
    unittest.main()
