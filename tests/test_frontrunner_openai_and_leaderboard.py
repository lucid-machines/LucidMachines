"""Unit tests for Front-Runner OpenAI server, endpoint verifier, leaderboard kit, and expert slicing."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from lucid_machines.model.junkie_v2 import JunkieV2Config, JunkieV2Transformer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))


def _load_script_mod(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _ByteTokenizer:
    eos_token_id = 3

    def encode(self, text: str) -> list[int]:
        return [b if b != 3 else 32 for b in text.encode("utf-8", errors="replace")]

    def decode(self, ids: list[int]) -> str:
        clean = bytes([int(i) % 256 for i in ids if 0 <= int(i) < 256 and int(i) != 3])
        return clean.decode("utf-8", errors="replace")


def _tiny_cfg() -> JunkieV2Config:
    return JunkieV2Config(
        vocab_size=256,
        hidden_dim=64,
        num_heads=4,
        head_dim=16,
        num_prelude_layers=1,
        num_loop_layers=1,
        num_coda_layers=1,
        num_experts=4,
        num_plastic_experts=2,
        top_k_experts=2,
        default_loops=2,
        max_loops=4,
        use_swiglu=True,
        use_delta_rule=True,
        use_episodic_cross_attn=True,
        use_calm_logit_fuser=True,
    )


class TestFrontRunnerOpenAIAndLeaderboard(unittest.TestCase):
    def test_openai_server_and_endpoint_verifier(self) -> None:
        srv_mod = _load_script_mod("serve_junkie_openai")
        ver_mod = _load_script_mod("benchmark_openai_endpoint")

        import torch

        model = JunkieV2Transformer(_tiny_cfg()).eval()
        with torch.no_grad():
            model.final_head.weight[:65].fill_(-100.0)
            model.final_head.weight[91:].fill_(-100.0)
        tok = _ByteTokenizer()
        app = srv_mod.create_junkie_openai_app(
            model,
            tok,
            device="cpu",
            model_name="LucidMachines/Junkie-v5-Test",
            calm_calib={"calibrated_calm_threshold": 0.44, "calibrated_hybrid_threshold": 0.66},
            api_key="secret-test-key",
            num_loops=2,
            adaptive_calm=True,
            use_tir=False,
            use_nvme_rag=False,
        )
        client = TestClient(app)

        h = client.get("/health")
        self.assertEqual(h.status_code, 200)
        self.assertTrue(h.json()["calibrated"])

        unauth = client.get("/v1/models")
        self.assertEqual(unauth.status_code, 401)

        def _get(path: str, headers: dict[str, str]):
            r = client.get(path, headers=headers)
            return int(r.status_code), dict(r.headers), r.text

        def _post(path: str, payload: dict, headers: dict[str, str]):
            r = client.post(path, json=payload, headers=headers)
            return int(r.status_code), dict(r.headers), r.text

        report = ver_mod.run_endpoint_verification(
            _post,
            _get,
            model_name="LucidMachines/Junkie-v5-Test",
            api_key="secret-test-key",
            max_tokens=8,
        )
        self.assertIn("LucidMachines/Junkie-v5-Test", report["models_listed"])
        self.assertTrue(report["non_streaming_ok"])
        self.assertTrue(report["streaming_ok"])
        self.assertTrue(report["streaming_done"])
        self.assertGreater(report["reported_tok_per_sec"], 0.0)

        # Verify OpenAI tools schema formatting doesn't error
        tool_resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer secret-test-key"},
            json={
                "model": "LucidMachines/Junkie-v5-Test",
                "messages": [{"role": "user", "content": "Call tool if needed."}],
                "tools": [{"type": "function", "function": {"name": "calc", "description": "Math"}}],
                "max_tokens": 6,
                "temperature": 0.0,
            },
        )
        self.assertEqual(tool_resp.status_code, 200)
        self.assertIn("x-lucid-ttft-ms", {k.lower() for k in tool_resp.headers})

    def test_leaderboard_kit_and_unfrozen_expert_slicing(self) -> None:
        lb_mod = _load_script_mod("prepare_leaderboard_submissions")
        heal_mod = _load_script_mod("heal_and_grpo_junkie_v2_1")

        with tempfile.TemporaryDirectory() as tmp:
            out = lb_mod.build_submission_kit(
                Path(tmp) / "kit",
                hf_repo_id="LucidMachines/Junkie-v5-2.1B",
                hf_bundle_dir=Path("release/hf_junkie_v5_2.1b"),
                checkpoint_path=Path("checkpoints/junkie_v5_frontier/junkie_v4_best.pt"),
            )
            sh_txt = (out / "arena_and_artificial_analysis" / "serve_junkie_openai_api.sh").read_text(encoding="utf-8")
            self.assertIn("scripts/serve_junkie_openai.py", sh_txt)
            self.assertIn("--memory_dir", sh_txt)
            intake = json.loads((out / "arena_and_artificial_analysis" / "artificial_analysis_intake.json").read_text(encoding="utf-8"))
            self.assertEqual(intake["weights_access"], "open-weights")
            self.assertEqual(intake["model_name"], "LucidMachines/Junkie-v5-2.1B")

        model = JunkieV2Transformer(_tiny_cfg())
        heal_mod._configure_trainable_params(model, freeze_embeddings=True, unfreeze_all_experts=True)
        for p in model.loop_core[0].ffn.experts[0].parameters():
            self.assertTrue(p.requires_grad)

        heal_mod._configure_trainable_params(
            model,
            max_plastic_experts=1,
            freeze_embeddings=True,
            unfreeze_all_experts=False,
            trainable_expert_range=(0, 2),
        )
        # Experts 0,1 in slice -> trainable; expert 2 outside slice -> frozen; plastic 3 -> trainable
        self.assertTrue(all(p.requires_grad for p in model.loop_core[0].ffn.experts[0].parameters()))
        self.assertTrue(all(p.requires_grad for p in model.loop_core[0].ffn.experts[1].parameters()))
        self.assertTrue(all(not p.requires_grad for p in model.loop_core[0].ffn.experts[2].parameters()))
        self.assertTrue(all(p.requires_grad for p in model.loop_core[0].ffn.experts[3].parameters()))


if __name__ == "__main__":
    unittest.main()
