"""CPU unit and numerical parity tests for standalone Junkie v2 Hugging Face export & leaderboard kits."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from lucid_machines.export.junkie_hf_export import export_junkie_v2_to_huggingface
from lucid_machines.model.junkie_v2 import JunkieV2Config, JunkieV2Transformer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from prepare_leaderboard_submissions import build_submission_kit  # noqa: E402


class TestJunkieV2HFExport(unittest.TestCase):
    def _build_tiny_model(self, *, use_fp4: bool = False) -> JunkieV2Transformer:
        torch.manual_seed(42)
        cfg = JunkieV2Config(
            vocab_size=128,
            hidden_dim=64,
            num_heads=4,
            head_dim=16,
            num_prelude_layers=1,
            num_loop_layers=2,
            num_coda_layers=1,
            num_experts=4,
            num_plastic_experts=1,
            top_k_experts=2,
            shared_expert=True,
            shared_expert_scale=0.5,
            expert_hidden_multiplier=2,
            factored_plastic_routing=True,
            loop_step_conditioning=True,
            default_loops=3,
            min_loops=1,
            max_loops=6,
            damping_alpha=0.5,
            rope_max_seq_len=256,
            use_fp4=use_fp4,
        )
        model = JunkieV2Transformer(cfg).float().eval()
        with torch.no_grad():
            model.set_recurrent_gate_value(0.3)
            for idx, blk in enumerate(model.loop_core):
                blk.ffn.expert_bias.copy_(torch.linspace(-0.08, 0.08, cfg.num_experts) * (idx + 1))
                if blk.ffn.loop_router_proj is not None:
                    blk.ffn.loop_router_proj.weight.fill_(0.05)
                    blk.ffn.loop_router_proj.bias.fill_(0.01)
            for sn in model.loop_step_norms:
                sn.step_mlp[-1].weight.fill_(0.02)
                sn.step_mlp[-1].bias.fill_(0.01)
        return model

    def test_standalone_export_zero_lucid_imports_and_logit_parity(self) -> None:
        ref_model = self._build_tiny_model(use_fp4=False)
        input_ids = torch.tensor([[5, 19, 42, 7, 88, 12, 63, 91], [3, 14, 27, 55, 9, 101, 4, 77]], dtype=torch.long)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "hf_bundle"
            export_junkie_v2_to_huggingface(
                ref_model,
                out_dir,
                tokenizer_path=REPO_ROOT / "triune_tokenizer.json" if (REPO_ROOT / "triune_tokenizer.json").exists() else None,
                dtype="float32",
                model_name="LucidMachines/Junkie-v2-Tiny-Test",
            )

            cfg_code = (out_dir / "configuration_junkie_v2.py").read_text(encoding="utf-8")
            mod_code = (out_dir / "modeling_junkie_v2.py").read_text(encoding="utf-8")
            self.assertNotIn("lucid_machines", cfg_code)
            self.assertNotIn("lucid_machines", mod_code)
            self.assertTrue((out_dir / "model.safetensors").is_file())
            self.assertTrue((out_dir / "README.md").is_file())

            hf_model = AutoModelForCausalLM.from_pretrained(str(out_dir), trust_remote_code=True).float().eval()

            with torch.no_grad():
                ref_out = ref_model(input_ids, num_loops=3, return_dict=True, update_stats=False)
                hf_out = hf_model(input_ids=input_ids, use_cache=True)

            max_prefill_diff = float((ref_out.logits - hf_out.logits).abs().max().item())
            self.assertLess(max_prefill_diff, 1e-4, f"Prefill logit diff too large: {max_prefill_diff}")

            # Verify incremental cached decode step-by-step matches prefill prefix logits
            prefix = input_ids[:, :5]
            with torch.no_grad():
                step_out = hf_model(input_ids=prefix, use_cache=True)
                past = step_out.past_key_values
                cached_steps = [step_out.logits]
                for pos in range(5, input_ids.size(1)):
                    tok = input_ids[:, pos : pos + 1]
                    step_out = hf_model(input_ids=tok, past_key_values=past, use_cache=True)
                    past = step_out.past_key_values
                    cached_steps.append(step_out.logits)
                stitched = torch.cat(cached_steps, dim=1)

            max_cache_diff = float((ref_out.logits - stitched).abs().max().item())
            self.assertLess(max_cache_diff, 1e-4, f"Cached decode logit diff too large: {max_cache_diff}")

            with torch.no_grad():
                generated = hf_model.generate(input_ids[:, :4], max_new_tokens=4, do_sample=False)
            self.assertEqual(tuple(generated.shape), (2, 8))

    def test_fp4_checkpoint_export_dequantizes_cleanly(self) -> None:
        from lucid_machines.model.fp4 import convert_to_nvfp4

        fp4_model = self._build_tiny_model(use_fp4=True)
        convert_to_nvfp4(fp4_model)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "tiny_nvfp4.pt"
            torch.save(
                {
                    "model_state_dict": fp4_model.state_dict(),
                    "config": dict(fp4_model.config.__dict__),
                },
                ckpt_path,
            )
            out_dir = Path(tmp) / "hf_fp4_export"
            export_junkie_v2_to_huggingface(ckpt_path, out_dir, dtype="float32")
            hf_model = AutoModelForCausalLM.from_pretrained(str(out_dir), trust_remote_code=True).float().eval()
            with torch.no_grad():
                out = hf_model(input_ids=torch.tensor([[1, 2, 3, 4]], dtype=torch.long), use_cache=False)
            self.assertEqual(tuple(out.logits.shape), (1, 4, 128))
            self.assertTrue(bool(torch.isfinite(out.logits).all().item()))

    def test_prepare_leaderboard_submissions_generates_all_kits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kit_dir = Path(tmp) / "leaderboard_kit"
            build_submission_kit(
                kit_dir,
                hf_repo_id="LucidMachines/Junkie-v2-1.5B",
                hf_bundle_dir=Path(tmp) / "hf_bundle",
                checkpoint_path=Path("checkpoints/junkie_v2_1.5b_sleep_mutated/evolved_best.pt"),
                benchmarks_json=None,
            )
            manifest = json.loads((kit_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["kits"]), 5)
            expected_files = (
                kit_dir / "hf_hub_and_community_evals" / "upload_and_eval.sh",
                kit_dir / "hf_hub_and_community_evals" / ".eval_results" / "junkie_v2_1.5b.yaml",
                kit_dir / "hf_transformers_upstream_pr" / "UPSTREAM_PR_CHECKLIST.md",
                kit_dir / "opencompass" / "opencompass_junkie_v2_hf.py",
                kit_dir / "opencompass" / "opencompass_junkie_v2_api.py",
                kit_dir / "evalplus" / "run_evalplus_junkie.sh",
                kit_dir / "arena_and_artificial_analysis" / "serve_junkie_openai_api.sh",
            )
            for p in expected_files:
                self.assertTrue(p.is_file(), f"Missing expected leaderboard kit file: {p}")

    def test_save_safetensors_cpu_resolves_mnt_paths_and_saves_valid_file(self) -> None:
        from unittest import mock

        from safetensors.torch import load_file

        from lucid_machines.export.junkie_hf_export import _save_safetensors_cpu

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            out_path = tmp_root / "model.safetensors"
            tensors = {"w": torch.arange(6, dtype=torch.float32).reshape(2, 3)}
            _save_safetensors_cpu(tensors, out_path)
            self.assertTrue(out_path.is_file())
            loaded = load_file(str(out_path))
            self.assertTrue(torch.equal(loaded["w"], tensors["w"]))

            # Verify /mnt/ staging via /tmp and cleanup on relative-resolved path
            out_path2 = tmp_root / "model_mnt.safetensors"
            staged_files: list[str] = []
            orig_mkstemp = tempfile.mkstemp
            orig_resolve = Path.resolve

            def fake_mkstemp(**kwargs):
                kwargs["dir"] = str(tmp_root)
                fd, name = orig_mkstemp(**kwargs)
                staged_files.append(name)
                return fd, name

            def fake_resolve(p: Path) -> Path:
                if p == out_path2:
                    return Path("/mnt/c/fake/hf/model_mnt.safetensors")
                return orig_resolve(p)

            with (
                mock.patch("lucid_machines.export.junkie_hf_export.os.name", "posix"),
                mock.patch("pathlib.Path.resolve", fake_resolve),
                mock.patch("lucid_machines.export.junkie_hf_export.tempfile.mkstemp", side_effect=fake_mkstemp),
            ):
                _save_safetensors_cpu(tensors, out_path2)

            self.assertEqual(len(staged_files), 1)
            self.assertFalse(Path(staged_files[0]).exists())
            self.assertTrue(out_path2.is_file())
            self.assertFalse(out_path2.with_suffix(".safetensors.tmp").exists())

    def test_pointer_copy_surprise_gate_scale_hf_export_parity(self) -> None:
        ref_model = self._build_tiny_model(use_fp4=False)
        ptr = ref_model.enable_pointer_copy(copy_dim=16)
        with torch.no_grad():
            ptr.gate_proj.bias.fill_(-0.5)
            ptr.surprise_gate_scale.fill_(0.75)
        ref_model = ref_model.float().eval()

        input_ids = torch.tensor([[5, 19, 42, 7, 88, 12, 63, 91]], dtype=torch.long)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "hf_ptr_bundle"
            export_junkie_v2_to_huggingface(ref_model, out_dir, dtype="float32")
            hf_model = AutoModelForCausalLM.from_pretrained(str(out_dir), trust_remote_code=True).float().eval()

            hf_ptr = getattr(hf_model.model, "pointer_copy_head", None)
            self.assertIsNotNone(hf_ptr)
            assert hf_ptr is not None
            self.assertAlmostEqual(float(hf_ptr.surprise_gate_scale.item()), 0.75, places=6)
            self.assertAlmostEqual(float(hf_ptr.gate_proj.bias.item()), -0.5, places=6)

            with torch.no_grad():
                ref_logits = ref_model(
                    input_ids,
                    num_loops=3,
                    return_dict=True,
                    update_stats=False,
                    skip_halt_metrics=True,
                ).logits
                hf_prefill = hf_model(input_ids=input_ids, use_cache=True)
                max_prefill_diff = float((ref_logits - hf_prefill.logits).abs().max().item())
                self.assertLess(max_prefill_diff, 1e-4)

                hidden_states, _ = hf_model.model(input_ids=input_ids, use_cache=False)
                base_logits = hf_model.lm_head(hidden_states)
                out_no_surp, _, _ = hf_ptr(base_logits, hidden_states, input_ids, jev_surprise=0.0)
                out_hi_surp, _, _ = hf_ptr(base_logits, hidden_states, input_ids, jev_surprise=1.0)
                self.assertGreater(float((out_hi_surp - out_no_surp).abs().max().item()), 1e-4)

                past = None
                step_logits = []
                for pos in range(input_ids.size(1)):
                    st = hf_model(input_ids=input_ids[:, pos : pos + 1], past_key_values=past, use_cache=True)
                    past = st.past_key_values
                    step_logits.append(st.logits)
                stitched = torch.cat(step_logits, dim=1)
                self.assertLess(float((hf_prefill.logits - stitched).abs().max().item()), 1e-4)


if __name__ == "__main__":
    unittest.main()
