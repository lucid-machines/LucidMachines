#!/usr/bin/env python3
"""Generate ready-to-submit public leaderboard kits for Junkie v2 by Lucid Machines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load_best_dev_scores(benchmarks_json: Path | None) -> dict[str, Any]:
    """Read verified local dev scores if available (never fabricates missing scores)."""
    if benchmarks_json is None or not benchmarks_json.is_file():
        return {}
    raw = json.loads(benchmarks_json.read_text(encoding="utf-8"))
    modes = raw.get("modes") or {}
    best_mode = None
    best_macro = -1.0
    for name, payload in modes.items():
        macro = float(payload.get("macro_acc", 0.0))
        if macro > best_macro:
            best_macro = macro
            best_mode = (name, payload)
    if best_mode is None:
        return {}
    return {"mode": best_mode[0], "macro_acc": best_macro, "by_task": best_mode[1].get("by_task") or {}}


def build_submission_kit(
    out_dir: Path,
    *,
    hf_repo_id: str,
    hf_bundle_dir: Path,
    checkpoint_path: Path,
    benchmarks_json: Path | None = None,
    memory_dir: Path | None = Path("checkpoints/junkie_v3_memory_cpu/memory_pack_v3"),
    cartridge_bank: Path | None = Path("checkpoints/junkie_v3_memory_cpu/cartridge_bank_v3"),
    calm_calib_json: Path | None = Path("checkpoints/junkie_v5_frontier/calm_jev_calibration.json"),
) -> Path:
    """Create all 5 public leaderboard submission bundles cleanly."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_scores = _load_best_dev_scores(benchmarks_json)

    # 1. Hugging Face Hub + Community Evals
    hf_dir = out_dir / "hf_hub_and_community_evals"
    eval_res_dir = hf_dir / ".eval_results"
    eval_res_dir.mkdir(parents=True, exist_ok=True)

    (hf_dir / "upload_and_eval.sh").write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail

HF_REPO="{hf_repo_id}"
BUNDLE_DIR="{hf_bundle_dir.as_posix()}"

# 1. Export finalized checkpoint first if not already exported:
python3 scripts/export_junkie_hf.py \\
  --checkpoint "{checkpoint_path.as_posix()}" \\
  --output_dir "$BUNDLE_DIR" \\
  --tokenizer triune_tokenizer.json \\
  --dtype bfloat16 \\
  --model_name "$HF_REPO"

# 2. Upload standalone bundle (model.safetensors + modeling_junkie_v2.py + config.json)
huggingface-cli upload "$HF_REPO" "$BUNDLE_DIR" . --repo-type model

# 3. Run full official splits (required by public leaderboards; no max_samples cap)
lm_eval \\
  --model hf \\
  --model_args "pretrained=$HF_REPO,trust_remote_code=True,dtype=bfloat16" \\
  --tasks arc_easy,arc_challenge,piqa,hellaswag,boolq,winogrande,mmlu,gsm8k \\
  --batch_size auto \\
  --output_path release/leaderboard_kit/hf_hub_and_community_evals/full_lm_eval_results.json

# Optional Open LLM Leaderboard v2 tasks via lighteval:
# lighteval accelerate "pretrained=$HF_REPO,trust_remote_code=True,dtype=bfloat16" \\
#   "leaderboard|ifeval|0|0,leaderboard|bbh|3|0,leaderboard|math_lvl_5|4|0,leaderboard|gpqa|0|0,leaderboard|musr|0|0,leaderboard|mmlu_pro|5|0"
""",
        encoding="utf-8",
    )

    yaml_lines = [
        f"model_id: {hf_repo_id}",
        "architecture: JunkieV2ForCausalLM",
        "trust_remote_code: true",
        "harness: lm-evaluation-harness",
        "full_official_split_results:",
    ]
    for task_name in ("arc_easy", "arc_challenge", "piqa", "hellaswag", "boolq", "winogrande", "mmlu", "gsm8k"):
        yaml_lines.append(f"  {task_name}: TBD_AFTER_FULL_EVAL")
    if dev_scores:
        yaml_lines.append("recorded_local_dev_subset_n150:")
        yaml_lines.append(f"  mode: {dev_scores['mode']}")
        for task_name, info in sorted(dev_scores["by_task"].items()):
            val = round(float(info.get("acc", 0.0)) * 100.0, 2)
            yaml_lines.append(f"  {task_name}: {val}")
    (eval_res_dir / "junkie_v2_1.5b.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    (hf_dir / "PR_CHECKLIST.md").write_text(
        f"""# Hugging Face Hub & Community Evals PR Checklist

1. Verify `{hf_bundle_dir.as_posix()}/modeling_junkie_v2.py` loads cleanly offline with `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`.
2. Push `{hf_bundle_dir.as_posix()}` to `{hf_repo_id}` as a **public** HF Hub model repo.
3. Run full-split `lm_eval` / `lighteval` (never submit `--max_samples 150` dev subset scores as official leaderboard entries).
4. Replace every `TBD_AFTER_FULL_EVAL` in `.eval_results/junkie_v2_1.5b.yaml` with the verified full-split output and open a PR to `huggingface/community-evals` alongside the raw harness JSON logs.
""",
        encoding="utf-8",
    )

    # 2. Hugging Face Upstream Transformers PR Checklist (for Open LLM Leaderboard v2)
    upstream_dir = out_dir / "hf_transformers_upstream_pr"
    upstream_dir.mkdir(parents=True, exist_ok=True)
    (upstream_dir / "UPSTREAM_PR_CHECKLIST.md").write_text(
        f"""# Upstream `huggingface/transformers` PR Checklist (Required for Open LLM Leaderboard v2)

Hugging Face Open LLM Leaderboard v2 cluster execution rejects `trust_remote_code=True`. To qualify for automated evaluation:

1. Fork `huggingface/transformers` and add:
   - `src/transformers/models/junkie_v2/configuration_junkie_v2.py` (from `{hf_bundle_dir.as_posix()}/configuration_junkie_v2.py`)
   - `src/transformers/models/junkie_v2/modeling_junkie_v2.py` (from `{hf_bundle_dir.as_posix()}/modeling_junkie_v2.py`)
2. Register `JunkieV2Config` and `JunkieV2ForCausalLM` in `MODEL_FOR_CAUSAL_LM_MAPPING_NAMES` and `AutoConfig`.
3. Add modular transformers model equivalence/integration tests (`tests/models/junkie_v2/test_modeling_junkie_v2.py`).
4. Once merged and shipped in a released `transformers` version, submit `{hf_repo_id}` with `tie_word_embeddings` & Safetensors on the HF Open LLM Leaderboard v2 Space.
""",
        encoding="utf-8",
    )

    # 3. OpenCompass Configs
    oc_dir = out_dir / "opencompass"
    oc_dir.mkdir(parents=True, exist_ok=True)
    (oc_dir / "opencompass_junkie_v2_hf.py").write_text(
        f"""from opencompass.models import HuggingFaceCausalLM

models = [
    dict(
        type=HuggingFaceCausalLM,
        abbr="junkie-v2-1.5b-lucid-machines",
        path="{hf_repo_id}",
        tokenizer_path="{hf_repo_id}",
        model_kwargs=dict(trust_remote_code=True, torch_dtype="bfloat16", device_map="auto"),
        tokenizer_kwargs=dict(trust_remote_code=True),
        max_out_len=512,
        max_seq_len=4096,
        batch_size=8,
        run_cfg=dict(num_gpus=1),
    )
]
""",
        encoding="utf-8",
    )
    (oc_dir / "opencompass_junkie_v2_api.py").write_text(
        f"""from opencompass.models import OpenAISDK

models = [
    dict(
        type=OpenAISDK,
        abbr="junkie-v2-1.5b-api",
        path="{hf_repo_id}",
        openai_api_base="http://localhost:8000/v1",
        key="ENV",
        meta_template=dict(
            round=[
                dict(role="HUMAN", api_role="USER"),
                dict(role="BOT", api_role="ASSISTANT", generate=True),
            ]
        ),
        query_per_second=4,
        max_out_len=512,
        max_seq_len=4096,
        batch_size=4,
    )
]
""",
        encoding="utf-8",
    )

    # 4. EvalPlus
    ep_dir = out_dir / "evalplus"
    ep_dir.mkdir(parents=True, exist_ok=True)
    (ep_dir / "run_evalplus_junkie.sh").write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail

# Generate HumanEval+ and MBPP+ completion JSONL files for EvalPlus PR submission
MODEL_PATH="{hf_bundle_dir.as_posix()}"

evalplus.evaluate \\
  --model "$MODEL_PATH" \\
  --dataset humaneval \\
  --backend hf \\
  --trust_remote_code \\
  --greedy

evalplus.evaluate \\
  --model "$MODEL_PATH" \\
  --dataset mbpp \\
  --backend hf \\
  --trust_remote_code \\
  --greedy

# Inspect generated JSONL files under evalplus_results/ before opening an EvalPlus PR.
""",
        encoding="utf-8",
    )

    # 5. LMSYS Chatbot Arena & Artificial Analysis (Live OpenAI-Compatible Memory-CPU API)
    arena_dir = out_dir / "arena_and_artificial_analysis"
    arena_dir.mkdir(parents=True, exist_ok=True)
    mem_flag = f' \\\n  --memory_dir "{memory_dir.as_posix()}"' if memory_dir is not None else ""
    bank_flag = f' \\\n  --cartridge_bank "{cartridge_bank.as_posix()}"' if cartridge_bank is not None else ""
    calib_flag = f' \\\n  --calm_calib_json "{calm_calib_json.as_posix()}"' if calm_calib_json is not None else ""
    (arena_dir / "serve_junkie_openai_api.sh").write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail

# Expose Lucid Machines Junkie v5 Memory-CPU OpenAI-compatible server (/v1/chat/completions, /v1/models)
export LUCID_MACHINES_HOST="${{LUCID_MACHINES_HOST:-0.0.0.0}}"
export LUCID_MACHINES_PORT="${{LUCID_MACHINES_PORT:-8000}}"

python3 -u scripts/serve_junkie_openai.py \\
  --checkpoint "{checkpoint_path.as_posix()}" \\
  --tokenizer_path triune_tokenizer.json \\
  --model_name "{hf_repo_id}"{mem_flag}{bank_flag}{calib_flag} \\
  --nvfp4 \\
  --unitary_loops \\
  --host "$LUCID_MACHINES_HOST" \\
  --port "$LUCID_MACHINES_PORT"
""",
        encoding="utf-8",
    )
    intake_payload = {
        "model_name": hf_repo_id,
        "provider": "Lucid Machines",
        "architecture": "JunkieV2ForCausalLM (MoE + GLA/DeltaNet + Memory-CPU + JEV + Conformal CALM)",
        "weights_access": "open-weights",
        "hf_repo_id": hf_repo_id,
        "checkpoint": checkpoint_path.as_posix(),
        "api_contract": {
            "base_url": "https://<your-public-domain>/v1",
            "models_endpoint": "/v1/models",
            "chat_endpoint": "/v1/chat/completions",
            "streaming": True,
            "tools_supported": True,
            "auth_header": "Authorization: Bearer $LUCID_MACHINES_API_KEY",
        },
        "verification_commands": {
            "endpoint_probe": f"python3 scripts/benchmark_openai_endpoint.py --base_url http://127.0.0.1:8000 --model_name {hf_repo_id}",
            "full_split_lm_eval": (
                f"lm_eval --model local-chat-completions "
                f'--model_args "model={hf_repo_id},base_url=http://127.0.0.1:8000/v1/chat/completions,num_concurrent=1" '
                f"--tasks mmlu,arc_challenge,gsm8k,hellaswag,winogrande --apply_chat_template"
            ),
        },
        "submission_portal": "https://artificialanalysis.ai/contact",
    }
    (arena_dir / "artificial_analysis_intake.json").write_text(
        json.dumps(intake_payload, indent=2),
        encoding="utf-8",
    )
    (arena_dir / "INTEGRATION_CHECKLIST.md").write_text(
        f"""# LMSYS Chatbot Arena (LMArena) & Artificial Analysis Integration Checklist

1. Complete full-weight & post-training passes on `{checkpoint_path.as_posix()}` so multi-turn chat, coding, and abstention are strong.
2. Start the Memory-CPU OpenAI API (`bash {arena_dir.as_posix()}/serve_junkie_openai_api.sh`) and run `python3 scripts/benchmark_openai_endpoint.py` to verify SSE streaming, TTFT/tok-s, and Omniscience probes.
3. Expose `/v1/models` and `/v1/chat/completions` behind HTTPS TLS with bearer auth (`LUCID_MACHINES_API_KEY`).
4. Run full-split evaluations (never submit `--max_samples 150` dev subsets as official entries).
5. Submit `{arena_dir.as_posix()}/artificial_analysis_intake.json` + live HTTPS endpoint via **https://artificialanalysis.ai/contact** and LMArena intake.
""",
        encoding="utf-8",
    )

    manifest = {
        "model_name": hf_repo_id,
        "checkpoint": checkpoint_path.as_posix(),
        "hf_bundle_dir": hf_bundle_dir.as_posix(),
        "kits": [
            "hf_hub_and_community_evals",
            "hf_transformers_upstream_pr",
            "opencompass",
            "evalplus",
            "arena_and_artificial_analysis",
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare public leaderboard kits for Junkie v5 by Lucid Machines.")
    parser.add_argument("--out_dir", type=Path, default=Path("release/leaderboard_kit"))
    parser.add_argument("--hf_repo_id", type=str, default="LucidMachines/Junkie-v5-2.1B")
    parser.add_argument("--hf_bundle_dir", type=Path, default=Path("release/hf_junkie_v5_2.1b"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/junkie_v5_frontier/junkie_v4_best.pt"),
    )
    parser.add_argument(
        "--benchmarks_json",
        type=Path,
        default=Path("benchmarks/junkie_v5_mc.json"),
    )
    parser.add_argument(
        "--memory_dir",
        type=Path,
        default=Path("checkpoints/junkie_v3_memory_cpu/memory_pack_v3"),
    )
    parser.add_argument(
        "--cartridge_bank",
        type=Path,
        default=Path("checkpoints/junkie_v3_memory_cpu/cartridge_bank_v3"),
    )
    parser.add_argument(
        "--calm_calib_json",
        type=Path,
        default=Path("checkpoints/junkie_v5_frontier/calm_jev_calibration.json"),
    )
    args = parser.parse_args()

    out = build_submission_kit(
        args.out_dir,
        hf_repo_id=args.hf_repo_id,
        hf_bundle_dir=args.hf_bundle_dir,
        checkpoint_path=args.checkpoint,
        benchmarks_json=args.benchmarks_json if args.benchmarks_json.exists() else None,
        memory_dir=args.memory_dir,
        cartridge_bank=args.cartridge_bank,
        calm_calib_json=args.calm_calib_json,
    )
    print(f"Prepared public leaderboard submission kit in: {out}")


if __name__ == "__main__":
    main()
