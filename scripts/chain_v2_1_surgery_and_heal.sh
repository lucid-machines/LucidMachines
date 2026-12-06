#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

source /home/yasho4867/venvs/triune/bin/activate
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export MALLOC_MMAP_THRESHOLD_="131072"
export HF_HUB_DISABLE_XET="1"

if [ -z "${HF_TOKEN:-}" ] && [ -f ".env" ]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi

SLEEP_DIR="checkpoints/junkie_v2_1.5b_sleep_mutated"
EVOLVE_DIR="checkpoints/junkie_v2_1.5b_evolved"
V21_DIR="checkpoints/junkie_v2_1_upgraded"
STATUS_JSON="${V21_DIR}/v2_1_chain_status.json"
LOG_FILE="${V21_DIR}/v2_1_chain.log"
CURRENT_STAGE="init"
mkdir -p "$V21_DIR" benchmarks release

log() {
    printf '[%s] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*" | tee -a "$LOG_FILE"
}

write_status() {
    local stage="$1"
    local state="$2"
    local detail="${3:-}"
    python3 - "$STATUS_JSON" "$stage" "$state" "$detail" <<'PY'
import json, os, sys, time
path, stage, state, detail = sys.argv[1:5]
payload = {
    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "stage": stage,
    "state": state,
    "detail": detail,
}
tmp = path + ".tmp"
with open(tmp, "w", encoding="utf-8") as fp:
    json.dump(payload, fp, indent=2)
os.replace(tmp, path)
PY
}

on_err() {
    local rc=$?
    local line=${1:-unknown}
    write_status "$CURRENT_STAGE" "failed" "Failed at line ${line} (exit code ${rc})"
    log "Junkie v2.1 auto-chain FAILED during ${CURRENT_STAGE} at line ${line} (exit code ${rc})"
    exit "$rc"
}
trap 'on_err $LINENO' ERR

CURRENT_STAGE="waiting_for_stage_7"
write_status "$CURRENT_STAGE" "waiting" "Waiting for Stages 4.5-7 (benchmarks/junkie_v2_1.5b_post_sleep_memory.json) to finish"
log "Armed Stage 8+ Junkie v2.1 Surgical Upgrade, Healing, GRPO RL & Export watcher"

while true; do
    if [ -f "benchmarks/junkie_v2_1.5b_post_sleep_memory.json" ] \
        && [ -f "${SLEEP_DIR}/evolved_best.pt" ] \
        && ! pgrep -f '[c]hain_post_ingest_sleep_1.5b.sh' >/dev/null 2>&1 \
        && ! pgrep -f '[e]volve_junkie_v2.py' >/dev/null 2>&1 \
        && ! pgrep -f '[e]val_downstream.py' >/dev/null 2>&1; then
        break
    fi
    sleep 20
done

# Stage 8: Zero-Loss Surgical Upgrade (CPU) -> 64x fine-grained experts + Dormant Recycling + FastSwiGLU + DeltaNet + Coda SDPA + Per-Token Halting
CURRENT_STAGE="stage_8_surgical_upgrade"
if [ ! -f "${V21_DIR}/surgery_init.pt" ]; then
    STAGE8_SRC_CKPT=$(python3 - "${EVOLVE_DIR}/evolved_best.pt" "${SLEEP_DIR}/evolved_best.pt" "benchmarks/junkie_v2_1.5b_post_evolve_memory.json" "benchmarks/junkie_v2_1.5b_post_sleep_memory.json" <<'PY'
import json, pathlib, sys
evolve_ckpt, sleep_ckpt, evolve_json, sleep_json = sys.argv[1:5]
def score(path):
    p = pathlib.Path(path)
    if not p.is_file():
        return (-1.0, -1.0)
    data = json.loads(p.read_text(encoding="utf-8"))
    m = (data.get("modes") or {}).get("loops_2") or {}
    return (float(m.get("macro_acc", -1.0)), float(m.get("macro_acc_norm", -1.0)))
s_evolve = score(evolve_json)
s_sleep = score(sleep_json)
chosen = sleep_ckpt if (s_sleep >= s_evolve and pathlib.Path(sleep_ckpt).is_file()) else evolve_ckpt
print(
    f"Selected {chosen} (stage4 loops_2={s_evolve[0]:.4f}/{s_evolve[1]:.4f}, "
    f"stage6 loops_2={s_sleep[0]:.4f}/{s_sleep[1]:.4f})",
    file=sys.stderr,
)
print(chosen)
PY
    )
    log "Stage 8: Running Junkie v2 -> v2.1 Surgical Upgrade on CPU (source=${STAGE8_SRC_CKPT})"
    write_status "$CURRENT_STAGE" "running" "Slicing 16->64 experts, recycling dormant neurons, enabling FastSwiGLU, DeltaNet, Coda SDPA & per-token halting"
    python3 -u scripts/upgrade_junkie_v2_1.py \
        --checkpoint "$STAGE8_SRC_CKPT" \
        --output "${V21_DIR}/surgery_init.pt" \
        --split_factor 4 \
        --use_swiglu \
        --use_delta_rule \
        --coda_sdpa_alpha 0.25 \
        --per_token_halting \
        --recycle_fraction 0.10 \
        --symmetry_noise 1e-4 \
        --device cpu 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 9: Full-Stack GPU Healing + Verifiable GRPO RL
CURRENT_STAGE="stage_9_heal_and_grpo"
if [ ! -f "${V21_DIR}/healed_best.pt" ]; then
    log "Stage 9: Healing Junkie v2.1 + Verifiable GRPO RL (BF16 SR + CentroidSteer + Muon + TriangularCore + NVFP4 frozen logic)"
    write_status "$CURRENT_STAGE" "running" "Annealing Coda SDPA alpha 0.25->1.00 and running verifiable GRPO RL"
    python3 -u scripts/heal_and_grpo_junkie_v2_1.py \
        --checkpoint "${V21_DIR}/surgery_init.pt" \
        --output_dir "$V21_DIR" \
        --tokenizer_path triune_tokenizer.json \
        --memory_dir "${EVOLVE_DIR}/memory_pack" \
        --memory_alpha 0.12 \
        --heal_steps 400 \
        --grpo_steps 12 \
        --grpo_group_size 4 \
        --batch_size 1 \
        --grad_accum 8 \
        --seq_len 512 \
        --nvfp4_frozen_logic_experts \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 10: Downstream Evaluation on Junkie v2.1
CURRENT_STAGE="stage_10_v2_1_eval"
if [ ! -f "benchmarks/junkie_v2_1_upgraded_memory.json" ]; then
    log "Stage 10: Evaluating healed Junkie v2.1 + Engram Memory across 8 public benchmarks"
    write_status "$CURRENT_STAGE" "running" "Evaluating ${V21_DIR}/healed_best.pt + memory_pack across 8 public benchmarks"
    python3 -u scripts/eval_downstream.py \
        --checkpoint "${V21_DIR}/healed_best.pt" \
        --tokenizer triune_tokenizer.json \
        --device cuda \
        --nvfp4 \
        --memory_dir "${EVOLVE_DIR}/memory_pack" \
        --memory_alpha 0.12 \
        --tasks "arc_easy,arc_challenge,piqa,hellaswag,boolq,winogrande,mmlu,gsm8k" \
        --modes "loops_2,adaptive_calm" \
        --max_samples 150 \
        --output_json benchmarks/junkie_v2_1_upgraded_memory.json 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 11: Standalone Hugging Face Bundle + 5-Leaderboard Submission Kit
CURRENT_STAGE="stage_11_hf_and_leaderboard_kit"
log "Stage 11: Exporting standalone HF Junkie v2.1 bundle & 5-platform leaderboard kit"
write_status "$CURRENT_STAGE" "running" "Exporting release/hf_junkie_v2_1_1.5b and release/leaderboard_kit"
python3 -u scripts/export_junkie_hf.py \
    --checkpoint "${V21_DIR}/healed_best.pt" \
    --output_dir release/hf_junkie_v2_1_1.5b \
    --tokenizer triune_tokenizer.json \
    --memory_dir "${EVOLVE_DIR}/memory_pack" \
    --dtype bfloat16 \
    --benchmarks_json benchmarks/junkie_v2_1.5b_post_sleep_memory.json benchmarks/junkie_v2_1_upgraded_memory.json \
    --model_name LucidMachines/Junkie-v2.1-1.5B 2>&1 | tee -a "$LOG_FILE"

python3 -u scripts/prepare_leaderboard_submissions.py \
    --out_dir release/leaderboard_kit \
    --hf_repo_id LucidMachines/Junkie-v2.1-1.5B \
    --hf_bundle_dir release/hf_junkie_v2_1_1.5b \
    --checkpoint "${V21_DIR}/healed_best.pt" \
    --benchmarks_json benchmarks/junkie_v2_1_upgraded_memory.json 2>&1 | tee -a "$LOG_FILE"

CURRENT_STAGE="completed"
log "Junkie v2.1 Full-Stack Surgery, Healing, GRPO & Release Kit (Stages 8-11) completed cleanly!"
write_status "completed" "completed" "Stages 8-11 finished cleanly -> benchmarks/junkie_v2_1_upgraded_memory.json + release/hf_junkie_v2_1_1.5b"
