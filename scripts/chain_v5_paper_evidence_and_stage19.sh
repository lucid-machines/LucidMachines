#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

source /home/yasho4867/venvs/triune/bin/activate
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(nproc)}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export MALLOC_MMAP_THRESHOLD_="131072"
export HF_HUB_DISABLE_XET="1"

RUN_ROOT="checkpoints/paper_evidence_run"
LOG_FILE="${RUN_ROOT}/pipeline.log"
STATUS_JSON="${RUN_ROOT}/status.json"
INIT_CKPT="checkpoints/junkie_v5_usable_rlvr/junkie_v4_best.pt"
mkdir -p "$RUN_ROOT" benchmarks

exec 9>>"$RUN_ROOT/.paper_evidence.lock"
if [[ "${1:-}" == "--status" ]]; then
    live=1
    if flock -n 9; then live=0; fi
    python3 - "$STATUS_JSON" "$live" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
status = json.loads(path.read_text()) if path.exists() else {"state": "not_started"}
status["lock_held"] = sys.argv[2] == "1"
if not status["lock_held"] and status["state"] == "running":
    status["state"] = "interrupted"
print(json.dumps(status))
PY
    exit 0
fi
flock -n 9 || { echo "Paper evidence & Stage 19 pipeline is already running." >&2; exit 1; }

CURRENT_STAGE="init"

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
    log "Pipeline FAILED during ${CURRENT_STAGE} at line ${line} (exit code ${rc})"
    exit "$rc"
}
trap 'on_err $LINENO' ERR
trap 'write_status "$CURRENT_STAGE" interrupted "Received termination signal"; exit 130' INT TERM HUP

# 1. Fixed Evaluator Baseline + MoE Health + Held-Out BPB on pre-Stage-19 2.35B Checkpoint
CURRENT_STAGE="step1_fixed_eval_and_moe_health"
STEP1_JSON="benchmarks/junkie_v5_pre_stage19_health_and_eval.json"
if [ ! -f "$STEP1_JSON" ] && [ -f "$INIT_CKPT" ]; then
    log "Step 1/4: Fixed Evaluator + MoE Health + Held-Out BPB -> ${STEP1_JSON}"
    write_status "$CURRENT_STAGE" "running" "Fixed eval_downstream + MoE dead-expert/entropy + BPB (loops_2, n=150)"
    python3 -u scripts/eval_downstream.py \
        --checkpoint "$INIT_CKPT" \
        --tokenizer triune_tokenizer.json \
        --device cuda \
        --nvfp4 \
        --tasks "arc_easy,arc_challenge,piqa,hellaswag,boolq,winogrande,mmlu" \
        --modes "loops_2" \
        --max_samples 150 \
        --bpb_file data/fineweb_edu_real.jsonl \
        --bpb_max_docs 64 \
        --log_moe_health \
        --output_json "$STEP1_JSON" 2>&1 | tee -a "$LOG_FILE"
fi

# 2. Paper 2 & Junkie Ablation: Equal-Tokens + Equal-FLOPs Dense vs Plain-GLA vs Junkie + 5-Variant Component Ablation
CURRENT_STAGE="step2_dense_vs_junkie_and_components"
STEP2_JSON="benchmarks/dense_vs_junkie_ablation_medium.json"
if [ ! -f "$STEP2_JSON" ]; then
    log "Step 2/4: Equal-Tokens + Equal-FLOPs Dense/GLA/Junkie + Component Ablation -> ${STEP2_JSON}"
    write_status "$CURRENT_STAGE" "running" "Matched Dense SDPA vs Plain-GLA vs Junkie (equal tokens & equal FLOPs) + 5-variant component ablation"
    python3 -u scripts/benchmark_dense_vs_junkie.py \
        --scale medium \
        --steps 400 \
        --batch_size 4 \
        --seq_len 512 \
        --lr 3.0e-4 \
        --shard_dirs "data/junkie_v2_shards/junkie_stage1:1.0" \
        --tokenizer_path triune_tokenizer.json \
        --match_equal_flops \
        --run_component_ablation \
        --device cuda \
        --seed 42 \
        --output_json "$STEP2_JSON" 2>&1 | tee -a "$LOG_FILE"
fi

# 3a. Paper 1 Fair LR-Swept Memory-Matched Optimizer Benchmark (FP32 Master Weights + BF16 Autocast)
CURRENT_STAGE="step3a_optimizer_sweep_fp32_master"
STEP3A_JSON="benchmarks/optimizer_lr_sweep_fp32_master.json"
if [ ! -f "$STEP3A_JSON" ]; then
    log "Step 3a/4: Paper 1 LR-Swept Optimizer Benchmark (fp32_master, moe75m, 5 seeds) -> ${STEP3A_JSON}"
    write_status "$CURRENT_STAGE" "running" "LR-swept 7-optimizer 5-seed benchmark at moe75m (fp32_master)"
    python3 -u scripts/benchmark_optimizer_lr_sweep.py \
        --scale moe75m \
        --optimizers "adamw,adamw_8bit,muon_adamw,lion,adafactor,galore_r16,centroid_steer" \
        --weight_precision fp32_master \
        --sweep_steps 200 \
        --eval_steps 500 \
        --seeds "42,1337,2026,777,1024" \
        --batch_size 4 \
        --seq_len 512 \
        --rank 16 \
        --shard_dirs "data/junkie_v2_shards/junkie_stage1:1.0" \
        --tokenizer_path triune_tokenizer.json \
        --device cuda \
        --resume_trials --output_json "$STEP3A_JSON" 2>&1 | tee -a "$LOG_FILE"
fi

# 3b. Paper 1 Fair LR-Swept Memory-Matched Optimizer Benchmark (Pure BF16 + Identical Stochastic Rounding)
CURRENT_STAGE="step3b_optimizer_sweep_bf16_sr"
STEP3B_JSON="benchmarks/optimizer_lr_sweep_bf16_sr.json"
if [ ! -f "$STEP3B_JSON" ]; then
    log "Step 3b/4: Paper 1 LR-Swept Optimizer Benchmark (bf16_sr, moe75m, 5 seeds) -> ${STEP3B_JSON}"
    write_status "$CURRENT_STAGE" "running" "LR-swept 7-optimizer 5-seed benchmark at moe75m (bf16_sr parity)"
    python3 -u scripts/benchmark_optimizer_lr_sweep.py \
        --scale moe75m \
        --optimizers "adamw,adamw_8bit,muon_adamw,lion,adafactor,galore_r16,centroid_steer" \
        --weight_precision bf16_sr \
        --sweep_steps 200 \
        --eval_steps 500 \
        --seeds "42,1337,2026,777,1024" \
        --batch_size 4 \
        --seq_len 512 \
        --rank 16 \
        --shard_dirs "data/junkie_v2_shards/junkie_stage1:1.0" \
        --tokenizer_path triune_tokenizer.json \
        --device cuda \
        --resume_trials --output_json "$STEP3B_JSON" 2>&1 | tee -a "$LOG_FILE"
fi

# 4. Launch Stage 19 Ignition on Full 2.35B Junkie v5
CURRENT_STAGE="step4_stage19_ignition"
log "Step 4/4: Rolling into Stage 19 Ignition (Full 2.35B Junkie v5)"
write_status "$CURRENT_STAGE" "running" "Running scripts/chain_v5_stage19_ignition.sh on full 2.35B Junkie v5"
if [[ ! -f "$RUN_ROOT/stage19.finished" ]]; then
    bash scripts/chain_v5_stage19_ignition.sh 2>&1 | tee -a "$LOG_FILE"
    touch "$RUN_ROOT/stage19.finished"
fi

CURRENT_STAGE="optimizer_boundary_followup"
write_status "$CURRENT_STAGE" "running" "Checking learning-rate boundary winners"
PAPER_LOCK_FD=9 python3 -u scripts/extend_paper_lr_sweep.py 2>&1 | tee -a "$LOG_FILE"

write_status "complete" "done" "All Paper 1/2 evidence benchmarks + Stage 19 Ignition completed cleanly"
log "Paper evidence + Stage 19 pipeline COMPLETED cleanly."
