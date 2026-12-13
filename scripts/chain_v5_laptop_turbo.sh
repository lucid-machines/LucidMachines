#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

source /home/yasho4867/venvs/triune/bin/activate
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export MALLOC_MMAP_THRESHOLD_="131072"
export HF_HUB_DISABLE_XET="1"

V3_MEM="checkpoints/junkie_v3_memory_cpu/memory_pack_v3"
V3_BANK="checkpoints/junkie_v3_memory_cpu/cartridge_bank_v3"
V5_LOCK="checkpoints/junkie_v5_frontier/.chain.lock"
V5_BEST="checkpoints/junkie_v5_frontier/junkie_v4_best.pt"
V5_CPT_FALLBACK="checkpoints/junkie_v5_cpt/healed_best.pt"
SFT_JSONL="data/junkie_v2_sft/reasoning_math_sft_train.jsonl"
CHAT_JSONL="data/junkie_v4_chat/human_chat_sft_train.jsonl"
TIR_JSONL="data/junkie_v5_tir/original_tir_sft_train.jsonl"

TURBO_CPT_DIR="checkpoints/junkie_v5_turbo_cpt"
TURBO_CPT_CKPT="${TURBO_CPT_DIR}/healed_best.pt"
TURBO_CHAT_DIR="checkpoints/junkie_v5_turbo_chat"
TURBO_CHAT_BEST="${TURBO_CHAT_DIR}/junkie_v4_chat_best.pt"
TURBO_CHAT_FINAL="${TURBO_CHAT_DIR}/junkie_v4_chat_final.pt"
TURBO_FINAL_DIR="checkpoints/junkie_v5_turbo_final"
TURBO_FINAL_BEST="${TURBO_FINAL_DIR}/junkie_v4_chat_best.pt"
TURBO_FINAL_DONE="${TURBO_FINAL_DIR}/junkie_v4_chat_final.pt"
TURBO_CALIB_JSON="${TURBO_FINAL_DIR}/calm_jev_calibration.json"

STATUS_JSON="${TURBO_FINAL_DIR}/v5_turbo_status.json"
LOG_FILE="${TURBO_FINAL_DIR}/v5_turbo.log"
CURRENT_STAGE="init"
mkdir -p "$TURBO_CPT_DIR" "$TURBO_CHAT_DIR" "$TURBO_FINAL_DIR" benchmarks release

exec 8>"$TURBO_FINAL_DIR/.turbo.lock"
flock -n 8 || { echo "Another v5 Laptop Turbo pipeline is already active." >&2; exit 1; }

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
    log "Junkie v5 Laptop Turbo FAILED during ${CURRENT_STAGE} at line ${line} (exit code ${rc})"
    exit "$rc"
}
trap 'on_err $LINENO' ERR

# GPU Barrier: Wait cleanly if v5 chain lock is active (Stage 15f/15g)
CURRENT_STAGE="gpu_barrier_wait_v5"
if [ -f "$V5_LOCK" ]; then
    while ! ( exec 7>"$V5_LOCK" && flock -n 7 ); do
        log "GPU Barrier: Waiting 30s for active v5 eval/export lock ($V5_LOCK) to release..."
        write_status "$CURRENT_STAGE" "waiting" "Waiting for Stage 15f/15g eval/export to release RTX 5070 GPU"
        sleep 30
    done
    exec 7>&- || true
fi

INIT_CKPT="$V5_BEST"
if [ ! -f "$INIT_CKPT" ] && [ -f "$V5_CPT_FALLBACK" ]; then
    INIT_CKPT="$V5_CPT_FALLBACK"
fi
if [ ! -f "$INIT_CKPT" ]; then
    echo "ERROR: Expected starting checkpoint $V5_BEST or $V5_CPT_FALLBACK." >&2
    exit 1
fi

# Stage 16a: Dense-Core Laptop Turbo CPT on 39 GB shards (~32.8M tokens in BF16 at 15K-35K tok/s)
CURRENT_STAGE="stage_16a_dense_core_cpt"
if [ ! -f "$TURBO_CPT_CKPT" ]; then
    TURBO_CPT_STEPS="${TURBO_CPT_STEPS:-4000}"
    log "Stage 16a: Running ${TURBO_CPT_STEPS}-step Dense-Core Laptop Turbo CPT (unfrozen embeddings + 275M core) -> ${TURBO_CPT_DIR}"
    write_status "$CURRENT_STAGE" "running" "Dense-Core Laptop Turbo CPT (${TURBO_CPT_STEPS} steps, 39 GB local shards, BF16)"
    python3 -u scripts/heal_and_grpo_junkie_v2_1.py \
        --checkpoint "$INIT_CKPT" \
        --output_dir "$TURBO_CPT_DIR" \
        --tokenizer_path triune_tokenizer.json \
        --memory_dir "$V3_MEM" \
        --shard_dirs "data/junkie_v2_shards/junkie_stage1:0.50,data/junkie_v2_shards/junkie_knowledge_2026:0.25,data/junkie_v2_shards/junkie_reasoning_2026:0.25" \
        --sft_ratio 0.0 \
        --disable_nvme_sync_in_train \
        --dense_core_only \
        --no-freeze_embeddings \
        --train_memory_gate \
        --heal_steps "$TURBO_CPT_STEPS" \
        --grpo_steps 0 \
        --batch_size 4 \
        --grad_accum 4 \
        --seq_len 512 \
        --lr 3.0e-4 \
        --elastic_loops "2,3" \
        --start_coda_alpha 1.0 \
        --end_coda_alpha 1.0 \
        --grad_ckpt_mode half \
        --eval_every 500 \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 16b: Pass A Pure Fluent English & Reading Comprehension SFT (0% <calc>, unfrozen embeddings)
CURRENT_STAGE="stage_16b_fluent_chat_sft"
if [ ! -f "$TURBO_CHAT_FINAL" ]; then
    CHAT_ARGS=(--checkpoint "$TURBO_CPT_CKPT")
    if [ -f "${TURBO_CHAT_DIR}/junkie_v4_chat_latest.pt" ]; then
        CHAT_ARGS=(--resume_from "${TURBO_CHAT_DIR}/junkie_v4_chat_latest.pt")
    fi
    log "Stage 16b: Running 600-step Pass A Pure Fluent English & Reading Comprehension SFT -> ${TURBO_CHAT_DIR}"
    write_status "$CURRENT_STAGE" "running" "Pass A pure chat & reading comprehension SFT (0% TIR, unfrozen embeddings, JEV InfoNCE)"
    python3 -u scripts/train_junkie_v4_chat_sft.py \
        "${CHAT_ARGS[@]}" \
        --output_dir "$TURBO_CHAT_DIR" \
        --tokenizer_path triune_tokenizer.json \
        --memory_dir "$V3_MEM" \
        --cartridge_bank "$V3_BANK" \
        --chat_jsonl "$CHAT_JSONL" \
        --reasoning_jsonl "$SFT_JSONL" \
        --tir_ratio 0.0 \
        --reasoning_ratio 0.0 \
        --steps 600 \
        --batch_size 4 \
        --grad_accum 2 \
        --seq_len 384 \
        --lr 8.0e-5 \
        --warmup_steps 40 \
        --min_lr_ratio 0.10 \
        --jev_loss_weight 0.05 \
        --memory_infonce_weight 0.05 \
        --distractor_hardening \
        --elastic_loops "2,3" \
        --dense_core_only \
        --no-freeze_embeddings \
        --train_episodic_cross_attn \
        --disable_nvme_sync_in_train \
        --grad_ckpt_mode half \
        --balanced_sampling \
        --calm_logit_fusion \
        --eval_every 150 \
        --save_every 150 \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 16c: Pass B Precision TIR + Memory-CPU Polish (15% TIR / 5% Reasoning / 80% Chat)
CURRENT_STAGE="stage_16c_tir_memory_polish"
if [ ! -f "$TURBO_FINAL_DONE" ]; then
    POLISH_ARGS=(--checkpoint "$TURBO_CHAT_BEST")
    if [ -f "${TURBO_FINAL_DIR}/junkie_v4_chat_latest.pt" ]; then
        POLISH_ARGS=(--resume_from "${TURBO_FINAL_DIR}/junkie_v4_chat_latest.pt")
    fi
    log "Stage 16c: Running 300-step Pass B Precision TIR + Memory-CPU Polish -> ${TURBO_FINAL_DIR}"
    write_status "$CURRENT_STAGE" "running" "Pass B gentle 15% TIR + Memory-CPU polish (lr=3e-5)"
    python3 -u scripts/train_junkie_v4_chat_sft.py \
        "${POLISH_ARGS[@]}" \
        --output_dir "$TURBO_FINAL_DIR" \
        --tokenizer_path triune_tokenizer.json \
        --memory_dir "$V3_MEM" \
        --cartridge_bank "$V3_BANK" \
        --chat_jsonl "$CHAT_JSONL" \
        --reasoning_jsonl "$SFT_JSONL" \
        --tir_jsonl "$TIR_JSONL" \
        --tir_ratio 0.15 \
        --reasoning_ratio 0.05 \
        --steps 300 \
        --batch_size 4 \
        --grad_accum 2 \
        --seq_len 384 \
        --lr 3.0e-5 \
        --warmup_steps 20 \
        --min_lr_ratio 0.10 \
        --jev_loss_weight 0.05 \
        --memory_infonce_weight 0.05 \
        --distractor_hardening \
        --elastic_loops "2,3" \
        --dense_core_only \
        --no-freeze_embeddings \
        --train_episodic_cross_attn \
        --disable_nvme_sync_in_train \
        --grad_ckpt_mode half \
        --balanced_sampling \
        --calm_logit_fusion \
        --eval_every 100 \
        --save_every 100 \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 16d: Full Dense-Core + 3.83M NVMe RAG + Conformal CALM+JEV Eval + HF Export
CURRENT_STAGE="stage_16d_eval_and_export"
FINAL_CKPT="$TURBO_FINAL_BEST"
if [ ! -f "$FINAL_CKPT" ]; then
    FINAL_CKPT="$TURBO_FINAL_DONE"
fi

if [ ! -f "benchmarks/junkie_v5_turbo_mc.json" ]; then
    log "Stage 16d (1/3): Conformal CALM+JEV calibration + 7 MC evals (Dense-Core + 3.83M NVMe RAG)"
    write_status "$CURRENT_STAGE" "running" "Conformal CALM+JEV + 7 MC evals (n=150)"
    python3 -u scripts/eval_downstream.py \
        --checkpoint "$FINAL_CKPT" \
        --tokenizer triune_tokenizer.json \
        --device cuda \
        --dense_core_only \
        --memory_dir "$V3_MEM" \
        --cartridge_bank "$V3_BANK" \
        --nvme_rag \
        --calm_logit_fusion \
        --calm_fusion_max_lambda 0.45 \
        --memory_alpha 0.12 \
        --auto_calibrate_calm \
        --calm_calib_json "$TURBO_CALIB_JSON" \
        --tasks "arc_easy,arc_challenge,piqa,hellaswag,boolq,winogrande,mmlu" \
        --modes "loops_2,loops_4,adaptive_calm" \
        --max_samples 150 \
        --output_json benchmarks/junkie_v5_turbo_mc.json 2>&1 | tee -a "$LOG_FILE"
fi

if [ ! -f "benchmarks/junkie_v5_turbo_tir_gsm8k.json" ]; then
    log "Stage 16d (2/3): Verifier + Tree-Search GSM8K TIR evaluation"
    write_status "$CURRENT_STAGE" "running" "GSM8K TIR + verifier voting evaluation (n=60)"
    python3 -u scripts/eval_downstream.py \
        --checkpoint "$FINAL_CKPT" \
        --tokenizer triune_tokenizer.json \
        --device cuda \
        --dense_core_only \
        --memory_dir "$V3_MEM" \
        --cartridge_bank "$V3_BANK" \
        --nvme_rag \
        --calm_logit_fusion \
        --calm_fusion_max_lambda 0.45 \
        --memory_alpha 0.12 \
        --calm_calib_json "$TURBO_CALIB_JSON" \
        --tasks "gsm8k" \
        --modes "adaptive_calm" \
        --gsm8k_samples 4 \
        --gsm8k_temperature 0.35 \
        --gsm8k_max_new_tokens 128 \
        --use_tir \
        --verifier_guided_gsm8k \
        --jev_tree_search \
        --max_samples 60 \
        --output_json benchmarks/junkie_v5_turbo_tir_gsm8k.json 2>&1 | tee -a "$LOG_FILE"
fi

log "Stage 16d (3/3): Exporting HuggingFace bundle & Front-Runner leaderboard kit -> release/hf_junkie_v5_turbo"
write_status "$CURRENT_STAGE" "running" "Exporting HF bundle + leaderboard kit"
CUDA_VISIBLE_DEVICES='' python3 -u scripts/export_junkie_hf.py \
    --checkpoint "$FINAL_CKPT" \
    --output_dir release/hf_junkie_v5_turbo \
    --tokenizer triune_tokenizer.json \
    --dtype bfloat16 \
    --model_name "LucidMachines/Junkie-v5-2.1B-Turbo" 2>&1 | tee -a "$LOG_FILE"

CUDA_VISIBLE_DEVICES='' python3 -u scripts/prepare_leaderboard_submissions.py \
    --out_dir release/leaderboard_kit \
    --hf_repo_id "LucidMachines/Junkie-v5-2.1B-Turbo" \
    --hf_bundle_dir release/hf_junkie_v5_turbo \
    --checkpoint "$FINAL_CKPT" \
    --memory_dir "$V3_MEM" \
    --cartridge_bank "$V3_BANK" \
    --calm_calib_json "$TURBO_CALIB_JSON" \
    --benchmarks_json benchmarks/junkie_v5_turbo_mc.json 2>&1 | tee -a "$LOG_FILE"

write_status "complete" "done" "Junkie v5 Laptop Turbo CPT + fluent Chat + TIR + Eval + HF export complete"
log "Junkie v5 Laptop Turbo pipeline COMPLETED cleanly."
