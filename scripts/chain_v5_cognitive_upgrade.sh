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
TURBO_LOCK="checkpoints/junkie_v5_turbo_final/.turbo.lock"
TURBO_BEST="checkpoints/junkie_v5_turbo_final/junkie_v4_chat_best.pt"
TURBO_CHAT_FALLBACK="checkpoints/junkie_v5_turbo_chat/junkie_v4_chat_best.pt"
TURBO_CPT_FALLBACK="checkpoints/junkie_v5_turbo_cpt/healed_best.pt"

COG_JSONL="data/junkie_v5_cognitive/cognitive_copy_reading_train.jsonl"
TIR_JSONL="data/junkie_v5_tir/original_tir_sft_train.jsonl"
SFT_JSONL="data/junkie_v2_sft/reasoning_math_sft_train.jsonl"

COG_DIR="checkpoints/junkie_v5_cognitive"
COG_BEST="${COG_DIR}/junkie_v4_chat_best.pt"
COG_FINAL="${COG_DIR}/junkie_v4_chat_final.pt"
COG_CALIB="${COG_DIR}/calm_jev_calibration.json"
STATUS_JSON="${COG_DIR}/v5_cognitive_status.json"
LOG_FILE="${COG_DIR}/v5_cognitive.log"

CURRENT_STAGE="init"
mkdir -p "$COG_DIR" data/junkie_v5_cognitive benchmarks release

exec 8>"$COG_DIR/.cognitive.lock"
flock -n 8 || { echo "Another v5 Cognitive Upgrade pipeline is already active." >&2; exit 1; }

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
    log "Junkie v5 Cognitive Upgrade FAILED during ${CURRENT_STAGE} at line ${line} (exit code ${rc})"
    exit "$rc"
}
trap 'on_err $LINENO' ERR

# Stage 17a: Build 100% Original Cognitive Copy + Extractive Reading + TIR Dataset (CPU)
CURRENT_STAGE="stage_17a_build_cognitive_dataset"
if [ ! -f "$COG_JSONL" ]; then
    log "Stage 17a: Building 100% original cognitive copy/multihop/abstention/reading/TIR corpus -> ${COG_JSONL}"
    write_status "$CURRENT_STAGE" "running" "Generating programmatic copy/multihop/abstain/TIR + SQuAD/chat mix"
    python3 -u scripts/build_cognitive_copy_dataset.py \
        --output_jsonl "$COG_JSONL" \
        --num_programmatic 10000 \
        --max_squad 8000 \
        --max_chat 4000 \
        --max_tir 3000 2>&1 | tee -a "$LOG_FILE"
fi

# GPU Barrier: Wait cleanly if Stage 16c/16d is still active on RTX 5070
CURRENT_STAGE="gpu_barrier_wait_turbo"
if [ -f "$TURBO_LOCK" ]; then
    while ! ( exec 7>"$TURBO_LOCK" && flock -n 7 ); do
        log "GPU Barrier: Waiting 30s for active Stage 16c/16d lock ($TURBO_LOCK) to release..."
        write_status "$CURRENT_STAGE" "waiting" "Waiting for Stage 16c/16d baseline eval/export to release RTX 5070 GPU"
        sleep 30
    done
    exec 7>&- || true
fi

INIT_CKPT="$TURBO_BEST"
if [ ! -f "$INIT_CKPT" ] && [ -f "$TURBO_CHAT_FALLBACK" ]; then
    INIT_CKPT="$TURBO_CHAT_FALLBACK"
fi
if [ ! -f "$INIT_CKPT" ] && [ -f "$TURBO_CPT_FALLBACK" ]; then
    INIT_CKPT="$TURBO_CPT_FALLBACK"
fi
if [ ! -f "$INIT_CKPT" ]; then
    echo "ERROR: Expected starting checkpoint $TURBO_BEST or fallback." >&2
    exit 1
fi

# Stage 17b: Pointer-Copy + Open-Book Cognitive Copy/Reading/TIR SFT (800 steps)
CURRENT_STAGE="stage_17b_pointer_copy_sft"
if [ ! -f "$COG_FINAL" ]; then
    SFT_ARGS=(--checkpoint "$INIT_CKPT")
    if [ -f "${COG_DIR}/junkie_v4_chat_latest.pt" ]; then
        SFT_ARGS=(--resume_from "${COG_DIR}/junkie_v4_chat_latest.pt")
    fi
    SRC_WEIGHTS='{"lucid_copy_distractor":0.12,"lucid_copy_multihop":0.08,"lucid_copy_abstain":0.08,"lucid_calc_copy_tir":0.10,"lucid_python_copy_tir":0.10,"lucid_multiturn_memory":0.08,"rajpurkar/squad_v2":0.10,"rajpurkar/squad_v2_unanswerable":0.02,"OpenAssistant/oasst1":0.10,"OpenAssistant/oasst2":0.08,"databricks/databricks-dolly-15k":0.10,"lucid_advanced_chat":0.02,"lucid_programmatic_chat":0.02}'
    COG_STEPS="${COG_STEPS:-800}"
    log "Stage 17b: Training ${COG_STEPS}-step PointerCopyHead + Cognitive Copy/Reading/TIR SFT -> ${COG_DIR}"
    write_status "$CURRENT_STAGE" "running" "PointerCopyHead + Cognitive Copy/Reading/TIR SFT (${COG_STEPS} steps)"
    python3 -u scripts/train_junkie_v4_chat_sft.py \
        "${SFT_ARGS[@]}" \
        --output_dir "$COG_DIR" \
        --tokenizer_path triune_tokenizer.json \
        --memory_dir "$V3_MEM" \
        --cartridge_bank "$V3_BANK" \
        --chat_jsonl "$COG_JSONL" \
        --reasoning_jsonl "$SFT_JSONL" \
        --tir_jsonl "$TIR_JSONL" \
        --tir_ratio 0.15 \
        --reasoning_ratio 0.05 \
        --source_weights_json "$SRC_WEIGHTS" \
        --enable_pointer_copy \
        --pointer_copy_dim 128 \
        --steps "$COG_STEPS" \
        --batch_size 4 \
        --grad_accum 2 \
        --seq_len 384 \
        --lr 1.2e-4 \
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
        --eval_every 200 \
        --save_every 200 \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 17c: Two-Track Fair Benchmarks + HF Export + Leaderboard Kit
CURRENT_STAGE="stage_17c_eval_and_export"
FINAL_CKPT="$COG_BEST"
if [ ! -f "$FINAL_CKPT" ]; then
    FINAL_CKPT="$COG_FINAL"
fi

if [ ! -f "benchmarks/junkie_v5_cognitive_standalone_mc.json" ]; then
    log "Stage 17c (1/4): Track 1 Standalone Neural Weights + PointerCopy MC Eval (n=150)"
    write_status "$CURRENT_STAGE" "running" "Track 1 Standalone MC eval (no NVMe RAG, n=150)"
    python3 -u scripts/eval_downstream.py \
        --checkpoint "$FINAL_CKPT" \
        --tokenizer triune_tokenizer.json \
        --device cuda \
        --dense_core_only \
        --tasks "arc_easy,arc_challenge,piqa,hellaswag,boolq,winogrande,mmlu" \
        --modes "loops_2,adaptive_calm" \
        --max_samples 150 \
        --output_json benchmarks/junkie_v5_cognitive_standalone_mc.json 2>&1 | tee -a "$LOG_FILE"
fi

if [ ! -f "benchmarks/junkie_v5_cognitive_memcpu_mc.json" ]; then
    log "Stage 17c (2/4): Track 2 Full Memory-CPU + PointerCopy + Conformal CALM+JEV MC Eval (n=150)"
    write_status "$CURRENT_STAGE" "running" "Track 2 Full Memory-CPU MC eval (3.83M NVMe RAG, n=150)"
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
        --calm_calib_json "$COG_CALIB" \
        --tasks "arc_easy,arc_challenge,piqa,hellaswag,boolq,winogrande,mmlu" \
        --modes "loops_2,loops_4,adaptive_calm" \
        --max_samples 150 \
        --output_json benchmarks/junkie_v5_cognitive_memcpu_mc.json 2>&1 | tee -a "$LOG_FILE"
fi

if [ ! -f "benchmarks/junkie_v5_cognitive_tir_gsm8k.json" ]; then
    log "Stage 17c (3/4): Track 2 Verifier + Tree-Search GSM8K TIR Evaluation (n=60)"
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
        --calm_calib_json "$COG_CALIB" \
        --tasks "gsm8k" \
        --modes "adaptive_calm" \
        --gsm8k_samples 4 \
        --gsm8k_temperature 0.35 \
        --gsm8k_max_new_tokens 128 \
        --use_tir \
        --verifier_guided_gsm8k \
        --jev_tree_search \
        --max_samples 60 \
        --output_json benchmarks/junkie_v5_cognitive_tir_gsm8k.json 2>&1 | tee -a "$LOG_FILE"
fi

log "Stage 17c (4/4): Exporting Standalone HF Bundle & Leaderboard Kit -> release/hf_junkie_v5_cognitive"
write_status "$CURRENT_STAGE" "running" "Exporting standalone HF bundle + leaderboard kit"
CUDA_VISIBLE_DEVICES='' python3 -u scripts/export_junkie_hf.py \
    --checkpoint "$FINAL_CKPT" \
    --output_dir release/hf_junkie_v5_cognitive \
    --tokenizer triune_tokenizer.json \
    --dtype bfloat16 \
    --benchmarks_json benchmarks/junkie_v5_cognitive_standalone_mc.json benchmarks/junkie_v5_cognitive_memcpu_mc.json \
    --model_name "LucidMachines/Junkie-v5-2.1B-Cognitive" 2>&1 | tee -a "$LOG_FILE"

CUDA_VISIBLE_DEVICES='' python3 -u scripts/prepare_leaderboard_submissions.py \
    --out_dir release/leaderboard_kit \
    --hf_repo_id "LucidMachines/Junkie-v5-2.1B-Cognitive" \
    --hf_bundle_dir release/hf_junkie_v5_cognitive \
    --checkpoint "$FINAL_CKPT" \
    --memory_dir "$V3_MEM" \
    --cartridge_bank "$V3_BANK" \
    --calm_calib_json "$COG_CALIB" \
    --benchmarks_json benchmarks/junkie_v5_cognitive_memcpu_mc.json 2>&1 | tee -a "$LOG_FILE"

write_status "complete" "done" "Junkie v5 Cognitive PointerCopy + OpenBook SFT + 2-Track Eval + HF export complete"
log "Junkie v5 Cognitive Upgrade pipeline COMPLETED cleanly."
