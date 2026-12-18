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

V3_MEM="checkpoints/junkie_v3_memory_cpu/memory_pack_v3"
V3_BANK="checkpoints/junkie_v3_memory_cpu/cartridge_bank_v3"
BASE_CPT_CKPT="checkpoints/junkie_v5_turbo_cpt/healed_best.pt"
FALLBACK_CKPT="checkpoints/junkie_v5_turbo_final/junkie_v4_chat_best.pt"

COG_JSONL="data/junkie_v5_cognitive/cognitive_copy_reading_train.jsonl"
TIR_JSONL="data/junkie_v5_tir/original_tir_sft_train.jsonl"
SFT_JSONL="data/junkie_v2_sft/reasoning_math_sft_train.jsonl"

RUN_ROOT="checkpoints/junkie_v5_usable"
DENSE_CPT_DIR="checkpoints/junkie_v5_usable_cpt"
DENSE_CPT_CKPT="${DENSE_CPT_DIR}/healed_best.pt"
MOE_CPT_DIR="checkpoints/junkie_v5_usable_moe_cpt"
MOE_CPT_CKPT="${MOE_CPT_DIR}/healed_best.pt"
SFT_DIR="checkpoints/junkie_v5_usable_sft"
SFT_BEST="${SFT_DIR}/junkie_v4_chat_best.pt"
SFT_FINAL="${SFT_DIR}/junkie_v4_chat_final.pt"
RLVR_DIR="checkpoints/junkie_v5_usable_rlvr"
RLVR_BEST="${RLVR_DIR}/junkie_v4_best.pt"
RLVR_FINAL="${RLVR_DIR}/junkie_v4_final.pt"
CALIB_JSON="${RUN_ROOT}/calm_jev_calibration.json"

STATUS_JSON="${RUN_ROOT}/v5_usable_status.json"
LOG_FILE="${RUN_ROOT}/v5_usable.log"
CURRENT_STAGE="init"
mkdir -p "$RUN_ROOT" "$DENSE_CPT_DIR" "$MOE_CPT_DIR" "$SFT_DIR" "$RLVR_DIR" data/junkie_v5_cognitive benchmarks release

exec 8>"$RUN_ROOT/.usable.lock"
flock -n 8 || { echo "Another v5 Usable Frontier pipeline is already active." >&2; exit 1; }

log() {
    printf '[%s] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*" | tee -a "$LOG_FILE"
}

write_status() {
    local stage="$1"
    local state="$2"
    local detail="${3:-}"
    python3 - "$STATUS_JSON" "$stage" "$state" "$detail" "$$" <<'PY'
import json, os, sys, time
path, stage, state, detail = sys.argv[1:5]
payload = {
    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "stage": stage,
    "state": state,
    "detail": detail,
    "pid": int(sys.argv[5]),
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
    log "Junkie v5 Usable Frontier FAILED during ${CURRENT_STAGE} at line ${line} (exit code ${rc})"
    exit "$rc"
}
trap 'on_err $LINENO' ERR
on_interrupt() {
    trap - ERR INT TERM HUP
    write_status "${CURRENT_STAGE:-startup}" "interrupted" "Received $1; restart to resume completed evaluation tasks"
    exit "$2"
}
trap 'on_interrupt INT 130' INT
trap 'on_interrupt TERM 143' TERM
trap 'on_interrupt HUP 129' HUP

INIT_CKPT="$BASE_CPT_CKPT"
if [ ! -f "$INIT_CKPT" ] && [ -f "$FALLBACK_CKPT" ]; then
    INIT_CKPT="$FALLBACK_CKPT"
fi
if [ ! -f "$INIT_CKPT" ]; then
    echo "ERROR: Expected starting checkpoint $BASE_CPT_CKPT or $FALLBACK_CKPT." >&2
    exit 1
fi

if [ ! -f "$COG_JSONL" ]; then
    log "Stage 18a-0: Building cognitive copy/reading/TIR corpus -> ${COG_JSONL}"
    write_status "stage_18a0_build_cognitive_dataset" "running" "Building cognitive copy/reading/TIR dataset"
    python3 -u scripts/build_cognitive_copy_dataset.py \
        --output_jsonl "$COG_JSONL" \
        --num_programmatic 10000 \
        --max_squad 8000 \
        --max_chat 4000 \
        --max_tir 3000 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 18a-1: Compiled Dense-Core Base CPT on 20.7B clean local shards (~49M tokens at 3000 steps)
CURRENT_STAGE="stage_18a1_compiled_dense_cpt"
if [ ! -f "$DENSE_CPT_CKPT" ]; then
    CPT_STEPS="${CPT_STEPS:-3000}"
    log "Stage 18a-1: Running ${CPT_STEPS}-step Compiled Dense-Core CPT (bs=8x4, seq=512) -> ${DENSE_CPT_DIR}"
    write_status "$CURRENT_STAGE" "running" "Compiled Dense-Core CPT (${CPT_STEPS} steps, bs=8x4, 20.7B local shards)"
    python3 -u scripts/heal_and_grpo_junkie_v2_1.py \
        --checkpoint "$INIT_CKPT" \
        --output_dir "$DENSE_CPT_DIR" \
        --tokenizer_path triune_tokenizer.json \
        --shard_dirs "data/junkie_v2_shards/junkie_stage1:0.45,data/junkie_v2_shards/junkie_knowledge_2026:0.25,data/junkie_v2_shards/junkie_reasoning_2026:0.30" \
        --sft_ratio 0.0 \
        --disable_nvme_sync_in_train \
        --compile \
        --dense_core_only \
        --no-freeze_embeddings \
        --heal_steps "$CPT_STEPS" \
        --grpo_steps 0 \
        --batch_size 8 \
        --grad_accum 4 \
        --seq_len 512 \
        --lr 2.5e-4 \
        --elastic_loops "1,2" \
        --start_coda_alpha 1.0 \
        --end_coda_alpha 1.0 \
        --grad_ckpt_mode half \
        --eval_every 500 \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 18a-2: Full-2.35B Resident NVFP4 MoE Co-Adaptation CPT (all 640 experts active in ~6.9 GB)
CURRENT_STAGE="stage_18a2_full_moe_nvfp4_cpt"
if [ ! -f "$MOE_CPT_CKPT" ]; then
    MOE_CPT_STEPS="${MOE_CPT_STEPS:-300}"
    log "Stage 18a-2: Running ${MOE_CPT_STEPS}-step Full-2.35B Resident NVFP4 MoE Co-Adaptation -> ${MOE_CPT_DIR}"
    write_status "$CURRENT_STAGE" "running" "Full-2.35B Resident NVFP4 MoE Co-Adaptation (${MOE_CPT_STEPS} steps, bs=8x2)"
    python3 -u scripts/heal_and_grpo_junkie_v2_1.py \
        --checkpoint "$DENSE_CPT_CKPT" \
        --output_dir "$MOE_CPT_DIR" \
        --tokenizer_path triune_tokenizer.json \
        --shard_dirs "data/junkie_v2_shards/junkie_stage1:0.40,data/junkie_v2_shards/junkie_knowledge_2026:0.25,data/junkie_v2_shards/junkie_reasoning_2026:0.35" \
        --sft_ratio 0.0 \
        --disable_nvme_sync_in_train \
        --nvfp4_frozen_logic_experts \
        --max_trainable_plastic_experts 0 \
        --no-freeze_embeddings \
        --heal_steps "$MOE_CPT_STEPS" \
        --grpo_steps 0 \
        --batch_size 8 \
        --grad_accum 2 \
        --seq_len 512 \
        --lr 8.0e-5 \
        --elastic_loops "1,2" \
        --start_coda_alpha 1.0 \
        --end_coda_alpha 1.0 \
        --grad_ckpt_mode full \
        --eval_every 150 \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 18b: Full-2.35B Resident NVFP4 MoE + FP32 PointerCopy + Balanced Chat/Copy/TIR SFT
CURRENT_STAGE="stage_18b_full_moe_pointer_copy_sft"
if [ ! -f "$SFT_FINAL" ]; then
    SFT_ARGS=(--checkpoint "$MOE_CPT_CKPT")
    if [ -f "${SFT_DIR}/junkie_v4_chat_latest.pt" ]; then
        SFT_ARGS=(--resume_from "${SFT_DIR}/junkie_v4_chat_latest.pt")
    fi
    SRC_WEIGHTS='{"lucid_copy_distractor":0.12,"lucid_copy_multihop":0.08,"lucid_copy_abstain":0.08,"lucid_calc_copy_tir":0.10,"lucid_python_copy_tir":0.10,"lucid_multiturn_memory":0.08,"rajpurkar/squad_v2":0.10,"rajpurkar/squad_v2_unanswerable":0.02,"OpenAssistant/oasst1":0.10,"OpenAssistant/oasst2":0.08,"databricks/databricks-dolly-15k":0.10,"lucid_advanced_chat":0.02,"lucid_programmatic_chat":0.02}'
    SFT_STEPS="${SFT_STEPS:-800}"
    log "Stage 18b: Running ${SFT_STEPS}-step Full-2.35B Resident NVFP4 MoE + FP32 PointerCopy SFT -> ${SFT_DIR}"
    write_status "$CURRENT_STAGE" "running" "Full-2.35B Resident NVFP4 MoE + FP32 PointerCopy SFT (${SFT_STEPS} steps)"
    # Stage 18b is the tightest stage on this 8 GB card: full 640-expert NVFP4 MoE
    # plus FP32 PointerCopy plus TIR. The global expandable_segments allocator can
    # fail a backward-recompute spike with "Failed to create GPU mapping"
    # (cuMemSetAccess) even when mem_get_info still reports >1 GB free, so this
    # stage runs on the classic allocator with eager cache reclamation instead.
    PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,garbage_collection_threshold:0.90" \
    python3 -u scripts/train_junkie_v4_chat_sft.py \
        "${SFT_ARGS[@]}" \
        --output_dir "$SFT_DIR" \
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
        --nvfp4_frozen_logic_experts \
        --max_trainable_plastic_experts 0 \
        --no-freeze_embeddings \
        --train_episodic_cross_attn \
        --disable_nvme_sync_in_train \
        --grad_ckpt_mode full \
        --steps "$SFT_STEPS" \
        --batch_size 2 \
        --grad_accum 4 \
        --seq_len 320 \
        --lr 1.0e-4 \
        --warmup_steps 40 \
        --min_lr_ratio 0.10 \
        --jev_loss_weight 0.05 \
        --memory_infonce_weight 0.05 \
        --distractor_hardening \
        --elastic_loops "2,3" \
        --balanced_sampling \
        --calm_logit_fusion \
        --eval_every 200 \
        --save_every 25 \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 18c: Full-2.35B Resident NVFP4 MoE Verifiable Self-Play RLVR
CURRENT_STAGE="stage_18c_full_moe_rlvr"
SFT_PICK="$SFT_BEST"
if [ ! -f "$SFT_PICK" ]; then
    SFT_PICK="$SFT_FINAL"
fi
if [ ! -f "$RLVR_FINAL" ]; then
    RLVR_ARGS=(--checkpoint "$SFT_PICK")
    if [ -f "${RLVR_DIR}/junkie_v4_rlvr_latest.pt" ]; then
        RLVR_ARGS+=(--resume_from "${RLVR_DIR}/junkie_v4_rlvr_latest.pt")
    fi
    RLVR_STEPS="${RLVR_STEPS:-100}"
    log "Stage 18c: Running ${RLVR_STEPS}-step Full-2.35B Resident NVFP4 MoE RLVR Self-Learning -> ${RLVR_DIR}"
    write_status "$CURRENT_STAGE" "running" "Full-2.35B NVFP4 MoE RLVR verifiable self-play (${RLVR_STEPS} steps)"
    python3 -u scripts/train_junkie_v4_rlvr.py \
        "${RLVR_ARGS[@]}" \
        --output_dir "$RLVR_DIR" \
        --tokenizer_path triune_tokenizer.json \
        --memory_dir "$V3_MEM" \
        --cartridge_bank "$V3_BANK" \
        --calm_logit_fusion \
        --gsm8k_train_jsonl "$SFT_JSONL" \
        --steps "$RLVR_STEPS" \
        --group_size 4 \
        --max_new_tokens 96 \
        --lr 2.5e-5 \
        --use_tir \
        --curriculum \
        --nvfp4_frozen_logic_experts \
        --max_trainable_plastic_experts 0 \
        --grad_ckpt_mode full \
        --save_every 25 \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 18d: Full-2.35B NVFP4 Two-Track Fair Benchmarks + Standalone HF Export + Leaderboard Kit
CURRENT_STAGE="stage_18d_two_track_eval_and_export"
FINAL_CKPT="$RLVR_BEST"
if [ ! -f "$FINAL_CKPT" ]; then
    FINAL_CKPT="$RLVR_FINAL"
fi
if [ ! -f "$FINAL_CKPT" ]; then
    FINAL_CKPT="$SFT_PICK"
fi

if [ ! -f "benchmarks/junkie_v5_usable_track1_mc.json" ]; then
    log "Stage 18d (1/4): Track 1 Full-2.35B NVFP4 Standalone Neural + PointerCopy MC Eval (n=150)"
    write_status "$CURRENT_STAGE" "running" "Track 1 Standalone Full-2.35B NVFP4 MC eval (no NVMe RAG, n=150)"
    python3 -u scripts/eval_downstream.py --resume \
        --checkpoint "$FINAL_CKPT" \
        --tokenizer triune_tokenizer.json \
        --device cuda \
        --nvfp4 \
        --tasks "arc_easy,arc_challenge,piqa,hellaswag,boolq,winogrande,mmlu" \
        --modes "loops_2,adaptive_calm" \
        --max_samples 150 \
        --output_json benchmarks/junkie_v5_usable_track1_mc.json 2>&1 | tee -a "$LOG_FILE"
fi

if [ ! -f "benchmarks/junkie_v5_usable_track2_mc.json" ]; then
    log "Stage 18d (2/4): Track 2 Full-2.35B NVFP4 + Memory-CPU + Conformal CALM+JEV MC Eval (n=150)"
    write_status "$CURRENT_STAGE" "running" "Track 2 Full-2.35B NVFP4 + Memory-CPU MC eval (3.83M NVMe RAG, n=150)"
    python3 -u scripts/eval_downstream.py --resume \
        --checkpoint "$FINAL_CKPT" \
        --tokenizer triune_tokenizer.json \
        --device cuda \
        --nvfp4 \
        --memory_dir "$V3_MEM" \
        --cartridge_bank "$V3_BANK" \
        --nvme_rag \
        --calm_logit_fusion \
        --calm_fusion_max_lambda 0.45 \
        --memory_alpha 0.12 \
        --auto_calibrate_calm \
        --calm_calib_json "$CALIB_JSON" \
        --tasks "arc_easy,arc_challenge,piqa,hellaswag,boolq,winogrande,mmlu" \
        --modes "loops_2,loops_4,adaptive_calm" \
        --max_samples 150 \
        --output_json benchmarks/junkie_v5_usable_track2_mc.json 2>&1 | tee -a "$LOG_FILE"
fi

if [ ! -f "benchmarks/junkie_v5_usable_gsm8k_tir.json" ]; then
    log "Stage 18d (3/4): Track 2 Full-2.35B NVFP4 Verifier + Tree-Search GSM8K TIR Eval (n=60)"
    write_status "$CURRENT_STAGE" "running" "GSM8K TIR + verifier voting evaluation (n=60)"
    python3 -u scripts/eval_downstream.py --resume \
        --checkpoint "$FINAL_CKPT" \
        --tokenizer triune_tokenizer.json \
        --device cuda \
        --nvfp4 \
        --memory_dir "$V3_MEM" \
        --cartridge_bank "$V3_BANK" \
        --nvme_rag \
        --calm_logit_fusion \
        --calm_fusion_max_lambda 0.45 \
        --memory_alpha 0.12 \
        --calm_calib_json "$CALIB_JSON" \
        --tasks "gsm8k" \
        --modes "adaptive_calm" \
        --gsm8k_samples 4 \
        --gsm8k_temperature 0.35 \
        --gsm8k_max_new_tokens 128 \
        --use_tir \
        --verifier_guided_gsm8k \
        --jev_tree_search \
        --max_samples 60 \
        --output_json benchmarks/junkie_v5_usable_gsm8k_tir.json 2>&1 | tee -a "$LOG_FILE"
fi

log "Stage 18d (4/4): Exporting Standalone HF Bundle & Leaderboard Kit -> release/hf_junkie_v5_usable"
write_status "$CURRENT_STAGE" "running" "Exporting standalone HF bundle + leaderboard kit"
CUDA_VISIBLE_DEVICES='' python3 -u scripts/export_junkie_hf.py \
    --checkpoint "$FINAL_CKPT" \
    --output_dir release/hf_junkie_v5_usable \
    --tokenizer triune_tokenizer.json \
    --dtype bfloat16 \
    --benchmarks_json benchmarks/junkie_v5_usable_track1_mc.json benchmarks/junkie_v5_usable_track2_mc.json \
    --model_name "LucidMachines/Junkie-v5-2.35B-Usable" 2>&1 | tee -a "$LOG_FILE"

CUDA_VISIBLE_DEVICES='' python3 -u scripts/prepare_leaderboard_submissions.py \
    --out_dir release/leaderboard_kit \
    --hf_repo_id "LucidMachines/Junkie-v5-2.35B-Usable" \
    --hf_bundle_dir release/hf_junkie_v5_usable \
    --checkpoint "$FINAL_CKPT" \
    --memory_dir "$V3_MEM" \
    --cartridge_bank "$V3_BANK" \
    --calm_calib_json "$CALIB_JSON" \
    --benchmarks_json benchmarks/junkie_v5_usable_track2_mc.json 2>&1 | tee -a "$LOG_FILE"

write_status "complete" "done" "Junkie v5 Usable Frontier CPT + Full-MoE + PointerCopy SFT + RLVR + 2-Track Eval + HF export complete"
log "Junkie v5 Usable Frontier pipeline COMPLETED cleanly."
