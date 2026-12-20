#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -n "${TRIUNE_VENV:-}" ]]; then
    source "$TRIUNE_VENV/bin/activate"
elif [[ -z "${VIRTUAL_ENV:-}" && -f "$HOME/venvs/triune/bin/activate" ]]; then
    source "$HOME/venvs/triune/bin/activate"
fi
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(nproc)}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export MALLOC_MMAP_THRESHOLD_="131072"
export HF_HUB_DISABLE_XET="1"

V3_MEM="checkpoints/junkie_v3_memory_cpu/memory_pack_v3"
V3_BANK="checkpoints/junkie_v3_memory_cpu/cartridge_bank_v3"
INIT_CKPT="checkpoints/junkie_v5_usable_rlvr/junkie_v4_best.pt"
FALLBACK_CKPT="checkpoints/junkie_v5_usable_cpt/healed_best.pt"

COG_JSONL="${COG_JSONL:-data/junkie_v5_cognitive/stage19_tinygsm_train.jsonl}"
# Full supervision is the measured baseline. Opt into selective ablations explicitly.
KEEP_RATIO="${STAGE19_KEEP_RATIO:-1.0}"
# MTP k=2 slightly trailed base_ce/plus_jev in the 400-step ablation; keep disabled unless explicitly ablated.
MTP_HORIZONS="${STAGE19_MTP_HORIZONS:-1}"
MTP_WEIGHT="${STAGE19_MTP_WEIGHT:-0.0}"
TIR_JSONL="data/junkie_v5_tir/original_tir_sft_train.jsonl"
SFT_JSONL="data/junkie_v2_sft/reasoning_math_sft_train.jsonl"

RUN_ROOT="checkpoints/junkie_v5_stage19"
DENSE_CPT_DIR="checkpoints/junkie_v5_stage19_cpt"
DENSE_CPT_CKPT="${DENSE_CPT_DIR}/healed_best.pt"
MOE_CPT_DIR="checkpoints/junkie_v5_stage19_moe_cpt"
MOE_CPT_CKPT="${MOE_CPT_DIR}/healed_best.pt"
SFT_DIR="checkpoints/junkie_v5_stage19_sft"
SFT_BEST="${SFT_DIR}/junkie_v4_chat_best.pt"
SFT_FINAL="${SFT_DIR}/junkie_v4_chat_final.pt"
RSI_DIR="checkpoints/junkie_v5_stage19_rsi"
RSI_BEST="${RSI_DIR}/rsi_best.pt"
RSI_FINAL="${RSI_DIR}/rsi_final.pt"
CALIB_JSON="${RUN_ROOT}/calm_jev_calibration.json"

STATUS_JSON="${RUN_ROOT}/v5_stage19_status.json"
LOG_FILE="${RUN_ROOT}/v5_stage19.log"
CURRENT_STAGE="init"
mkdir -p "$RUN_ROOT" "$DENSE_CPT_DIR" "$MOE_CPT_DIR" "$SFT_DIR" "$RSI_DIR" data/junkie_v5_cognitive benchmarks release

exec 8>"$RUN_ROOT/.stage19.lock"
flock -n 8 || { echo "Another Stage 19 Ignition pipeline is already active." >&2; exit 1; }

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
    log "Junkie v5 Stage 19 Ignition FAILED during ${CURRENT_STAGE} at line ${line} (exit code ${rc})"
    exit "$rc"
}
trap 'on_err $LINENO' ERR

if [ ! -f "$INIT_CKPT" ] && [ -f "$FALLBACK_CKPT" ]; then
    INIT_CKPT="$FALLBACK_CKPT"
fi
if [ ! -f "$INIT_CKPT" ]; then
    echo "ERROR: Expected starting checkpoint $INIT_CKPT or $FALLBACK_CKPT." >&2
    exit 1
fi

CURRENT_STAGE="stage_19a0_build_cognitive_dataset"
if [ ! -s "$COG_JSONL" ]; then
    log "Stage 19a-0: Building 88K multi-core cognitive copy/reading/TinyGSM-Python-TIR corpus -> ${COG_JSONL}"
    write_status "stage_19a0_build_cognitive_dataset" "running" "Building 88K multi-core cognitive copy/reading/TinyGSM-Python-TIR dataset"
    python3 -u scripts/build_cognitive_copy_dataset.py \
        --output_jsonl "$COG_JSONL" \
        --num_workers "${COG_WORKERS:-0}" \
        --num_programmatic 60000 \
        --max_squad 12000 \
        --max_chat 6000 \
        --max_tir 10000 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 19a-1: Compiled Dense-Core Base CPT with Hyperspherical Dispersion + Loop-Foresight JEV
CURRENT_STAGE="stage_19a1_compiled_dense_cpt"
if [ ! -f "$DENSE_CPT_CKPT" ] || [ ! -s "$DENSE_CPT_DIR/heal_telemetry.json" ]; then
    CPT_STEPS="${CPT_STEPS:-12000}"
    log "Stage 19a-1: Running ${CPT_STEPS}-step Compiled Dense-Core CPT (Hyperspherical + Loop-Foresight JEV) -> ${DENSE_CPT_DIR}"
    write_status "$CURRENT_STAGE" "running" "Compiled Dense-Core CPT (${CPT_STEPS} steps, bs=8x4, Hyperspherical + Loop-Foresight JEV)"
    python3 -u scripts/heal_and_grpo_junkie_v2_1.py \
        --checkpoint "$INIT_CKPT" \
        --output_dir "$DENSE_CPT_DIR" \
        --tokenizer_path triune_tokenizer.json \
        --shard_dirs "data/junkie_v2_shards/junkie_reasoning_2026:0.45,data/junkie_v2_shards/junkie_knowledge_2026:0.30,data/junkie_v2_shards/junkie_stage1:0.25" \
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
        --lr 2.0e-4 \
        --elastic_loops "1,2" \
        --loop_probs "0.75,0.25" \
        --start_coda_alpha 1.0 \
        --end_coda_alpha 1.0 \
        --jev_loss_weight 0.05 \
        --jev_lambda_sphere 0.10 \
        --jev_loop_foresight_weight 0.50 \
        --selective_token_keep_ratio "$KEEP_RATIO" \
        --selective_token_mode hybrid_loop_loss \
        --mtp_horizons "$MTP_HORIZONS" \
        --mtp_weight "$MTP_WEIGHT" \
        --grad_ckpt_mode half \
        --eval_every 1000 \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 19a-2: Full-2.35B Resident NVFP4 MoE Co-Adaptation CPT (Wakes All 640 Experts + Rank-16 QLoRA)
CURRENT_STAGE="stage_19a2_full_moe_nvfp4_cpt"
if [ ! -f "$MOE_CPT_CKPT" ] || [ ! -s "$MOE_CPT_DIR/heal_telemetry.json" ]; then
    MOE_CPT_STEPS="${MOE_CPT_STEPS:-600}"
    log "Stage 19a-2: Running ${MOE_CPT_STEPS}-step Full-2.35B Resident NVFP4 MoE Co-Adaptation -> ${MOE_CPT_DIR}"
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
        --jev_loss_weight 0.05 \
        --jev_lambda_sphere 0.10 \
        --jev_loop_foresight_weight 0.50 \
        --expert_qlora_rank 16 \
        --expert_qlora_alpha 32.0 \
        --selective_token_keep_ratio "$KEEP_RATIO" \
        --selective_token_mode hybrid_loop_loss \
        --mtp_horizons "$MTP_HORIZONS" \
        --mtp_weight "$MTP_WEIGHT" \
        --grad_ckpt_mode full \
        --eval_every 150 \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 19b: Full-2.35B Resident NVFP4 MoE + All 3 Lucid Upgrades SFT
CURRENT_STAGE="stage_19b_lucid_sft"
if [ ! -f "$SFT_FINAL" ]; then
    SFT_ARGS=(--checkpoint "$MOE_CPT_CKPT")
    if [ -f "${SFT_DIR}/junkie_v4_chat_latest.pt" ]; then
        SFT_ARGS=(--resume_from "${SFT_DIR}/junkie_v4_chat_latest.pt")
    fi
    # Dialed-back abstention weights so PointerCopyHead favors grounded span copying over refusal.
    SRC_WEIGHTS='{"lucid_copy_distractor":0.14,"lucid_copy_multihop":0.10,"lucid_copy_abstain":0.03,"lucid_calc_copy_tir":0.11,"lucid_python_copy_tir":0.11,"lucid_multiturn_memory":0.09,"rajpurkar/squad_v2":0.11,"rajpurkar/squad_v2_unanswerable":0.01,"OpenAssistant/oasst1":0.10,"OpenAssistant/oasst2":0.08,"databricks/databricks-dolly-15k":0.10,"lucid_advanced_chat":0.01,"lucid_programmatic_chat":0.01}'
    SFT_STEPS="${SFT_STEPS:-800}"
    log "Stage 19b: Running ${SFT_STEPS}-step Full-2.35B MoE + Lucid Upgrades SFT -> ${SFT_DIR}"
    write_status "$CURRENT_STAGE" "running" "Full-2.35B MoE + Hyperspherical/Cross-View JEV + 10x Span PointerCopy SFT (${SFT_STEPS} steps)"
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
        --pointer_copy_aux_weight 0.50 \
        --pointer_copy_gate_weight 0.50 \
        --pointer_copy_lr_mult 10.0 \
        --expert_qlora_rank 16 \
        --expert_qlora_alpha 32.0 \
        --retrieval_in_context_prob 0.35 \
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
        --jev_lambda_sphere 0.10 \
        --jev_loop_foresight_weight 0.50 \
        --jev_cross_view_weight 0.15 \
        --memory_infonce_weight 0.05 \
        --distractor_hardening \
        --elastic_loops "2,3" \
        --balanced_sampling \
        --calm_logit_fusion \
        --eval_every 200 \
        --save_every 25 \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 19c: Closed-Loop Generational RSI (RLVR + Sleep Loop Compilation + Anchor Rollback Gate)
CURRENT_STAGE="stage_19c_generational_rsi"
SFT_PICK="$SFT_BEST"
if [ ! -f "$SFT_PICK" ]; then
    SFT_PICK="$SFT_FINAL"
fi
if [ ! -f "$RSI_FINAL" ]; then
    RSI_GENERATIONS="${RSI_GENERATIONS:-3}"
    RSI_STEPS_PER_GEN="${RSI_STEPS_PER_GEN:-40}"
    log "Stage 19c: Running ${RSI_GENERATIONS}-gen Closed-Loop Generational RSI (${RSI_STEPS_PER_GEN} steps/gen) -> ${RSI_DIR}"
    write_status "$CURRENT_STAGE" "running" "Closed-Loop Generational RSI (${RSI_GENERATIONS} gens x ${RSI_STEPS_PER_GEN} steps)"
    python3 -u scripts/run_lucid_rsi_loop.py \
        --checkpoint "$SFT_PICK" \
        --output_dir "$RSI_DIR" \
        --tokenizer_path triune_tokenizer.json \
        --memory_dir "$V3_MEM" \
        --cartridge_bank "$V3_BANK" \
        --calm_logit_fusion \
        --gsm8k_train_jsonl "$SFT_JSONL" \
        --generations "$RSI_GENERATIONS" \
        --steps_per_gen "$RSI_STEPS_PER_GEN" \
        --sleep_steps 4 \
        --group_size 4 \
        --max_new_tokens 96 \
        --lr 2.5e-5 \
        --use_tir \
        --nvfp4_frozen_logic_experts \
        --max_trainable_plastic_experts 0 \
        --grad_ckpt_mode full \
        --jev_lambda_sphere 0.10 \
        --jev_loop_foresight_weight 0.50 \
        --pointer_copy_aux_weight 0.25 \
        --pointer_copy_gate_weight 0.25 \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 19d: Two-Track Fair Benchmarks + Standalone HF Export + Leaderboard Kit
CURRENT_STAGE="stage_19d_two_track_eval_and_export"
FINAL_CKPT="$RSI_BEST"
if [ ! -f "$FINAL_CKPT" ]; then
    FINAL_CKPT="$RSI_FINAL"
fi
if [ ! -f "$FINAL_CKPT" ]; then
    FINAL_CKPT="$SFT_PICK"
fi

if [ ! -f "benchmarks/junkie_v5_stage19_track1_mc.json" ]; then
    log "Stage 19d (1/4): Track 1 Full-2.35B NVFP4 Standalone MC Eval (n=150)"
    write_status "$CURRENT_STAGE" "running" "Track 1 Standalone Full-2.35B NVFP4 MC eval (n=150)"
    python3 -u scripts/eval_downstream.py \
        --checkpoint "$FINAL_CKPT" \
        --tokenizer triune_tokenizer.json \
        --device cuda \
        --nvfp4 \
        --tasks "arc_easy,arc_challenge,piqa,hellaswag,boolq,winogrande,mmlu" \
        --modes "loops_2,adaptive_calm" \
        --max_samples 150 \
        --log_moe_health \
        --moe_probe_file data/fineweb_edu_real.jsonl \
        --output_json benchmarks/junkie_v5_stage19_track1_mc.json 2>&1 | tee -a "$LOG_FILE"
fi

if [ ! -f "benchmarks/junkie_v5_stage19_track2_mc.json" ]; then
    log "Stage 19d (2/4): Track 2 Full-2.35B NVFP4 + Memory-CPU MC Eval (n=150)"
    write_status "$CURRENT_STAGE" "running" "Track 2 Full-2.35B NVFP4 + Memory-CPU MC eval (n=150)"
    python3 -u scripts/eval_downstream.py \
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
        --log_moe_health \
        --moe_probe_file data/fineweb_edu_real.jsonl \
        --output_json benchmarks/junkie_v5_stage19_track2_mc.json 2>&1 | tee -a "$LOG_FILE"
fi

if [ ! -f "benchmarks/junkie_v5_stage19_gsm8k_tir.json" ]; then
    log "Stage 19d (3/4): Track 2 Full-2.35B NVFP4 Verifier + Tree-Search GSM8K TIR Eval (n=60)"
    write_status "$CURRENT_STAGE" "running" "GSM8K TIR + verifier voting evaluation (n=60)"
    python3 -u scripts/eval_downstream.py \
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
        --output_json benchmarks/junkie_v5_stage19_gsm8k_tir.json 2>&1 | tee -a "$LOG_FILE"
fi

log "Stage 19d (4/4): Exporting Standalone HF Bundle & Leaderboard Kit -> release/hf_junkie_v5_stage19"
write_status "$CURRENT_STAGE" "running" "Exporting standalone HF bundle + leaderboard kit"
CUDA_VISIBLE_DEVICES='' python3 -u scripts/export_junkie_hf.py \
    --checkpoint "$FINAL_CKPT" \
    --output_dir release/hf_junkie_v5_stage19 \
    --tokenizer triune_tokenizer.json \
    --dtype bfloat16 \
    --benchmarks_json benchmarks/junkie_v5_stage19_track1_mc.json benchmarks/junkie_v5_stage19_track2_mc.json \
    --model_name "LucidMachines/Junkie-v5-2.35B-Stage19" 2>&1 | tee -a "$LOG_FILE"

CUDA_VISIBLE_DEVICES='' python3 -u scripts/prepare_leaderboard_submissions.py \
    --out_dir release/leaderboard_submission_kit_v5_stage19 \
    --hf_repo_id "LucidMachines/Junkie-v5-2.35B-Stage19" \
    --hf_bundle_dir release/hf_junkie_v5_stage19 \
    --checkpoint "$FINAL_CKPT" \
    --memory_dir "$V3_MEM" \
    --cartridge_bank "$V3_BANK" \
    --calm_calib_json "$CALIB_JSON" \
    --benchmarks_json benchmarks/junkie_v5_stage19_track2_mc.json 2>&1 | tee -a "$LOG_FILE"

write_status "complete" "done" "Junkie v5 Stage 19 Ignition + Closed-Loop Generational RSI + 2-Track Eval + HF export complete"
log "Junkie v5 Stage 19 Ignition pipeline COMPLETED cleanly."
