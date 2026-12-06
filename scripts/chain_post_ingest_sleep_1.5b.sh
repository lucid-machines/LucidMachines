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

CKPT_DIR="checkpoints/junkie_v2_1.5b"
EVOLVE_DIR="checkpoints/junkie_v2_1.5b_evolved"
SLEEP_DIR="checkpoints/junkie_v2_1.5b_sleep_mutated"
STATUS_JSON="${CKPT_DIR}/post_ingest_sleep_status.json"
LOG_FILE="${CKPT_DIR}/post_ingest_sleep.log"
CURRENT_STAGE="init"
mkdir -p "$CKPT_DIR" "$EVOLVE_DIR" "$SLEEP_DIR" benchmarks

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
    log "Post-ingest sleep chain FAILED during ${CURRENT_STAGE} at line ${line} (exit code ${rc})"
    exit "$rc"
}
trap 'on_err $LINENO' ERR

CURRENT_STAGE="waiting_for_stage_4"
write_status "$CURRENT_STAGE" "waiting" "Waiting for Stages 1-4 (benchmarks/junkie_v2_1.5b_post_evolve_memory.json) to finish"
log "Armed Stage 5-6 post-ingestion sleep & mutation watcher"

while true; do
    if [ -f "benchmarks/junkie_v2_1.5b_post_evolve_memory.json" ] \
        && [ -f "${EVOLVE_DIR}/evolved_best.pt" ] \
        && [ -f "${EVOLVE_DIR}/memory_pack/memory_meta.json" ] \
        && ! pgrep -f '[c]hain_post_2k_1.5b.sh' >/dev/null 2>&1 \
        && ! pgrep -f '[i]ngest_memory.py' >/dev/null 2>&1 \
        && ! pgrep -f '[e]val_downstream.py' >/dev/null 2>&1; then
        break
    fi
    sleep 30
done

CURRENT_STAGE="stage_4_5_elite_ingest"
for preset_name in junkie_reasoning_2026 junkie_knowledge_2026; do
    tier_dir="data/junkie_v2_shards/${preset_name}"
    if [ -d "$tier_dir" ] && compgen -G "${tier_dir}/*.bin" >/dev/null 2>&1; then
        log "Stage 4.5: Ingesting downloaded elite tier ${preset_name} (${tier_dir}) into ${EVOLVE_DIR}/memory_pack"
        write_status "$CURRENT_STAGE" "running" "Ingesting ${preset_name} shards with cursor ingest_cursor_${preset_name}.json"
        python3 -u scripts/ingest_memory.py \
            --checkpoint "${EVOLVE_DIR}/evolved_best.pt" \
            --preset junkie-v2-1.5b \
            --device cuda \
            --nvfp4 \
            --batch_size 8 \
            --chunk_size 512 \
            --fineweb_bin "$tier_dir" \
            --dynamic_vocab_rules "${CKPT_DIR}/dynamic_vocab_rules.json" \
            --use_dynamic_tokenizer \
            --compress_mode order_pool \
            --max_memmap_tokens 0 \
            --neural_max_tokens 4000000 \
            --max_engrams 1000000 \
            --max_episodic 50000 \
            --save_every_shards 1 \
            --cursor_file "ingest_cursor_${preset_name}.json" \
            --memory_dir "${EVOLVE_DIR}/memory_pack" \
            --export_replay "${EVOLVE_DIR}/replay_buffer.sqlite" \
            --export_min_recalls 0 \
            --export_max_items 2048 2>&1 | tee -a "$LOG_FILE"
    else
        log "Stage 4.5: No shards found yet in ${tier_dir} — skipping ${preset_name}"
    fi
done

CURRENT_STAGE="stage_5_post_ingest_sleep_mutation"
if [ -f "${SLEEP_DIR}/evolved_best.pt" ]; then
    log "Stage 5: Found existing ${SLEEP_DIR}/evolved_best.pt — skipping Stage 5"
else
    log "Stage 5: Dual-Predictor Hippocampal Memory Sleep Consolidation & Evolutionary Mutation"
    write_status "$CURRENT_STAGE" "running" "Running evolve_junkie_v2.py with memory_pack + replay_buffer.sqlite + junkie_reasoning_2026"
    REASONING_ARGS=()
    if [ -d "data/junkie_v2_shards/junkie_reasoning_2026" ] && compgen -G "data/junkie_v2_shards/junkie_reasoning_2026/*.bin" >/dev/null 2>&1; then
        REASONING_ARGS=(--reasoning_bin data/junkie_v2_shards/junkie_reasoning_2026 --reasoning_replay_items 256)
    fi
    if [ -d "checkpoints/junkie_v2_1.5b" ] && [ -f "${CKPT_DIR}/dynamic_vocab_rules.json" ]; then
        DYN_ARGS=(--dynamic_vocab_rules "${CKPT_DIR}/dynamic_vocab_rules.json" --compress_mode order_pool)
    else
        DYN_ARGS=()
    fi
    python3 -u scripts/evolve_junkie_v2.py \
        --checkpoint "${EVOLVE_DIR}/evolved_best.pt" \
        --preset junkie-v2-1.5b \
        --nvfp4_frozen_logic_experts \
        --device cuda \
        --output_dir "$SLEEP_DIR" \
        --fineweb_bin data/junkie_v2_shards/junkie_stage1 \
        --memory_dir "${EVOLVE_DIR}/memory_pack" \
        --memory_alpha 0.12 \
        --replay_db "${EVOLVE_DIR}/replay_buffer.sqlite" \
        --sleep_export_max_items 2048 \
        "${DYN_ARGS[@]}" \
        "${REASONING_ARGS[@]}" \
        --seq_len 256 \
        --calibrate_calm_jev \
        --ref_loops 4 \
        --alpha 0.05 \
        --calib_batches 4 \
        --generations 3 \
        --population_size 4 \
        --top_k_verify 2 \
        --enable_promotion \
        --sleep_steps 48 \
        --sleep_batch_size 2 2>&1 | tee -a "$LOG_FILE"
fi

CURRENT_STAGE="stage_6_post_sleep_eval"
if [ -f "benchmarks/junkie_v2_1.5b_post_sleep_memory.json" ]; then
    log "Stage 6: Found existing benchmarks/junkie_v2_1.5b_post_sleep_memory.json — skipping Stage 6"
else
    log "Stage 6: Final Post-Sleep + Memory Public Benchmarks"
    write_status "$CURRENT_STAGE" "running" "Evaluating ${SLEEP_DIR}/evolved_best.pt + memory_pack across 8 public benchmarks"
    if [ -f "${CKPT_DIR}/dynamic_vocab_rules.json" ]; then
        DYN_EVAL_ARGS=(--dynamic_vocab_rules "${CKPT_DIR}/dynamic_vocab_rules.json" --compress_mode order_pool)
    else
        DYN_EVAL_ARGS=()
    fi
    python3 -u scripts/eval_downstream.py \
        --checkpoint "${SLEEP_DIR}/evolved_best.pt" \
        --tokenizer triune_tokenizer.json \
        --device cuda \
        --nvfp4 \
        --memory_dir "${EVOLVE_DIR}/memory_pack" \
        --memory_alpha 0.12 \
        "${DYN_EVAL_ARGS[@]}" \
        --tasks "arc_easy,arc_challenge,piqa,hellaswag,boolq,winogrande,mmlu,gsm8k" \
        --modes "loops_2,loops_4,adaptive_calm" \
        --max_samples 150 \
        --output_json benchmarks/junkie_v2_1.5b_post_sleep_memory.json 2>&1 | tee -a "$LOG_FILE"
fi

CURRENT_STAGE="stage_7_iso_token_baselines"
if [ ! -f "benchmarks/pythia_410m_step64_baseline.json" ]; then
    log "Stage 7a: Iso-Token Public Baseline (EleutherAI/pythia-410m @ step64, 134M tokens)"
    write_status "$CURRENT_STAGE" "running" "Evaluating EleutherAI/pythia-410m@step64 across 8 public benchmarks"
    python3 -u scripts/eval_downstream.py \
        --hf_model "EleutherAI/pythia-410m" \
        --hf_revision "step64" \
        --device cuda \
        --tasks "arc_easy,arc_challenge,piqa,hellaswag,boolq,winogrande,mmlu,gsm8k" \
        --modes "hf_base" \
        --max_samples 150 \
        --output_json benchmarks/pythia_410m_step64_baseline.json 2>&1 | tee -a "$LOG_FILE"
fi

if [ ! -f "benchmarks/pythia_1.4b_step64_baseline.json" ]; then
    log "Stage 7b: Iso-Token Public Baseline (EleutherAI/pythia-1.4b @ step64, 134M tokens)"
    write_status "$CURRENT_STAGE" "running" "Evaluating EleutherAI/pythia-1.4b@step64 across 8 public benchmarks"
    python3 -u scripts/eval_downstream.py \
        --hf_model "EleutherAI/pythia-1.4b" \
        --hf_revision "step64" \
        --device cuda \
        --tasks "arc_easy,arc_challenge,piqa,hellaswag,boolq,winogrande,mmlu,gsm8k" \
        --modes "hf_base" \
        --max_samples 150 \
        --output_json benchmarks/pythia_1.4b_step64_baseline.json 2>&1 | tee -a "$LOG_FILE"
fi

CURRENT_STAGE="completed"
log "Post-ingestion sleep, mutation & iso-token baseline chain (Stages 4.5-7) completed cleanly!"
write_status "completed" "completed" "Stages 4.5-7 finished cleanly -> benchmarks/junkie_v2_1.5b_post_sleep_memory.json + pythia baselines"
