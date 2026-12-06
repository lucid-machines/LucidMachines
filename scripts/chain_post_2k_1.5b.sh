#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

source /home/yasho4867/venvs/triune/bin/activate
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export MALLOC_MMAP_THRESHOLD_="131072"

CKPT_DIR="checkpoints/junkie_v2_1.5b"
EVOLVE_DIR="checkpoints/junkie_v2_1.5b_evolved"
STATUS_JSON="${CKPT_DIR}/post_2k_chain_status.json"
LOG_FILE="${CKPT_DIR}/post_2k_chain.log"
mkdir -p "$CKPT_DIR" "$EVOLVE_DIR" benchmarks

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

write_status "waiting_for_step_2000" "waiting" "Waiting for ${CKPT_DIR}/step_2000.pt and train_junkie_v2.py GPU exit"
log "Armed post-2k auto-chain watcher for ${CKPT_DIR}/step_2000.pt"

while true; do
    if [ -f "${CKPT_DIR}/step_2000.pt" ] && ! pgrep -f '[t]rain_junkie_v2.py' >/dev/null 2>&1; then
        break
    fi
    sleep 30
done

EVAL_CKPT="${CKPT_DIR}/best.pt"
if [ ! -f "$EVAL_CKPT" ]; then
    EVAL_CKPT="${CKPT_DIR}/step_2000.pt"
fi

log "Step 2000 complete (${EVAL_CKPT}). Stage 1: Pre-Evolution Public Benchmarks"
write_status "stage_1_pre_eval" "running" "Evaluating ${EVAL_CKPT} across 8 public benchmarks"
python3 -u scripts/eval_downstream.py \
    --checkpoint "$EVAL_CKPT" \
    --tokenizer triune_tokenizer.json \
    --device cuda \
    --nvfp4 \
    --tasks "arc_easy,arc_challenge,piqa,hellaswag,boolq,winogrande,mmlu,gsm8k" \
    --modes "loops_2,loops_4" \
    --max_samples 150 \
    --output_json benchmarks/junkie_v2_1.5b_pre_evolve.json 2>&1 | tee -a "$LOG_FILE"

log "Stage 2: Conformal CALM+JEV Calibration & Zero-Forgetting Evolution"
write_status "stage_2_evolution" "running" "Running evolve_junkie_v2.py with --nvfp4_frozen_logic_experts"
python3 -u scripts/evolve_junkie_v2.py \
    --checkpoint "$EVAL_CKPT" \
    --preset junkie-v2-1.5b \
    --nvfp4_frozen_logic_experts \
    --device cuda \
    --output_dir "$EVOLVE_DIR" \
    --fineweb_bin data/junkie_v2_shards/junkie_stage1 \
    --seq_len 256 \
    --calibrate_calm_jev \
    --ref_loops 4 \
    --alpha 0.05 \
    --calib_batches 4 \
    --generations 2 \
    --population_size 4 \
    --top_k_verify 2 2>&1 | tee -a "$LOG_FILE"

log "Stage 3: Full 2.5B-Token Resumable Memory Ingestion across ALL 50 shards"
write_status "stage_3_full_ingest" "running" "Sweeping all shards in data/junkie_v2_shards/junkie_stage1 (--max_memmap_tokens 0)"
python3 -u scripts/ingest_memory.py \
    --checkpoint "${EVOLVE_DIR}/evolved_best.pt" \
    --preset junkie-v2-1.5b \
    --device cuda \
    --nvfp4 \
    --fineweb_bin data/junkie_v2_shards/junkie_stage1 \
    --dynamic_vocab_rules "${CKPT_DIR}/dynamic_vocab_rules.json" \
    --use_dynamic_tokenizer \
    --compress_mode order_pool \
    --max_memmap_tokens 0 \
    --max_engrams 1000000 \
    --save_every_shards 1 \
    --memory_dir "${EVOLVE_DIR}/memory_pack" \
    --export_replay "${EVOLVE_DIR}/replay_buffer.sqlite" 2>&1 | tee -a "$LOG_FILE"

log "Stage 4: Post-Evolution + Full-Memory Public Benchmarks"
write_status "stage_4_post_eval" "running" "Evaluating evolved_best.pt + memory_pack across public benchmarks"
python3 -u scripts/eval_downstream.py \
    --checkpoint "${EVOLVE_DIR}/evolved_best.pt" \
    --tokenizer triune_tokenizer.json \
    --device cuda \
    --nvfp4 \
    --memory_dir "${EVOLVE_DIR}/memory_pack" \
    --memory_alpha 0.12 \
    --tasks "arc_easy,arc_challenge,piqa,hellaswag,boolq,winogrande,mmlu,gsm8k" \
    --modes "loops_2,loops_4,adaptive_calm" \
    --max_samples 150 \
    --output_json benchmarks/junkie_v2_1.5b_post_evolve_memory.json 2>&1 | tee -a "$LOG_FILE"

log "Post-2k auto-chain completed cleanly!"
write_status "completed" "completed" "All 4 post-2k stages (pre-eval, evolution, full-corpus ingest, post-eval+memory) finished cleanly"
