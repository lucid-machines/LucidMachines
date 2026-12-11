#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

source /home/yasho4867/venvs/triune/bin/activate
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export MALLOC_MMAP_THRESHOLD_="131072"
export HF_HUB_DISABLE_XET="1"

if [ -z "${HF_TOKEN:-}" ] && [ -f ".env" ]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi

V22_DIR="checkpoints/junkie_v2_2_scaled"
V3_DIR="checkpoints/junkie_v3_memory_cpu"
V3_MEM="${V3_DIR}/memory_pack_v3"
V3_BANK="${V3_DIR}/cartridge_bank_v3"
SFT_JSONL="data/junkie_v2_sft/reasoning_math_sft_train.jsonl"
STATUS_JSON="${V3_DIR}/v3_chain_status.json"
LOG_FILE="${V3_DIR}/v3_chain.log"
V3_STEPS="${V3_STEPS:-400}"
CURRENT_STAGE="init"
mkdir -p "$V3_DIR" benchmarks release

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
    log "Junkie v3 Memory-CPU FAILED during ${CURRENT_STAGE} at line ${line} (exit code ${rc})"
    exit "$rc"
}
trap 'on_err $LINENO' ERR

if [ ! -f "${V22_DIR}/healed_best.pt" ]; then
    echo "ERROR: Missing base checkpoint ${V22_DIR}/healed_best.pt" >&2
    exit 1
fi
log "Starting Fast-Track Junkie v3 Memory-CPU pipeline directly from ${V22_DIR}/healed_best.pt"

# Stage 13a: Single-pass Triton GPU ingestion of ALL 20.7B SSD tokens (Top-4 canonical table + 64-topic CartridgeBank)
CURRENT_STAGE="stage_13a_memory_cpu_ingest"
if [ ! -f "${V3_MEM}/stage_13a_done.flag" ]; then
    mkdir -p "$V3_MEM" "$V3_BANK"
    for tier in junkie_stage1 junkie_knowledge_2026 junkie_reasoning_2026; do
        tier_dir="data/junkie_v2_shards/${tier}"
        if [ -d "$tier_dir" ] && compgen -G "${tier_dir}/*.bin" >/dev/null 2>&1; then
            log "Stage 13a: Single-pass Triton ingest of ALL SSD shards (${tier}) -> canonical Top-4 table + 64-topic CartridgeBank"
            write_status "$CURRENT_STAGE" "running" "Ingesting ${tier} (all shards, Triton Top-4) into ${V3_MEM} + ${V3_BANK}"
            python3 -u scripts/ingest_memory.py \
                --checkpoint "${V22_DIR}/healed_best.pt" \
                --tokenizer_path triune_tokenizer.json \
                --device cuda \
                --nvfp4 \
                --fineweb_bin "$tier_dir" \
                --max_memmap_tokens 0 \
                --save_every_shards 40 \
                --fast_engram \
                --canonical_keys \
                --flat_topk_next 4 \
                --ngram_sizes 3,4 \
                --flat_table_size 8388608 \
                --normalize_flat_engrams \
                --flat_max_load_factor 0.70 \
                --flat_min_purity 0.38 \
                --flat_max_stopword_count 2000 \
                --neural_max_tokens 1500000 \
                --batch_size 8 \
                --chunk_size 512 \
                --max_engrams 500000 \
                --max_episodic 30000 \
                --memory_dir "$V3_MEM" \
                --cartridge_out "${V3_MEM}/cartridge_${tier}.pt" \
                --cartridge_bank_out "$V3_BANK" \
                --num_topic_cartridges 64 \
                --cursor_file "ingest_cursor_${tier}.json" 2>&1 | tee -a "$LOG_FILE"
        fi
    done

    python3 - "$V3_MEM" <<'PY' 2>&1 | tee -a "$LOG_FILE"
import pathlib, sys
from lucid_machines.model.engram_memory import DeltaNetMemoryCartridge
mem_dir = pathlib.Path(sys.argv[1])
specs = [
    (mem_dir / "cartridge_junkie_stage1.pt", 0.35),
    (mem_dir / "cartridge_junkie_knowledge_2026.pt", 0.30),
    (mem_dir / "cartridge_junkie_reasoning_2026.pt", 0.35),
]
carts, weights = [], []
for p, w in specs:
    if p.is_file():
        carts.append(DeltaNetMemoryCartridge.load(p))
        weights.append(w)
if carts:
    DeltaNetMemoryCartridge.blend(carts, weights=weights).save(mem_dir / "cartridge.pt")
    print(f"[Stage 13a] Blended fallback cartridge -> {mem_dir / 'cartridge.pt'}")
PY
    touch "${V3_MEM}/stage_13a_done.flag"
fi

# Stage 13b: Clean A/B Eval on Step 750 v2.2 Weights (no-memory baseline vs Milestone 1 CALM Logit Fusion + 64-Topic CartridgeBank)
CURRENT_STAGE="stage_13b_m1_zero_train_eval"
if [ ! -f "benchmarks/junkie_v2_2_no_memory.json" ]; then
    log "Stage 13b (1/2): Evaluating Step 750 Junkie v2.2 baseline (no memory)"
    write_status "$CURRENT_STAGE" "running" "Evaluating Step 750 Junkie v2.2 (no memory)"
    python3 -u scripts/eval_downstream.py \
        --checkpoint "${V22_DIR}/healed_best.pt" \
        --tokenizer triune_tokenizer.json \
        --device cuda \
        --nvfp4 \
        --tasks "arc_easy,arc_challenge,piqa,hellaswag,boolq,winogrande,mmlu,gsm8k" \
        --modes "loops_2,loops_4,adaptive_calm" \
        --max_samples 150 \
        --output_json benchmarks/junkie_v2_2_no_memory.json 2>&1 | tee -a "$LOG_FILE"
fi

if [ ! -f "benchmarks/junkie_v3_m1_zero_train.json" ]; then
    log "Stage 13b (2/2): Evaluating Milestone 1 zero-training A/B (CALMMemoryLogitFuser + 64-Topic CartridgeBank)"
    write_status "$CURRENT_STAGE" "running" "Evaluating CALM logit fusion + CartridgeBank directly on Step 750 Junkie v2.2 weights"
    python3 -u scripts/eval_downstream.py \
        --checkpoint "${V22_DIR}/healed_best.pt" \
        --tokenizer triune_tokenizer.json \
        --device cuda \
        --nvfp4 \
        --memory_dir "$V3_MEM" \
        --cartridge_bank "$V3_BANK" \
        --calm_logit_fusion \
        --calm_fusion_max_lambda 0.35 \
        --memory_alpha 0.12 \
        --tasks "arc_easy,arc_challenge,piqa,hellaswag,boolq,winogrande,mmlu,gsm8k" \
        --modes "loops_2,loops_4,adaptive_calm" \
        --max_samples 150 \
        --output_json benchmarks/junkie_v3_m1_zero_train.json 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 13c: Open-Book Contrastive Memory-CPU Training (InfoNCE JEV Alignment + Episodic Cross-Attn + CALM Fuser)
CURRENT_STAGE="stage_13c_open_book_training"
if [ ! -f "${V3_DIR}/healed_best.pt" ]; then
    log "Stage 13c: Training Junkie v3 Open-Book Memory-CPU (steps=${V3_STEPS})"
    write_status "$CURRENT_STAGE" "running" "Open-Book InfoNCE + JEVEpisodicCrossAttention + CALMMemoryLogitFuser training"
    python3 -u scripts/train_junkie_v3_memory_cpu.py \
        --checkpoint "${V22_DIR}/healed_best.pt" \
        --output_dir "$V3_DIR" \
        --tokenizer_path triune_tokenizer.json \
        --memory_dir "$V3_MEM" \
        --cartridge_bank "$V3_BANK" \
        --memory_alpha 0.12 \
        --sft_jsonl "$SFT_JSONL" \
        --sft_ratio 0.45 \
        --elastic_loops "2,3,4" \
        --loop_aux_weight 0.15 \
        --lookahead_weight 0.10 \
        --infonce_weight 0.15 \
        --steps "$V3_STEPS" \
        --eval_every 100 \
        --batch_size 2 \
        --grad_accum 2 \
        --seq_len 512 \
        --lr 8.0e-5 \
        --max_trainable_plastic_experts 8 \
        --freeze_embeddings \
        --nvfp4_frozen_logic_experts \
        --grad_ckpt_mode full \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 13d: Full Junkie v3 Benchmark Suite, Verifier-Guided GSM8K, Standalone HF Export & Charts
CURRENT_STAGE="stage_13d_final_eval_and_export"
if [ ! -f "benchmarks/junkie_v3_memory_cpu.json" ]; then
    log "Stage 13d (1/2): Evaluating Junkie v3 Memory-CPU across 8 public benchmarks"
    write_status "$CURRENT_STAGE" "running" "Evaluating Junkie v3 Memory-CPU across 8 benchmarks"
    python3 -u scripts/eval_downstream.py \
        --checkpoint "${V3_DIR}/healed_best.pt" \
        --tokenizer triune_tokenizer.json \
        --device cuda \
        --nvfp4 \
        --memory_dir "$V3_MEM" \
        --cartridge_bank "$V3_BANK" \
        --calm_logit_fusion \
        --calm_fusion_max_lambda 0.35 \
        --memory_alpha 0.12 \
        --tasks "arc_easy,arc_challenge,piqa,hellaswag,boolq,winogrande,mmlu,gsm8k" \
        --modes "loops_2,loops_4,adaptive_calm" \
        --max_samples 150 \
        --output_json benchmarks/junkie_v3_memory_cpu.json 2>&1 | tee -a "$LOG_FILE"
fi

if [ ! -f "benchmarks/junkie_v3_verifier_gsm8k.json" ]; then
    log "Stage 13d (2/2): Evaluating AST Verifier + JEV Surprise-Guided GSM8K voting (K=4)"
    write_status "$CURRENT_STAGE" "running" "Evaluating Verifier + JEV Surprise-Guided GSM8K (K=4)"
    python3 -u scripts/eval_downstream.py \
        --checkpoint "${V3_DIR}/healed_best.pt" \
        --tokenizer triune_tokenizer.json \
        --device cuda \
        --nvfp4 \
        --memory_dir "$V3_MEM" \
        --cartridge_bank "$V3_BANK" \
        --calm_logit_fusion \
        --calm_fusion_max_lambda 0.35 \
        --memory_alpha 0.12 \
        --tasks "gsm8k" \
        --modes "loops_4,adaptive_calm" \
        --gsm8k_samples 4 \
        --gsm8k_temperature 0.4 \
        --verifier_guided_gsm8k \
        --max_samples 150 \
        --output_json benchmarks/junkie_v3_verifier_gsm8k.json 2>&1 | tee -a "$LOG_FILE"
fi

python3 -u scripts/generate_junkie_charts.py 2>&1 | tee -a "$LOG_FILE"
python3 -u scripts/export_junkie_hf.py \
    --checkpoint "${V3_DIR}/healed_best.pt" \
    --output_dir release/hf_junkie_v3_1.5b \
    --tokenizer triune_tokenizer.json \
    --memory_dir "$V3_MEM" \
    --dtype bfloat16 \
    --benchmarks_json benchmarks/junkie_v2_2_no_memory.json benchmarks/junkie_v3_m1_zero_train.json benchmarks/junkie_v3_memory_cpu.json \
    --model_name LucidMachines/Junkie-v3-MemoryCPU-1.5B 2>&1 | tee -a "$LOG_FILE"

python3 - release/hf_junkie_v3_1.5b <<'PY' 2>&1 | tee -a "$LOG_FILE"
import sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
bundle = sys.argv[1]
tok = AutoTokenizer.from_pretrained(bundle, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(bundle, trust_remote_code=True, torch_dtype=torch.bfloat16)
inp = tok("Question: What is 12 + 30?\nAnswer:", return_tensors="pt")
with torch.no_grad():
    out = model(**inp)
assert torch.isfinite(out.logits).all(), "Non-finite HF export logits"
print(f"[HF Verify] OK shape={tuple(out.logits.shape)} max_abs={float(out.logits.abs().max()):.3f}")
PY

CURRENT_STAGE="completed"
log "Junkie v3 Memory-CPU Pipeline (Stages 13a-13d) completed cleanly!"
write_status "completed" "completed" "Stages 13a-13d finished cleanly -> release/hf_junkie_v3_1.5b"
