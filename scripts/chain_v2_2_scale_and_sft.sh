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

HEAL_STEPS="${HEAL_STEPS:-1500}"
V21_DIR="checkpoints/junkie_v2_1_upgraded"
V21_MEM="${V21_DIR}/memory_pack_v2_1"
V22_DIR="checkpoints/junkie_v2_2_scaled"
V22_MEM="${V22_DIR}/memory_pack_v2_2"
SFT_JSONL="data/junkie_v2_sft/reasoning_math_sft_train.jsonl"
STATUS_JSON="${V22_DIR}/v2_2_chain_status.json"
LOG_FILE="${V22_DIR}/v2_2_chain.log"
CURRENT_STAGE="init"
mkdir -p "$V22_DIR" benchmarks release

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
    log "Junkie v2.2 scaled pipeline FAILED during ${CURRENT_STAGE} at line ${line} (exit code ${rc})"
    exit "$rc"
}
trap 'on_err $LINENO' ERR

# Stage 12a: Scaled Elastic-Depth Healing + Memory Gate Co-Training + Math/Reasoning SFT + GRPO RL
CURRENT_STAGE="stage_12a_scale_heal_and_sft"
if [ ! -f "${V22_DIR}/healed_best.pt" ]; then
    log "Stage 12a: Scaled elastic-depth healing (steps=${HEAL_STEPS}), MemoryResidualGate, lookahead loss & train-split SFT"
    write_status "$CURRENT_STAGE" "running" "Healing from ${V21_DIR}/healed_best.pt with T={2,3,4}, memory gate, lookahead & SFT"
    python3 -u scripts/heal_and_grpo_junkie_v2_1.py \
        --checkpoint "${V21_DIR}/healed_best.pt" \
        --output_dir "$V22_DIR" \
        --tokenizer_path triune_tokenizer.json \
        --memory_dir "$V21_MEM" \
        --memory_alpha 0.12 \
        --train_memory_gate \
        --shard_dirs "data/junkie_v2_shards/junkie_stage1:0.35,data/junkie_v2_shards/junkie_knowledge_2026:0.30,data/junkie_v2_shards/junkie_reasoning_2026:0.35" \
        --sft_jsonl "$SFT_JSONL" \
        --sft_ratio 0.30 \
        --elastic_loops "2,3,4" \
        --loop_aux_weight 0.15 \
        --lookahead_weight 0.10 \
        --heal_steps "$HEAL_STEPS" \
        --eval_every 250 \
        --grpo_steps 32 \
        --grpo_group_size 4 \
        --batch_size 1 \
        --grad_accum 4 \
        --seq_len 512 \
        --lr 1.0e-4 \
        --start_coda_alpha 0.75 \
        --end_coda_alpha 1.0 \
        --max_trainable_plastic_experts 8 \
        --freeze_embeddings \
        --centroid_rank 64 \
        --nvfp4_frozen_logic_experts \
        --grad_ckpt_mode half \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 12b: Scaled Canonical Anti-Saturation Memory Ingestion (ALL 20.70B tokens across 3 SSD tiers)
CURRENT_STAGE="stage_12b_canonical_memory_ingest"
if [ ! -f "${V22_MEM}/cartridge.pt" ] || [ ! -f "${V22_MEM}/memory_meta.json" ]; then
    mkdir -p "$V22_MEM"
    for tier in junkie_stage1 junkie_knowledge_2026 junkie_reasoning_2026; do
        tier_dir="data/junkie_v2_shards/${tier}"
        if [ -d "$tier_dir" ] && compgen -G "${tier_dir}/*.bin" >/dev/null 2>&1; then
            log "Stage 12b: Ingesting ALL SSD shards for ${tier} on healed Junkie v2.2"
            write_status "$CURRENT_STAGE" "running" "Ingesting all SSD shards (20.7B tokens total) into ${V22_MEM} [tier=${tier}]"
            python3 -u scripts/ingest_memory.py \
                --checkpoint "${V22_DIR}/healed_best.pt" \
                --tokenizer_path triune_tokenizer.json \
                --device cuda \
                --nvfp4 \
                --fineweb_bin "$tier_dir" \
                --max_memmap_tokens 0 \
                --save_every_shards 25 \
                --fast_engram \
                --canonical_keys \
                --ngram_sizes 3,4 \
                --flat_table_size 8388608 \
                --normalize_flat_engrams \
                --flat_max_load_factor 0.70 \
                --flat_min_purity 0.38 \
                --flat_max_stopword_count 2000 \
                --neural_max_tokens 2000000 \
                --batch_size 8 \
                --chunk_size 512 \
                --max_engrams 500000 \
                --max_episodic 30000 \
                --memory_dir "$V22_MEM" \
                --cartridge_out "${V22_MEM}/cartridge_${tier}.pt" \
                --cursor_file "ingest_cursor_${tier}.json" 2>&1 | tee -a "$LOG_FILE"
        fi
    done

    log "Stage 12b: Blending domain DeltaNet cartridges (0.35 stage1 / 0.30 knowledge / 0.35 reasoning)"
    python3 - "$V22_MEM" <<'PY' 2>&1 | tee -a "$LOG_FILE"
import pathlib, sys
import numpy as np
from lucid_machines.model.engram_memory import DeltaNetMemoryCartridge, HashEngramMemory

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
    blended = DeltaNetMemoryCartridge.blend(carts, weights=weights)
    blended.save(mem_dir / "cartridge.pt")
    print(f"[Memory Health] Blended {len(carts)} DeltaNet cartridges -> {mem_dir / 'cartridge.pt'} ({blended.size_bytes() / 1e6:.2f} MB)")

mem = HashEngramMemory.load(mem_dir)
st = mem.stats()
if mem._flat_keys is not None and mem._flat_vecs is not None and mem._flat_counts is not None:
    act = mem._flat_keys != 0
    norms = np.linalg.norm(mem._flat_vecs[act].astype(np.float32), axis=-1) if act.any() else np.empty((0,), dtype=np.float32)
    cnts = mem._flat_counts[act] if act.any() else np.empty((0,), dtype=np.int32)
    mean_p = float(norms.mean()) if norms.size else 0.0
    med_c = float(np.median(cnts)) if cnts.size else 0.0
    max_c = int(cnts.max()) if cnts.size else 0
else:
    mean_p, med_c, max_c = 0.0, 0.0, 0
print(
    f"[Memory Health] active_slots={st['flat_active_slots']:,}/{st['flat_table_size']:,} "
    f"load={st['flat_load_factor']:.2%} canonical={st.get('canonical_keys')} "
    f"mean_purity={mean_p:.4f} count_median={med_c:.1f} count_max={max_c:,}"
)
PY
fi

# Stage 12c: Full A/B Downstream Benchmarks (no-memory, with-memory, and JEV surprise-guided GSM8K)
CURRENT_STAGE="stage_12c_ab_evals"
if [ ! -f "benchmarks/junkie_v2_2_no_memory.json" ]; then
    log "Stage 12c (1/3): Evaluating Junkie v2.2 (no memory) across loops_2, loops_4, adaptive_calm"
    write_status "$CURRENT_STAGE" "running" "Evaluating Junkie v2.2 without memory across 8 public benchmarks"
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

if [ ! -f "benchmarks/junkie_v2_2_with_memory.json" ]; then
    log "Stage 12c (2/3): Evaluating Junkie v2.2 + canonical full-SSD (20.7B-token) memory_pack_v2_2"
    write_status "$CURRENT_STAGE" "running" "Evaluating Junkie v2.2 with memory_pack_v2_2 across 8 public benchmarks"
    python3 -u scripts/eval_downstream.py \
        --checkpoint "${V22_DIR}/healed_best.pt" \
        --tokenizer triune_tokenizer.json \
        --device cuda \
        --nvfp4 \
        --memory_dir "$V22_MEM" \
        --memory_alpha 0.12 \
        --tasks "arc_easy,arc_challenge,piqa,hellaswag,boolq,winogrande,mmlu,gsm8k" \
        --modes "loops_2,loops_4,adaptive_calm" \
        --max_samples 150 \
        --output_json benchmarks/junkie_v2_2_with_memory.json 2>&1 | tee -a "$LOG_FILE"
fi

if [ ! -f "benchmarks/junkie_v2_2_surprise_gsm8k.json" ]; then
    log "Stage 12c (3/3): Evaluating JEV surprise-guided multi-sample voting on GSM8K (samples=4)"
    write_status "$CURRENT_STAGE" "running" "Evaluating Junkie v2.2 surprise-guided GSM8K voting (K=4)"
    python3 -u scripts/eval_downstream.py \
        --checkpoint "${V22_DIR}/healed_best.pt" \
        --tokenizer triune_tokenizer.json \
        --device cuda \
        --nvfp4 \
        --memory_dir "$V22_MEM" \
        --memory_alpha 0.12 \
        --tasks "gsm8k" \
        --modes "loops_4,adaptive_calm" \
        --gsm8k_samples 4 \
        --gsm8k_temperature 0.4 \
        --max_samples 150 \
        --output_json benchmarks/junkie_v2_2_surprise_gsm8k.json 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 12d: Charts + Standalone Hugging Face Bundle + Offline Verification
CURRENT_STAGE="stage_12d_hf_and_charts"
log "Stage 12d: Regenerating charts & exporting standalone HF bundle release/hf_junkie_v2_2_1.5b"
write_status "$CURRENT_STAGE" "running" "Generating charts and verifying standalone release/hf_junkie_v2_2_1.5b"

python3 -u scripts/generate_junkie_charts.py 2>&1 | tee -a "$LOG_FILE"

python3 -u scripts/export_junkie_hf.py \
    --checkpoint "${V22_DIR}/healed_best.pt" \
    --output_dir release/hf_junkie_v2_2_1.5b \
    --tokenizer triune_tokenizer.json \
    --memory_dir "$V22_MEM" \
    --dtype bfloat16 \
    --benchmarks_json benchmarks/junkie_v2_2_no_memory.json benchmarks/junkie_v2_2_with_memory.json \
    --model_name LucidMachines/Junkie-v2.2-1.5B 2>&1 | tee -a "$LOG_FILE"

python3 - release/hf_junkie_v2_2_1.5b <<'PY' 2>&1 | tee -a "$LOG_FILE"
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
log "Junkie v2.2 Scaled Multi-Depth Healing, SFT, Canonical Memory & HF Export (Stages 12a-12d) completed cleanly!"
write_status "completed" "completed" "Stages 12a-12d finished cleanly -> release/hf_junkie_v2_2_1.5b"
