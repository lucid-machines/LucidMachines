#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

source /home/yasho4867/venvs/triune/bin/activate
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export MALLOC_MMAP_THRESHOLD_="131072"
export HF_HUB_DISABLE_XET="1"

V3_DIR="checkpoints/junkie_v3_memory_cpu"
V3_CKPT="${V3_DIR}/junkie_v3_best.pt"
V3_MEM="${V3_DIR}/memory_pack_v3"
V3_BANK="${V3_DIR}/cartridge_bank_v3"
V4_DIR="checkpoints/junkie_v4_original"
LOG_FILE="${V4_DIR}/v4_chain.log"
mkdir -p "$V4_DIR" benchmarks release

log() {
    printf '[%s] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*" | tee -a "$LOG_FILE"
}

if [ ! -f "$V3_CKPT" ]; then
    echo "ERROR: Expected Stage 13c checkpoint $V3_CKPT before starting v4 chain." >&2
    exit 1
fi

# Stage 14a: Build NVMeDenseSemanticIndex + VariableSuffixMemory from original shards
if [ ! -f "${V3_MEM}/semantic_index/index_meta.json" ]; then
    log "Stage 14a: Building NVMe Dense Semantic Index + Variable Suffix Memory into ${V3_MEM}"
    python3 -u scripts/build_semantic_memory_pack.py \
        --checkpoint "$V3_CKPT" \
        --memory_dir "$V3_MEM" \
        --tokenizer_path triune_tokenizer.json \
        --shards_dir data/junkie_v2_shards \
        --max_passages 50000 \
        --window_tokens 128 \
        --num_clusters 256 \
        --nvfp4 \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 14b: 100% Original Self-Play RLVR + Tool-Integrated Reasoning
if [ ! -f "${V4_DIR}/junkie_v4_best.pt" ]; then
    log "Stage 14b: Running 100% Original Self-Play RLVR + TIR (${V4_DIR})"
    python3 -u scripts/train_junkie_v4_rlvr.py \
        --checkpoint "$V3_CKPT" \
        --output_dir "$V4_DIR" \
        --tokenizer_path triune_tokenizer.json \
        --memory_dir "$V3_MEM" \
        --cartridge_bank "$V3_BANK" \
        --calm_logit_fusion \
        --steps 200 \
        --group_size 4 \
        --max_new_tokens 96 \
        --grad_ckpt_mode full \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 14c: Evaluate Junkie v4 Original Frontier (Semantic Memory + TIR + JEV Tree Search + Symbolic Verifier)
if [ ! -f "benchmarks/junkie_v4_original_eval.json" ]; then
    log "Stage 14c: Evaluating Junkie v4 Original Frontier"
    python3 -u scripts/eval_downstream.py \
        --checkpoint "${V4_DIR}/junkie_v4_best.pt" \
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
        --gsm8k_samples 4 \
        --verifier_guided_gsm8k \
        --use_tir \
        --jev_tree_search \
        --output_json benchmarks/junkie_v4_original_eval.json 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 14d: Export standalone HF package
if [ ! -f "release/hf_junkie_v4_original/README.md" ]; then
    log "Stage 14d: Exporting Junkie v4 Original HF package"
    python3 -u scripts/export_junkie_hf.py \
        --checkpoint "${V4_DIR}/junkie_v4_best.pt" \
        --tokenizer triune_tokenizer.json \
        --memory_dir "$V3_MEM" \
        --cartridge_bank "$V3_BANK" \
        --output_dir release/hf_junkie_v4_original 2>&1 | tee -a "$LOG_FILE"
fi

log "Junkie v4 Original Frontier pipeline COMPLETE."
