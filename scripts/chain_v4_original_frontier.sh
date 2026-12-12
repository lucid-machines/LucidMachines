#!/usr/bin/env bash
set -euo pipefail

if (( $# > 1 )) || [[ $# == 1 && $1 != --stop-after-chat ]]; then
    echo "Usage: $0 [--stop-after-chat]" >&2
    exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

source /home/yasho4867/venvs/triune/bin/activate
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export MALLOC_MMAP_THRESHOLD_="131072"
export HF_HUB_DISABLE_XET="1"

V3_DIR="checkpoints/junkie_v3_memory_cpu"
V3_CKPT="${V3_DIR}/healed_best.pt"
V3_MEM="${V3_DIR}/memory_pack_v3"
V3_BANK="${V3_DIR}/cartridge_bank_v3"
SFT_JSONL="data/junkie_v2_sft/reasoning_math_sft_train.jsonl"
CHAT_JSONL="data/junkie_v4_chat/human_chat_sft_train.jsonl"
V4_CHAT_DIR="checkpoints/junkie_v4_chat"
V4_DIR="checkpoints/junkie_v4_original"
STATUS_JSON="${V4_DIR}/v4_chain_status.json"
LOG_FILE="${V4_DIR}/v4_chain.log"
CURRENT_STAGE="init"
mkdir -p "$V4_CHAT_DIR" "$V4_DIR" benchmarks release
exec 9>"$V4_DIR/.chain.lock"
flock -n 9 || { echo "Another v4 training chain is active." >&2; exit 1; }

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
    log "Junkie v4 Original Frontier FAILED during ${CURRENT_STAGE} at line ${line} (exit code ${rc})"
    exit "$rc"
}
trap 'on_err $LINENO' ERR

if [ ! -f "$V3_CKPT" ]; then
    echo "ERROR: Expected Stage 13c checkpoint $V3_CKPT before starting v4 chain." >&2
    exit 1
fi

# Stage 14a: Build NVMeDenseSemanticIndex (500K original passages) + VariableSuffixMemory
CURRENT_STAGE="stage_14a_semantic_memory_pack"
if [ ! -f "${V3_MEM}/semantic_index/index_meta.json" ]; then
    log "Stage 14a: Building 500K-passage NVMe Dense Semantic Index + Variable Suffix Memory into ${V3_MEM}"
    write_status "$CURRENT_STAGE" "running" "Building 500K-passage NVMeDenseSemanticIndex + VariableSuffixMemory (full_original_stack)"
    python3 -u scripts/build_semantic_memory_pack.py \
        --checkpoint "$V3_CKPT" \
        --memory_dir "$V3_MEM" \
        --tokenizer_path triune_tokenizer.json \
        --preset full_original_stack \
        --shards_dir data/junkie_v2_shards \
        --target_passages 500000 \
        --window_tokens 128 \
        --batch_size 512 \
        --num_clusters 1024 \
        --suffix_max_passages 25000 \
        --nvfp4 \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 14b (1/2): Build 100K+ 100% Human-Authored + Programmatic Multi-Turn Chat & Instruction Corpus
CURRENT_STAGE="stage_14b_chat_sft"
CHAT_COUNT="$(python3 -c 'import json, pathlib; p=pathlib.Path("data/junkie_v4_chat/chat_manifest.json"); print(json.loads(p.read_text()).get("total_conversations", 0) if p.is_file() else 0)')"
if [ ! -f "$CHAT_JSONL" ] || [ "$CHAT_COUNT" -lt 50000 ]; then
    log "Stage 14b (1/2): Building 100K+ human-authored multi-turn chat & instruction corpus -> ${CHAT_JSONL} (existing=${CHAT_COUNT})"
    write_status "$CURRENT_STAGE" "running" "Building 100K+ human-authored chat & instruction corpus (zero LLM distillation)"
    CUDA_VISIBLE_DEVICES='' python3 -u scripts/build_human_chat_sft.py 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 14b (2/2): Multi-Turn Assistant-Only Chat & Instruction SFT
V4_CHAT_FINAL="${V4_CHAT_DIR}/junkie_v4_chat_final.pt"
V4_CHAT_LATEST="${V4_CHAT_DIR}/junkie_v4_chat_latest.pt"
V4_CHAT_BEST="${V4_CHAT_DIR}/junkie_v4_chat_best.pt"
if [ ! -f "$V4_CHAT_FINAL" ]; then
    EXTRA_SFT_ARGS=()
    if [ -f "$V4_CHAT_LATEST" ]; then
        SFT_SOURCE_ARGS=(--resume_from "$V4_CHAT_LATEST")
        SFT_SOURCE_DETAIL="resuming SFT from latest full-state checkpoint"
    elif [ -f "$V4_CHAT_BEST" ]; then
        SFT_SOURCE_ARGS=(--warm_start_from "$V4_CHAT_BEST")
        EXTRA_SFT_ARGS=(--reset_best_val_on_warm_start)
        SFT_SOURCE_DETAIL="warm-starting balanced SFT from model-only best checkpoint with a fresh optimizer"
    else
        SFT_SOURCE_ARGS=(--checkpoint "$V3_CKPT")
        SFT_SOURCE_DETAIL="starting balanced SFT from the V3 checkpoint"
    fi
    log "Stage 14b (2/2): Training multi-turn Assistant-Only Chat & Instruction SFT -> ${V4_CHAT_DIR}"
    write_status "$CURRENT_STAGE" "running" "Multi-turn assistant-only Chat & Instruction SFT; ${SFT_SOURCE_DETAIL} (950 total steps)"
    python3 -u scripts/train_junkie_v4_chat_sft.py \
        "${SFT_SOURCE_ARGS[@]}" \
        "${EXTRA_SFT_ARGS[@]}" \
        --output_dir "$V4_CHAT_DIR" \
        --tokenizer_path triune_tokenizer.json \
        --chat_jsonl "$CHAT_JSONL" \
        --reasoning_jsonl "$SFT_JSONL" \
        --reasoning_ratio 0.10 \
        --balanced_sampling \
        --disable_nvme_sync_in_train \
        --memory_dir "$V3_MEM" \
        --cartridge_bank "$V3_BANK" \
        --calm_logit_fusion \
        --steps 950 \
        --eval_every 100 \
        --batch_size 1 \
        --grad_accum 4 \
        --save_every 50 \
        --grad_ckpt_mode full \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

if [[ ${1:-} == --stop-after-chat ]]; then
    test -s "$V4_CHAT_FINAL"
    write_status "$CURRENT_STAGE" "paused" "Chat SFT complete; stopped before RLVR by request"
    log "Chat SFT complete; stopped before RLVR by request"
    exit 0
fi

# Stage 14c: 100% Original Self-Play RLVR + Tool-Integrated Reasoning (starting from Chat-tuned checkpoint)
CURRENT_STAGE="stage_14c_selfplay_rlvr"
if [ ! -f "${V4_DIR}/junkie_v4_best.pt" ]; then
    log "Stage 14c: Running 100% Original Self-Play RLVR + TIR (${V4_DIR})"
    RLVR_RESUME_ARGS=()
    if [ -f "${V4_DIR}/junkie_v4_rlvr_latest.pt" ]; then
        RLVR_RESUME_ARGS=(--resume_from "${V4_DIR}/junkie_v4_rlvr_latest.pt")
        log "Stage 14c: Resuming from ${V4_DIR}/junkie_v4_rlvr_latest.pt"
    fi
    write_status "$CURRENT_STAGE" "running" "Self-Play RLVR + TIR across programmatic tasks and GSM8K train split"
    python3 -u scripts/train_junkie_v4_rlvr.py \
        --checkpoint "${V4_CHAT_DIR}/junkie_v4_chat_best.pt" \
        "${RLVR_RESUME_ARGS[@]}" \
        --output_dir "$V4_DIR" \
        --tokenizer_path triune_tokenizer.json \
        --memory_dir "$V3_MEM" \
        --cartridge_bank "$V3_BANK" \
        --calm_logit_fusion \
        --disable_nvme_sync_in_train \
        --gsm8k_train_jsonl "$SFT_JSONL" \
        --steps 200 \
        --group_size 4 \
        --max_new_tokens 96 \
        --save_every 25 \
        --grad_ckpt_mode full \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 14d (1/2): Evaluate 7 MC Benchmarks across all 3 loop/CALM modes
CURRENT_STAGE="stage_14d_eval"
if [ ! -f "benchmarks/junkie_v4_original_mc.json" ]; then
    log "Stage 14d (1/2): Evaluating Junkie v4 Original on 7 MC benchmarks"
    write_status "$CURRENT_STAGE" "running" "Evaluating Junkie v4 Original across 7 MC tasks (n=150)"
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
        --tasks "arc_easy,arc_challenge,piqa,hellaswag,boolq,winogrande,mmlu" \
        --modes "loops_2,loops_4,adaptive_calm" \
        --max_samples 150 \
        --output_json benchmarks/junkie_v4_original_mc.json 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 14d (2/2): Evaluate GSM8K with TIR + Step-Level JEV Tree Search + Symbolic Verifier
if [ ! -f "benchmarks/junkie_v4_original_gsm8k.json" ]; then
    log "Stage 14d (2/2): Evaluating Junkie v4 Original on GSM8K with TIR + JEV Tree Search"
    write_status "$CURRENT_STAGE" "running" "Evaluating Junkie v4 Original GSM8K (TIR + JEV Tree Search, n=150)"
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
        --tasks "gsm8k" \
        --modes "adaptive_calm" \
        --max_samples 150 \
        --verifier_guided_gsm8k \
        --use_tir \
        --jev_tree_search \
        --tree_beam_width 2 \
        --tree_branch_factor 2 \
        --tree_max_steps 4 \
        --output_json benchmarks/junkie_v4_original_gsm8k.json 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 14e: Export standalone HF package + offline verification
CURRENT_STAGE="stage_14e_hf_export"
if [ ! -f "release/hf_junkie_v4_original/README.md" ]; then
    log "Stage 14e: Exporting Junkie v4 Original HF package"
    write_status "$CURRENT_STAGE" "running" "Exporting standalone HF bundle to release/hf_junkie_v4_original"
    python3 -u scripts/export_junkie_hf.py \
        --checkpoint "${V4_DIR}/junkie_v4_best.pt" \
        --output_dir release/hf_junkie_v4_original \
        --tokenizer triune_tokenizer.json \
        --memory_dir "$V3_MEM" \
        --dtype bfloat16 \
        --benchmarks_json benchmarks/junkie_v2_2_no_memory.json benchmarks/junkie_v3_m1_zero_train.json benchmarks/junkie_v4_original_mc.json benchmarks/junkie_v4_original_gsm8k.json \
        --model_name LucidMachines/Junkie-v4-Original-1.5B 2>&1 | tee -a "$LOG_FILE"

    python3 - release/hf_junkie_v4_original <<'PY' 2>&1 | tee -a "$LOG_FILE"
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
fi

CURRENT_STAGE="completed"
write_status "$CURRENT_STAGE" "completed" "Junkie v4 Original Frontier pipeline (Stages 14a-14d) completed cleanly."
log "Junkie v4 Original Frontier pipeline COMPLETE."
