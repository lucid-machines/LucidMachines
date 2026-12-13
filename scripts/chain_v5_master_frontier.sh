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

V3_DIR="checkpoints/junkie_v3_memory_cpu"
V3_MEM="${V3_DIR}/memory_pack_v3"
V3_BANK="${V3_DIR}/cartridge_bank_v3"
V4_LOCK="checkpoints/junkie_v4_original/.chain.lock"
V4_CHAT_BEST="checkpoints/junkie_v4_chat/junkie_v4_chat_best.pt"
V4_BEST="checkpoints/junkie_v4_original/junkie_v4_best.pt"

SFT_JSONL="data/junkie_v2_sft/reasoning_math_sft_train.jsonl"
CHAT_JSONL="data/junkie_v4_chat/human_chat_sft_train.jsonl"
TIR_DIR="data/junkie_v5_tir"
TIR_JSONL="${TIR_DIR}/original_tir_sft_train.jsonl"

V5_CPT_DIR="checkpoints/junkie_v5_cpt"
V5_CPT_CKPT="${V5_CPT_DIR}/healed_best.pt"
V5_CHAT_DIR="checkpoints/junkie_v5_chat"
V5_CHAT_BEST="${V5_CHAT_DIR}/junkie_v4_chat_best.pt"
V5_CHAT_FINAL="${V5_CHAT_DIR}/junkie_v4_chat_final.pt"
V5_DIR="checkpoints/junkie_v5_frontier"
V5_BEST="${V5_DIR}/junkie_v4_best.pt"
CALM_CALIB_JSON="${V5_DIR}/calm_jev_calibration.json"

STATUS_JSON="${V5_DIR}/v5_chain_status.json"
LOG_FILE="${V5_DIR}/v5_chain.log"
CURRENT_STAGE="init"
mkdir -p "$V5_CPT_DIR" "$V5_CHAT_DIR" "$V5_DIR" "$TIR_DIR" benchmarks release

exec 8>"$V5_DIR/.chain.lock"
flock -n 8 || { echo "Another v5 training chain is active." >&2; exit 1; }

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
    log "Junkie v5 Master Frontier FAILED during ${CURRENT_STAGE} at line ${line} (exit code ${rc})"
    exit "$rc"
}
trap 'on_err $LINENO' ERR

# Stage 15a (CPU): Build 20K+ 100% original verified TIR + Human Chat corpus
CURRENT_STAGE="stage_15a_build_original_tir"
if [ ! -f "$TIR_JSONL" ]; then
    log "Stage 15a: Building 20K+ verified TIR & chat SFT corpus -> ${TIR_JSONL}"
    write_status "$CURRENT_STAGE" "running" "Generating 20K+ zero-distillation sandbox-verified TIR examples on CPU"
    CUDA_VISIBLE_DEVICES='' python3 -u scripts/build_original_tir_sft.py --output_dir "$TIR_DIR" 2>&1 | tee -a "$LOG_FILE"
fi

# GPU Barrier: Wait cleanly if v4 daemon holds checkpoints/junkie_v4_original/.chain.lock
CURRENT_STAGE="gpu_barrier_wait_v4"
if [ -f "$V4_LOCK" ]; then
    while ! ( exec 7>"$V4_LOCK" && flock -n 7 ); do
        log "GPU Barrier: Waiting 30s for Junkie v4 pipeline lock ($V4_LOCK) to release..."
        write_status "$CURRENT_STAGE" "waiting" "Waiting for active Junkie v4 eval/export to release GPU"
        sleep 30
    done
    exec 7>&- || true
fi

INIT_CKPT="$V4_CHAT_BEST"
if [ ! -f "$INIT_CKPT" ] && [ -f "$V4_BEST" ]; then
    INIT_CKPT="$V4_BEST"
fi
if [ ! -f "$INIT_CKPT" ]; then
    echo "ERROR: Expected starting checkpoint $V4_CHAT_BEST before Stage 15b." >&2
    exit 1
fi

# Stage 15b: Minimal Continued Pretraining on 39 GB Local Shards (150 steps) + MemoryResidualGate + JEV Loss
CURRENT_STAGE="stage_15b_continued_pretrain"
if [ ! -f "$V5_CPT_CKPT" ]; then
    log "Stage 15b: Running 150-step minimal Continued Pretraining on 39 GB shards -> ${V5_CPT_DIR}"
    write_status "$CURRENT_STAGE" "running" "Minimal continued pretraining on 39 GB local shards (150 steps, JEV + MemoryResidualGate)"
    python3 -u scripts/heal_and_grpo_junkie_v2_1.py \
        --checkpoint "$INIT_CKPT" \
        --output_dir "$V5_CPT_DIR" \
        --tokenizer_path triune_tokenizer.json \
        --memory_dir "$V3_MEM" \
        --shard_dirs "data/junkie_v2_shards/junkie_stage1:0.45,data/junkie_v2_shards/junkie_knowledge_2026:0.25,data/junkie_v2_shards/junkie_reasoning_2026:0.30" \
        --sft_jsonl "$SFT_JSONL" \
        --sft_ratio 0.20 \
        --disable_nvme_sync_in_train \
        --train_memory_gate \
        --heal_steps 150 \
        --grpo_steps 0 \
        --batch_size 1 \
        --grad_accum 4 \
        --seq_len 512 \
        --lr 8.0e-5 \
        --elastic_loops "2,3" \
        --start_coda_alpha 1.0 \
        --end_coda_alpha 1.0 \
        --nvfp4_frozen_logic_experts \
        --max_trainable_plastic_experts 8 \
        --grad_ckpt_mode full \
        --eval_every 75 \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 15c: Build 4.0M-passage NVMe Dense Semantic Index + 60K Suffix Memory Pack (mega_original_stack)
CURRENT_STAGE="stage_15c_mega_memory_pack"
MEGA_OK="$(python3 - "${V3_MEM}/semantic_index/index_meta.json" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
if not p.is_file():
    print("0")
    raise SystemExit(0)
obj = json.loads(p.read_text(encoding="utf-8"))
ok = (obj.get("preset") == "mega_original_stack") and int(obj.get("num_entries", 0)) >= 3500000
print("1" if ok else "0")
PY
)"
if [ "$MEGA_OK" != "1" ]; then
    log "Stage 15c: Building 4.0M mega_original_stack NVMe Semantic Index + 60K Suffix Memory -> ${V3_MEM}"
    write_status "$CURRENT_STAGE" "running" "Building 4.0M-passage NVMeDenseSemanticIndex (shards+Wiki+FineWeb-Edu+Math+Code+10 QA) + 60K suffix"
    TOKENIZERS_PARALLELISM=true python3 -u scripts/build_semantic_memory_pack.py \
        --checkpoint "$V5_CPT_CKPT" \
        --memory_dir "$V3_MEM" \
        --tokenizer_path triune_tokenizer.json \
        --preset mega_original_stack \
        --shards_dir data/junkie_v2_shards \
        --target_passages 4000000 \
        --window_tokens 128 \
        --batch_size 2048 \
        --num_clusters 4096 \
        --suffix_max_passages 60000 \
        --nvfp4 \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 15d: Focused Memory-Active + JEV-Supervised + Verified TIR + Human Chat SFT (500 steps)
CURRENT_STAGE="stage_15d_chat_tir_sft"
if [ ! -f "$V5_CHAT_FINAL" ]; then
    SFT_ARGS=(--checkpoint "$V5_CPT_CKPT")
    if [ -f "${V5_CHAT_DIR}/junkie_v4_chat_latest.pt" ]; then
        SFT_ARGS=(--resume_from "${V5_CHAT_DIR}/junkie_v4_chat_latest.pt")
    elif [ -f "$V5_CHAT_BEST" ]; then
        SFT_ARGS=(--warm_start_from "$V5_CHAT_BEST" --reset_best_val_on_warm_start)
    fi
    log "Stage 15d: Training 500-step focused Memory-Active JEV+TIR+Chat SFT -> ${V5_CHAT_DIR}"
    write_status "$CURRENT_STAGE" "running" "500-step JEV-supervised + episodic cross-attn + 18.6K verified TIR + Human Chat SFT"
    python3 -u scripts/train_junkie_v4_chat_sft.py \
        "${SFT_ARGS[@]}" \
        --output_dir "$V5_CHAT_DIR" \
        --tokenizer_path triune_tokenizer.json \
        --memory_dir "$V3_MEM" \
        --cartridge_bank "$V3_BANK" \
        --chat_jsonl "$CHAT_JSONL" \
        --reasoning_jsonl "$SFT_JSONL" \
        --tir_jsonl "$TIR_JSONL" \
        --tir_ratio 0.20 \
        --reasoning_ratio 0.10 \
        --steps 500 \
        --batch_size 2 \
        --grad_accum 4 \
        --seq_len 384 \
        --lr 5.0e-5 \
        --warmup_steps 40 \
        --min_lr_ratio 0.10 \
        --jev_loss_weight 0.05 \
        --memory_infonce_weight 0.05 \
        --distractor_hardening \
        --elastic_loops "2,3" \
        --train_episodic_cross_attn \
        --disable_nvme_sync_in_train \
        --nvfp4_frozen_logic_experts \
        --max_trainable_plastic_experts 8 \
        --grad_ckpt_mode full \
        --balanced_sampling \
        --calm_logit_fusion \
        --eval_every 100 \
        --save_every 100 \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 15e: Curriculum Shaped-Reward RLVR + Batched TIR (100 steps)
CURRENT_STAGE="stage_15e_curriculum_rlvr"
if [ ! -f "$V5_BEST" ]; then
    RLVR_ARGS=()
    if [ -f "${V5_DIR}/junkie_v4_rlvr_latest.pt" ]; then
        RLVR_ARGS=(--resume_from "${V5_DIR}/junkie_v4_rlvr_latest.pt")
    fi
    log "Stage 15e: Running 100-step Curriculum Shaped-Reward RLVR + Batched TIR -> ${V5_DIR}"
    write_status "$CURRENT_STAGE" "running" "100-step curriculum shaped-reward RLVR + batched KV-cached TIR"
    python3 -u scripts/train_junkie_v4_rlvr.py \
        --checkpoint "$V5_CHAT_BEST" \
        "${RLVR_ARGS[@]}" \
        --output_dir "$V5_DIR" \
        --tokenizer_path triune_tokenizer.json \
        --memory_dir "$V3_MEM" \
        --cartridge_bank "$V3_BANK" \
        --gsm8k_train_jsonl "$SFT_JSONL" \
        --steps 100 \
        --group_size 4 \
        --max_new_tokens 96 \
        --lr 4.0e-5 \
        --curriculum \
        --disable_nvme_sync_in_train \
        --nvfp4_frozen_logic_experts \
        --max_trainable_plastic_experts 8 \
        --grad_ckpt_mode full \
        --calm_logit_fusion \
        --save_every 25 \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 15f: Conformal CALM+JEV Calibration + Full NVMe RAG & Dual-Tier JEV-kNN Evaluation
CURRENT_STAGE="stage_15f_eval"
if [ ! -f "benchmarks/junkie_v5_mc.json" ]; then
    log "Stage 15f (1/2): Calibrating Conformal CALM+JEV & Evaluating Junkie v5 on 7 MC benchmarks"
    write_status "$CURRENT_STAGE" "running" "Conformal CALM+JEV calibration + 7 MC evals with NVMe RAG + JEV-kNN fusion (n=150)"
    python3 -u scripts/eval_downstream.py \
        --checkpoint "$V5_BEST" \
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
        --calm_calib_json "$CALM_CALIB_JSON" \
        --tasks "arc_easy,arc_challenge,piqa,hellaswag,boolq,winogrande,mmlu" \
        --modes "loops_2,loops_4,adaptive_calm" \
        --max_samples 150 \
        --output_json benchmarks/junkie_v5_mc.json 2>&1 | tee -a "$LOG_FILE"
fi

if [ ! -f "benchmarks/junkie_v5_gsm8k.json" ]; then
    log "Stage 15f (2/2): Evaluating Junkie v5 on GSM8K with TIR + JEV Tree Search + NVMe RAG + JEV-kNN Fusion"
    write_status "$CURRENT_STAGE" "running" "Evaluating Junkie v5 GSM8K (n=100, TIR + JEV Tree Search + Conformal CALM)"
    python3 -u scripts/eval_downstream.py \
        --checkpoint "$V5_BEST" \
        --tokenizer triune_tokenizer.json \
        --device cuda \
        --nvfp4 \
        --memory_dir "$V3_MEM" \
        --cartridge_bank "$V3_BANK" \
        --nvme_rag \
        --calm_logit_fusion \
        --calm_fusion_max_lambda 0.45 \
        --memory_alpha 0.12 \
        --calm_calib_json "$CALM_CALIB_JSON" \
        --tasks "gsm8k" \
        --modes "adaptive_calm" \
        --max_samples 100 \
        --verifier_guided_gsm8k \
        --use_tir \
        --jev_tree_search \
        --tree_beam_width 2 \
        --tree_branch_factor 2 \
        --tree_max_steps 4 \
        --gsm8k_max_new_tokens 192 \
        --output_json benchmarks/junkie_v5_gsm8k.json 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 15g: Export standalone HF package + offline verification
CURRENT_STAGE="stage_15g_hf_export"
if [ ! -f "release/hf_junkie_v5_frontier/README.md" ]; then
    log "Stage 15g: Exporting Junkie v5 Master Frontier HF package"
    write_status "$CURRENT_STAGE" "running" "Exporting standalone HF bundle to release/hf_junkie_v5_frontier"
    python3 -u scripts/export_junkie_hf.py \
        --checkpoint "$V5_BEST" \
        --output_dir release/hf_junkie_v5_frontier \
        --tokenizer triune_tokenizer.json \
        --memory_dir "$V3_MEM" \
        --dtype bfloat16 \
        --benchmarks_json benchmarks/junkie_v2_2_no_memory.json benchmarks/junkie_v4_original_mc.json benchmarks/junkie_v5_mc.json benchmarks/junkie_v5_gsm8k.json \
        --model_name LucidMachines/Junkie-v5-Frontier-1.5B 2>&1 | tee -a "$LOG_FILE"

    python3 - release/hf_junkie_v5_frontier <<'PY' 2>&1 | tee -a "$LOG_FILE"
import sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
bundle = sys.argv[1]
tok = AutoTokenizer.from_pretrained(bundle, trust_remote_code=True, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(bundle, trust_remote_code=True, local_files_only=True, torch_dtype=torch.bfloat16)
inp = tok("Question: What is 12 + 30?\nAnswer:", return_tensors="pt")
with torch.no_grad():
    out = model(**inp)
assert torch.isfinite(out.logits).all(), "Non-finite HF export logits"
print(f"[HF Verify v5] OK shape={tuple(out.logits.shape)} max_abs={float(out.logits.abs().max()):.3f}")
PY
fi

CURRENT_STAGE="completed"
write_status "$CURRENT_STAGE" "completed" "Junkie v5 Master Frontier pipeline (Stages 15a-15g) completed cleanly."
log "Junkie v5 Master Frontier pipeline COMPLETE."
