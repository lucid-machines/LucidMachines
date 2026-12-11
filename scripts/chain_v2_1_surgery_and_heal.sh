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

SLEEP_DIR="checkpoints/junkie_v2_1.5b_sleep_mutated"
EVOLVE_DIR="checkpoints/junkie_v2_1.5b_evolved"
V21_DIR="checkpoints/junkie_v2_1_upgraded"
STATUS_JSON="${V21_DIR}/v2_1_chain_status.json"
LOG_FILE="${V21_DIR}/v2_1_chain.log"
CURRENT_STAGE="init"
mkdir -p "$V21_DIR" benchmarks release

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
    log "Junkie v2.1 auto-chain FAILED during ${CURRENT_STAGE} at line ${line} (exit code ${rc})"
    exit "$rc"
}
trap 'on_err $LINENO' ERR

CURRENT_STAGE="waiting_for_stage_7"
write_status "$CURRENT_STAGE" "waiting" "Waiting for Stages 4.5-7 (benchmarks/junkie_v2_1.5b_post_sleep_memory.json) to finish"
log "Armed Stage 8+ Junkie v2.1 Surgical Upgrade, Healing, GRPO RL & Export watcher"

while true; do
    if [ -f "benchmarks/junkie_v2_1.5b_post_sleep_memory.json" ] \
        && [ -f "${SLEEP_DIR}/evolved_best.pt" ] \
        && ! pgrep -f '[c]hain_post_ingest_sleep_1.5b.sh' >/dev/null 2>&1 \
        && ! pgrep -f '[e]volve_junkie_v2.py' >/dev/null 2>&1 \
        && ! pgrep -f '[e]val_downstream.py' >/dev/null 2>&1; then
        break
    fi
    sleep 20
done

# Stage 8: Zero-Loss Surgical Upgrade (CPU) -> 64x fine-grained experts + Dormant Recycling + FastSwiGLU + DeltaNet + Coda SDPA + Per-Token Halting
CURRENT_STAGE="stage_8_surgical_upgrade"
if [ ! -f "${V21_DIR}/surgery_init.pt" ]; then
    STAGE8_SRC_CKPT=$(python3 - "${EVOLVE_DIR}/evolved_best.pt" "${SLEEP_DIR}/evolved_best.pt" "benchmarks/junkie_v2_1.5b_post_evolve_memory.json" "benchmarks/junkie_v2_1.5b_post_sleep_memory.json" <<'PY'
import json, pathlib, sys
evolve_ckpt, sleep_ckpt, evolve_json, sleep_json = sys.argv[1:5]
def score(path):
    p = pathlib.Path(path)
    if not p.is_file():
        return (-1.0, -1.0)
    data = json.loads(p.read_text(encoding="utf-8"))
    m = (data.get("modes") or {}).get("loops_2") or {}
    return (float(m.get("macro_acc", -1.0)), float(m.get("macro_acc_norm", -1.0)))
s_evolve = score(evolve_json)
s_sleep = score(sleep_json)
chosen = sleep_ckpt if (s_sleep >= s_evolve and pathlib.Path(sleep_ckpt).is_file()) else evolve_ckpt
print(
    f"Selected {chosen} (stage4 loops_2={s_evolve[0]:.4f}/{s_evolve[1]:.4f}, "
    f"stage6 loops_2={s_sleep[0]:.4f}/{s_sleep[1]:.4f})",
    file=sys.stderr,
)
print(chosen)
PY
    )
    log "Stage 8: Running Junkie v2 -> v2.1 Surgical Upgrade on CPU (source=${STAGE8_SRC_CKPT})"
    write_status "$CURRENT_STAGE" "running" "Slicing 16->64 experts, recycling dormant neurons, enabling FastSwiGLU, DeltaNet, Coda SDPA & per-token halting"
    python3 -u scripts/upgrade_junkie_v2_1.py \
        --checkpoint "$STAGE8_SRC_CKPT" \
        --output "${V21_DIR}/surgery_init.pt" \
        --split_factor 4 \
        --use_swiglu \
        --use_delta_rule \
        --coda_sdpa_alpha 0.25 \
        --per_token_halting \
        --recycle_fraction 0.10 \
        --symmetry_noise 1e-4 \
        --device cpu 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 9: Full-Stack GPU Healing + SFT Mix + Verifiable GRPO RL (NO memory yet)
CURRENT_STAGE="stage_9_heal_and_grpo"
if [ ! -f "${V21_DIR}/healed_best.pt" ]; then
    log "Stage 9: Healing Junkie v2.1 + SFT Mix + Verifiable GRPO RL (BF16 SR + CentroidSteer + Muon + TriangularCore + NVFP4 frozen logic, no memory)"
    write_status "$CURRENT_STAGE" "running" "Domain-balanced healing (800 steps) + SFT mix + GRPO RL (32 steps)"
    python3 -u scripts/heal_and_grpo_junkie_v2_1.py \
        --checkpoint "${V21_DIR}/surgery_init.pt" \
        --output_dir "$V21_DIR" \
        --tokenizer_path triune_tokenizer.json \
        --shard_dirs "data/junkie_v2_shards/junkie_stage1:0.50,data/junkie_v2_shards/junkie_knowledge_2026:0.25,data/junkie_v2_shards/junkie_reasoning_2026:0.25" \
        --sft_ratio 0.15 \
        --heal_steps 800 \
        --eval_every 200 \
        --grpo_steps 32 \
        --grpo_group_size 4 \
        --batch_size 1 \
        --grad_accum 4 \
        --seq_len 512 \
        --lr 1.5e-4 \
        --max_trainable_plastic_experts 8 \
        --freeze_embeddings \
        --centroid_rank 64 \
        --nvfp4_frozen_logic_experts \
        --grad_ckpt_mode half \
        --device cuda 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 10a: Downstream Evaluation on Junkie v2.1 (NO memory baseline)
CURRENT_STAGE="stage_10a_v2_1_no_memory_eval"
if [ ! -f "benchmarks/junkie_v2_1_no_memory.json" ]; then
    log "Stage 10a: Evaluating healed Junkie v2.1 (no memory) across 8 public benchmarks"
    write_status "$CURRENT_STAGE" "running" "Evaluating ${V21_DIR}/healed_best.pt (no memory) across 8 public benchmarks"
    python3 -u scripts/eval_downstream.py \
        --checkpoint "${V21_DIR}/healed_best.pt" \
        --tokenizer triune_tokenizer.json \
        --device cuda \
        --nvfp4 \
        --tasks "arc_easy,arc_challenge,piqa,hellaswag,boolq,winogrande,mmlu,gsm8k" \
        --modes "loops_2,adaptive_calm" \
        --max_samples 150 \
        --output_json benchmarks/junkie_v2_1_no_memory.json 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 10b: Clean Anti-Saturation Memory Ingestion directly from upgraded Junkie v2.1
V21_MEM="${V21_DIR}/memory_pack_v2_1"
CURRENT_STAGE="stage_10b_clean_memory_ingest"
if [ ! -f "${V21_MEM}/cartridge.pt" ] || [ ! -f "${V21_MEM}/memory_meta.json" ]; then
    mkdir -p "$V21_MEM"
    for tier in junkie_stage1 junkie_knowledge_2026 junkie_reasoning_2026; do
        tier_dir="data/junkie_v2_shards/${tier}"
        if [ -d "$tier_dir" ] && compgen -G "${tier_dir}/*.bin" >/dev/null 2>&1; then
            log "Stage 10b: Ingesting clean anti-saturation memory for ${tier} on healed Junkie v2.1"
            write_status "$CURRENT_STAGE" "running" "Ingesting ${tier} into ${V21_MEM} ((3,4)-grams, purity>=0.35, load<=70%)"
            python3 -u scripts/ingest_memory.py \
                --checkpoint "${V21_DIR}/healed_best.pt" \
                --tokenizer_path triune_tokenizer.json \
                --device cuda \
                --nvfp4 \
                --fineweb_bin "$tier_dir" \
                --max_memmap_tokens 150000000 \
                --fast_engram \
                --ngram_sizes 3,4 \
                --flat_table_size 4194304 \
                --normalize_flat_engrams \
                --flat_max_load_factor 0.70 \
                --flat_min_purity 0.35 \
                --flat_max_stopword_count 2000 \
                --neural_max_tokens 1500000 \
                --batch_size 8 \
                --chunk_size 512 \
                --max_engrams 500000 \
                --max_episodic 30000 \
                --memory_dir "$V21_MEM" \
                --cartridge_out "${V21_MEM}/cartridge_${tier}.pt" \
                --cursor_file "ingest_cursor_${tier}.json" 2>&1 | tee -a "$LOG_FILE"
        fi
    done

    log "Stage 10b: Blending domain DeltaNet cartridges (0.50 stage1 / 0.25 knowledge / 0.25 reasoning) and reporting health"
    python3 - "$V21_MEM" <<'PY' 2>&1 | tee -a "$LOG_FILE"
import pathlib, sys
import numpy as np
from lucid_machines.model.engram_memory import DeltaNetMemoryCartridge, HashEngramMemory

mem_dir = pathlib.Path(sys.argv[1])
specs = [
    (mem_dir / "cartridge_junkie_stage1.pt", 0.50),
    (mem_dir / "cartridge_junkie_knowledge_2026.pt", 0.25),
    (mem_dir / "cartridge_junkie_reasoning_2026.pt", 0.25),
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
    f"load={st['flat_load_factor']:.2%} mean_purity={mean_p:.4f} count_median={med_c:.1f} count_max={max_c:,}"
)
PY
fi

# Stage 10c: Downstream Evaluation on Junkie v2.1 + Clean Memory
CURRENT_STAGE="stage_10c_v2_1_with_memory_eval"
if [ ! -f "benchmarks/junkie_v2_1_upgraded_memory.json" ]; then
    log "Stage 10c: Evaluating healed Junkie v2.1 + Clean Anti-Saturation Memory across 8 public benchmarks"
    write_status "$CURRENT_STAGE" "running" "Evaluating ${V21_DIR}/healed_best.pt + memory_pack_v2_1 across 8 public benchmarks"
    python3 -u scripts/eval_downstream.py \
        --checkpoint "${V21_DIR}/healed_best.pt" \
        --tokenizer triune_tokenizer.json \
        --device cuda \
        --nvfp4 \
        --memory_dir "$V21_MEM" \
        --memory_alpha 0.10 \
        --tasks "arc_easy,arc_challenge,piqa,hellaswag,boolq,winogrande,mmlu,gsm8k" \
        --modes "loops_2,adaptive_calm" \
        --max_samples 150 \
        --output_json benchmarks/junkie_v2_1_upgraded_memory.json 2>&1 | tee -a "$LOG_FILE"
fi

# Stage 11: Charts + Standalone Hugging Face Bundle + 5-Leaderboard Submission Kit
CURRENT_STAGE="stage_11_hf_and_leaderboard_kit"
log "Stage 11: Selecting best Junkie v2.1 mode (no-memory vs clean-memory), generating charts & exporting HF + leaderboard kit"
write_status "$CURRENT_STAGE" "running" "Generating charts + release/hf_junkie_v2_1_1.5b + release/leaderboard_kit"

BEST_INFO=$(python3 - "benchmarks/junkie_v2_1_no_memory.json" "benchmarks/junkie_v2_1_upgraded_memory.json" "$V21_MEM" <<'PY'
import json, pathlib, sys
no_mem_p, with_mem_p, mem_dir = sys.argv[1:4]
def score(path):
    p = pathlib.Path(path)
    if not p.is_file():
        return (-1.0, -1.0)
    data = json.loads(p.read_text(encoding="utf-8"))
    m = (data.get("modes") or {}).get("loops_2") or {}
    return (float(m.get("macro_acc", -1.0)), float(m.get("macro_acc_norm", -1.0)))
s_no = score(no_mem_p)
s_mem = score(with_mem_p)
use_mem = s_mem >= s_no and pathlib.Path(with_mem_p).is_file()
best_json = with_mem_p if use_mem else no_mem_p
print(f"[Stage 11 Selector] no_memory={s_no[0]:.4f}/{s_no[1]:.4f} with_memory={s_mem[0]:.4f}/{s_mem[1]:.4f} -> attach_memory={use_mem} ({best_json})", file=sys.stderr)
print(f"{1 if use_mem else 0}|{best_json}")
PY
)
ATTACH_MEM="${BEST_INFO%%|*}"
BEST_V21_JSON="${BEST_INFO#*|}"
MEM_EXPORT_ARGS=()
if [ "$ATTACH_MEM" = "1" ]; then
    MEM_EXPORT_ARGS=(--memory_dir "$V21_MEM")
fi

python3 -u scripts/generate_junkie_charts.py 2>&1 | tee -a "$LOG_FILE"

python3 -u scripts/export_junkie_hf.py \
    --checkpoint "${V21_DIR}/healed_best.pt" \
    --output_dir release/hf_junkie_v2_1_1.5b \
    --tokenizer triune_tokenizer.json \
    "${MEM_EXPORT_ARGS[@]}" \
    --dtype bfloat16 \
    --benchmarks_json benchmarks/junkie_v2_1.5b_post_sleep_memory.json benchmarks/junkie_v2_1_no_memory.json benchmarks/junkie_v2_1_upgraded_memory.json \
    --model_name LucidMachines/Junkie-v2.1-1.5B 2>&1 | tee -a "$LOG_FILE"

python3 -u scripts/prepare_leaderboard_submissions.py \
    --out_dir release/leaderboard_kit \
    --hf_repo_id LucidMachines/Junkie-v2.1-1.5B \
    --hf_bundle_dir release/hf_junkie_v2_1_1.5b \
    --checkpoint "${V21_DIR}/healed_best.pt" \
    --benchmarks_json "$BEST_V21_JSON" 2>&1 | tee -a "$LOG_FILE"

CURRENT_STAGE="completed"
log "Junkie v2.1 Full-Stack Surgery, Healing, Clean Memory & Release Kit (Stages 8-11) completed cleanly!"
write_status "completed" "completed" "Stages 8-11 finished cleanly -> ${BEST_V21_JSON} + release/hf_junkie_v2_1_1.5b"
