#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

source /home/yasho4867/venvs/triune/bin/activate
export HF_HUB_DISABLE_XET="1"

if [ -z "${HF_TOKEN:-}" ] && [ -f ".env" ]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi

OUT_ROOT="data/junkie_v2_shards"
LOG_FILE="${OUT_ROOT}/elite_download.log"
STATUS_JSON="${OUT_ROOT}/elite_download_status.json"
MIN_FREE_GB=25
CURRENT_PRESET="init"
mkdir -p "$OUT_ROOT"

log() {
    printf '[%s] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*" | tee -a "$LOG_FILE"
}

write_status() {
    local preset="$1"
    local state="$2"
    local detail="${3:-}"
    python3 - "$STATUS_JSON" "$preset" "$state" "$detail" <<'PY'
import json, os, sys, time
path, preset, state, detail = sys.argv[1:5]
payload = {
    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "preset": preset,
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
    write_status "$CURRENT_PRESET" "failed" "Failed at line ${line} (exit code ${rc})"
    log "Elite curriculum download FAILED during ${CURRENT_PRESET} at line ${line} (exit code ${rc})"
    exit "$rc"
}
trap 'on_err $LINENO' ERR

free_gb_int() {
    df -BG /mnt/c | awk 'NR==2 {gsub("G","",$4); print int($4)}'
}

download_tier() {
    local preset="$1"
    local target_tokens="$2"
    CURRENT_PRESET="$preset"
    local avail_gb
    avail_gb=$(free_gb_int)
    if [ "$avail_gb" -lt "$MIN_FREE_GB" ]; then
        log "Skipping ${preset}: free disk ${avail_gb}G < safety floor ${MIN_FREE_GB}G"
        return 0
    fi
    log "Starting 2026 frontier CPU download: preset=${preset} target_tokens=${target_tokens} free_disk=${avail_gb}G (floor=${MIN_FREE_GB}G)"
    write_status "$preset" "downloading" "Preparing ${preset} (${target_tokens} tokens, 100M/shard) in ${OUT_ROOT}/${preset} (min_free_gb=${MIN_FREE_GB})"
    python3 -u scripts/prepare_local_dataset.py \
        --preset "$preset" \
        --target_tokens "$target_tokens" \
        --shard_tokens 100000000 \
        --min_free_gb "$MIN_FREE_GB" \
        --output_dir "$OUT_ROOT" \
        --tokenizer_path triune_tokenizer.json \
        --batch_docs 512 2>&1 | tee -a "$LOG_FILE"
}

download_tier "junkie_reasoning_2026" "15000000000"
download_tier "junkie_knowledge_2026" "55000000000"

CURRENT_PRESET="completed"
log "2026 frontier curated dataset fill finished cleanly into ${OUT_ROOT} (free disk=$(free_gb_int)G)!"
write_status "completed" "completed" "Finished downloading junkie_reasoning_2026 + junkie_knowledge_2026 up to ${MIN_FREE_GB}GB OS safety floor"
