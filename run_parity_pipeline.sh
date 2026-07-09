#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"
FROM="${FROM:-download}"

for tool in uv cargo; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "ERROR: required tool '$tool' not found on PATH" >&2
        exit 1
    fi
done

STAGES=(download preprocess validate features labels train export parity)

stage_index() {
    local target="$1" i
    for i in "${!STAGES[@]}"; do
        [[ "${STAGES[$i]}" == "$target" ]] && { echo "$i"; return 0; }
    done
    echo "ERROR: unknown stage '$target' (valid: ${STAGES[*]})" >&2
    exit 1
}
FROM_IDX="$(stage_index "$FROM")"

should_run() {
    local idx
    idx="$(stage_index "$1")"
    (( idx >= FROM_IDX ))
}

log() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }

run_step() {
    local stage="$1" label="$2"; shift 2
    if ! should_run "$stage"; then
        printf '   \033[2m-- skip [%s] %s\033[0m\n' "$stage" "$label"
        return 0
    fi
    log "[$stage] $label"
    printf '    $ %s\n' "$*"
    "$@"
}

START_TS=$(date +%s)

if [[ "$SKIP_DOWNLOAD" == "1" ]]; then
    printf '   \033[2m-- skip [download] SKIP_DOWNLOAD=1\033[0m\n'
else
    run_step download "Download raw market data"     uv run python research/scripts/download_data.py
fi

run_step preprocess "Preprocess raw -> processed"    uv run python research/scripts/preprocess_data.py
run_step validate   "Validate processed data"        uv run python research/scripts/validate_processed_data.py
run_step features   "Build technical features"       uv run python research/build_features.py
run_step labels     "Build labels"                   uv run python research/scripts/build_labels.py
run_step train      "Train LSTM models (+ scalers)"  uv run python research/scripts/train_lstm.py
run_step export     "Export ONNX bundles"            uv run python research/scripts/export_onnx.py

if should_run parity; then
    if ! find artifacts/bundles -mindepth 1 -maxdepth 1 -type d 2>/dev/null | read -r; then
        echo "ERROR: no bundles found in artifacts/bundles — nothing for parity to check" >&2
        exit 1
    fi
    log "[parity] Verify Torch<->ONNX parity in the Rust engine"
    printf '    $ %s\n' "cargo test --locked --test parity -- --ignored"
    ( cd engine && cargo test --locked --test parity -- --ignored )
else
    printf '   \033[2m-- skip [parity]\033[0m\n'
fi

ELAPSED=$(( $(date +%s) - START_TS ))
log "Pipeline finished successfully in ${ELAPSED}s"
