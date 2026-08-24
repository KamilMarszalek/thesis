#!/usr/bin/env bash
# Runs every phase of the thesis pipeline end to end, in order.
#
# Bash counterpart of run_pipeline.ps1, for the WSL clone. The GPU works there without the
# cuDNN RNN teardown crash that Windows hits on sm_120 (0xC0000409 after training finishes).
#
# Feature building and alignment always produce BOTH variants, because align_feature_sets
# trims them to a common index and a baseline scored on more rows is not a comparison.
# Everything downstream of alignment runs for the variant named by --variant.

set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

VARIANT=baseline
FROM=download
ONLY=""
SYMBOLS=()
SKIP_DOWNLOAD=0
DRY_RUN=0
TAG=""
DEVICE=auto
LEARNING_RATE=""
PATIENCE=""
LABEL_THRESHOLD=""
LOG_FILE=log.txt
NO_LOG=0

usage() {
    cat <<USAGE
Runs every phase of the thesis pipeline end to end, in order.

  --variant baseline|vp      feature set carried through labels, training and evaluation
  --from STAGE               start here and run everything after it
  --only STAGE               run just this stage
  --symbols "A B"            restrict training and evaluation to these symbols
  --tag NAME                 suffix every label and artifact directory, so an experiment
                             cannot overwrite the frozen baseline
  --learning-rate X          override the frozen learning rate
  --patience N               override the frozen early-stopping patience
  --device auto|cuda|cpu     cuda fails fast when no GPU is visible
  --label-threshold X        log return a bar must exceed to be labelled positive
  --skip-download            skip both download stages
  --dry-run                  print the stages and commands without executing
  --log FILE                 transcript path (default log.txt, appended)
  --no-log                   do not write a transcript

Stages: ${STAGES_HELP}

Examples:
  ./run_pipeline.sh --dry-run
  ./run_pipeline.sh --tag lr1e-4 --from labels --learning-rate 1e-4 --patience 20 --device cuda
  ./run_pipeline.sh --only walkforward --symbols "BTCUSDT-1h" --device cuda
USAGE
}

STAGES=(download aggtrades preprocess validate profiles features align labels
        train export parity backtest crosscheck walkforward select aggregate plots)
STAGES_HELP="${STAGES[*]}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --variant)         VARIANT="$2"; shift 2 ;;
        --from)            FROM="$2"; shift 2 ;;
        --only)            ONLY="$2"; shift 2 ;;
        --symbols)         read -r -a SYMBOLS <<< "$2"; shift 2 ;;
        --tag)             TAG="$2"; shift 2 ;;
        --learning-rate)   LEARNING_RATE="$2"; shift 2 ;;
        --patience)        PATIENCE="$2"; shift 2 ;;
        --device)          DEVICE="$2"; shift 2 ;;
        --label-threshold) LABEL_THRESHOLD="$2"; shift 2 ;;
        --log)             LOG_FILE="$2"; shift 2 ;;
        --skip-download)   SKIP_DOWNLOAD=1; shift ;;
        --dry-run)         DRY_RUN=1; shift ;;
        --no-log)          NO_LOG=1; shift ;;
        -h|--help)         usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

stage_index() {
    local target="$1" i
    for i in "${!STAGES[@]}"; do
        if [[ "${STAGES[$i]}" == "$target" ]]; then echo "$i"; return 0; fi
    done
    echo "Unknown stage '$target' (valid: ${STAGES[*]})" >&2
    exit 2
}

if [[ -n "$ONLY" ]]; then stage_index "$ONLY" >/dev/null; fi
FROM_INDEX="$(stage_index "$FROM")"

case "$VARIANT" in
    vp)       ALIGNED_FEATURES=data/features_experiments/volume_profile ;;
    baseline) ALIGNED_FEATURES=data/features_experiments/baseline ;;
    *) echo "Unknown variant '$VARIANT' (baseline|vp)" >&2; exit 2 ;;
esac

suffix() {
    if [[ -n "$TAG" ]]; then printf '%s_%s' "$1" "$TAG"; else printf '%s' "$1"; fi
}

if [[ "$VARIANT" == vp ]]; then
    LABELED_DIR=$(suffix data/labeled_vp)
    WALKFORWARD_DIR=$(suffix artifacts/walkforward_vp)
    BUNDLES_DIR=$(suffix artifacts/bundles_vp)
    MODELS_DIR=$(suffix artifacts/models_vp)
    SCALERS_DIR=$(suffix artifacts/scalers_vp)
    BACKTEST_DIR=$(suffix artifacts/backtests_vp)
else
    LABELED_DIR=$(suffix data/labeled)
    WALKFORWARD_DIR=$(suffix artifacts/walkforward)
    BUNDLES_DIR=$(suffix artifacts/bundles)
    MODELS_DIR=$(suffix artifacts/models)
    SCALERS_DIR=$(suffix artifacts/scalers)
    BACKTEST_DIR=$(suffix artifacts/backtests)
fi

FEATURES_BASELINE=data/features_baseline
FEATURES_VP=data/features_vp
ALIGNED_ROOT=data/features_experiments

TRAINING_OVERRIDES=()
if [[ -n "$LEARNING_RATE" ]]; then TRAINING_OVERRIDES+=(--learning-rate "$LEARNING_RATE"); fi
if [[ -n "$PATIENCE" ]]; then TRAINING_OVERRIDES+=(--patience "$PATIENCE"); fi
if [[ "$DEVICE" != auto ]]; then TRAINING_OVERRIDES+=(--device "$DEVICE"); fi

LABEL_OVERRIDES=()
if [[ -n "$LABEL_THRESHOLD" ]]; then LABEL_OVERRIDES+=(--threshold "$LABEL_THRESHOLD"); fi

SYMBOL_ARGS=()
if [[ ${#SYMBOLS[@]} -gt 0 ]]; then SYMBOL_ARGS=(--symbols "${SYMBOLS[@]}"); fi

for tool in uv cargo; do
    if ! command -v "$tool" >/dev/null; then
        echo "Required tool '$tool' is not on PATH" >&2
        exit 1
    fi
done

if [[ $NO_LOG -eq 0 && $DRY_RUN -eq 0 ]]; then
    exec > >(tee -a "$LOG_FILE") 2>&1
    printf '\n=== run started %s  variant=%s  from=%s%s ===\n' \
        "$(date '+%Y-%m-%d %H:%M:%S')" "$VARIANT" "$FROM" "${ONLY:+ only=$ONLY}"
fi

printf 'Variant: %s   labeled: %s   walk-forward: %s\n' "$VARIANT" "$LABELED_DIR" "$WALKFORWARD_DIR"
if [[ ${#TRAINING_OVERRIDES[@]} -gt 0 || ${#LABEL_OVERRIDES[@]} -gt 0 ]]; then
    printf 'Overrides: %s %s\n' "${TRAINING_OVERRIDES[*]:-}" "${LABEL_OVERRIDES[*]:-}"
fi
if [[ $DRY_RUN -eq 1 ]]; then echo "DRY RUN - nothing will be executed"; fi

should_run() {
    local stage="$1" idx
    if [[ -n "$ONLY" ]]; then [[ "$stage" == "$ONLY" ]]; return; fi
    if [[ $SKIP_DOWNLOAD -eq 1 ]] && [[ "$stage" == download || "$stage" == aggtrades ]]; then
        return 1
    fi
    idx="$(stage_index "$stage")"
    (( idx >= FROM_INDEX ))
}

TIMINGS=()
PIPELINE_STARTED=$SECONDS
STAGE_STARTED=0
CURRENT_STAGE=""

begin_stage() {
    CURRENT_STAGE="$1"
    printf '\n==> [%s] %s\n' "$1" "$2"
    STAGE_STARTED=$SECONDS
}

end_stage() {
    TIMINGS+=("$(printf '%-12s %4ss' "$CURRENT_STAGE" "$((SECONDS - STAGE_STARTED))")")
}

skip_stage() { printf '   -- skip [%s] %s\n' "$1" "$2"; }

run() {
    printf '    $ %s\n' "$*"
    if [[ $DRY_RUN -eq 1 ]]; then return 0; fi
    "$@"
}

if should_run download; then
    begin_stage download 'Download raw klines'
    run uv run python research/scripts/download_data.py
    end_stage
else skip_stage download 'Download raw klines'; fi

if should_run aggtrades; then
    begin_stage aggtrades 'Download aggTrades archives (large; volume profile needs them)'
    run uv run python research/scripts/download_agg_trades.py
    end_stage
else skip_stage aggtrades 'Download aggTrades archives'; fi

if should_run preprocess; then
    begin_stage preprocess 'Preprocess raw -> processed'
    run uv run python research/scripts/preprocess_data.py
    end_stage
else skip_stage preprocess 'Preprocess raw -> processed'; fi

if should_run validate; then
    begin_stage validate 'Validate processed data'
    run uv run python research/scripts/validate_processed_data.py
    end_stage
else skip_stage validate 'Validate processed data'; fi

if should_run profiles; then
    begin_stage profiles 'Build rolling volume profiles from aggTrades'
    run uv run python research/scripts/build_volume_profiles.py
    end_stage
else skip_stage profiles 'Build rolling volume profiles'; fi

if should_run features; then
    begin_stage features 'Build both feature sets (baseline and volume profile)'
    run uv run python research/build_features.py --output "$FEATURES_BASELINE"
    run uv run python research/build_features.py --output "$FEATURES_VP" \
        --volume-profile-dir data/volume_profile
    end_stage
else skip_stage features 'Build both feature sets'; fi

if should_run align; then
    begin_stage align 'Trim both feature sets to a common index'
    run uv run python research/scripts/align_feature_sets.py \
        --baseline "$FEATURES_BASELINE" --volume-profile "$FEATURES_VP" \
        --output-root "$ALIGNED_ROOT"
    end_stage
else skip_stage align 'Trim both feature sets to a common index'; fi

if should_run labels; then
    begin_stage labels "Build labels for the '$VARIANT' variant"
    run uv run python research/scripts/build_labels.py \
        --input "$ALIGNED_FEATURES" --output "$LABELED_DIR" \
        ${LABEL_OVERRIDES[@]+"${LABEL_OVERRIDES[@]}"}
    end_stage
else skip_stage labels "Build labels for the '$VARIANT' variant"; fi

if should_run train; then
    begin_stage train 'Train the single-split model (phase 1/2 reference)'
    run uv run python research/scripts/train_lstm.py \
        --labeled-dir "$LABELED_DIR" --models-dir "$MODELS_DIR" --scalers-dir "$SCALERS_DIR" \
        ${SYMBOL_ARGS[@]+"${SYMBOL_ARGS[@]}"} ${TRAINING_OVERRIDES[@]+"${TRAINING_OVERRIDES[@]}"}
    end_stage
else skip_stage train 'Train the single-split model'; fi

if should_run export; then
    begin_stage export 'Export ONNX bundles'
    run uv run python research/scripts/export_onnx.py \
        --labeled-dir "$LABELED_DIR" --models-dir "$MODELS_DIR" --scalers-dir "$SCALERS_DIR" \
        --bundles-dir "$BUNDLES_DIR" ${SYMBOL_ARGS[@]+"${SYMBOL_ARGS[@]}"}
    end_stage
else skip_stage export 'Export ONNX bundles'; fi

if should_run parity; then
    begin_stage parity 'Phase 1: Torch <-> ONNX parity in the Rust engine'
    if [[ $DRY_RUN -eq 1 ]]; then
        printf '    (one cargo test per bundle in %s, via ENGINE_BUNDLE_DIR)\n' "$BUNDLES_DIR"
    else
        shopt -s nullglob
        bundles=("$BUNDLES_DIR"/*/)
        shopt -u nullglob
        if [[ ${#bundles[@]} -eq 0 ]]; then
            echo "No bundles to verify in $BUNDLES_DIR" >&2
            exit 1
        fi
        # parity.rs falls back to artifacts/bundles when ENGINE_BUNDLE_DIR is unset, so without
        # pointing it at this variant's bundles a vp run would verify the baseline's and pass.
        for bundle in "${bundles[@]}"; do
            abs_bundle="$(cd "$bundle" && pwd)"
            printf '    bundle: %s\n' "$(basename "$bundle")"
            printf '    $ cargo test --locked --release --test parity -- --ignored\n'
            ( cd engine && ENGINE_BUNDLE_DIR="$abs_bundle" \
                cargo test --locked --release --test parity -- --ignored )
        done
    fi
    end_stage
else skip_stage parity 'Phase 1: parity'; fi

if should_run backtest; then
    begin_stage backtest 'Phase 2: single-window backtest against the baselines'
    if [[ $DRY_RUN -eq 1 ]]; then
        printf '    (one cargo run per bundle in %s)\n' "$BUNDLES_DIR"
    else
        shopt -s nullglob
        for bundle in "$BUNDLES_DIR"/*/; do
            symbol="$(basename "$bundle")"
            data="$LABELED_DIR/$symbol.parquet"
            if [[ ! -f "$data" ]]; then
                echo "Bundle $symbol has no labeled data at $data" >&2
                exit 1
            fi
            printf '    $ cargo run --release -- backtest --bundle ../%s/%s\n' \
                "$BUNDLES_DIR" "$symbol"
            ( cd engine && cargo run --release --locked --quiet -- backtest \
                --bundle "../$BUNDLES_DIR/$symbol" --data "../$data" --out "../$BACKTEST_DIR" )
        done
        shopt -u nullglob
    fi
    end_stage
else skip_stage backtest 'Phase 2: single-window backtest'; fi

if should_run crosscheck; then
    begin_stage crosscheck 'Cross-check the engine accounting against Python'
    run uv run python research/scripts/crosscheck_backtest.py \
        --reports "$BACKTEST_DIR" --data "$LABELED_DIR"
    end_stage
else skip_stage crosscheck 'Cross-check the accounting'; fi

if should_run walkforward; then
    begin_stage walkforward 'Phase 3: walk-forward, one model per window'
    FORCE_ARGS=()
    # Earlier stages may have changed the feature contract while leaving complete-looking
    # reports behind. In that case every window must be retrained instead of being skipped.
    if [[ -z "$ONLY" ]] && (( FROM_INDEX < $(stage_index walkforward) )); then
        FORCE_ARGS=(--force)
    fi
    run uv run python research/scripts/walkforward.py \
        --labeled-dir "$LABELED_DIR" --out "$WALKFORWARD_DIR" \
        ${SYMBOL_ARGS[@]+"${SYMBOL_ARGS[@]}"} ${FORCE_ARGS[@]+"${FORCE_ARGS[@]}"} \
        ${TRAINING_OVERRIDES[@]+"${TRAINING_OVERRIDES[@]}"}
    end_stage
else skip_stage walkforward 'Phase 3: walk-forward'; fi

if should_run select; then
    begin_stage select 'Pick thresholds on each validation span, score them on its test span'
    run uv run python research/scripts/select_thresholds.py \
        --labeled-dir "$LABELED_DIR" --out "$WALKFORWARD_DIR" \
        ${SYMBOL_ARGS[@]+"${SYMBOL_ARGS[@]}"}
    end_stage
else skip_stage select 'Pick thresholds on validation'; fi

if should_run aggregate; then
    begin_stage aggregate 'Flatten every run into one tidy table'
    run uv run python research/scripts/aggregate_results.py \
        --root "$WALKFORWARD_DIR" --feature-set "$VARIANT"
    end_stage
else skip_stage aggregate 'Flatten every run into one tidy table'; fi

if should_run plots; then
    begin_stage plots 'Draw the evaluation figures'
    run uv sync --group plots
    run uv run python research/scripts/plot_results.py \
        --root "$WALKFORWARD_DIR" --labeled-dir "$LABELED_DIR" --out "$WALKFORWARD_DIR/figures"
    end_stage
else skip_stage plots 'Draw the evaluation figures'; fi

printf '\n'
for row in ${TIMINGS[@]+"${TIMINGS[@]}"}; do printf '  %s\n' "$row"; done
printf '\nPipeline finished in %ss\n' "$((SECONDS - PIPELINE_STARTED))"
