#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$TASK_DIR/../.." && pwd)"
VENV_PATH="${MINITAUR_VENV:-$PROJECT_DIR/.venv-minitaur}"
export HF_HOME="${HF_HOME:-$PROJECT_DIR/.hf_cache_minitaur}"
source "$VENV_PATH/bin/activate"

MODEL_ID="marcelbinz/Llama-3.1-Minitaur-8B"
MODEL_REVISION="7e784a8933931f4e8a6954aa0d8dae5f5b0b764d"
MODE="${1:-smoke}"
case "$MODE" in
  tokenizer)
    python "$TASK_DIR/validate_minitaur_tokenizer.py" --contexts "$TASK_DIR/pilot_contexts_v2.csv"
    exit 0
    ;;
  download)
    huggingface-cli download "$MODEL_ID" --revision "$MODEL_REVISION"
    exit 0
    ;;
  load)
    python -u "$TASK_DIR/evaluate_minitaur_baseline.py" --model-id "$MODEL_ID" --revision "$MODEL_REVISION" \
      --load-only --local-files-only
    exit 0
    ;;
  smoke)
    CONTEXTS="$TASK_DIR/smoke_test_contexts.csv"; OUTPUT="$TASK_DIR/smoke_test_results.csv"
    ;;
  pilot16)
    CONTEXTS="$TASK_DIR/pilot_contexts_16.csv"; OUTPUT="$TASK_DIR/pilot16_results.csv"
    ;;
  pilot400)
    CONTEXTS="$TASK_DIR/pilot_contexts_v2.csv"; OUTPUT="$TASK_DIR/baseline_pilot_results_v2.csv"
    ;;
  full)
    CONTEXTS="${FULL_CONTEXTS_CSV:-$PROJECT_DIR/outputs/full_first_free_contexts.csv}"
    mkdir -p "$(dirname "$CONTEXTS")"
    if [[ ! -f "$CONTEXTS" ]]; then
      python "$PROJECT_DIR/scripts/build_full_contexts.py" --output "$CONTEXTS" --exclude-duplicates
    fi
    OUTPUT="${FULL_RESULTS_CSV:-$PROJECT_DIR/outputs/full_baseline.csv}"
    ;;
  *) echo "Usage: $0 {tokenizer|download|load|smoke|pilot16|pilot400|full}" >&2; exit 2 ;;
esac
if (( ${NUM_SHARDS:-1} > 1 )); then
  OUTPUT="${OUTPUT%.csv}_shard_${SHARD_INDEX:-0}_of_${NUM_SHARDS}.csv"
fi

# The evaluator appends and fsyncs each context/variant. Re-running the same mode
# resumes from successful (unique_prompt_id, prompt_variant) keys without duplicates.
EVAL_ARGS=()
if [[ -n "${MINITAUR_SPLIT:-}" ]]; then EVAL_ARGS+=(--split "$MINITAUR_SPLIT"); fi
if [[ -n "${MINITAUR_EXPERIMENT:-}" ]]; then EVAL_ARGS+=(--experiment "$MINITAUR_EXPERIMENT"); fi
EVAL_ARGS+=(--shard-index "${SHARD_INDEX:-0}" --num-shards "${NUM_SHARDS:-1}")
python -u "$TASK_DIR/evaluate_minitaur_baseline.py" \
  --model-id "$MODEL_ID" --revision "$MODEL_REVISION" \
  --contexts "$CONTEXTS" --output "$OUTPUT" --device cuda --dtype bfloat16 \
  --local-files-only --variants full_prefix,game_local,game_local_with_instructions "${EVAL_ARGS[@]}"
