# Final Pre-Merge Corrective Patch

## Status

Local-only corrective patch on `review/pr11-pr12-integration`. This patch does not merge or push. No Final Steering Evaluation data, production experiment, SAE retraining, or existing result artifact was accessed or modified. SAE feature-level alignment remains pending. The known BF16 cross-prefill numerical limitation remains unchanged.

## Root causes and corrections

### A. Steering token metadata was blank

The runner validated candidate token IDs and branch position before scoring, and the scorer returned those same values, but row construction populated neither continuation-token columns nor branch index. The row also omitted related baseline scoring metadata.

The runner now compares the actual scorer token sequences and branch data against both the locally validated candidate tokens and paired baseline row. Missing or inconsistent metadata stops evaluation. It serializes scorer token arrays with `json.dumps`, matching the baseline evaluator. Rows now also contain branch token IDs/counts, boundary status, and context token limit from scoring; sequence-choice, human-sequence, and matched-arm sequence fields are populated from the score.

### B. BF16/FP16 random control realized norm was too small

The previous implementation made a random vector with the target's post-cast norm, added it to the hidden state in higher precision, then rounded the resulting state to the activation dtype. That final rounding changed the residual delta: GPU BF16 controls realized only about 0.00038–0.00049 versus target values around 0.00107–0.00121.

The target reference is now explicitly the target's realized post-addition, post-cast norm. The control searches a scalar along the same seeded unit direction and measures each candidate after casting to the original residual dtype. It chooses the closest representable result and checks the existing absolute tolerance of `1e-4`. If that seeded direction and dtype cannot attain the target norm within tolerance, it raises before a scientific row is emitted. This preserves the target intervention, seeded direction, activation dtype, and quantization.

Synthetic BF16, FP16, and FP32 activations at residual width 4096 matched the actual target norm within `1e-4`. Across the synthetic sweeps the largest observed absolute error was `8.49e-5` for BF16, `2.21e-5` for FP16, and below `7.4e-10` for FP32. In the regression fixture, intended pre-cast target norm (`0.0011`) is measured separately from actual post-cast target norm and actual post-cast random norm. BF16 at residual width 12 and a one-coordinate BF16 edge case could not meet the threshold and correctly failed closed. Zero strength returns the original activation unchanged. Thus BF16 controls are eligible only when the per-row realized norm check passes; otherwise that evaluation stops and cannot be treated as valid.

## Validation

- Unit tests: **111/111 PASS** (`python -m unittest discover -s tests -v`).
- Steering-specific tests: **23/23 PASS**.
- Tests cover actual post-cast norms in BF16/FP16/FP32, deterministic seeded direction, zero strength, fail-closed unrepresentable norms, metadata serialization, and scorer/baseline mismatch rejection.
- Mutation suite: **22/22 mutants killed**; unmutated mutation baseline passed.
- Python `compileall`: **PASS** (`scripts`, `src`, and `tests`).
- `git diff --check`: **PASS**.
- GPU revalidation: not run in this local corrective phase.

## Changed files

- `scripts/evaluate_steering.py`
- `src/centaur_pipeline/steering.py`
- `tests/test_steering_runner.py`

## Minimal GPU revalidation

Run on the GPU host after this commit using the already-created fresh Feature Validation fixture, paired smoke baseline, disposable smoke SAE checkpoint, and existing selected smoke feature from `PHASE3_GPU_SMOKE_COMMANDS.md` Gate D. Keep the checkpoint and inputs read-only, choose fresh output paths, and do not use Final data. In the same `centaur-integration` environment, with `$SMOKE`, `$VAL_CTX`, `$CHECKPOINT`, and `$FEATURE_ID` set to those existing artifacts:

```bash
export CORR="$SMOKE/final-corrective-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$CORR"
common=(--contexts "$VAL_CTX" --baseline "$SMOKE/val-baseline.csv" --checkpoint "$CHECKPOINT" --layer 12 \
  --features "$FEATURE_ID" --strength-reference max --prompt-variant full_prefix --split 'Feature Validation' \
  --token-position opening_delimiter --limit 4 --local-files-only --device cuda --dtype bfloat16 --model-sharding two-gpu \
  --prefill-mode chunked --prefill-chunk-size 512)
CUDA_VISIBLE_DEVICES=0,1 conda run -n centaur-integration python scripts/evaluate_steering.py "${common[@]}" \
  --mode add --strength 0.05 --output "$CORR/add-positive.csv"
CUDA_VISIBLE_DEVICES=0,1 conda run -n centaur-integration python scripts/evaluate_steering.py "${common[@]}" \
  --mode add --strength 0.05 --direction-control-index 0 --output "$CORR/direction-control.csv"
conda run -n centaur-integration python - "$SMOKE/val-baseline.csv" "$CORR/add-positive.csv" "$CORR/direction-control.csv" <<'PY'
import csv, json, math, sys

def rows(path):
    with open(path, newline='', encoding='utf-8') as f:
        return {r['unique_prompt_id']: r for r in csv.DictReader(f)}
base, target, control = map(rows, sys.argv[1:])
assert target.keys() == control.keys() and target.keys() <= base.keys()
for uid, row in target.items():
    for scored in (row, control[uid]):
        for name in ('arm_a_continuation_token_ids', 'arm_b_continuation_token_ids'):
            ids = json.loads(scored[name])
            assert ids == json.loads(base[uid][name]), (uid, name)
            assert ids
        assert scored['choice_branch_token_index'] != ''
        assert int(scored['choice_branch_token_index']) == int(base[uid]['choice_branch_token_index'])
    a = float(row['residual_delta_l2'])
    b = float(control[uid]['residual_delta_l2'])
    assert math.isfinite(a) and math.isfinite(b) and abs(a-b) <= 1e-4, (uid, a, b)
print(f'{len(target)} rows: scored token metadata and target/random realized norms PASS')
PY
```

Pass only if both runs complete, token arrays and branch indices match the paired baseline, and each direction-control `residual_delta_l2` matches the target within `1e-4`. A fail-closed norm error is a GPU revalidation failure for that BF16 fixture; preserve logs and do not use those controls scientifically.

## Final record

- Source commit: `d3055fb731bc69035e2765a9c13b4de4d30c8aaf`.
- The report and GPU revalidation plan are committed separately after the source commit.
- GPU revalidation result: NOT RUN.
- Recommendation: **READY FOR GPU REVALIDATION**. The GPU rerun itself remains outstanding; no scientific or merge completion is claimed.
