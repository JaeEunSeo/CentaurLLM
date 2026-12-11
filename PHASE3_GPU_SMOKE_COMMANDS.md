# Phase 3 GPU Software/Hardware Smoke Plan

**Purpose:** validate the committed integration code, model loading, sharding, chunked prefill, activation/SAE plumbing, and steering on approved non-protected smoke inputs. These commands do not run a production study or a Final evaluation.

**Expected commit:** `514e3245784a23ecacaefab983e4c0f9bfffe2fb` (replace with the SHA recorded in `PHASE2_5_CORRECTIVE_REVIEW.md`).

## Inputs and safety boundary

Prepare three approved GPU-host fixtures without printing prompt text:

- `SAE_CTX`: at least 20 independent participant/prompt components (up to 128 rows) of non-protected `SAE Training` data, full prompt schema, unique IDs, and all three prompt variants. Put two short rows first for baseline/activation comparison.
- `VAL_CTX`: up to 4 non-protected `Feature Validation` rows with matching baseline metadata. Plumbing only; do not inspect outcomes or select strength.
- `LONG_CTX`: one newly generated, non-protected `SAE Training` prompt of approximately 31,887 tokens. Never derive it from a Final row.

Use fresh output paths. Keep original data, model cache, activations, production SAE, and study outputs read-only. Gate C creates a disposable smoke SAE only. Do not use Final data, protected transcript rows, existing experiment outputs, or a production checkpoint.

```bash
export PROJECT=/srv/centaur/centaur_review_pr11_pr12
export SAE_CTX=/srv/centaur/smoke_inputs/sae_training_smoke.csv
export VAL_CTX=/srv/centaur/smoke_inputs/feature_validation_smoke.csv
export LONG_CTX=/srv/centaur/smoke_inputs/nonprotected_31887_token.csv
export SMOKE=/srv/centaur/smoke_outputs/phase3-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -m 700 "$SMOKE"
test -s "$SAE_CTX" && test -s "$VAL_CTX" && test -s "$LONG_CTX"
```

Run from `$PROJECT` with `centaur-integration` active (or use `conda run -n centaur-integration`). Model identity must be `marcelbinz/Llama-3.1-Minitaur-8B`, revision `7e784a8933931f4e8a6954aa0d8dae5f5b0b764d`; use `--local-files-only` so a missing cache fails without a download.

## Gate A — Environment and code integrity

```bash
cd "$PROJECT"
EXPECTED_SHA=514e3245784a23ecacaefab983e4c0f9bfffe2fb
test "$(git rev-parse "$EXPECTED_SHA^{commit}")" = "$EXPECTED_SHA"
git merge-base --is-ancestor "$EXPECTED_SHA" HEAD
test -z "$(git status --porcelain)"
conda run -n centaur-integration python -V
conda run -n centaur-integration python -m pip freeze > "$SMOKE/python-freeze.txt"
nvidia-smi
conda run -n centaur-integration python -c 'import torch; print("torch",torch.__version__,"cuda",torch.version.cuda,"available",torch.cuda.is_available()); assert torch.cuda.is_available(); print([(i,torch.cuda.get_device_name(i),torch.cuda.get_device_properties(i).total_memory) for i in range(torch.cuda.device_count())]); assert torch.cuda.device_count() >= 2'
sha256sum "$MODEL_FILE" "$SAE_CHECKPOINT"
conda run -n centaur-integration python -m unittest discover -s tests -v > "$SMOKE/unit.stdout" 2> "$SMOKE/unit.stderr"
conda run -n centaur-integration python tests/mutation_check.py > "$SMOKE/mutation.stdout" 2> "$SMOKE/mutation.stderr"
conda run -n centaur-integration python -m compileall -q src scripts
git diff --check
```

`MODEL_FILE` and `SAE_CHECKPOINT` point to approved local files; Gate A only hashes them, and Gate C later creates a separate disposable smoke checkpoint. Record both hashes and the pinned revision. **Pass:** exact commit, clean tree, compatible CUDA, two visible GPUs, local model, unit/mutation/compile checks pass. **Stop:** commit/tree mismatch, wrong model, missing cache, CUDA error, or any failed test. Do not change code/dependencies in place to get past a failure.

## Gate B — Model and multi-GPU smoke

Check two-GPU loading and placement:

```bash
CUDA_VISIBLE_DEVICES=0,1 conda run -n centaur-integration python artifacts/minitaur_baseline/evaluate_minitaur_baseline.py \
  --load-only --load-report "$SMOKE/model-loading.json" --local-files-only \
  --model-sharding two-gpu --device cuda --dtype bfloat16
```

Run the same two short SAE Training rows as a single-GPU/full-prefill reference and a two-GPU/chunked run. Only attempt single GPU if at least 32 GiB is free in preflight; otherwise mark `NOT RUN—CAPACITY` and proceed with two GPUs.

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n centaur-integration python artifacts/minitaur_baseline/evaluate_minitaur_baseline.py \
  --contexts "$SAE_CTX" --output "$SMOKE/base-single.csv" --split 'SAE Training' --variants full_prefix --limit 2 \
  --local-files-only --model-sharding single --device cuda --dtype bfloat16 --prefill-mode full
CUDA_VISIBLE_DEVICES=0,1 conda run -n centaur-integration python artifacts/minitaur_baseline/evaluate_minitaur_baseline.py \
  --contexts "$SAE_CTX" --output "$SMOKE/base-two-full.csv" --split 'SAE Training' --variants full_prefix --limit 2 \
  --local-files-only --model-sharding two-gpu --device cuda --dtype bfloat16 --prefill-mode full
CUDA_VISIBLE_DEVICES=0,1 conda run -n centaur-integration python artifacts/minitaur_baseline/evaluate_minitaur_baseline.py \
  --contexts "$SAE_CTX" --output "$SMOKE/base-two-chunked.csv" --split 'SAE Training' --variants full_prefix --limit 2 \
  --local-files-only --model-sharding two-gpu --device cuda --dtype bfloat16 --prefill-mode chunked --prefill-chunk-size 512
```

Compare all three outputs by `(unique_prompt_id, prompt_variant)`: candidate token-ID arrays exact, arm-A restricted probability within `1e-4` absolute. The two-GPU full/chunked pair isolates the prefill change; the single/two-GPU full pair isolates model placement. This allows small BF16/kernel accumulation differences; it is not an effect threshold. Record each `gpu_memory_peaks_by_device`; inspect `model-loading.json` device map for no `cpu`/`disk` placement.

Executable row/probability comparison:

```bash
conda run -n centaur-integration python - "$SMOKE/base-single.csv" "$SMOKE/base-two-full.csv" "$SMOKE/base-two-chunked.csv" <<'PY'
import csv,json,sys
def read(p):
    with open(p,newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    return {(r['unique_prompt_id'],r['prompt_variant']):r for r in rows}
base=read(sys.argv[1]); variants=[read(p) for p in sys.argv[2:]]
for other in variants:
    assert set(other)==set(base), (set(base)-set(other),set(other)-set(base))
    for key,a in base.items():
        b=other[key]
        for col in ('arm_a_continuation_token_ids','arm_b_continuation_token_ids'):
            assert json.loads(a[col])==json.loads(b[col]), (key,col)
        delta=abs(float(a['arm_a_branch_probability_restricted'])-float(b['arm_a_branch_probability_restricted']))
        assert delta<=1e-4, (key,delta)
print('three baseline paths agree; max absolute probability difference <= 1e-4')
PY
```

Run only chunked prefill for the approximately 31,887-token input, with limit 1:

```bash
CUDA_VISIBLE_DEVICES=0,1 conda run -n centaur-integration python artifacts/minitaur_baseline/evaluate_minitaur_baseline.py \
  --contexts "$LONG_CTX" --output "$SMOKE/base-long-chunked.csv" --split 'SAE Training' --variants full_prefix --limit 1 \
  --local-files-only --model-sharding two-gpu --device cuda --dtype bfloat16 --prefill-mode chunked --prefill-chunk-size 512
```

Check `abs(prompt_token_length - 31887) <= 16`, split remains `SAE Training`, no offload, and log peak allocated/reserved memory per GPU. Do not attempt full prefill for this prompt.

Test parallel baseline merge on the same two short rows:

```bash
for shard in 0 1; do
  CUDA_VISIBLE_DEVICES=0,1 conda run -n centaur-integration python artifacts/minitaur_baseline/evaluate_minitaur_baseline.py \
    --contexts "$SAE_CTX" --output "$SMOKE/base-shard-$shard.csv" --split 'SAE Training' --variants full_prefix --limit 2 \
    --num-shards 2 --shard-index "$shard" --local-files-only --model-sharding two-gpu --device cuda --dtype bfloat16 \
    --prefill-mode chunked --prefill-chunk-size 512
done
conda run -n centaur-integration python scripts/merge_shards.py \
  --inputs "$SMOKE/base-shard-0.csv" "$SMOKE/base-shard-1.csv" --output "$SMOKE/base-shards-merged.csv" \
  --manifests "$SMOKE/base-shard-0.csv.manifest.json" "$SMOKE/base-shard-1.csv.manifest.json"
```

**Pass:** merged IDs are unique and match the unsharded short reference, probabilities within `1e-4`, two-GPU short and long runs complete without offload. **Stop:** OOM, offload, duplicate/missing rows, token ID mismatch, probability error above tolerance. Preserve failed logs, stop, and retry only a smaller non-protected smoke in a new output directory; do not enable offload or reuse the failed output path. Record any single-GPU capacity skip.

## Gate C — Activation and SAE plumbing

Extract the same two short SAE Training rows at layer 12 with full and chunked prefill:

```bash
for prefill in full chunked; do
  CUDA_VISIBLE_DEVICES=0,1 conda run -n centaur-integration python scripts/extract_activations.py \
    --contexts "$SAE_CTX" --layers 12 --prompt-variant full_prefix --split 'SAE Training' --token-position opening_delimiter \
    --limit 2 --chunk-size 2 --device cuda --dtype bfloat16 --model-sharding two-gpu --prefill-mode "$prefill" \
    --prefill-chunk-size 512 --local-files-only --output-dir "$SMOKE/activations-$prefill"
done
```

Compare matching tensors with `torch.testing.assert_close(full, chunked, atol=5e-2, rtol=1e-2)`, the existing GPU_SETUP BF16 tolerance; record maximum absolute difference. Confirm source-ID order and uniqueness. Assemble, component-split (seed 42 unchanged), and train a disposable one-epoch SAE:

For the one-shard smoke artifacts, the tensors are `layer_12_shard_0_chunk_00000.pt`. Run the numeric comparison explicitly:

```bash
conda run -n centaur-integration python - "$SMOKE" <<'PY'
from pathlib import Path
import sys,torch
r=Path(sys.argv[1])
a=torch.load(r/'activations-full/layer_12_shard_0_chunk_00000.pt',map_location='cpu',weights_only=True)
b=torch.load(r/'activations-chunked/layer_12_shard_0_chunk_00000.pt',map_location='cpu',weights_only=True)
torch.testing.assert_close(a,b,atol=5e-2,rtol=1e-2)
print('activation max abs difference:',float((a.float()-b.float()).abs().max()))
PY
```

```bash
CUDA_VISIBLE_DEVICES=0,1 conda run -n centaur-integration python scripts/extract_activations.py \
  --contexts "$SAE_CTX" --layers 12 --prompt-variant full_prefix --split 'SAE Training' --token-position opening_delimiter \
  --limit 128 --chunk-size 32 --device cuda --dtype bfloat16 --model-sharding two-gpu --prefill-mode chunked \
  --prefill-chunk-size 512 --local-files-only --output-dir "$SMOKE/activations-sae-training"
conda run -n centaur-integration python scripts/assemble_activations.py \
  --input-dir "$SMOKE/activations-sae-training" --layer 12 --split 'SAE Training' --output "$SMOKE/sae-activations.pt"
conda run -n centaur-integration python scripts/split_sae_train_validation.py \
  --activations "$SMOKE/sae-activations.pt" --metadata "$SMOKE/sae-activations_metadata.csv" --contexts "$SAE_CTX" \
  --output-dir "$SMOKE/sae-split" --validation-fraction 0.1 --seed 42
CUDA_VISIBLE_DEVICES=0 conda run -n centaur-integration python scripts/train_sae.py \
  --train "$SMOKE/sae-split/train_activations.pt" --validation "$SMOKE/sae-split/internal_validation_activations.pt" \
  --output-dir "$SMOKE/sae-checkpoint" --dictionary-size 128 --top-k 8 --epochs 1 --batch-size 16 --lr 3e-4 \
  --seed 42 --device cuda --layer 12 --token-position opening_delimiter --prompt-variant full_prefix
```

**Pass:** no participant or exact-prompt component crosses internal folds; tensor/checkpoint values and losses finite; config records seed/layer/token position/prompt variant; at least one feature has positive max activation. One epoch has no reconstruction-quality threshold. **Stop:** overlap/alignment failure, nonfinite output, missing feature stats, or any production-checkpoint path. Never overwrite original artifacts.

## Gate D — Steering and matched controls

Use only the small approved Feature Validation fixture for plumbing; do not inspect outcomes or select strength. Generate a matching baseline and matched feature control from the disposable SAE:

```bash
CUDA_VISIBLE_DEVICES=0,1 conda run -n centaur-integration python artifacts/minitaur_baseline/evaluate_minitaur_baseline.py \
  --contexts "$VAL_CTX" --output "$SMOKE/val-baseline.csv" --split 'Feature Validation' --variants full_prefix --limit 4 \
  --local-files-only --model-sharding two-gpu --device cuda --dtype bfloat16 --prefill-mode chunked --prefill-chunk-size 512
export CHECKPOINT="$SMOKE/sae-checkpoint/sae_checkpoint.pt"
export FEATURE_ID="$(conda run -n centaur-integration python - "$CHECKPOINT" <<'PY'
import sys,torch
c=torch.load(sys.argv[1],map_location='cpu',weights_only=False)
ids=[i for i,x in enumerate(c['feature_stats']['max'].tolist()) if x>0]
assert ids, 'smoke SAE has no positive-max feature'
print(ids[0])
PY
)"
conda run -n centaur-integration python scripts/select_matched_controls.py \
  --checkpoint "$CHECKPOINT" --features "$FEATURE_ID" --n 1 --output "$SMOKE/controls.json"
```

Run additive zero, floor-clamp zero, positive floor clamp, matched feature, and random-direction control. Use a fresh output name for each run:

```bash
common=(--contexts "$VAL_CTX" --baseline "$SMOKE/val-baseline.csv" --checkpoint "$CHECKPOINT" --layer 12 \
  --features "$FEATURE_ID" --strength-reference max --prompt-variant full_prefix --split 'Feature Validation' \
  --token-position opening_delimiter --limit 4 --local-files-only --device cuda --dtype bfloat16 --model-sharding two-gpu \
  --prefill-mode chunked --prefill-chunk-size 512)
CUDA_VISIBLE_DEVICES=0,1 conda run -n centaur-integration python scripts/evaluate_steering.py "${common[@]}" \
  --mode add --strength 0 --output "$SMOKE/add-zero.csv"
CUDA_VISIBLE_DEVICES=0,1 conda run -n centaur-integration python scripts/evaluate_steering.py "${common[@]}" \
  --mode clamp_floor --strength 0 --output "$SMOKE/clamp-zero.csv"
CUDA_VISIBLE_DEVICES=0,1 conda run -n centaur-integration python scripts/evaluate_steering.py "${common[@]}" \
  --mode clamp_floor --strength 0.05 --output "$SMOKE/clamp-positive.csv"
CUDA_VISIBLE_DEVICES=0,1 conda run -n centaur-integration python scripts/evaluate_steering.py "${common[@]}" \
  --mode add --strength 0.05 --output "$SMOKE/add-positive.csv"
CUDA_VISIBLE_DEVICES=0,1 conda run -n centaur-integration python scripts/evaluate_steering.py "${common[@]}" \
  --mode add --strength 0.05 --controls "$SMOKE/controls.json" --control-index 0 --output "$SMOKE/feature-control.csv"
CUDA_VISIBLE_DEVICES=0,1 conda run -n centaur-integration python scripts/evaluate_steering.py "${common[@]}" \
  --mode add --strength 0.05 --direction-control-index 0 --output "$SMOKE/direction-control.csv"
```

Assert zero-strength probabilities equal baseline within `1e-4` absolute; target/direction-control `residual_delta_l2` agrees per row within `1e-4` absolute. Confirm finite nonnegative positive-floor delta, role/seed/control fields, manifest fingerprints, schema, and peak memory. The L2 tolerance matches the existing row-level CPU test. Run lifecycle, device/dtype, and frozen-settings refusal tests:

Example executable zero-strength and row-wise norm assertions (the target `add-positive` output is the norm reference):

```bash
conda run -n centaur-integration python - "$SMOKE" <<'PY'
import csv,math,sys
from pathlib import Path
r=Path(sys.argv[1])
def read(name):
    with (r/name).open(newline='',encoding='utf-8') as f:
        return {x['unique_prompt_id']:x for x in csv.DictReader(f)}
base=read('val-baseline.csv')
for name in ('add-zero.csv','clamp-zero.csv'):
    rows=read(name);assert set(rows)==set(base)
    for uid,x in rows.items():
        assert abs(float(x['arm_a_branch_probability_restricted'])-float(base[uid]['arm_a_branch_probability_restricted']))<=1e-4
target=read('add-positive.csv');direction=read('direction-control.csv')
assert set(target)==set(direction)
for uid,x in target.items():
    a=float(x['residual_delta_l2']);b=float(direction[uid]['residual_delta_l2'])
    assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<=1e-4,(uid,a,b)
print('zero-strength baseline and per-row target/direction norms pass')
PY
```

```bash
conda run -n centaur-integration python -m unittest tests.test_steering_runner -v
```

The synthetic tests cover missing discovery/settings, manual feature IDs, changed strength/mode/reference/layer/token position, checkpoint/frozen/dataset provenance, mismatched control fingerprint, and incomplete validation evidence. Do not invoke the Final split here.

**Pass:** all five outputs/manifests validate, neutral runs agree, matched/random controls preserve per-row L2, tests pass. **Stop:** hook assertion, dtype/device error, nonfinite or mismatched norm, stale manifest, or protected/Final input.

## Gate E — Synthetic cognitive fitting

No GPU or study data is used; tests invoke the actual fit CLI using generated rows and a hash-bound synthetic prompt fixture:

```bash
conda run -n centaur-integration python -m unittest \
  tests.test_label_order tests.test_pipeline_synthetic.WilsonFitValidationTests -v
```

**Pass:** non-A/B labels and A/B parameter recovery pass; reversed/missing/ambiguous/mismatched label order blocks fitting; degenerate designs report reduced identifiable coefficient/scale combinations or a fixed predictor; optimizer failure is distinct from unidentifiability; legacy `alpha_information_bonus`, `sigma_decision_noise_scale`, and `first_label_bias` output keys remain. This repository has no downstream `side_bias` schema consumer; `first_label_bias` remains explicitly different from spatial side bias. **Stop:** any invalid synthetic fit accepted, unidentifiable value silently set to zero, failed optimizer presented as converged, or output schema compatibility break.

## Final-split structural label audit (separate; not a Phase 3 gate)

The Phase 2.5 local work did not open Final data. Only after separate data-governance authorization, run this aggregate-only structural check without printing prompts or row IDs:

```bash
conda run -n centaur-integration python scripts/validate_arm_label_order.py \
  --contexts "$APPROVED_FINAL_CONTEXTS" --split 'Final Steering Evaluation' \
  --output "$AUTHORIZED_AUDIT_DIR/final-label-order-report.json"
```

It reports counts by validated/reversed/missing/ambiguous/mismatch status and hash-binds the source file. It exits nonzero unless every row has one prompt label pair matching source arm identities. Review aggregate pair counts and schema; do not fit cognitive parameters or inspect outcomes as part of that audit. This command is outside Gates A–E and was not run in Phase 2.5. A failed audit blocks `first_label_bias` fitting until the source mapping is corrected.

## Completion rule

Record each gate as `PASS`, `FAIL`, `NOT RUN—CAPACITY`, or `BLOCKED`, including commands, logs, model/checkpoint hashes, per-GPU peaks, and manifests. Passing gates authorizes only the next reviewed software/hardware check. **Passing all gates does not start, authorize, or schedule a production experiment or Final evaluation.**
