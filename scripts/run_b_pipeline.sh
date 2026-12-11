#!/usr/bin/env bash
# Role B end to end: activations (2 GPUs) -> layer choice -> SAE grid -> final SAE -> latents for C.
# Every stage skips itself when its output exists, so re-running after a crash resumes.
#
#   PRIVATE=/data/centaur VARIANT=full_prefix bash scripts/run_b_pipeline.sh
#   PRIVATE=/data/centaur VARIANT=full_prefix MODEL_SHARDING=two-gpu GPUS="0 1" \
#     PREFILL_MODE=chunked bash scripts/run_b_pipeline.sh
#   # Two independent data shards, each on a disjoint GPU pair:
#   PRIVATE=/data/centaur VARIANT=full_prefix MODEL_SHARDING=two-gpu GPUS="0 1 2 3" \
#     PREFILL_MODE=chunked bash scripts/run_b_pipeline.sh
#
# Required: PRIVATE (holds A's context files), VARIANT (the prompt variant A fixed).
# A ships SAE Training separately: SAE_CONTEXTS (SAE Training only) and CONTEXTS
# (Feature Discovery + Feature Validation). Override either path if the names differ.
# Optional: BASELINE, GPUS, MODEL_SHARDING=single|two-gpu, PREFILL_MODE,
# PREFILL_CHUNK_SIZE, RUN_DIR, LAYERS, DICT_SIZES, TOP_KS.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PRIVATE:?set PRIVATE}" "${VARIANT:?set VARIANT}"
CONTEXTS="${CONTEXTS:-$PRIVATE/context_filtered.csv}"
SAE_CONTEXTS="${SAE_CONTEXTS:-$PRIVATE/context_sae_training_filtered.csv}"
GPU_LIST="${GPUS:-0 1}"
read -r -a GPUS <<< "$GPU_LIST"
MODEL_SHARDING="${MODEL_SHARDING:-single}"
PREFILL_MODE="${PREFILL_MODE:-full}"
PREFILL_CHUNK_SIZE="${PREFILL_CHUNK_SIZE:-512}"
if [[ "$MODEL_SHARDING" != single && "$MODEL_SHARDING" != two-gpu ]]; then
  echo "MODEL_SHARDING must be single or two-gpu" >&2; exit 2
fi
if [[ "$PREFILL_MODE" != full && "$PREFILL_MODE" != chunked ]] || ! [[ "$PREFILL_CHUNK_SIZE" =~ ^[1-9][0-9]*$ ]]; then
  echo "PREFILL_MODE must be full or chunked and PREFILL_CHUNK_SIZE must be positive" >&2; exit 2
fi
if ((${#GPUS[@]} == 0)); then echo "GPUS must contain at least one GPU ID" >&2; exit 2; fi
declare -A SEEN_GPUS=()
for gpu in "${GPUS[@]}"; do
  if ! [[ "$gpu" =~ ^[0-9]+$ ]]; then echo "Invalid GPU ID: $gpu" >&2; exit 2; fi
  if [[ -n "${SEEN_GPUS[$gpu]:-}" ]]; then echo "Duplicate GPU ID: $gpu" >&2; exit 2; fi
  SEEN_GPUS[$gpu]=1
done
if [[ "$MODEL_SHARDING" == two-gpu ]] && ((${#GPUS[@]} != 2 && ${#GPUS[@]} != 4)); then
  echo "Two-GPU mode requires two GPUs (one model) or four GPUs (two data shards)" >&2; exit 2
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_COUNT=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
  for gpu in "${GPUS[@]}"; do
    if ((gpu >= GPU_COUNT)); then echo "GPU ID $gpu is unavailable; server reports $GPU_COUNT GPUs" >&2; exit 2; fi
  done
  PYTHONPATH="$PWD/src" python - "${GPUS[*]}" "$MODEL_SHARDING" "$GPU_COUNT" <<'PY'
import sys
from centaur_pipeline.gpu_config import validate_gpu_configuration
validate_gpu_configuration([int(x) for x in sys.argv[1].split()],sys.argv[2],int(sys.argv[3]))
PY
else
  PYTHONPATH="$PWD/src" python - "${GPUS[*]}" "$MODEL_SHARDING" <<'PY'
import sys
from centaur_pipeline.gpu_config import validate_gpu_configuration
validate_gpu_configuration([int(x) for x in sys.argv[1].split()],sys.argv[2])
PY
fi
LAYERS="${LAYERS:-8,10,12,14,16,18,20}"
POSITION="${POSITION:-opening_delimiter}"    # must match evaluate_steering.py --token-position
export GPU_LIST MODEL_SHARDING PREFILL_MODE PREFILL_CHUNK_SIZE LAYERS POSITION VARIANT
OUT="${RUN_DIR:-$PRIVATE/role_b}"; ACT="$OUT/activations"; SEL="$OUT/layer_selection"
PIPELINE_MANIFEST="$OUT/role_b_pipeline.manifest.json"
PYTHONPATH="$PWD/src" python - "$PIPELINE_MANIFEST" "$CONTEXTS" "$SAE_CONTEXTS" "${BASELINE:-}" <<'PY'
import hashlib,os,pathlib,sys
from centaur_pipeline.provenance import write_or_validate_run_lock
manifest_path=pathlib.Path(sys.argv[1]); contexts,sae_contexts,baseline=sys.argv[2:]
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
for path in (contexts,sae_contexts):
    if not pathlib.Path(path).is_file():raise SystemExit(f'Missing pipeline input: {path}')
inputs={'contexts_sha256':sha(contexts),'sae_contexts_sha256':sha(sae_contexts)}
if baseline:
    if not pathlib.Path(baseline).is_file():raise SystemExit(f'Missing baseline input: {baseline}')
    inputs['baseline_sha256']=sha(baseline)
config={'variant':os.environ['VARIANT'],'layers':os.environ['LAYERS'],'token_position':os.environ['POSITION'],
 'model_id':'marcelbinz/Llama-3.1-Minitaur-8B','model_revision':'7e784a8933931f4e8a6954aa0d8dae5f5b0b764d',
 'dtype':'bfloat16','model_sharding':os.environ['MODEL_SHARDING'],'prefill_mode':os.environ['PREFILL_MODE'],
 'prefill_chunk_size':int(os.environ['PREFILL_CHUNK_SIZE']),'gpu_ids':os.environ['GPU_LIST'],
 'device':os.environ.get('DEVICE','cuda'),'dict_sizes_override':os.environ.get('DICT_SIZES','auto'),
 'top_ks':os.environ.get('TOP_KS','16 32 64'),'seed':42,'internal_validation_fraction':0.1,
 'batch_size':512,'learning_rate':3e-4,'step_budget':10000,'resume_policy':'manifest-fingerprint-required'}
source_paths=['scripts/run_b_pipeline.sh','scripts/extract_activations.py','scripts/assemble_activations.py',
 'scripts/select_layer.py','scripts/split_sae_train_validation.py','scripts/train_sae.py','scripts/encode_latents.py',
 'src/centaur_pipeline/activation.py','src/centaur_pipeline/sae.py','src/centaur_pipeline/data_split.py',
 'src/centaur_pipeline/provenance.py','artifacts/minitaur_baseline/evaluate_minitaur_baseline.py',
 'artifacts/minitaur_baseline/model_sharding.py','artifacts/minitaur_baseline/choice_probability.py',
 'artifacts/minitaur_baseline/result_storage.py']
code_hash=hashlib.sha256()
for rel in source_paths:
    code_hash.update(rel.encode()+b'\0');code_hash.update(pathlib.Path(rel).read_bytes())
config['pipeline_code_sha256']=code_hash.hexdigest()
try:
    write_or_validate_run_lock(manifest_path,config,inputs)
except ValueError as exc:
    raise SystemExit(f'Role B safety check failed: {exc}; preserve existing results and use a fresh RUN_DIR')
PY
mkdir -p "$ACT" "$SEL" "$OUT/logs"
SPLITS=("SAE Training" "Feature Discovery" "Feature Validation")   # never Final Steering Evaluation

# 1. Extraction: all candidate layers in one pass. Single mode uses one model per GPU;
#    two-gpu mode uses pairs and optionally runs two pair-level data shards.
if [ -z "${SKIP_EXTRACT:-}" ]; then
  for split in "${SPLITS[@]}"; do
    tag="${split// /_}"
    ctx="$CONTEXTS"; [ "$split" = "SAE Training" ] && ctx="$SAE_CONTEXTS"
    config_path="$ACT/$tag.pipeline.json"; expected_config="$OUT/logs/$tag.pipeline.expected.json"
    python - "$ctx" "$expected_config" "$split" <<'PY'
import hashlib,json,os,sys
source,target,split=sys.argv[1:]
h=hashlib.sha256()
with open(source,'rb') as f:
    for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
value={'split':split,'input_sha256':h.hexdigest(),'variant':os.environ['VARIANT'],
 'layers':os.environ.get('LAYERS','8,10,12,14,16,18,20'),
 'position':os.environ.get('POSITION','opening_delimiter'),
 'model_sharding':os.environ.get('MODEL_SHARDING','single'),
 'prefill_mode':os.environ.get('PREFILL_MODE','full'),
 'prefill_chunk_size':int(os.environ.get('PREFILL_CHUNK_SIZE','512')),
 'gpus':os.environ.get('GPU_LIST','0 1')}
open(target,'w').write(json.dumps(value,sort_keys=True,indent=2)+'\n')
PY
    if [ -f "$ACT/$tag.done" ]; then
      if [ ! -f "$config_path" ] || ! cmp -s "$config_path" "$expected_config"; then
        echo "Completed extraction $tag has missing or mismatched pipeline settings; use a new output directory" >&2; exit 2
      fi
      rm -f "$expected_config"
      continue
    fi
    pids=()
    if [[ "$MODEL_SHARDING" == single ]]; then
      shard_count=${#GPUS[@]}
    else
      shard_count=$((${#GPUS[@]} / 2))
    fi
    for ((i=0; i<shard_count; i++)); do
      if [[ "$MODEL_SHARDING" == single ]]; then
        visible_gpu="${GPUS[$i]}"
      else
        pair_start=$((i * 2)); visible_gpu="${GPUS[$pair_start]},${GPUS[$((pair_start + 1))]}"
      fi
      CUDA_VISIBLE_DEVICES="$visible_gpu" python scripts/extract_activations.py \
        --contexts "$ctx" --layers "$LAYERS" --prompt-variant "$VARIANT" --split "$split" \
        --token-position "$POSITION" --output-dir "$ACT/$tag" --device cuda \
        --model-sharding "$MODEL_SHARDING" --prefill-mode "$PREFILL_MODE" \
        --prefill-chunk-size "$PREFILL_CHUNK_SIZE" --local-files-only \
        --num-shards "$shard_count" --shard-index "$i" > "$OUT/logs/extract_${tag}_$i.log" 2>&1 &
      pids+=($!)
    done
    failed=0
    for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
    if ((failed)); then echo "Activation extraction failed for $tag; completion marker not written" >&2; exit 1; fi
    mv "$expected_config" "$config_path"
    touch "$ACT/$tag.done"
  done
else
  # SKIP_EXTRACT is safe only when every shard has a completion marker and the
  # exact input/model/prefill settings recorded during extraction.
  for split in "${SPLITS[@]}"; do
    tag="${split// /_}"; ctx="$CONTEXTS"; [ "$split" = "SAE Training" ] && ctx="$SAE_CONTEXTS"
    config_path="$ACT/$tag.pipeline.json"; expected_config="$OUT/logs/$tag.pipeline.expected.json"
    python - "$ctx" "$expected_config" "$split" <<'PY'
import hashlib,json,os,sys
source,target,split=sys.argv[1:]
h=hashlib.sha256()
with open(source,'rb') as f:
    for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
value={'split':split,'input_sha256':h.hexdigest(),'variant':os.environ['VARIANT'],
 'layers':os.environ.get('LAYERS','8,10,12,14,16,18,20'),
 'position':os.environ.get('POSITION','opening_delimiter'),
 'model_sharding':os.environ.get('MODEL_SHARDING','single'),
 'prefill_mode':os.environ.get('PREFILL_MODE','full'),
 'prefill_chunk_size':int(os.environ.get('PREFILL_CHUNK_SIZE','512')),
 'gpus':os.environ.get('GPU_LIST','0 1')}
open(target,'w').write(json.dumps(value,sort_keys=True,indent=2)+'\n')
PY
    if [ ! -f "$ACT/$tag.done" ] || [ ! -f "$config_path" ] || ! cmp -s "$config_path" "$expected_config"; then
      echo "SKIP_EXTRACT requested, but $tag is incomplete or its manifest differs; refusing stale activations" >&2; exit 2
    fi
    rm -f "$expected_config"
  done
fi

# 2. Layer choice on SAE Training only.
if [ ! -f "$SEL/layer_selection.json" ]; then
  for layer in ${LAYERS//,/ }; do
    python scripts/assemble_activations.py --input-dir "$ACT/SAE_Training" --layer "$layer" \
      --split "SAE Training" --output "$SEL/layer_${layer}_train.pt"
  done
  python scripts/select_layer.py --input-dir "$SEL" --layers "$LAYERS" --output "$SEL/layer_selection.json" \
    ${BASELINE:+--baseline "$BASELINE" --variant "$VARIANT"}
fi
LAYER=$(python -c "import json;print(json.load(open('$SEL/layer_selection.json'))['chosen_layer'])")
echo "layer=$LAYER"

# 3. Internal split: participant groups plus exact prompt hashes of all three variants (no prompt leakage).
[ -f "$OUT/sae_split/internal_split_report.json" ] || python scripts/split_sae_train_validation.py \
  --activations "$SEL/layer_${LAYER}_train.pt" --metadata "$SEL/layer_${LAYER}_train_metadata.csv" \
  --contexts "$SAE_CONTEXTS" --output-dir "$OUT/sae_split" --validation-fraction 0.1 --seed 42
N=$(python -c "import json;print(json.load(open('$OUT/sae_split/internal_split_report.json'))['train_rows'])")

# 4. SAE grid. Budget is about 10k Adam steps regardless of dataset size; dictionaries stay <= N/8.
BATCH=512; LR=3e-4
EPOCHS=$(python -c "import math;print(max(20,min(300,math.ceil(10000*$BATCH/$N))))")
DICT_SIZES="${DICT_SIZES:-$(python -c "print(' '.join(str(d) for d in (1024,2048,4096) if d<=$N/8) or 512)")}"
TOP_KS="${TOP_KS:-16 32 64}"
train() {  # dict k seed outdir
  [ -f "$4/training_report.json" ] || python scripts/train_sae.py \
    --train "$OUT/sae_split/train_activations.pt" --validation "$OUT/sae_split/internal_validation_activations.pt" \
    --layer "$LAYER" --token-position "$POSITION" --prompt-variant "$VARIANT" \
    --output-dir "$4" --dictionary-size "$1" --top-k "$2" --epochs "$EPOCHS" --batch-size "$BATCH" --lr "$LR" \
    --seed "$3" --device "${DEVICE:-cuda}" > "$OUT/logs/sae_d$1_k$2_s$3.log" 2>&1
}
for d in $DICT_SIZES; do for k in $TOP_KS; do
  CUDA_VISIBLE_DEVICES="${GPUS[0]}" train "$d" "$k" 42 "$OUT/sae_grid/d${d}_k${k}"
done; done

# 5. Selection rule (fixed in advance): among runs with <=10% dead features, the smallest
#    (dictionary, k) whose validation explained variance is within 0.02 of the best.
read -r BEST_D BEST_K < <(python - "$OUT/sae_grid" <<'EOF'
import json,sys,pathlib
runs=[]
for f in pathlib.Path(sys.argv[1]).glob('*/training_report.json'):
    r=json.loads(f.read_text());c,m=r['config'],r['validation_metrics']
    runs.append({'d':c['dictionary_size'],'k':c['top_k'],'ev':m['explained_variance'],'l0':m['mean_l0'],
                 'dead_fraction':m['dead_features']/c['dictionary_size']})
alive=[r for r in runs if r['dead_fraction']<=0.10] or runs
best=max(r['ev'] for r in alive)
pick=min((r for r in alive if r['ev']>=best-0.02),key=lambda r:(r['d'],r['k']))
pathlib.Path(sys.argv[1],'grid_summary.json').write_text(json.dumps({'runs':sorted(runs,key=lambda r:(r['d'],r['k'])),'selected':pick},indent=2)+'\n')
print(pick['d'],pick['k'])
EOF
)
echo "dictionary=$BEST_D top_k=$BEST_K epochs=$EPOCHS"

# 6. Final checkpoint = the selected grid run (seed 42); two more seeds for a stability report.
FINAL="$OUT/sae_grid/d${BEST_D}_k${BEST_K}"
CUDA_VISIBLE_DEVICES="${GPUS[0]}" train "$BEST_D" "$BEST_K" 43 "$OUT/sae_seeds/seed43" &
CUDA_VISIBLE_DEVICES="${GPUS[-1]}" train "$BEST_D" "$BEST_K" 44 "$OUT/sae_seeds/seed44" &
wait

# 7. Hand-off for C/D: aligned Discovery+Validation activations, their SAE latents, hashes.
H="$OUT/handoff"; mkdir -p "$H"
cp "$FINAL/sae_checkpoint.pt" "$FINAL/training_report.json" "$FINAL/sae_run_manifest.json" "$H/"
cp "$SEL/layer_selection.json" "$OUT/sae_grid/grid_summary.json" "$OUT/sae_split/internal_split_report.json" "$H/"
python scripts/assemble_activations.py --input-dir "$ACT/Feature_Discovery" --layer "$LAYER" \
  --split "Feature Discovery" --output "$H/discovery.pt"
python scripts/assemble_activations.py --input-dir "$ACT/Feature_Validation" --layer "$LAYER" \
  --split "Feature Validation" --output "$H/validation.pt"
for s in discovery validation; do
  python scripts/encode_latents.py --checkpoint "$H/sae_checkpoint.pt" --activations "$H/$s.pt" --output "$H/${s}_latents.pt"
done
cat > "$H/config.json" <<EOF
{"layer": $LAYER, "token_position": "$POSITION", "prompt_variant": "$VARIANT", "dictionary_size": $BEST_D,
 "top_k": $BEST_K, "epochs": $EPOCHS, "batch_size": $BATCH, "lr": $LR, "seed": 42, "train_rows": $N,
 "normalization": "per-dimension center + one shared scalar scale, stored in sae_checkpoint.pt['normalization']",
 "feature_stats": "per-feature frequency/fired_rows/max/p50/p90/p99 (whole SAE Training split, normalized latent units) in sae_checkpoint.pt['feature_stats']",
 "git_commit": "$(git rev-parse HEAD)"}
EOF
(cd "$H" && sha256sum *.pt *.json *.csv > SHA256SUMS)
echo "done: $H"
