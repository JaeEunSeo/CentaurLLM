#!/usr/bin/env bash
# Role B end to end: activations (2 GPUs) -> layer choice -> SAE grid -> final SAE -> latents for C.
# Every stage skips itself when its output exists, so re-running after a crash resumes.
#
#   PRIVATE=/data/centaur VARIANT=full_prefix bash scripts/run_b_pipeline.sh
#
# Required: PRIVATE (holds A's context files), VARIANT (the prompt variant A fixed).
# A ships SAE Training separately: SAE_CONTEXTS (SAE Training only) and CONTEXTS
# (Feature Discovery + Feature Validation). Override either path if the names differ.
# Optional: BASELINE (A's baseline CSV, improves layer choice), GPUS, LAYERS, DICT_SIZES, TOP_KS.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PRIVATE:?set PRIVATE}" "${VARIANT:?set VARIANT}"
CONTEXTS="${CONTEXTS:-$PRIVATE/context_filtered.csv}"
SAE_CONTEXTS="${SAE_CONTEXTS:-$PRIVATE/context_sae_training_filtered.csv}"
GPUS=(${GPUS:-0 1})
LAYERS="${LAYERS:-8,10,12,14,16,18,20}"
POSITION="${POSITION:-opening_delimiter}"    # must match evaluate_steering.py --token-position
OUT="$PRIVATE/role_b"; ACT="$OUT/activations"; SEL="$OUT/layer_selection"; mkdir -p "$ACT" "$SEL" "$OUT/logs"
SPLITS=("SAE Training" "Feature Discovery" "Feature Validation")   # never Final Steering Evaluation

# 1. Extraction: all candidate layers in one forward pass, one shard per GPU.
if [ -z "${SKIP_EXTRACT:-}" ]; then
  for split in "${SPLITS[@]}"; do
    tag="${split// /_}"; [ -f "$ACT/$tag.done" ] && continue
    ctx="$CONTEXTS"; [ "$split" = "SAE Training" ] && ctx="$SAE_CONTEXTS"
    pids=()
    for i in "${!GPUS[@]}"; do
      CUDA_VISIBLE_DEVICES="${GPUS[$i]}" python scripts/extract_activations.py \
        --contexts "$ctx" --layers "$LAYERS" --prompt-variant "$VARIANT" --split "$split" \
        --token-position "$POSITION" --output-dir "$ACT/$tag" --device cuda \
        --num-shards "${#GPUS[@]}" --shard-index "$i" > "$OUT/logs/extract_${tag}_$i.log" 2>&1 &
      pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    touch "$ACT/$tag.done"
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
