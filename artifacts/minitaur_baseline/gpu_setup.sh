#!/usr/bin/env bash
set -euo pipefail

TASK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$TASK_DIR/../.." && pwd)"
cd "$PROJECT_DIR"
VENV_PATH="${MINITAUR_VENV:-$PROJECT_DIR/.venv-minitaur}"
export HF_HOME="${HF_HOME:-$PROJECT_DIR/.hf_cache_minitaur}"
mkdir -p "$HF_HOME"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Use a Linux CUDA GPU server." >&2
  exit 2
fi
nvidia-smi

PYTHON_BIN="${PYTHON_BIN:-python3}"
"$PYTHON_BIN" - <<'PY'
import sys
if sys.version_info[:2] not in {(3,10),(3,11)}:
    raise SystemExit(f"Use Python 3.10 or 3.11; got {sys.version}")
print('Python',sys.version)
PY
FREE_GIB="$(python3 -c 'import shutil; print(shutil.disk_usage(".").free//(1024**3))')"
echo "Free disk space: ${FREE_GIB} GiB"
if (( FREE_GIB < 80 )); then
  echo "WARNING: 80 GiB free is recommended for weights, HF cache, venv, and outputs." >&2
fi

"$PYTHON_BIN" -m venv "$VENV_PATH"
# shellcheck disable=SC1091
source "$VENV_PATH/bin/activate"
python -m pip install --upgrade 'pip==24.2'
# CUDA 12.1 wheel is pinned for the reproducible Torch 2.4.1 stack. For a server
# with a different supported CUDA driver/toolkit, use the matching official PyTorch index.
python -m pip install 'torch==2.4.1' --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r "$TASK_DIR/requirements.txt"

python - <<'PY'
import torch
print('torch',torch.__version__,'compiled CUDA',torch.version.cuda,'CUDA available',torch.cuda.is_available())
if not torch.cuda.is_available(): raise SystemExit('CUDA torch is not available')
for i in range(torch.cuda.device_count()):
    p=torch.cuda.get_device_properties(i)
    print(f'GPU {i}: {p.name}; VRAM={p.total_memory/1024**3:.1f} GiB; BF16={torch.cuda.is_bf16_supported()}')
PY

MODEL_REVISION="7e784a8933931f4e8a6954aa0d8dae5f5b0b764d"
ASSET_DIR="$TASK_DIR/model_assets"
mkdir -p "$ASSET_DIR"
huggingface-cli download marcelbinz/Llama-3.1-Minitaur-8B \
  config.json tokenizer.json tokenizer_config.json special_tokens_map.json \
  --revision "$MODEL_REVISION" --local-dir "$ASSET_DIR"
python "$TASK_DIR/validate_minitaur_tokenizer.py" --contexts "$TASK_DIR/pilot_contexts_v2.csv"

LOCK_FILE="$TASK_DIR/requirements-gpu-lock-$(date +%Y%m%d).txt"
if [[ -e "$LOCK_FILE" ]]; then
  echo "Refusing to overwrite existing lock: $LOCK_FILE" >&2
  exit 3
fi
python -m pip freeze --all > "$LOCK_FILE"
echo "Setup done. Tokenizer assets validated; Minitaur weights were not downloaded."
echo "HF_HOME=$HF_HOME"
echo "Lock file: $LOCK_FILE"
