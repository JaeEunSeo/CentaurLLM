# GPU Setup

## Environment

Use Linux with a CUDA-enabled PyTorch build compatible with the server driver. The repository's `requirements-pipeline.txt` pins CPU/data packages; install the appropriate PyTorch wheel for the server separately, then install model tooling from the Minitaur baseline requirements. Record `python -m pip freeze` with each run. Do not assume a particular VRAM figure is sufficient without testing the exact sequence lengths and attention implementation.

```bash
git clone https://github.com/Leonardo-DongCaprio/CentaurLLM.git
cd CentaurLLM
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)'
export HF_HOME=/scratch/$USER/hf_cache
python -m pip install -r requirements-pipeline.txt
python -m pip install -r artifacts/minitaur_baseline/requirements.txt
python -m pip freeze > environment-lock.txt
```

Install a CUDA-matched PyTorch version from the official PyTorch selector before the requirements above if it is not present. Authenticate through `hf auth login` only when the account has legitimate access to the gated repository; never put tokens in scripts or logs. Download the exact revision using `huggingface-cli download marcelbinz/Llama-3.1-Minitaur-8B --revision 7e784a8933931f4e8a6954aa0d8dae5f5b0b764d` after access is confirmed.

## Sanity commands

```bash
python artifacts/minitaur_baseline/validate_minitaur_tokenizer.py --help
python artifacts/minitaur_baseline/evaluate_minitaur_baseline.py --contexts artifacts/minitaur_baseline/smoke_test_contexts.csv --output outputs/smoke.csv --limit 4 --local-files-only
python artifacts/minitaur_baseline/evaluate_minitaur_baseline.py --contexts artifacts/minitaur_baseline/pilot_contexts_v2.csv --output outputs/pilot16.csv --limit 16 --split 'SAE Training'
python artifacts/minitaur_baseline/evaluate_minitaur_baseline.py --contexts artifacts/minitaur_baseline/pilot_contexts_v2.csv --output outputs/pilot400.csv --split 'SAE Training'
```

These commands require local context CSVs and the pinned model cache. The examples do not download the model or run automatically during setup. For sharding use the same `--num-shards N` and distinct `--shard-index` values, then `scripts/merge_shards.py` with matching run manifests.

## Memory estimates

The tested local CPU environment's exact versions are recorded in `requirements-test-macos-py311.lock`. That lock is platform-specific and is not a CUDA lock. The following are planning estimates, not measured requirements. Full BF16 weights for an 8B model alone are on the order of 16 GB decimal before KV cache, CUDA context, temporary tensors, and allocator overhead. 24 GB may be too constrained for long contexts; 40/48 GB is more practical for baseline and selected-layer activation extraction; 80 GB gives more headroom for large batches and SAE training. Keep batch size 1 for initial inference, monitor peak memory, and never silently truncate prompts. SAE training memory depends on activation rows, hidden width, dictionary expansion, optimizer state, and batch size; use chunked activation storage and start with a small validated batch.

For a long baseline prompt, the evaluator supports `--prefill-mode chunked --prefill-chunk-size 512`. This keeps the full prompt and full KV cache but lowers transient prefill activation size; it does not reduce the model weights or final KV-cache requirement. The existing scoring probabilities are unchanged, and `full` remains the default. The selected mode and effective chunk size enter the run manifest/config fingerprint. Start with a fresh result output path and a small, representative GPU check; synthetic equivalence tests do not establish GPU memory fit.
