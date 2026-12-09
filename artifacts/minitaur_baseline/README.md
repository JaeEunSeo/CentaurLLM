# Minitaur baseline pilot: GPU setup and execution

The existing 400 seed-42 contexts are preserved. `pilot_contexts_v2.csv` adds an instruction-preserving game-local prompt without resampling. The three variants are `full_prefix`, `game_local`, and `game_local_with_instructions`. Each row keeps the human target in separate columns; the evaluator passes only the selected prompt string and candidate continuations to the model.

The official Minitaur repository is `marcelbinz/Llama-3.1-Minitaur-8B`, pinned here to revision `7e784a8933931f4e8a6954aa0d8dae5f5b0b764d`. It is a merged BF16 checkpoint, so load it directly with Transformers/PyTorch; do not attach the separate LoRA adapter again. The model remains frozen. PyTorch/Transformers preserve access to the module tree and hidden states for later activation work.

## What has already been validated

- Tokenizer and config only were downloaded to `model_assets/`; no model weights were downloaded.
- Actual tokenizer runtime tested: `tokenizers==0.19.1`.
- BOS ID 128000 is inserted on each prompt. Candidate strings are encoded without BOS/EOS.
- All 26 uppercase arm labels encountered are single tokens. ` <<` is token 1134 (`Ġ<<`), and the choice label is the next token; `>>` closes the answer.
- All 2,400 prompt/continuation boundaries across 400 contexts × 3 variants × 2 arms are stable under concatenated tokenization. Prompt and candidate decode round-trips passed.
- Measured token lengths: full prefix min 192, median 8,622, mean 9,050.6, p95 18,517, max 31,888; game-local is 64 for all rows; game-local plus instructions is 192 for all rows. No truncation was used.
- `smoke_test_contexts.csv` contains the shortest full-prefix context from each of the four Horizon × Information cells. `pilot_contexts_16.csv` contains the four shortest contexts per cell. Neither changes the 400-row pilot.

See `tokenizer_validation_report.json` and `evaluator_validation_report.md` for details. Tokenization tests and synthetic probability/cache tests are not Minitaur inference.

## GPU/VRAM guidance

These are estimates, not measurements. For a single 31,888-token BF16 context, weights are about 15.0 GiB and model KV cache about 3.9 GiB, before CUDA buffers and allocator overhead.

| VRAM | Practical expectation |
|---:|---|
| 24 GB | Borderline for the longest full-prefix row; batch 1 and the four short smoke cases first. OOM is possible. |
| 40 GB | Good starting tier for batch-1 BF16 baseline inference. |
| 48 GB | More headroom; broad activation capture still needs measured batch sizing. |
| 80 GB | Recommended for later long-context activation capture and SAE preparation. |

Full all-layer activation capture at the longest prompt can itself require roughly 7.8 GiB per sequence in BF16, before other buffers. `gpu_resource_report.md` shows the calculation and caveats.

## Linux CUDA server setup

Use Python 3.10 or 3.11, Linux, an NVIDIA CUDA GPU, and preferably at least 80 GiB of free disk for the checkpoint, cache, environment, and intermediate outputs. The setup script prints `nvidia-smi`, creates a separate `.venv-minitaur`, installs pinned dependencies, downloads only the small tokenizer/config assets, runs tokenizer validation, and records `pip freeze`. It does **not** download the 8B weights.

```bash
cd "/path/to/LLM Final project/bandit_activation_steering"
bash artifacts/minitaur_baseline/gpu_setup.sh
```

The script pins PyTorch 2.4.1 from the CUDA 12.1 wheel index and installs the remaining versions from `requirements.txt`. If your server driver requires a different supported CUDA wheel, install the matching official PyTorch build before the rest of the requirements. The full CUDA/model combination has not yet been exercised, so the recorded lock from the target server is authoritative:

```bash
source .venv-minitaur/bin/activate
python -m pip freeze --all > artifacts/minitaur_baseline/requirements-gpu-lock-$(date +%Y%m%d).txt
```

The model checkpoint metadata reports Transformers 4.43.3 and Unsloth 2024.8. The pinned stack matches the Transformers/tokenizer metadata and common PEFT/Accelerate compatibility, but full GPU inference compatibility must be confirmed by the load-only smoke step. `tokenizers==0.19.1` was exercised locally; other dependency versions were not.

## Run order

Set the HF cache location first. The scripts default to project-local `.hf_cache_minitaur`; provide another path if needed.

```bash
export HF_HOME="/path/with/adequate/space/hf_cache_minitaur"
```

The small-tokenizer check can run before model weights. Setup already runs it, or run it again with:

```bash
bash artifacts/minitaur_baseline/run_baseline.sh tokenizer
```

Download the **merged BF16 model** explicitly when ready. This is the only command below that downloads the large checkpoint:

```bash
bash artifacts/minitaur_baseline/run_baseline.sh download
```

Then perform a model-loading smoke test (loads weights, no task inference):

```bash
bash artifacts/minitaur_baseline/run_baseline.sh load
```

Run four short contexts, one per cell (three prompt variants per context):

```bash
bash artifacts/minitaur_baseline/run_baseline.sh smoke
```

Then run 16 contexts, four per cell (48 prompt-variant evaluations):

```bash
bash artifacts/minitaur_baseline/run_baseline.sh pilot16
```

Finally run the 400-context pilot (1,200 prompt-variant evaluations):

```bash
bash artifacts/minitaur_baseline/run_baseline.sh pilot400
```

The evaluator writes each successful context/variant row to CSV and fsyncs it immediately. Re-running the same command resumes by `(unique_prompt_id, prompt_variant)` and avoids duplicate results. Errors go to a sibling `*_failed.csv`; an OOM is recorded and stops the run without removing completed rows. No context is silently truncated: the evaluator checks the model context limit and records a failure if a prompt plus candidate does not fit.

### Long-context prefill memory mode

The default `--prefill-mode full` preserves the original one-call prompt prefill. The evaluator calls the transformer backbone and applies the vocabulary head only to the final prompt hidden state; it does not generate vocabulary logits for every prompt token. For long contexts, `--prefill-mode chunked --prefill-chunk-size 512` bounds transient prefill activations while retaining the complete prompt KV cache. Chunk boundaries use absolute position IDs and an all-ones attention mask covering the BOS token and every key seen so far. Candidate continuation scoring and both probability definitions are unchanged. Chunking does not reduce model weights or the final KV-cache size, so it may not prevent every OOM. Prompt truncation is never used.

Example for the 390-row pilot, scoring the longest variant first:

```bash
python artifacts/minitaur_baseline/evaluate_minitaur_baseline.py \
  --contexts outputs/team_handoff_final/context_pilot_gpu_390.csv \
  --output outputs/team_handoff_final/baseline_390_full_prefix_chunked512.csv \
  --variants full_prefix --device cuda --dtype bfloat16 \
  --attn-implementation sdpa --local-files-only \
  --prefill-mode chunked --prefill-chunk-size 512
```

`prefill_mode` and the effective chunk size are recorded in the run manifest/config fingerprint. Use a new output path when changing modes or chunk sizes; incompatible run configurations are rejected on resume/merge. Synthetic equivalence tests are not a GPU-server validation; confirm memory use on the target server before launching the complete pilot.

## Evaluator probability definitions

The official Centaur evaluation code uses completion-only language-model loss; it does not implement a two-arm choice probability. This project reports two separately defined measures:

1. **Choice-branch probability:** after the shared ` <<` token, softmax over the two one-token arm labels only. The evaluator also records the sum of their probabilities in the full vocabulary. This is the primary measure for a discrete choice and aligns with the token-level choice point.
2. **Full-sequence probability:** sum of conditional log probabilities for the entire ` <<ARM>>` continuation, then normalize the two candidate strings. This includes delimiters and is a sensitivity analysis, not the same probability as the branch softmax.

The method and its limits are documented in `evaluator_validation_report.md`. Both are research-defined probability measures, not a method claimed to be official Minitaur/Centaur code.

## Preserved files

`pilot_contexts.csv`, the original pilot seed, unique IDs, participant splits, duplicate exclusion, and prior result files remain intact. New variants are in `pilot_contexts_v2.csv`; new resumable inference output defaults to `baseline_pilot_results_v2.csv` so the old header-only file is not overwritten.
