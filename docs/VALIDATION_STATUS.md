# Validation Status

Last updated: 2026-12-10.

| Validation | Status | Evidence / limitation |
|---|---|---|
| Local project recovery | PASS | Original local project and code backup found; existing outputs retained |
| Public repository safety review | PASS for initial staged snapshot | 52 code/docs files, about 0.24 MiB; secret-pattern scan returned no matches; raw data, prompts, caches, weights, outputs excluded |
| Initial GitHub upload | PASS | Remote `main` matched local commit `babf56823f5dee4b2e74c6e714022ca6c01df648` |
| Python syntax | PASS | Clean `.venv-pipeline` `compileall` passed for `src`, `scripts`, and preprocessing/baseline code |
| Synthetic pipeline tests | PASS | `tests/test_pipeline_synthetic.py`: 12 synthetic/unit tests passed, including aligned feature metadata joins, internal SAE group partitioning, discovery split guard, paired behavior summaries, recovery, result merge, and run-manifest behavior |
| Tiny PyTorch integration | PASS | Tiny causal-LM choice-scoring/KV-cache, activation capture, SAE fit, intervention hook lifecycle, one-shot intervention, and zero-strength checks passed; this is not Minitaur inference |
| Baseline helper tests | PASS | 10 choice probability, prompt variant, and incremental result-storage tests passed |
| Full participant-data preprocessing test | BLOCKED_BY_LOCAL_FILE | Test attempts to read existing Parquet, but file has size 5,440,434 bytes and macOS reports zero allocated blocks; PyArrow receives `Operation timed out` reading the cloud/dataless placeholder. The test did not validate the dataset in this run |
| GPU inference/activation/steering | GPU_TEST_REQUIRED | No Minitaur weights downloaded or inference performed |
| Full baseline and cognitive fit | NOT RUN | Explicitly outside code-validation scope |

## Environment note

The project's pre-existing `.venv` cannot import NumPy because `libcblas.3.dylib` is missing. A separate ignored `.venv-pipeline` was created with Python 3.11 and the pinned CPU/data requirements plus PyTorch 2.15.0; the synthetic tests above ran there. To repeat them:

```bash
cd /path/to/bandit_activation_steering
source .venv-pipeline/bin/activate
python -m compileall -q src scripts artifacts/minitaur_baseline artifacts/horizon_preprocessing
python -m unittest discover -s tests -v
PYTHONPATH=artifacts/minitaur_baseline python -m unittest test_choice_probability test_prompt_variants test_result_storage -v
```

To retry the data-backed tests, first hydrate/re-download the three Step 5 files locally (`horizon_trials.parquet`, `horizon_first_free_choices.csv`, `wilson_raw_transcripts.jsonl`) from the user's trusted Psych-201 cache or approved storage, then run `python -m unittest test_preprocess_horizon_task.py -v`. This session did not re-download participant data. GPU runs must separately record server-specific CUDA/PyTorch versions.

## SAE connected-component split update (2026-12-08)

- Implemented in `src/centaur_pipeline/data_split.py` and `scripts/split_sae_train_validation.py`. Component edges connect rows sharing `participant_group_id` or an exact SHA-256 prompt hash in any of the three prompt variants. Missing prompt hashes fail closed; `--legacy-participant-only` is an explicit opt-in that does not provide prompt-leakage protection.
- Real CPU validation on `outputs/team_handoff_final/context_sae_training_filtered.csv`: 12,490 rows, 47 connected components (sizes min 106, median 297, p90 422.4, max 576); train 11,241 rows / 44 participant groups; validation 1,249 rows / 5 participant groups. Requested and realized validation fraction were both 0.1. Participant-group overlap, each of the three prompt-hash overlaps, missing assignments, and multiply assigned rows were all zero. Repeated execution at seed 42 produced identical indices. The outer SAE Training split membership was unchanged.
- Added `tests/test_data_split.py`: 5 focused synthetic tests passed. Existing `tests/test_pipeline_synthetic.py`: 12 tests passed. `compileall` passed for the modified implementation, CLI, and new test file. The CLI was additionally exercised with synthetic activations and aligned prompt contexts.
- Aggregate actual-data evidence is in the local-only `outputs/team_handoff_final/sae_internal_split_validation.json`. No prompt, row ID, activation extraction, SAE training, model download, or Minitaur inference was performed.


## Integrated CPU and GPU validation (2026-12-10)

Validated code commit: `deee79fe00936fb233b4a26d7dc91d8ef4faab65`.

The following results supersede the earlier GPU execution status
for the tested configurations only. Earlier validation records
are retained for provenance.

### CPU validation

| Test | Result |
|---|---|
| Mac mini unit tests | 63/63 PASS |
| GPU server unit tests | 63/63 PASS |
| Mac mini mutation tests | 15/15 PASS |
| GPU server mutation tests | 15/15 PASS |
| Python compilation and shell syntax checks | PASS |

### Minitaur GPU integration

Hardware: four NVIDIA RTX 3090 GPUs, approximately 24 GB each.
GPU environment: PyTorch 2.4.1+cu118, Transformers 4.43.3,
Accelerate 0.33.0, BF16 inference.

| Test | Observed result |
|---|---|
| Two-GPU model loading | PASS |
| Single-GPU vs two-GPU full-prefill smoke test | Restricted branch and sequence probabilities matched |
| Full vs chunked short-prompt inference | Restricted branch probabilities matched; sequence probability differences observed |
| Synthetic 31,883-token chunked inference | PASS |
| Short-prompt activation extraction | Full/chunked activations passed tested numerical tolerances |
| Long-prompt activation extraction | 7/7 requested layers extracted |
| Synthetic SAE activation extraction | 64/64 |
| Internal connected-component split | 58 training / 6 validation; zero tested participant and prompt-hash overlaps |
| Small SAE training and checkpoint | PASS |
| Feature Validation baseline | 16/16 |
| Zero-strength additive steering | 4/4; zero probability delta |
| Non-zero additive steering | 4/4; non-zero probability change observed in one context |
| Independent two-GPU pair data sharding | 8 + 8 successful rows |
| Result merge | 16 unique rows; zero missing or duplicate contexts |
| Serial vs merged baseline | Maximum tested probability difference 0 |
| Merged baseline zero-strength steering | 4/4; maximum tested difference 0 |

The small SAE was a technical smoke test rather than a
scientifically optimized dictionary. The non-zero intervention
demonstrates that the intervention path can alter model behavior;
it does not establish a semantic or cognitive interpretation
of the selected feature.

### Development dataset checks

- Filtered SAE Training: 12,490 contexts.
- Filtered Feature Discovery: 7,281 contexts.
- Filtered Feature Validation: 5,792 contexts.
- Filtered pilot: 358 contexts, consisting of 212 SAE Training
  and 146 Feature Discovery contexts.
- All 32 removals from the previous 390-context pilot were
  accounted for by the recorded development cross-split manifest.
- Zero context-ID overlap with the checked exclusion manifests
  in the three final filtered development files.
- Instruction arm ordering: 7,281/7,281 Feature Discovery
  and 5,792/5,792 Feature Validation contexts matched.
- The SAE Training owner separately reported 12,490/12,490
  matching instruction arm orderings.

These are structural checks against the available manifests,
not a new independent audit of the entire source corpus.

### Remaining validation before the final experiment

- Final Steering Evaluation instruction arm-order verification.
- Repeat the eligible actual long-context inference with the
  final integrated code; an earlier two-GPU run succeeded.
- Full real-data activation extraction and SAE training.
- Full execution of the owner-specific experiment runners.
- Feature discovery, confirmatory validation, and frozen
  matched-control steering.
- Integration and validation of the planned follow-up steering
  and cognitive-model revision.
- Full behavioral evaluation and cognitive-model fitting.

No full scientific experiment or final held-out inference is
claimed as completed by this integration validation.
