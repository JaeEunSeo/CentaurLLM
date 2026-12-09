# Validation Status

Last updated: 2026-12-07.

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
