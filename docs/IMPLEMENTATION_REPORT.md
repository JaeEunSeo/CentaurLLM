# Implementation Report

## Implemented in repository

- Existing Step 1–6.1 source scripts and code-only preprocessing/evaluator utilities retained.
- Pipeline modules for baseline analysis, activation capture, SAE training, dictionary export, feature association discovery, steering hooks, paired behavior summaries, Wilson-style model fitting, and run provenance retained.
- Added `scripts/evaluate_steering.py` for paired, frozen-model feature interventions against matching baseline rows.
- Added `scripts/evaluate_behavior.py` for held-out paired baseline/intervention accuracy, NLL, condition effects, and participant-group bootstrap summaries.
- Implemented leakage-safe SAE internal splitting in `src/centaur_pipeline/data_split.py` and `scripts/split_sae_train_validation.py`: participant groups and exact prompt hashes from all three prompt variants form indivisible connected components; missing prompt metadata fails closed unless explicit legacy mode is requested. The split report includes component sizes, realized validation fraction, and group/prompt overlap checks.
- Extended activation metadata and shard assembly for multiple named splits; added `scripts/build_feature_metadata.py` to join baseline probabilities/outcomes to activation metadata by unique prompt ID without copying prompt text, and enabled `.pt` tensors as `discover_features.py` input.
- Corrected feature-association p-values to use Pearson correlation and added participant-cluster bootstrap intervals for discovery-selected candidates.
- Added research, methodology, dataset, GPU, artifact, roadmap, validation, and handoff documentation.

## Not implemented/verified as empirical work

No Minitaur model weights were downloaded or loaded in this implementation session. No human data was republished. No real activations, SAE dictionary, selected exploration feature, steering effect, or cognitive-model result was generated. CUDA server behavior, full-length prompt memory, SAE scale, and actual model intervention hooks remain GPU_TEST_REQUIRED.

## Known implementation risks

- Existing split has reported experiment imbalance; decide whether to use experiment-balanced sampling for SAE fitting before training while preserving participant groups and final evaluation.
- Feature discovery uses simple linear nuisance residualization and Pearson correlation; preregister outcome families and validation correction before substantive inference.
- Transcripts have no side position, so the Wilson model fits `first_label_bias` (bias toward arm A, the label named first in the instructions) instead of a side bias. Arm A is the first-named label in every row of SAE Training (12,490), Feature Discovery (7,281) and Feature Validation (5,792), with no missing, ambiguous or mismatched rows; Final Steering Evaluation is checked separately before the main run.
- The token-level hook has synthetic/tiny-model coverage requirements and needs a matching frozen SAE checkpoint for a GPU smoke run.
- Checkpoint file loading uses PyTorch serialization and assumes trusted local artifacts.

## Repository snapshot

Initial upload is explicitly a development snapshot. See `VALIDATION_STATUS.md` and Git history for actual tests and remaining checks.

## Local validation performed

- `python -m compileall -q src scripts artifacts/minitaur_baseline artifacts/horizon_preprocessing tests` — passed.
- `python -m unittest discover -s tests -v` — 12 passed, including the tiny synthetic causal LM, SAE, steering hook, data join, and synthetic cognitive recovery.
- `PYTHONPATH=artifacts/minitaur_baseline python -m unittest test_choice_probability test_prompt_variants test_result_storage -v` — 10 passed.
- The data-backed Step 5 test could not read the existing dataless Parquet placeholder (`PyArrow: Error creating dataset; Operation timed out`). It is not counted as a pass.
- No Minitaur or CUDA experiment was run.
