# Dataset and Split Contract

## Source

Primary dataset is the locally downloaded Psych-201 Wilson et al. Horizon Task extraction. Local raw transcripts and participant-level derived files are not part of this public repository. See `artifacts/horizon_preprocessing/README.md` and `references.md` for local data provenance and reconstruction notes.

## Existing data

The previously validated counts (225 transcripts, 40,245 games, 301,845 trials, and 40,245 first free choices) are user-reported prior validation, not recomputed in this code-only public snapshot. The exact-context exclusion manifest is local and must be applied before downstream use. Never alter the established seed-42 participant split without a documented new version and explicit analysis plan.

## Split names

- SAE Training: fit representation dictionary only.
- Feature Discovery: exploratory feature-outcome associations.
- Feature Validation: confirm candidate feature associations.
- Final Steering Evaluation: untouched paired intervention evaluation.
- Psych-101 test provenance: protected holdout; never use for SAE training or feature discovery.

Participant grouping is conservative and provisional across experiments. Keep group IDs intact. Check experiment × horizon × information condition counts after duplicate exclusions. The current split's experiment imbalance means a grouped stratified redesign or experiment-balanced training sampler should be considered before SAE training; do not silently resample the final evaluation set.

## Local input requirements

`scripts/build_full_contexts.py` requires `artifacts/horizon_preprocessing/horizon_prompts_compact.parquet` and `wilson_raw_transcripts.jsonl`. Generated context CSVs contain human-subject text and are ignored by Git. Run only within approved storage and compute environments.
