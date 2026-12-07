# Wilson Horizon preprocessing artifacts

## Reproduce

From the `bandit_activation_steering` directory (existing cache is reused):

```bash
export HF_HOME="$PWD/.hf_cache"
export HF_HUB_OFFLINE=1
.venv/bin/python preprocess_horizon_task.py --out artifacts/horizon_preprocessing
.venv/bin/python build_horizon_analysis.py
.venv/bin/python -m unittest test_preprocess_horizon_task.py -v
```

The original structured Wilson parquet files were used only for an audit; the Psych-201 dataset itself was not re-downloaded. The split is provisional and grouped conservatively by raw numeric participant label across experiments.

## Files

- `wilson_raw_transcripts.jsonl`: verbatim source text and provenance fields.
- `horizon_trials.parquet`: one observed trial per row; histories are pre-choice.
- `horizon_first_free_choices.csv`: one trial-5 record per complete game, with behavioral proxies.
- `horizon_prompts.jsonl`: exact transcript-prefix and game-local prompt variants; target is external metadata.
- `horizon_prompts_compact.parquet`: prompt keys, offsets and metadata without repeated prefix text.
- `build_compact_prompts.py`, `reconstruct_horizon_prompt.py`: compact generation and per-prompt reconstruction.
- `test_compact_prompts.py`: compact index, Unicode offsets and guarded full-text comparison tests.
- `prompt_storage_comparison.json`, `split_distribution.csv`, `final_data_validation_report.md`, `unit_test_results.txt`: Step 5.1 results.
- `dataset_splits.csv`, `dataset_summary.json`: provisional participant-grouped split and counts.
- `human_behavior_summary.csv`, `human_behavior_plots.png`: descriptive human-data checks.
- `experiment_crosswalk.md`, `preprocessing_report.md`, `sample_parsed_cases.md`: provenance, interpretation and examples.
- `parsing_errors.csv`: any parse failures (expected empty).

No Minitaur, activation extraction, SAE, steering, or cognitive model fitting is included.

To rebuild the compact index without replacing the expanded JSONL:

```bash
.venv/bin/python artifacts/horizon_preprocessing/build_compact_prompts.py
```

To restore one prefix (the prompt ID is `transcript_id::game-N::trial-N`):

```bash
.venv/bin/python artifacts/horizon_preprocessing/reconstruct_horizon_prompt.py --prompt-id 'wilson2014humans::wilson2014humans/exp1.csv::0::game-1::trial-5'
```
