# CentaurLLM — Phase 2.5 Corrective Review

**Verdict: READY FOR GPU VALIDATION**

## Scope and safety

Work continued in the existing integration worktree:

- Repository/worktree: `/Users/thed.w/Documents/ChatGPT/LLM Final project/centaur_review_pr11_pr12`
- Branch: `review/pr11-pr12-integration`
- Integration starting commit: `c580b07cd6239031815762eac468ddad6e47fb89`
- Final source commit: `514e3245784a23ecacaefab983e4c0f9bfffe2fb` (local commit; no push or main merge)
- Conda environment: `centaur-integration`

No edits were made to the original repository, original PR branches, or main. No participant split or seed was changed. No Final data/behavior, GPU, production experiment, model-weight download, or actual steering evaluation was performed. The existing Phase 2 reports remain, with correction addenda where the earlier p-value/helper statements became stale.

## Finding 1 — Matched-control p-value was used inferentially

The independent review was correct. In the Phase 2 starting revision `c580b07`, `src/centaur_pipeline/behavior.py:144-150` computed `p=(1 + number of controls >= target)/(n+1)` and returned `p_value`/`beats_all`; its docstring explicitly said 19 controls beating the target implied `p=.05`. This value affected decisions: `scripts/select_strength.py:79` used `beats_all` to select strength, and `scripts/analyze_exploration_effect.py:81-82,112-113` used `beats_all` in `supports_hypothesis`. `docs/METHODOLOGY.md:51` called it a chance probability and described the Final comparison as rank tests. Conservative tie handling did not address non-exchangeability.

The final code removes the p-value and inferential language for these deterministic matches. `src/centaur_pipeline/behavior.py:192-217` now returns target effect, per-control signed effects at callers, control-effect distribution, outperformed/tied counts, descriptive fraction, average-tie rank, and percentile. `scripts/select_strength.py:155-175` and `scripts/analyze_exploration_effect.py:62-83` use descriptive outputs/criteria only. Existing 19-feature matching and random-direction controls/seeds remain unchanged. No new test was introduced. `docs/METHODOLOGY.md:51` and the Phase 2 correction addenda state the limitation explicitly.

## Finding 2 — Final fail-closed settings

The previous fingerprint checks alone did not stop manual Final invocations. The Final path now requires frozen discovery, outcome, and a content-hash-bound Feature Validation decision; rejects manual `--features`; validates every frozen execution setting against runtime; and checks checkpoint, discovery, controls, dataset, and split provenance. Strength/reference/clamp differences are rejected. A same-value explicit strength restatement is allowed because it does not change the frozen setting.

`select_strength.py:32-51,54-120` requires a signed Feature Validation baseline manifest and a complete, same-config target plus 19 matched-feature plus 19 direction-control run set. The decision binds the successful selected level, dataset and baseline hashes, split-ID fingerprint, SAE checkpoint, discovery file, controls fingerprint, seeds, and 39 unique run-manifest fingerprints. `evaluate_steering.py:160-231,371-445` enforces the decision and control provenance at Final invocation.

All ten requested refusal cases were exercised using synthetic documents/fixtures. Exact tests include `SteeringSplitTests.test_final_configuration_is_required_and_manual_targets_are_refused`, `test_final_frozen_configuration_rejects_every_override_and_bad_provenance`, `test_final_control_file_must_match_frozen_discovery_and_validation_fingerprint`, `test_control_run_rejects_tampered_control_file_fingerprint`, `SelectionTests.test_validation_baseline_manifest_binds_dataset_split_and_filtered_ids`, and `test_frozen_configuration_requires_complete_identical_validation_run_set`. No Final dataset was used.

## Finding 3 — `first_label_bias` and identifiability

`src/centaur_pipeline/label_order.py:5-41` checks exactly one explicit `labeled X and Y` pair in instruction text before the first `Game 1.` marker and compares it with `arm_a_original_label`/`arm_b_original_label`. It supports non-A/B label tokens. Missing, reversed, ambiguous, and mismatched mappings fail closed. `scripts/validate_arm_label_order.py:14-49` writes a hash-bound aggregate report without storing prompt text or row IDs. `scripts/fit_wilson_model.py:56-83` validates that report and source CSV hash, joins fit rows to source contexts, verifies the original labels, rechecks each prompt, and refuses fitting if the check fails.

Synthetic tests cover A/B, non-A/B, reversed/missing/ambiguous/mismatched cases, prompt body text after Game 1, and fitting refusal. `src/centaur_pipeline/cognitive.py:50-135` uses design rank and scale anchoring to distinguish identifiable information bonus, scale, and first-label bias. Degenerate reward designs can retain identifiable coefficient/scale ratios or a fixed predictor instead of rejecting the entire fit. Optimizer failure is returned separately from identifiability. Tests include `WilsonFitValidationTests.test_information_bonus_requires_independent_covariate_variation`, `test_non_finite_covariates_are_rejected_and_degenerate_design_is_reported`, and `test_optimizer_failure_is_distinct_from_unidentifiability`.

Search found no `side_bias` consumer in repository scripts/source/tests/docs. The established JSON keys, including `alpha_information_bonus`, `sigma_decision_noise_scale`, and `first_label_bias`, remain. The latter is explicitly a prompt-order policy term, not spatial side bias.

Actual Final prompt text was not read. The parser was verified on synthetic fixtures only. `PHASE3_GPU_SMOKE_COMMANDS.md` gives the requested separate structural-only Final audit command; it is outside all GPU gates and requires separate authorization. It must pass before interpreting a Final fit's `first_label_bias` as a first-presented-label effect.

## Finding 4 — Participant bootstrap audit

`src/centaur_pipeline/behavior.py:93-180` pairs baseline/steering on unique prompt ID and rejects duplicates, missing contexts in either direction, mismatched group/horizon/split, missing probabilities, empty groups, non-finite values, and groups without both horizons. It analyzes the predefined information condition per outcome. The point estimate is the context-weighted mean change at horizon 6 minus horizon 1. Bootstrap draws sample `participant_group_id`, retaining all that participant's rows and both horizons together. The interval is percentile with the recorded seed (default 42) and 2,000 draws.

The existing estimand and resampling method were retained. New synthetic tests cover symmetric pairing failure, duplicates, group/horizon mismatch, complete cluster resampling, seed reproducibility, and finite-value validation. Unequal group sizes therefore contribute according to their number of contexts; this is context-weighted, not equal-participant weighting. Few participant groups can make a cluster CI unstable or too narrow. These limitations are reported; no replacement statistical method was chosen.

## Finding 5 — Pilot prompt helper

The integration worktree lacks the ignored/local-only `pilot_contexts.csv`, but the exact source files exist in the original repository at:

`/Users/thed.w/Documents/ChatGPT/LLM Final project/bandit_activation_steering/artifacts/minitaur_baseline/`

The repository README documents a preserved 400-row seed-42 pilot and a v2 prompt file made without resampling. Metadata shows only `feature_discovery` (161) and `sae_training` (239) rows; the exact-test-provenance flag is false for all rows. This is a development/non-Final fixture. The repo documents that status; no separate formal governance approval record was present. The helper was run using temporary copies of both CSVs and its original test file plus a read-only symlink to the tokenizer JSON. It passed 4/4. The exact test names and stdout/stderr are in `PHASE2_5_TEST_RESULTS.txt`. Temporary copies were removed; source files were not changed.

## Local validation

- `python -m unittest discover -s tests -v`: **PASS, 108 tests, no skips/errors/failures**.
- Existing `test_prompt_variants.py` helper: **PASS, 4 tests**.
- `python tests/mutation_check.py`: **PASS, 22/22 mutants killed**; unmutated baseline passed.
- `python -m compileall -q src scripts`: **PASS**.
- `git diff --check`: **PASS**.

Logs are captured in `PHASE2_5_TEST_RESULTS.txt` and `PHASE2_5_MUTATION_RESULTS.txt`. After source commit `514e3245784a23ecacaefab983e4c0f9bfffe2fb`, the full 108-test suite passed again from a clean worktree at `0f438cfd416dc59af4243c71bf64b0aec87976f8`; its actual stdout/stderr is appended in the test-results file. A first full run exposed a stale synthetic run-manifest fixture, and early structural tests exposed a spelling-regex error; both were corrected before the final passing run. The initial mutation audit also exposed a non-unique mutation pattern; it was narrowed and rerun successfully. No existing test was removed or weakened.

## Changed files

Source and tests:

- `docs/METHODOLOGY.md`
- `scripts/analyze_exploration_effect.py`
- `scripts/evaluate_steering.py`
- `scripts/fit_wilson_model.py`
- `scripts/select_matched_controls.py`
- `scripts/select_strength.py`
- `scripts/validate_arm_label_order.py`
- `src/centaur_pipeline/behavior.py`
- `src/centaur_pipeline/cognitive.py`
- `src/centaur_pipeline/controls.py`
- `src/centaur_pipeline/label_order.py`
- `src/centaur_pipeline/steering_runs.py`
- `tests/mutation_check.py`
- `tests/test_controls.py`
- `tests/test_exploration_analysis.py`
- `tests/test_label_order.py`
- `tests/test_pipeline_synthetic.py`
- `tests/test_steering_runner.py`
- `tests/test_strength_selection.py`

Reports and plans:

- `PHASE2_INTEGRATION_REPORT.md` (correction addendum)
- `PHASE2_CHANGELOG.md` (correction addendum)
- `PHASE2_TEST_RESULTS.txt` (prior Phase 2 evidence preserved)
- `PHASE2_MUTATION_RESULTS.txt` (prior Phase 2 evidence preserved)
- `PHASE3_GPU_VALIDATION_PLAN.md` (prior plan preserved)
- `PHASE2_5_CORRECTIVE_REVIEW.md`
- `PHASE2_5_COMPLIANCE_MATRIX.md`
- `PHASE2_5_TEST_RESULTS.txt`
- `PHASE2_5_MUTATION_RESULTS.txt`
- `PHASE2_5_CHANGELOG.md`
- `PHASE3_GPU_SMOKE_COMMANDS.md`

## Remaining limits and verdict

There is no measured GPU, model-loading, activation, SAE, or steering result yet. The local checks validate the code and fail-closed behavior only. The actual Final prompt syntax remains unverified until the separately authorized aggregate label audit is run. Matched-feature controls remain descriptive because they are not randomized exchangeable null samples. The bootstrap CI is context-weighted and may be unstable with few participant groups. Cognitive outputs describe a conditional choice policy and are not automatically psychological parameters.

**READY FOR GPU VALIDATION.** Run only Gates A–E in `PHASE3_GPU_SMOKE_COMMANDS.md` using its approved non-protected fixtures. No Final/production evaluation is included, and passing every gate does not launch or authorize the main experiment. The local source commit is `514e3245784a23ecacaefab983e4c0f9bfffe2fb`; the reporting-only follow-up commit changes no source or test code. The post-commit clean-tree regression check passed at reporting commit `0f438cfd416dc59af4243c71bf64b0aec87976f8` (108 tests); the final reporting commit adds only its captured test log and this record.
