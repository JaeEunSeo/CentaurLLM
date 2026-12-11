# Phase 2.5 Compliance Matrix

**Reviewed integration baseline:** `c580b07cd6239031815762eac468ddad6e47fb89`
**Branch/worktree:** `review/pr11-pr12-integration` / `/Users/thed.w/Documents/ChatGPT/LLM Final project/centaur_review_pr11_pr12`
**Final source commit:** recorded in `PHASE2_5_CORRECTIVE_REVIEW.md` after local commit.

## Matched-control p-value correction

| Requirement | Result | Evidence |
|---|---|---|
| Trace old `control_rank_test()` use | PASS | At `c580b07`, `src/centaur_pipeline/behavior.py:144-150` computed `(1 + controls >= target)/(n + 1)`, returned `p_value`, and defined `beats_all` as `p=.05` for 19 controls. `scripts/select_strength.py:79` used `beats_all` to select strength. `scripts/analyze_exploration_effect.py:81-82,112-113` exposed `supports_hypothesis` from the rank result. `docs/METHODOLOGY.md:51` called it “chance probability 1/20 = 0.05” and described Final as rank tests/support. This was an inferential use, not a display-only value. |
| Remove inferential p-value and significance language for deterministic controls | PASS | Current `src/centaur_pipeline/behavior.py:192-217` exposes descriptive counts, fraction, average-tie rank, percentile, and control distribution; no p-value. `scripts/select_strength.py:165-175` uses a named descriptive criterion. `scripts/analyze_exploration_effect.py:77-83` emits `descriptive_criteria_met`. `docs/METHODOLOGY.md:51` states deterministic matches are not exchangeable and assigns no p-value/null-sampling interpretation. |
| Preserve matching algorithm and number of controls | PASS | Control-selection logic and 19 feature controls/19 direction controls unchanged; current `scripts/select_strength.py:29,159-169` and existing control tests confirm 0–18 indices. |
| Preserve target/control effects and descriptive rank fields | PASS | Each caller retains target signed effect and signed control effects; `scripts/select_strength.py:155-165`, `scripts/analyze_exploration_effect.py:62-77`. Summary fields are in `behavior.py:210-217`. |
| Avoid introducing another test | PASS | No replacement null test or inferential statistic was added. |

## Final-split frozen configuration: synthetic-only checks

| Independent review case | Result | Code and test evidence |
|---|---|---|
| 1. Omit frozen discovery file on Final | PASS | `scripts/evaluate_steering.py:205-212,378-402`; `SteeringSplitTests.test_final_configuration_is_required_and_manual_targets_are_refused`. |
| 2. Manual feature ID on Final | PASS | `evaluate_steering.py:205-210`; same test rejects `--features`. |
| 3. Change frozen strength | PASS | `evaluate_steering.py:215-223`; `SteeringSplitTests.test_final_frozen_configuration_rejects_every_override_and_bad_provenance` rejects a changed value. An explicit restatement of the identical frozen value does not alter the configuration. |
| 4. Change steering mode | PASS | Runtime setting equality at `evaluate_steering.py:196-201`; synthetic test changes `mode`. |
| 5. Change reference/configuration | PASS | Runtime comparison and override checks at `evaluate_steering.py:188-201,215-223`; synthetic test changes reference, layer, token position, and prompt variant. |
| 6. SAE checkpoint hash mismatch | PASS | Runtime SHA comparison at `evaluate_steering.py:392-402`; synthetic test changes `sae_checkpoint_sha256`. |
| 7. Discovery/control provenance mismatch | PASS | `evaluate_steering.py:93-118,226-231,440-445` binds controls to targets/checkpoint/frozen file and to the frozen validation decision; `SteeringSplitTests.test_final_control_file_must_match_frozen_discovery_and_validation_fingerprint`. |
| 8. Control fingerprint mismatch | PASS | `evaluate_steering.py:99-102`; `SteeringSplitTests.test_control_run_rejects_tampered_control_file_fingerprint`. |
| 9. Dataset/split provenance mismatch | PASS | `scripts/select_strength.py:32-51,54-119` verifies a Feature Validation baseline manifest, dataset SHA, split filter, filtered-ID/split fingerprint, and all 39 steering-run manifests; Final checks exact contexts SHA and runtime split at `evaluate_steering.py:388-402,422-435`. Tests: `SelectionTests.test_validation_baseline_manifest_binds_dataset_split_and_filtered_ids`, `SelectionTests.test_frozen_configuration_requires_complete_identical_validation_run_set`, and final context-hash mismatch subtest. |
| 10. Configuration not selected on Feature Validation | PASS | `select_strength.py:99-119,205-220` only records a frozen configuration for a passing selected level; `evaluate_steering.py:171-195` requires the selected decision, 39 unique run-manifest fingerprints, control fingerprint, and 19 fixed direction seeds. Tested with missing, incomplete, duplicate, unselected, and stale-fingerprint synthetic decisions. |

No Final data or behavior was loaded. These are pure synthetic fixture/unit checks; they establish refusal paths, not a real Final evaluation.

## First-label bias and identifiability

| Requirement | Result | Evidence |
|---|---|---|
| Verify arm A is the first label in instruction text | PASS—synthetic | `src/centaur_pipeline/label_order.py:5-41` recognizes one explicit label pair before `Game 1.` and checks it against source arm identity. `scripts/validate_arm_label_order.py:14-49` creates a hash-bound aggregate report. |
| Bind original labels and fit rows | PASS—synthetic | `scripts/fit_wilson_model.py:56-83` validates report fingerprint/source SHA/split, joins by unique prompt ID, checks both original labels, then rechecks each prompt before fit. |
| Non-A/B labels | PASS | `ArmLabelOrderTests.test_valid_a_b_and_non_a_b_order_before_game_one`; `WilsonFitValidationTests.test_non_ab_arm_labels_are_supported_when_prompt_order_matches`. |
| Reversed, missing, ambiguous, mismatch | PASS | `ArmLabelOrderTests.test_reversed_missing_ambiguous_and_mismatched_labels_fail_closed`; label-order report status must be `PASS` or fitting stops. |
| Distinguish optimizer failure from nonidentifiability | PASS—synthetic | `src/centaur_pipeline/cognitive.py:58-62,68-108,120-135`; `WilsonFitValidationTests.test_optimizer_failure_is_distinct_from_unidentifiability`. |
| Information bonus, scale, bias identifiability | PASS—synthetic | Design-rank/scale checks at `cognitive.py:50-62`; reduced composite design at `68-108`; tests `test_equal_information_group_reports_alpha_as_not_identifiable`, `test_information_bonus_requires_independent_covariate_variation`, and `test_non_finite_covariates_are_rejected_and_degenerate_design_is_reported`. Constant reward can retain identifiable coefficient/scale ratios; the whole model is not automatically rejected. |
| `side_bias` downstream schema | NOT APPLICABLE | Search of `scripts/`, `src/`, `tests/`, and `docs/` found no `side_bias` consumer. Existing JSON keys including `alpha_information_bonus`, `sigma_decision_noise_scale`, and `first_label_bias` remain; the output describes `first_label_bias` as a prompt-order term, not spatial side bias. |
| Actual Final prompt syntax | NOT RUN by instruction | No Final context or behavior data was read. See the separate structural-only command in `PHASE3_GPU_SMOKE_COMMANDS.md`; it is not part of GPU gates and requires separate data-governance authorization. |

## Participant-level bootstrap audit

| Requirement | Result | Evidence |
|---|---|---|
| Participant cluster is resampling unit | PASS | `src/centaur_pipeline/behavior.py:165-180` samples `participant_group_id`; all rows for each sampled group and both horizons are collected together. |
| Baseline/steering pairing | PASS | `behavior.py:93-136` joins by unique prompt ID, rejects duplicates and missing rows in either direction, and checks participant group, horizon, split, and finite probabilities. |
| Horizon and condition | PASS | `OUTCOME_SPECS` separates information conditions; `behavior.py:99-135` selects the outcome condition and validates both horizons per participant group. |
| Horizon contrast | PASS | `behavior.py:138-146` computes context-weighted mean change at horizon 6 minus horizon 1. |
| Missing context policy | PASS | Missing outcome-condition context on either side fails closed; duplicate IDs, missing probabilities, or a participant with one horizon fail. Non-outcome-condition rows are filtered by the predefined outcome specification. |
| Weighting/estimand | PASS with stated interpretation | Point estimate is context-weighted within horizon; bootstrap resamples participant groups, preserving clusters while retaining each group's observed context count. It is not equal-participant weighting. The estimand is explicitly named at `behavior.py:144-146`. |
| Seed and interval | PASS | NumPy generator with recorded seed (default 42), percentile CI at requested alpha, default 2,000 resamples; reported at `behavior.py:165-180`. |
| Limits | DOCUMENTED | Few participant groups can make a cluster CI unstable/narrow; unequal group sizes imply a context-weighted estimand. No new analysis method was introduced. |

## Pilot helper fixture

**PASS, 4/4.** The integration checkout lacks the ignored/local-only CSV, but the exact source fixture exists in the original repository at `/Users/thed.w/Documents/ChatGPT/LLM Final project/bandit_activation_steering/artifacts/minitaur_baseline/`. The repository README describes a preserved 400-row, seed-42 pilot; the two CSVs contain only `feature_discovery` and `sae_training` rows, and `is_exact_test_provenance_transcript` is false for all rows. The fixture is development data, not a Final holdout. No standalone external governance approval record was present, so this status is based on repository documentation and split/provenance metadata.

For the helper run, copies of the two CSV fixtures and `test_prompt_variants.py` were placed in a temporary directory, with the original tokenizer JSON referenced read-only by symlink. No original file was edited. Expected schema includes stable `unique_prompt_id`, split/group metadata, full/game-local/instruction-preserving prompt columns, original arm labels and target, candidates, and prompt-boundary metadata. The four existing test methods checked row/split identity, instruction boundary, response boundary/arm mapping, and tokenizer round trips. Temporary copies were removed after logging; the local source fixture remains unchanged.

## Gate plan

`PHASE3_GPU_SMOKE_COMMANDS.md` replaces the broader Phase 2 GPU plan for this next step. It supplies exact commands, non-protected inputs, new output paths, tolerances, pass/stop rules, and Gates A–E. Final and production evaluation are excluded; the separate label-order audit command is not a GPU gate. Passing the gates does not launch a study.
