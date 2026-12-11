# CentaurLLM Phase 2 Integration Report

**Date:** 2026-12-11 (Asia/Seoul)
**Verdict:** **READY FOR GPU VALIDATION**

## Scope and safety

Phase 2 was performed in the isolated worktree at:

`/Users/thed.w/Documents/ChatGPT/LLM Final project/centaur_review_pr11_pr12`

The worktree branch is `review/pr11-pr12-integration`. The source working tree remained on `multi-gpu-sharding` at `b5c79b9adfde7e5b72fdb9f02ae788b55cd1fb14`; its pre-existing untracked artifacts were left untouched. No PR branch was modified, nothing was pushed, and the integration branch was not merged into `main`.

No Minitaur weights, participant data, Final Steering Evaluation behavior, or full experiment were loaded or run. Participant assignments and seed 42 were not changed. GPU validation remains outstanding.

## Commits used

| Ref | Commit |
|---|---|
| `origin/main` baseline | `c0bb277ffdab4b92fb6397cb8a154d06e8e48120` |
| `origin/pr/11` | `fc6fae611e688d6d86f1b0dda6cbc0e0cbcd6a04` |
| `origin/pr/12` | `57c496f299e1eabdb596f071a148175aec13f4dc` |
| Integration worktree HEAD after the two local merge commits | `c580b07cd6239031815762eac468ddad6e47fb89` |

The three requested objects were present and `git cat-file -e <sha>^{commit}` succeeded for each. No extra fetch was needed.

## Work performed

PR #11 and PR #12 were independently checked in detached worktrees, then merged locally into the integration branch. The combined pre-revision suite passed. The following revisions were then made:

- The initial Phase 2 version added a descriptive average-tie rank but retained a one-sided p-value. Phase 2.5 removes that p-value because deterministic matches are not exchangeable; see the correction addendum below. Non-finite effects are rejected.
- Frozen feature files are checked against their content fingerprint before matched-control construction or steering target selection. Steering verifies unique validated IDs and requires a valid `expected_direction` for every selected feature.
- Matched-control records are fingerprint-checked before use, and target IDs, checkpoint identity, set size, and non-reuse constraints are verified.
- Wilson-fit identifiability now checks whether the information covariate adds independent design rank after reward and intercept terms. Reward differences must vary to anchor the logistic scale. The result reports `first_label_bias_identifiable`, and an unfitted or unidentifiable bias remains null rather than being reported as zero.
- Unit tests now cover rank reporting, fingerprint tampering, feature direction validation, dependent covariates, and finite-value guard messages. The mutation runner includes these relevant suites and new targeted mutants.
- Existing PR #11 tests for `clamp_floor`, per-row norm-matched random-direction controls, seeds, and manifests passed without code changes.

No pre-existing tests were removed or relaxed.

## Validation results

Commands ran in Conda environment `centaur-integration`.

| Stage | Result |
|---|---|
| main baseline: compileall + `unittest discover -s tests -v` | **PASS**, 63 tests |
| main helper suite: `test_choice_probability`, `test_prompt_variants`, `test_result_storage` | **PARTIAL**: 5 tests passed; `test_prompt_variants.setUpClass` errored because `artifacts/minitaur_baseline/pilot_contexts.csv` is absent from this checkout |
| PR #11 alone: compileall + full `tests/` suite | **PASS**, 91 tests |
| PR #12 alone: compileall + full `tests/` suite | **PASS**, 64 tests |
| PR #11 + PR #12 before revision: full `tests/` suite + existing mutation check | **PASS**, 92 tests |
| revised integration: compileall + full `tests/` suite | **PASS**, 93 tests |
| revised integration: `git diff --check` | **PASS** |
| revised integration: `tests/mutation_check.py` | **PASS**, 19/19 mutants killed; unmutated baseline passed |

The missing pilot CSV is a local data fixture limitation documented by the repository. That one data-dependent helper setup was not counted as a passing test. It does not affect the 93-test synthetic/local suite result.

## Changed files

- `scripts/evaluate_steering.py`
- `scripts/fit_wilson_model.py`
- `scripts/select_matched_controls.py`
- `src/centaur_pipeline/behavior.py`
- `src/centaur_pipeline/cognitive.py`
- `src/centaur_pipeline/controls.py`
- `tests/mutation_check.py`
- `tests/test_controls.py`
- `tests/test_pipeline_synthetic.py`
- `tests/test_strength_selection.py`
- `PHASE2_INTEGRATION_REPORT.md`
- `PHASE2_TEST_RESULTS.txt`
- `PHASE2_MUTATION_RESULTS.txt`
- `PHASE2_CHANGELOG.md`
- `PHASE3_GPU_VALIDATION_PLAN.md`

## Remaining issues and next gate

There are no known failing code tests in the revised local suite. The local-only pilot-context helper test needs its expected private CSV to run. The pinned model/GPU path, real activation and SAE pipeline, frozen-feature handoff, and end-to-end execution still require validation on the approved GPU host. Follow `PHASE3_GPU_VALIDATION_PLAN.md`; this verdict authorizes starting that validation stage and does not claim GPU or scientific-effect validation has passed.

## Phase 2.5 independent-review correction

The matched-control p-value sentence in the original Phase 2 report is superseded. Nearest-feature matches are deterministic and are not treated as exchangeable null draws; final reports contain descriptive ranks, percentiles, counts/fractions, and the full control-effect distribution only. The Phase 2.5 review found the pilot fixture in the original local repository: a copy of its approved development fixture was used without changing the source file, and the existing helper test passed 4/4. The completed correction, evidence, and final local commit are documented in `PHASE2_5_CORRECTIVE_REVIEW.md`.
