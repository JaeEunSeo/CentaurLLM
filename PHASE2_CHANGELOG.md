# Phase 2 Changelog

## Integration

- Created isolated branch `review/pr11-pr12-integration` at main commit `c0bb277ffdab4b92fb6397cb8a154d06e8e48120`.
- Merged PR #11 (`fc6fae611e688d6d86f1b0dda6cbc0e0cbcd6a04`) and PR #12 (`57c496f299e1eabdb596f071a148175aec13f4dc`) locally. Integration HEAD before the Phase 2 revisions is `c580b07cd6239031815762eac468ddad6e47fb89`.
- No push, main merge, source-branch edit, or source working-tree edit was performed.

## Code revisions

- Phase 2 initially retained a one-sided matched-control p-value. Phase 2.5 removes it: deterministic nearest-feature controls are not justified as exchangeable null samples, regardless of tie handling.
- Added finite-value guards for target/control effect values.
- Added frozen-feature content-fingerprint validation at control construction and steering selection.
- Added matched-control file fingerprint validation and stricter feature-set checks at steering time.
- Added validated-feature uniqueness and direction checks for `--frozen` steering selection.
- Replaced the Wilson information-bonus nonzero check with a design-rank check conditional on reward and intercept columns.
- Require varying reward differences to anchor the free logistic scale and expose first-label-bias identifiability in fit output.
- Added regression and mutation coverage for the revised safeguards and rank report.

## Preserved study controls

- Participant splits and assignment were not changed.
- Seed 42 was not changed.
- `clamp_floor` behavior, random-direction control construction, and control seeds were validated by existing tests and retained.
- Final holdout behavior was not inspected and no model experiment was run.

## Phase 2.5 correction

The original Phase 2 wording above records the implementation at that time; its p-value treatment did not satisfy the review requirement. The final code now exposes descriptive outperformance fractions/counts, average-tie ranks and percentiles, plus the complete control-effect distribution. It emits no matched-control p-value or significance claim. See `PHASE2_5_CORRECTIVE_REVIEW.md` and `PHASE2_5_CHANGELOG.md` for the final audit.
