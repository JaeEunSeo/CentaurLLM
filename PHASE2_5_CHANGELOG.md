# Phase 2.5 Changelog

## Corrective revisions

- Removed matched-control p-values and significance claims. Deterministic nearest-feature controls remain the existing 19 controls; output retains target effects, each control effect, control distribution, outperformed count/fraction, average-tie rank, and percentile.
- Corrected `select_strength` and Final-analysis output to use explicit descriptive criteria. Strength selection remains on Feature Validation and the existing matching/seeds are unchanged.
- Made Final evaluation require a frozen discovery file, frozen Feature Validation decision, matching execution settings, and matching dataset/checkpoint/discovery/control provenance. Manual feature IDs and differing strength/config overrides are rejected.
- Required unique fingerprints for all 39 validation run manifests and a signed baseline manifest with filtered-ID/split provenance.
- Added prompt-structure validation for `first_label_bias`; the fitter fails closed on missing, reversed, ambiguous, mismatched, or row/context-label-inconsistent mappings. Non-A/B labels are supported when explicit prompt text maps them to source arm identities.
- Retained identifiable coefficient/scale ratios for degenerate reward designs; report optimizer failure separately from parameter nonidentifiability.
- Audited participant-cluster bootstrap behavior; added symmetric missing/duplicate pairing, group/horizon, finite-value, and reproducibility checks. The estimator remains context-weighted with participant-group resampling.
- Located and ran the existing pilot prompt helper test using an isolated temporary copy of the documented non-Final fixture; 4/4 passed.
- Added a software/hardware-only GPU smoke plan with capacity-gated single-GPU testing and explicit no-offload/OOM stop rules.
- Added synthetic tests for each critical fail-closed path and new mutation cases; no existing test was removed or weakened.

## Preserved constraints

- Branch remains `review/pr11-pr12-integration`; changes and local commits are confined to the integration worktree.
- No main merge, remote push, original repository edit, PR source-branch edit, Final data access, GPU run, or production experiment occurred.
- Participant split logic and seed 42 were preserved. Original data, checkpoints, and experiment outputs remain untouched.
