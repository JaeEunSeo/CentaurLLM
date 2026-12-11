# Phase 3 GPU Validation Plan

This plan is for the approved GPU host and private data location. Phase 2 did not load Minitaur weights, read Final Steering Evaluation behavior, or run a model experiment.

## Gate 0 — Host and environment

1. Use the isolated integration revision `c580b07cd6239031815762eac468ddad6e47fb89` plus the Phase 2 worktree changes. Transfer code through the approved internal route; do not push this branch as part of this plan.
2. Record OS, GPU models and memory, driver, CUDA runtime, Python, PyTorch, Transformers, and a full package lock. Confirm the pinned model revision is `7e784a8933931f4e8a6954aa0d8dae5f5b0b764d` and that model access is authorized.
3. Keep all prompts, participant data, activations, checkpoints, and outputs in approved private storage. Use fresh output directories with manifests.
4. Run compileall and the CPU synthetic suite before model loading. **Gate:** no environment or local suite failure.

## Gate 1 — Model and short non-protected smoke

1. Load the pinned model locally with the planned two-GPU BF16 sharding and record peak allocated/reserved memory per device.
2. Run the documented short baseline smoke using only approved SAE Training contexts. Keep tokenization, prompt variant, prefill mode, shard settings, and input hashes in the manifest.
3. Run the long-context memory smoke only with a newly created non-protected SAE Training context of approximately 31,887 tokens. Compare full and chunked activation extraction on the same non-protected rows.
4. **Gate:** model identity/revision verified, no offload, matched manifest settings, no failed contexts, bounded full/chunked difference, and peak memory fits the target host with headroom.

## Gate 2 — SAE Training and intervention plumbing

1. Extract and assemble SAE Training activations with prompt metadata, using the existing split contract and seed 42. Confirm component and participant-group separation; do not change the outer participant split.
2. Run the leakage-safe internal SAE train/validation split, then train a small plumbing-check SAE with fresh outputs. Record checkpoint and activation hashes.
3. Run the matching Feature Validation baseline and check a fired feature with zero-strength and small nonzero steering. Exercise `clamp_floor`, matched-feature control, and random-direction control on Feature Validation only; verify zero strength reproduces baseline row by row and each random direction has the target's per-row residual-change norm.
4. **Gate:** provenance fingerprints validate; no feature metadata or checkpoint mismatch; dtype, hook, row matching, and control checks pass. Keep this smoke SAE distinct from any production SAE.

## Gate 3 — Prespecified production pipeline

1. Follow the existing order: baseline → prompt-only activations → SAE → dictionary → discovery/validation → frozen feature selection → paired steering → behavioral summary → cognitive fit.
2. Preserve existing participant assignments, seed 42, model revision, feature-selection rules, and prompt contracts. Keep discovery, validation, and final holdout files separate.
3. Before steering, validate the frozen-file fingerprint, selected IDs, expected directions, checkpoint hash, and control-file fingerprint. Use Feature Validation for settings selection. Create the frozen settings and manifests before accessing final-run artifacts.
4. Use only the approved Final Steering Evaluation contexts after all prior gates and frozen choices are complete. Run the confirmatory target and prespecified matched-feature/random-direction controls once at the frozen settings; do not tune against Final results.
5. **Gate:** all inputs are hash-identified, required controls are complete, failures are accounted for, and the analysis report is generated without changing the frozen settings.

## Gate 4 — Cognitive analysis and handoff

1. Validate reward/information coding, arm A label order, fit target, and group-level covariate design. In equal-information groups, report the information bonus as not identifiable. Report first-label bias only when the design supports it.
2. Record optimizer status, group sizes, input fingerprints, code revision, and uncertainty/limitations. Treat synthetic recovery as a software check, not as evidence of empirical validity.
3. Deliver manifests and summary reports through approved private storage. Do not commit participant rows, prompts, activation tensors, SAE checkpoints, outputs, or credentials.

## Stop conditions

Stop before protected or final evaluation if model revision, tokenizer boundary, data split, manifest, provenance fingerprint, row pairing, feature direction, control completeness, or GPU memory checks fail. Preserve the failed output directory and logs for review; use a new output directory after correction.

## Current status

Local CPU validation: **PASS** (93 unit tests and 19/19 mutation checks).
GPU/model validation: **NOT RUN**.
Participant-data validation: **NOT RUN**.
Final holdout behavior: **NOT ACCESSED**.
