# Phase 3 — Final GPU Validation Report

Date: 2026-12-11

## Validated Source

- Source commit: d3055fb731bc69035e2765a9c13b4de4d30c8aaf
- Validated HEAD: 74f8d64b394a1bf8c7e70f33c5821d33a6b9ae97
- Base main: c0bb277ffdab4b92fb6397cb8a154d06e8e48120
- Integration branch: review/pr11-pr12-integration

## Environment

- Model: marcelbinz/Llama-3.1-Minitaur-8B
- Model revision: 7e784a8933931f4e8a6954aa0d8dae5f5b0b764d
- GPU: NVIDIA RTX 3090 x 4
- Model sharding: two GPUs per process
- Parallel inference: two independent processes
- Dtype: bfloat16
- Prefill: chunked, chunk size 512
- Steering layer: 12
- Token position: opening_delimiter
- Prompt variant: full_prefix

## Regression Tests

- Local unit tests: 111/111 PASS
- GPU-server unit tests: 111/111 PASS
- Local mutation tests: 22/22 mutants killed
- GPU-server mutation tests: 22/22 mutants killed
- Python compileall: PASS
- Git diff check: PASS

## Corrective GPU Steering Validation

All six steering conditions completed successfully.

| Condition | Completed | Result |
|---|---:|---|
| Add zero | 16/16 | PASS |
| Clamp zero | 16/16 | PASS |
| Add positive | 16/16 | PASS |
| Clamp positive | 16/16 | PASS |
| Matched feature | 16/16 | PASS |
| Random direction | 16/16 | PASS |

Total: 96/96 successful inferences.

All candidate token metadata matched the paired baseline.

Both zero-strength conditions exactly reproduced baseline
branch probabilities, sequence probabilities, and zero
residual intervention norms.

## Random Direction Norm Matching

| Metric | Before correction | After correction |
|---|---:|---:|
| Maximum absolute error | 7.708811e-4 | 7.323455e-6 |
| Mean absolute error | 7.214873e-4 | 1.535358e-6 |
| Maximum relative error | 66.1655% | 0.6136% |
| Absolute tolerance | 1e-4 | 1e-4 |

Result: PASS.

The maximum absolute norm error decreased by approximately
99.05%, without relaxing the existing acceptance threshold.

Detailed numerical results:
PHASE3_FINAL_GPU_VALIDATION_RESULTS.json

## Previously Validated Components

- Multi-GPU model sharding
- Parallel baseline inference
- Long-prefix chunked inference without OOM
- FP32 full/chunked prefill equivalence
- Activation extraction and assembly
- Leakage-safe SAE internal partitioning
- Synthetic SAE training and checkpoint integrity
- Matched feature control generation
- Cognitive model regression tests

## Remaining Scientific Limitations

1. BF16 full/chunked prefill numerical equivalence did not pass
   the original strict tolerance.
2. SAE feature-level alignment between activation extraction
   and steering-time scoring remains unverified.
3. Quantization may distort the realized random direction,
   even when its realized residual norm is matched.
4. Absolute norm tolerance does not guarantee sufficient
   relative accuracy for every possible intervention strength.
5. The corrective GPU validation used fresh synthetic contexts
   and a synthetic-data SAE checkpoint. It does not establish
   scientific effectiveness on real human behavioral data.
6. Production experiments require separate scientific approval.

## Data Governance

- No Final Steering Evaluation data was accessed during
  the corrective GPU validation.
- Existing datasets, checkpoints, and previous validation
  artifacts were preserved.
- No production scientific experiments were performed.

## Final Recommendation

Code integration: READY FOR MERGE REVIEW.

Scientific production experiments: NOT YET APPROVED.

The remaining scientific limitations must be acknowledged
by the team before production evaluation.
