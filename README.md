# CentaurLLM: Exploration/Exploitation Representation Pipeline

This repository contains code for a proposed behavioral-representation study of the frozen Minitaur model on Wilson et al.'s Horizon Task. The pipeline is intended to discover SAE features associated with exploration-related choice behavior and test prespecified feature interventions. It is a development repository: no Minitaur inference, real activation extraction, SAE result, steering effect, or final cognitive fit is claimed here.

## Research design

The primary task is the Wilson Horizon Task extracted from Psych-201. The primary behavioral evaluation uses first free choice after forced sampling. More-informative-arm choice in unequal-information conditions and lower-observed-mean choice in equal-information conditions are behavioral measures; neither is a definitive exploration label. Directed and random exploration are interpreted through condition contrasts and theory-based modeling.

The pipeline preserves the prior seed-42 participant-group splits and Minitaur revision. Exact duplicate contexts across splits should be removed using the local exclusion manifest before downstream runs. Split membership and participant data are not in this public code snapshot.

## Repository layout

- `src/centaur_pipeline/`: activation, SAE, dictionary, feature association, steering, behavior, cognitive fitting, provenance utilities.
- `scripts/`: context assembly, baseline analysis, activation shard extraction/assembly, SAE training, dictionary export, feature discovery, steering, paired behavioral analysis, and Wilson model fitting.
- `artifacts/minitaur_baseline/`: prior tokenizer/baseline evaluator and synthetic helper tests.
- `artifacts/horizon_preprocessing/`: code and source references only. Participant data and generated reports remain local.
- `tests/`: CPU synthetic integration tests; no Minitaur weights are loaded.
- `docs/`: proposal, methods, dataset/split contract, setup, artifacts, roadmap, validation, implementation, and team handoff.

## Safe installation and synthetic validation

```bash
python3 -m venv .venv-pipeline
source .venv-pipeline/bin/activate
python -m pip install -r requirements-pipeline.txt
python -m pip install torch
python -m compileall -q src scripts artifacts/minitaur_baseline artifacts/horizon_preprocessing tests
python -m unittest discover -s tests -v
PYTHONPATH=artifacts/minitaur_baseline python -m unittest test_choice_probability test_prompt_variants test_result_storage -v
```

The `tests/` suite uses a tiny synthetic causal LM and synthetic tensors only. Data-backed preprocessing tests require the user's locally hydrated Psych-201 outputs. The current Mac environment's existing `.venv` has a NumPy/BLAS loader issue; a separate `.venv-pipeline` was used for successful CPU synthetic tests. See [`docs/VALIDATION_STATUS.md`](docs/VALIDATION_STATUS.md).

The successful local Python 3.11 CPU test environment is recorded in [`requirements-test-macos-py311.lock`](requirements-test-macos-py311.lock). This platform lock is not the Linux/CUDA model environment lock.

## Research execution order

Read [`docs/TEAM_HANDOFF.md`](docs/TEAM_HANDOFF.md), [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md), and [`docs/ARTIFACT_CONTRACTS.md`](docs/ARTIFACT_CONTRACTS.md) before launching runs. The expected order is baseline → prompt-only activations → SAE → dictionary → discovery/validation → frozen feature selection → paired steering → behavioral summary → cognitive fitting. GPU-specific instructions are in [`docs/GPU_SETUP.md`](docs/GPU_SETUP.md).

Baseline scoring reports both first-branch restricted choice probability and normalized full-sequence probability. These are project-defined metrics, distinct from the official Centaur completion-loss evaluation. Activation and result files contain participant-linked or model-internal data; keep them in approved private storage. Do not commit participant data, transcripts, prompts, split tables, pilot contexts, weights, tensors, checkpoints, caches, environment files, or secrets.

## Model and reproducibility

- Model: `marcelbinz/Llama-3.1-Minitaur-8B`
- Revision: `7e784a8933931f4e8a6954aa0d8dae5f5b0b764d`
- Seed: 42 (existing task split/analysis default; do not silently change)
- Run manifests: include configuration and input fingerprints; resumptions reject incompatible manifests.

Gated model access must be obtained through the user's Hugging Face account. No credentials are stored here. Actual model loading and all GPU-scale work are marked `GPU_TEST_REQUIRED` until executed on the target server.

## Documentation

- [Research proposal](docs/RESEARCH_PROPOSAL.md)
- [Methodology](docs/METHODOLOGY.md)
- [Roadmap](docs/PROJECT_ROADMAP.md)
- [Dataset and split](docs/DATASET.md)
- [GPU setup](docs/GPU_SETUP.md)
- [Experiment guide / team handoff](docs/TEAM_HANDOFF.md)
- [Artifact contracts](docs/ARTIFACT_CONTRACTS.md)
- [Implementation report](docs/IMPLEMENTATION_REPORT.md)
- [Validation status](docs/VALIDATION_STATUS.md)
