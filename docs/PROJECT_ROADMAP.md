# Project Roadmap

| Step | Purpose | Main executable | Inputs | Outputs | Status |
|---|---|---|---|---|---|
| 1–5.1 | Source data, Horizon validation, prompts, splits | Existing root and preprocessing scripts | Psych-201 cache | Local-only participant data and reports | Completed in prior work; preserve outputs |
| 6.1 | Tokenizer/evaluator readiness | `artifacts/minitaur_baseline/validate_minitaur_tokenizer.py` | Pinned tokenizer | Tokenizer report | Prior validation; environment-specific |
| 6.2 | GPU baseline pilot | `artifacts/minitaur_baseline/evaluate_minitaur_baseline.py` | Pilot contexts, pinned model | Incremental choice scores | Code available; GPU run pending |
| 6.3 | Full baseline | Same evaluator with full context table | Approved contexts and model | Full baseline CSV and manifest | GPU_TEST_REQUIRED |
| 7 | Activation extraction | `scripts/extract_activations.py`, `scripts/assemble_activations.py` | Full contexts and frozen model | Activation shards and metadata | Tiny-model extraction test passed; real Minitaur GPU extraction pending |
| 8 | SAE training | `scripts/split_sae_train_validation.py`, `scripts/train_sae.py` | SAE Training activations and aligned group metadata | Checkpoint and report | Internal participant partition and tiny synthetic SAE fit passed; GPU scale pending |
| 9 | Feature dictionary | `scripts/export_dictionary.py` | SAE checkpoint | Decoder vectors and metadata | Code present; end-to-end checkpoint export not yet validated |
| 10 | Feature discovery/validation | `scripts/assemble_activations.py`, `scripts/build_feature_metadata.py`, `scripts/discover_features.py` | Discovery/validation activations, aligned baseline, contexts | Feature association report | Synthetic alignment/holdout guards passed; inferential plan needs prespecification and real data run |
| 11 | Steering | `scripts/evaluate_steering.py` | Frozen feature IDs, SAE, contexts | Paired intervention scores | Tiny one-shot hook/zero-strength checks passed; actual GPU_TEST_REQUIRED |
| 12 | Behavioral evaluation | `scripts/evaluate_behavior.py` (paired steering); `scripts/analyze_baseline.py` (baseline descriptives) | Human/model paired rows | Summary and uncertainty | Synthetic paired summary passed; real held-out run pending |
| 13 | Cognitive fitting | `scripts/fit_wilson_model.py` | First-choice rows/probabilities | Grouped model fits | Synthetic parameter-recovery test passed; actual human/model fits pending; first-label coding (arm A = first-named label) verified on SAE Training, Feature Discovery and Feature Validation |

Do not mark later steps empirically complete based on synthetic tests. Each stage should be committed with its validation report before the next stage is run.
