# Methodology

## Task and prompts

Primary task: the Wilson et al. (2014) Horizon Task from the locally held Psych-201 extraction. The intended primary analysis uses the first free choice after the forced samples. Prompt construction is implemented in `scripts/build_full_contexts.py`; it writes participant-level text locally and is Git-ignored. The builder supports full transcript prefix, current-game prefix, and original-instruction-plus-current-game prefix. The response target is not inserted into the prompt.

## Baseline choice probability

`artifacts/minitaur_baseline/evaluate_minitaur_baseline.py` scores two candidate continuations. It requires exact tokenizer boundary stability (`tokenize(prompt + candidate) == tokenize(prompt) + tokenize(candidate)`). It reports (A) a restricted softmax at the first diverging token and its full-vocabulary mass, and (B) the normalized conditional sequence log probabilities. These are project-defined choice estimators; official Centaur evaluation code uses completion likelihood and does not define this pairwise probability method. Compare both estimators and inspect vocabulary mass before interpretation.

## Activations and SAE

Activation convention: output of a selected decoder block (0-based, post-block residual stream) at either the last prompt token or the validated opening delimiter token. The pipeline uses the opening delimiter (` <<`) for response-aligned features: both candidate continuations start with this shared token, so its residual stream directly produces the branch logits used for the choice probability. `scripts/run_b_pipeline.sh` and `scripts/evaluate_steering.py --token-position` default to `opening_delimiter`, and the two must match. No human response/reward continuation is appended. Shards are resumable only when run manifests match.

The SAE supports ReLU Top-K or L1 sparsity. Use `scripts/split_sae_train_validation.py` to form a deterministic participant-grouped internal validation partition within the outer SAE Training groups; do not use the feature discovery, validation, final evaluation, or Psych-101 holdout split to tune SAE hyperparameters. Fit normalization on the internal SAE training rows only and persist the center/scale. Normalization subtracts the per-dimension mean and divides by one shared scalar (mean per-dimension variance 1), not a per-dimension standard deviation, so the residual geometry (including large-magnitude dimensions) is preserved and each decoder column is the feature direction in raw residual space. Decoder columns are kept at unit L2 norm during training (gradient component parallel to each column removed, then renormalized after each step), so latent magnitude equals the feature's contribution along that direction. Evaluate reconstruction, explained variance, L0, dead features, and activation frequency on the internal validation rows. The current trainer is a simple baseline, not a claim that a particular SAE objective/hyperparameter is scientifically optimal. Assess multiple seeds and sparsity settings before feature conclusions.

## Feature discovery and intervention

Associations use nuisance-adjusted residual correlations and discovery-split BH correction; candidate IDs are selected on Feature Discovery only. `scripts/build_feature_metadata.py` joins by unique prompt ID and matching prompt variant, while keeping activation/metadata row order aligned and excluding final/Psych-101 test rows. Participant-group bootstrap intervals are reported for discovery-selected features. Treat Feature Validation as confirmatory and declare validation multiplicity before interpretation. `scripts/evaluate_steering.py` runs paired interventions against a matching baseline context set; it requires the feature list to be supplied and does not select features automatically.

Steering computes SAE latent changes and maps decoder differences back to the residual stream while preserving the SAE reconstruction residual. With `opening_delimiter`, the intervention is applied once, on the cached forward step of the shared ` <<` token (the step whose logits give the branch probability); the prompt prefill and later candidate tokens are not modified. Intervention modes include amplify, suppress, ablate, validation-derived clamp, and matched random-feature control. Zero-strength intervention should reproduce baseline logits within numerical tolerance. Steering output must include zero-strength and random-feature controls before causal claims.

## Behavioral and cognitive analyses

Behavioral comparisons are paired by prompt and clustered by participant group. Wilson-style choice model is `P(A)=sigmoid((ΔR + αΔI + βΔside)/σ)`. Model probability fitting uses expected-probability cross entropy; human choices use Bernoulli maximum likelihood. The code explicitly marks side mapping as unresolved unless verified from transcript label/position coding. Parameters from the model's prompts describe its conditional policy and are not automatically human cognitive parameters.

## Provisional decisions

The existing split remains provisional pending analysis of experiment imbalance and exact-context exclusions. The current feature association implementation's residualization is linear; it does not identify causal representation by itself. Interpret steering causally only with matched prompts, prespecified features, controls, confidence intervals, and no split leakage.
