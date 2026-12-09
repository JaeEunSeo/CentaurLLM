# Methodology

## Task and prompts

Primary task: the Wilson et al. (2014) Horizon Task from the locally held Psych-201 extraction. The intended primary analysis uses the first free choice after the forced samples. Prompt construction is implemented in `scripts/build_full_contexts.py`; it writes participant-level text locally and is Git-ignored. The builder supports full transcript prefix, current-game prefix, and original-instruction-plus-current-game prefix. The response target is not inserted into the prompt.

## Baseline choice probability

`artifacts/minitaur_baseline/evaluate_minitaur_baseline.py` scores two candidate continuations. It requires exact tokenizer boundary stability (`tokenize(prompt + candidate) == tokenize(prompt) + tokenize(candidate)`). It reports (A) a restricted softmax at the first diverging token and its full-vocabulary mass, and (B) the normalized conditional sequence log probabilities. These are project-defined choice estimators; official Centaur evaluation code uses completion likelihood and does not define this pairwise probability method. Compare both estimators and inspect vocabulary mass before interpretation.

## Activations and SAE

Activation convention: output of a selected decoder block (0-based, post-block residual stream) at either the last prompt token or the validated opening delimiter token. The default pipeline uses opening delimiter for response-aligned features. No human response/reward continuation is appended. Shards are resumable only when run manifests match.

The SAE supports ReLU Top-K or L1 sparsity. `scripts/split_sae_train_validation.py` forms connected components within the outer SAE Training split. Rows are joined when they share a `participant_group_id` or an exact prompt string in any of `full_prefix_prompt`, `game_local_prompt`, or `game_local_with_instructions_prompt`; exact text is SHA-256 hashed byte-for-byte. Each component is assigned wholly to one internal fold. The split uses seed 42 and a requested validation fraction of 0.1 by default; the report records the realized fraction and its deviation because component sizes can prevent an exact match. When activation metadata does not carry the prompts, pass the aligned context CSV using `--contexts` so the script can join all three hashes by `unique_prompt_id` and verify group/split alignment. Missing prompt metadata fails closed unless `--legacy-participant-only` is explicitly selected; that legacy mode does not protect against duplicate-prompt leakage. Do not use Feature Discovery, Feature Validation, Final Steering Evaluation, or Psych-101 holdout rows to tune SAE hyperparameters. Fit normalization on the internal SAE training rows only and persist the center/scale. Evaluate reconstruction, explained variance, L0, dead features, and activation frequency on the internal validation rows. The current trainer is a simple baseline, not a claim that a particular SAE objective/hyperparameter is scientifically optimal. Assess multiple seeds and sparsity settings before feature conclusions.

## Feature discovery and intervention

Associations use nuisance-adjusted residual correlations and discovery-split BH correction; candidate IDs are selected on Feature Discovery only. `scripts/build_feature_metadata.py` joins by unique prompt ID and matching prompt variant, while keeping activation/metadata row order aligned and excluding final/Psych-101 test rows. Participant-group bootstrap intervals are reported for discovery-selected features. Treat Feature Validation as confirmatory and declare validation multiplicity before interpretation. `scripts/evaluate_steering.py` runs paired interventions against a matching baseline context set; it requires the feature list to be supplied and does not select features automatically.

Steering computes SAE latent changes and maps decoder differences back to the residual stream while preserving the SAE reconstruction residual. Intervention modes include amplify, suppress, ablate, validation-derived clamp, and matched random-feature control. Zero-strength intervention should reproduce baseline logits within numerical tolerance. Steering output must include zero-strength and random-feature controls before causal claims.

## Behavioral and cognitive analyses

Behavioral comparisons are paired by prompt and clustered by participant group. Wilson-style choice model is `P(A)=sigmoid((ΔR + αΔI + βΔside)/σ)`. Model probability fitting uses expected-probability cross entropy; human choices use Bernoulli maximum likelihood. The code explicitly marks side mapping as unresolved unless verified from transcript label/position coding. Parameters from the model's prompts describe its conditional policy and are not automatically human cognitive parameters.

## Provisional decisions

The existing split remains provisional pending analysis of experiment imbalance and exact-context exclusions. The current feature association implementation's residualization is linear; it does not identify causal representation by itself. Interpret steering causally only with matched prompts, prespecified features, controls, confidence intervals, and no split leakage.
