# Methodology

## Task and prompts

Primary task: the Wilson et al. (2014) Horizon Task from the locally held Psych-201 extraction. The intended primary analysis uses the first free choice after the forced samples. Prompt construction is implemented in `scripts/build_full_contexts.py`; it writes participant-level text locally and is Git-ignored. The builder supports full transcript prefix, current-game prefix, and original-instruction-plus-current-game prefix. The response target is not inserted into the prompt.

## Baseline choice probability

`artifacts/minitaur_baseline/evaluate_minitaur_baseline.py` scores two candidate continuations. It requires exact tokenizer boundary stability (`tokenize(prompt + candidate) == tokenize(prompt) + tokenize(candidate)`). It reports (A) a restricted softmax at the first diverging token and its full-vocabulary mass, and (B) the normalized conditional sequence log probabilities. These are project-defined choice estimators; official Centaur evaluation code uses completion likelihood and does not define this pairwise probability method. Compare both estimators and inspect vocabulary mass before interpretation.

## Activations and SAE

Activation convention: output of a selected decoder block (0-based, post-block residual stream) at either the last prompt token or the validated opening delimiter token. The default pipeline uses opening delimiter for response-aligned features. For opening-delimiter extraction, the shared ` <<` delimiter is
consumed without appending either candidate arm label. The post-block
activation at this step is aligned with the branch-choice logits.
Steering validates that the first diverging candidate token immediately
follows this delimiter. No human response/reward continuation is appended. Shards are resumable only when run manifests match.

The SAE supports ReLU Top-K or L1 sparsity. `scripts/split_sae_train_validation.py` forms connected components within the outer SAE Training split. Rows are joined when they share a `participant_group_id` or an exact prompt string in any of `full_prefix_prompt`, `game_local_prompt`, or `game_local_with_instructions_prompt`; exact text is SHA-256 hashed byte-for-byte. Each component is assigned wholly to one internal fold. The split uses seed 42 and a requested validation fraction of 0.1 by default; the report records the realized fraction and its deviation because component sizes can prevent an exact match. When activation metadata does not carry the prompts, pass the aligned context CSV using `--contexts` so the script can join all three hashes by `unique_prompt_id` and verify group/split alignment. Missing prompt metadata fails closed unless `--legacy-participant-only` is explicitly selected; that legacy mode does not protect against duplicate-prompt leakage. Do not use Feature Discovery, Feature Validation, Final Steering Evaluation, or Psych-101 holdout rows to tune SAE hyperparameters. Fit normalization on the internal SAE training rows only and persist
the center/scale. Center each activation dimension independently and
divide all dimensions by one shared scalar so that the mean
per-dimension variance is one. Apply the same fitted transformation to
internal validation and subsequent evaluation rows.

Decoder feature vectors are constrained to unit L2 norm. The encoder
is initialized from the decoder transpose. The trainer removes the
parallel decoder-gradient component and renormalizes decoder vectors
after optimizer updates.

For Top-K training, AuxK provides an auxiliary reconstruction objective
for dead latents using the main reconstruction residual. The default
auxiliary latent count is half the input dimension and the default
loss coefficient is 1/32. AuxK can be disabled with `--aux-k 0`.
These defaults are implementation settings, not empirically optimized
scientific conclusions. Evaluate reconstruction, explained variance, L0, dead features, and activation frequency on the internal validation rows. The current trainer is a simple baseline, not a claim that a particular SAE objective/hyperparameter is scientifically optimal. Assess multiple seeds and sparsity settings before feature conclusions.

## Feature discovery and intervention

Associations use nuisance-adjusted residual correlations with
participant-group cluster-robust inference. Discovery applies
Benjamini-Hochberg correction to Horizon 6 p-values across all
feature-outcome tests. Discovery candidates additionally use
participant-cluster bootstrap confidence intervals for the
Horizon 6 minus Horizon 1 correlation difference.

Feature Validation applies Holm correction to Horizon 6 p-values
across the discovery candidates. Candidate generation uses Feature
Discovery only; the validated feature list is frozen before
Final Steering Evaluation. `scripts/build_feature_metadata.py` joins by unique prompt ID and matching prompt variant, while keeping activation/metadata row order aligned and excluding final/Psych-101 test rows. Participant-group bootstrap intervals are reported for discovery-selected features. Treat Feature Validation as confirmatory and declare validation multiplicity before interpretation. `scripts/evaluate_steering.py` runs paired interventions against a matching baseline context set; it requires the feature list to be supplied and does not select features automatically.

Steering computes SAE latent changes and maps decoder differences back to the residual stream while preserving the SAE reconstruction residual. Intervention modes include amplify, suppress, add, ablate, floor clamp (`clamp_floor`) and `reconstruction_only`; controls are the matched feature controls and random-direction controls described below. Multiplicative amplify cannot move a latent that is zero in a context, so `--mode add` adds `strength × feature_stats[--strength-reference]` (max or percentile over the whole SAE Training split, from the SAE checkpoint) to the target latents; the run manifest records the strength in latent units and as the residual L2 change. These descriptive feature scales use the full outer SAE Training split; normalization and SAE fitting still use only the internal training fold. `--mode clamp_floor` sets each target latent to `max(z, strength × feature_stats[--strength-reference])`, i.e. strength k holds the feature at least at k times its max and never lowers it; `--clamp-value` gives one absolute floor instead, and the manifest records the latent floor per feature. Strengths are non-negative; suppression uses `ablate` (latent set to 0). Matched feature controls (`scripts/select_matched_controls.py`) remain 19 live features closest to each target in percentile rank of activation frequency and max (mean squared rank difference; Discovery BH-passed features excluded, ties by ID). They are deterministic matches and are not assumed exchangeable with the target; no p-value or null-sampling interpretation is assigned to them. Reports retain each signed effect, the control-effect distribution, the target's average-tie descriptive rank/percentile, and the number/fraction of controls outperformed. Random-direction controls (`--direction-control-index j`, j = 0..18, seed 10000 + j) replace the target's residual change, row by row, with a fixed random unit direction of the same L2 norm; every steering row records `run_role` and `residual_delta_l2`. Strength is selected on Feature Validation only (`scripts/select_strength.py`): for k in {1, 2, 5, 10} × max, the smallest k whose target run keeps mean choice-token mass ≥ 90% of baseline and descriptively exceeds every feature and direction control. This is a prespecified selection rule, not a statistical test; the decision file is written once. The Final analysis (`scripts/analyze_exploration_effect.py`) reports, per outcome, the baseline horizon 6 − 1 signal, the steering effect (horizon 6 − 1 change) with a participant-cluster bootstrap interval (seed 42, 2,000 resamples), both control-effect distributions and their descriptive ranks, and the analysed row and participant-group counts. Any displayed `descriptive_criteria_met` flag summarizes the predefined thresholds and is not a matched-control significance claim. `scripts/evaluate_behavior.py` remains a descriptive summary. Steering targets are read from C's frozen file with `evaluate_steering.py --frozen <frozen.json> --outcome directed|random` (optionally `--features` to steer a subset); only validated features are accepted, and the manifest records the frozen file's SHA-256, fingerprint and each target's expected direction. `--mode reconstruction_only` measures SAE splice-in quality (per-row `paired_branch_kl`, human-choice NLL). Strengths and splice-in checks are run with `--split "Feature Validation"`; `Final Steering Evaluation` requires a frozen configuration. With `--token-position opening_delimiter` the runner refuses candidates whose branch token is not right after ` <<`, so the intervened step is the step whose logits give the choice. Zero-strength intervention should reproduce baseline logits within numerical tolerance.

## Behavioral and cognitive analyses

Behavioral comparisons are paired by prompt and clustered by participant group. Wilson-style choice model is `P(A)=sigmoid((ΔR + αΔI + first_label_bias)/σ)`, where arm A must be structurally verified as the first arm named in the actual instruction prompt for each fitted row. The fitter requires a hash-bound label-order validation report; missing, reversed, ambiguous, nonmatching, or non-A/B-style labels are never inferred by position in a CSV. This term is distinct from Wilson et al.'s spatial side bias. Model probability fitting uses expected-probability cross entropy; human choices use Bernoulli maximum likelihood. Information bonus, first-label bias, and scale are reported as identifiable only under a design-rank and scale-anchor check; when reward differences are constant, only reduced composite log-odds terms may be identified. Optimizer failure is reported separately from nonidentifiability. Parameters from model prompts describe its conditional policy and are not automatically human cognitive parameters.

## Provisional decisions

The existing split remains provisional pending analysis of experiment imbalance and exact-context exclusions. The current feature association implementation's residualization is linear; it does not identify causal representation by itself. Interpret steering causally only with matched prompts, prespecified features, controls, confidence intervals, and no split leakage.


## GPU execution and provenance

The pipeline supports single-GPU execution and explicit two-GPU
model sharding, together with full or chunked prefill.

Independent GPU pairs can process disjoint context shards.
Result merging verifies experiment compatibility, source manifests,
and unique context-variant keys before downstream use.

Keep the model revision, prompt variant, layer, token position,
dtype, and execution configuration recorded in run manifests.
Activation extraction, SAE training, baseline evaluation, and
steering must use compatible artifact configurations.

See `GPU_SETUP.md` for execution guidance and
`VALIDATION_STATUS.md` for observed test results and limitations.
