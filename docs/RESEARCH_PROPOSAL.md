# Research Proposal: Probing Minitaur's Behavioral Representations

## Goal

Test whether sparse features in the frozen Minitaur model's residual stream encode choice behavior relevant to exploration and exploitation in Wilson et al.'s Horizon Task. We will identify candidate features on a discovery split, confirm associations on a separate validation split, intervene on prespecified features, and evaluate the resulting choice probabilities on held-out contexts. Lower observed-mean choices are behavioral proxies; they are not ground-truth random exploration labels.

## Research sequence

1. Use the existing Psych-201 Wilson Horizon Task preprocessing and participant-grouped split. Keep the existing seed, split membership, and model revision fixed.
2. Establish Minitaur choice probabilities on a balanced pilot and then the planned baseline set.
3. Extract residual-stream activations from prompt-only contexts, using a single documented layer/token convention per run.
4. Fit an SAE only on the SAE Training split; use a declared validation set for model selection and dictionary diagnostics.
5. Describe decoder directions and activations, then test prespecified behavioral associations on Feature Discovery and Feature Validation splits.
6. Freeze the feature and intervention rule before Final Steering Evaluation. Compare paired baseline and intervention results, including zero-strength and random-feature controls.
7. Fit the Wilson-style choice model to human and model probabilities separately. Do not equate model parameters with human psychological parameters.

## Outcomes and limits

Primary first-free-choice outcomes are choice of the more informative arm in unequal-information conditions and choice of the lower observed-mean arm in equal-information conditions. Compare horizon conditions. Trial-level follow-up may include reward sensitivity and choice history, but must preserve the pre-choice information boundary.

This repository contains research code and synthetic validation only. It contains no claim that a Minitaur SAE feature has been found or that steering changes model behavior. Actual model results require authorized access to the pinned Hugging Face revision and an appropriately sized CUDA environment.

## Confirmatory safeguards

- Keep participant groups intact across splits and exclude exact-duplicate contexts across splits using the local exclusion manifest.
- Never use final evaluation or Psych-101 test-provenance rows for SAE training or feature selection.
- Record model revision, dataset and prompt fingerprints, SAE checkpoint hash, layer, token position, feature IDs, intervention mode/strength, and random seed.
- Predefine multiple-testing families and report corrected statistics, effect sizes, and participant-cluster uncertainty intervals.
- Report failed, excluded, and boundary-invalid contexts; do not silently drop them.
