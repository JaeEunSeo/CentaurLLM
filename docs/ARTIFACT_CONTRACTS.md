# Artifact Contracts

| Artifact | Format | Required alignment/metadata | Never publish |
|---|---|---|---|
| Full contexts | CSV | `unique_prompt_id`, participant group, split, trial metadata, prompt variants, arm candidate continuations | Yes; participant-level prompts |
| Baseline results | CSV + run manifest | Unique `(unique_prompt_id, prompt_variant)`, model revision, estimator, status | Any row-level human target/context |
| Activation shards | `.pt` tensors + JSONL ledger + manifest | Same ordered IDs per chunk, layer convention, token position, split, model revision | Yes; activations may encode participant data |
| Assembled activations | `.pt` + metadata CSV | one-to-one row order and prompt IDs | Yes |
| SAE checkpoint | `.pt` + report + manifest | input dimension, dictionary size, top-k/L1, normalization, seed, data hashes | Yes; learned weights/activations |
| Feature dictionary | JSON + decoder tensor | feature ID, layer, checkpoint hash, normalized coordinate system | Decoder tensor not public by default |
| Discovery report | JSON/CSV | split, outcomes, nuisance variables, correction family, bootstrap seed/groups | Remove participant rows and exact text |
| Steering results | CSV + manifest | paired prompt ID, baseline/intervention probabilities, feature IDs, mode/strength, checkpoint hash | Participant-linked output |
| Cognitive fits | JSON/CSV | split, model formula, target type, optimizer status, convergence | Participant IDs |

Scripts must fail on missing inputs, mismatched manifests, duplicate IDs, invalid split assignments, or empty matched data. Writes of large outputs should be atomic or append-only with a resumable ledger. Public commits may include code and synthetic fixtures only.
