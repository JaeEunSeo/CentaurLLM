# Evaluator and probability validation

## Official evaluation code checked

The official Centaur repository's `test_adapter.py` constructs a completion-only `DataCollatorForCompletionOnlyLM` with response delimiter tokens for ` <<` and `>>`, then runs `trainer.evaluate()` and reports `eval_loss`. The `test.py` path likewise evaluates completion loss. Those scripts do **not** define a normalized two-arm choice probability. Source files: [test_adapter.py](https://github.com/marcelbinz/Llama-3.1-Centaur-70B/blob/main/test_adapter.py) and [test.py](https://github.com/marcelbinz/Llama-3.1-Centaur-70B/blob/main/test.py).

Therefore both probabilities below are research-defined measures for this project, not official Minitaur/Centaur metrics.

## A. Choice-branch probability — primary behavioral measure

The verified tokenization for every pilot row has one shared ` <<` delimiter token, followed by a single-token arm label, followed by the common `>>` token. The two candidates first diverge at the arm-label token. At that branch position, let the two arm logits be \(z_A,z_B\). The restricted choice probability is:

\[
P_{\text{branch}}(A\mid\{A,B\})=\frac{e^{z_A}}{e^{z_A}+e^{z_B}}.
\]

The evaluator separately records the full-vocabulary mass \(P(A)+P(B)\) at that next-token position. This indicates how much probability the model assigned to the two arm labels before conditioning on one of them; it is not the restricted probability.

This is the preferred primary choice metric because the two labels are single tokens and share a delimiter prefix. It isolates the arm decision token and does not include the model's probability of emitting the closing `>>` delimiter. It is still conditional on the two offered labels; the full-vocabulary mass must accompany it.

## B. Full-sequence candidate probability — sensitivity measure

For each candidate string such as ` <<A>>`, the evaluator sums the conditional token log probabilities for the entire continuation, including delimiters. It then normalizes the two candidate sequence log probabilities with a two-element softmax. This includes the probability of the shared opening delimiter and the label-conditioned closing delimiter, so it can differ from the branch probability even when both arm labels are single tokens. It is normalized only over the two candidate strings, not the entire space of possible responses.

The result CSV stores both probabilities, both human-choice NLLs, branch logits, branch vocabulary mass, candidate token IDs, and boundary status.

## Optimization and safe input handling

- One model prefill computes the prompt's final hidden state and initial KV cache.
- The shared continuation prefix (` <<`) is scored once; the cache is reused at the first branch.
- Candidate suffixes are scored from the shared cache. With the pinned Transformers 4.43.3 stack, the Llama KV cache is handled as immutable legacy tuples so the two branches do not mutate each other's prefix state.
- The evaluator calls the Llama backbone and applies `lm_head` only to the final hidden position. It does not materialize vocabulary logits for every prompt token.
- `torch.inference_mode()` covers scoring. Every context/variant row is flushed and fsynced. Existing successful keys are skipped on resume; schema mismatch does not alter an existing file. Failed rows are appended separately. OOM is logged and stops the run while retaining successful rows.
- Candidate tokenization must exactly equal `tokenize(prompt) + tokenize(candidate)`. A mismatch becomes a recorded failure; there is no silent separate-tokenization fallback.
- Prompt plus candidate length is checked against `max_position_embeddings`; inputs are not truncated.

## Tests and scope

`test_choice_probability.py` uses a tiny deterministic synthetic causal LM fixture. It compares cached shared-prefix scoring against naïve teacher-forced sequence scoring to numerical tolerance and verifies that branch and full-sequence probabilities are distinct. `test_result_storage.py` checks append, resume, duplicate prevention, schema protection, and failure logging. `test_prompt_variants.py` checks all 400 unchanged IDs and token boundaries across all three prompt variants.

These tests validate tokenization, probability arithmetic, prompt construction, and storage logic. They do **not** establish Minitaur model loading or inference. No model weights, Minitaur predictions, logits, or behavioral results were produced on the M4.

## Implication for later activation steering

For the current `You press` prompt, the branch label logits are obtained after the shared ` <<` token has been consumed. For causal alignment, a future intervention study should capture the last prompt position and the hidden state at the delimiter position, then report intervention effects on both branch probability and full-sequence probability. This turn does not extract or modify activations.
