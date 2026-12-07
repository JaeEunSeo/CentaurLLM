# Psych-101/201 bandit activation steering

## Research question

Can a sparse feature in Minitaur/Centaur activations be associated with
exploration, and does adding that feature direction make the model choose a
less-known arm when its current reward beliefs favor exploitation?

## Data source and first step

The public Hugging Face datasets are:

- Psych-101: `marcelbinz/Psych-101`, 60,092 participant transcripts, about
  859 MB. Its fields include `text`, `experiment`, and `participant`.
- Psych-201: `marcelbinz/Psych-201`, about 541 MB, 208,000 rows, with additional
  `study`, `is_psych101`, and `is_psych101_test` fields.

The best first candidate for a Kalman-filter analysis is the **drifting
four-armed bandit**: the arm values change over time, which is the setting a
Kalman belief update is designed to represent. The Centaur paper reports this
task and gives an example transcript with four arms and point feedback.

Run the discovery script in an internet-enabled Python/Colab environment:

```bash
python -m pip install -r requirements.txt
python discover_bandit_tasks.py --out artifacts/task_candidates
```

It downloads Psych-201 through Hugging Face and writes a task/experiment
candidate table with example transcript snippets. The transcript format is
task-specific, so this audit must identify the exact experiment before reward
and option parsing is finalized. The Kalman script only accepts four-option transcripts with four distinct
choice keys and repeated point-feedback lines. By default, it fits parameters
on records not marked as Psych-101 test participants and evaluates held-out
records. It writes trial-level labels and a model summary as CSV/JSON. Inspect
parsed rows and verify the task assumptions before treating those labels as
psychological ground truth. Supply the exact experiment identifier (or a
distinctive substring) copied from `task_candidates.csv`:

```bash
python fit_kalman_labels.py --experiment '<experiment identifier>' --out artifacts/kalman
```

To restrict the listing to records marked as part of Psych-101:

```bash
python discover_bandit_tasks.py --psych101-only --out artifacts/psych101_candidates
```

## Planned analysis (not yet run)

1. Select the exact drifting four-armed bandit experiment and verify the
   transcript parser against several rows and the source study's task rules.
2. Fit a group-level Kalman belief model to participant sequences. Use its
   posterior expected arm values and
   uncertainty/information bonus to label exploitation-favoring and
   exploration-favoring decision contexts. Compare with an RL/softmax baseline.
3. Extract Minitaur/Centaur residual-stream activations at a preregistered
   decision-token position. Fit a sparse autoencoder on training-participant
   activations and identify candidate latents using held-out prediction of the
   Kalman-derived labels, controlling for arm, reward history, trial number,
   and response-token identity.
4. Inject the selected latent decoder direction only at the decision position.
   Compare no-steering, positive/negative steering, and matched random-direction
   controls on held-out participants and held-out decision contexts.
5. Report changes in choice probabilities, exploration rate, cumulative reward,
   Kalman-model parameters, and prompt-level uncertainty intervals.

The Kalman model must match the selected task's reward-generating process. A
stationary Bernoulli bandit would need a different belief update; a Kalman
filter should not be applied to every bandit task by default. “Exploration” also
needs an operational definition fixed before examining steering outcomes.

## Current execution status

The task-discovery and Kalman-analysis scripts are ready, but no dataset or
model run has completed in this workspace. SAE training, activation extraction,
and steering injection are not included yet; they depend on validating the
selected task and having the model runtime available. The current runtime cannot resolve external hosts (Hugging Face
download attempts fail at DNS), has no PyTorch/Transformers installation, and
has about 5.8 GB free RAM. That is insufficient to load an 8B model here, much
less the 70B Centaur model. No empirical steering or Kalman results are reported
in this project yet.

Use Google Colab with a GPU (T4 or better) for Minitaur 8B. In Colab, the
discovery script downloads Psych-201 automatically. To download by browser, open
the dataset page and use **Files and versions**:

- Psych-201: <https://huggingface.co/datasets/marcelbinz/Psych-201>
- Psych-101: <https://huggingface.co/datasets/marcelbinz/Psych-101>
- Minitaur 8B model: <https://huggingface.co/marcelbinz/Llama-3.1-Minitaur-8B>

For the full experiment, keep the raw dataset and model weights in the Colab
runtime/Drive and run the analysis there; copying the entire model to this
workspace is not necessary.
