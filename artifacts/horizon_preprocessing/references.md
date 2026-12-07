# References and data sources

1. Wilson, R. C., Geana, A., White, J. M., Ludvig, E. A., & Cohen, J. D. (2014). “Humans use directed and random exploration to solve the explore–exploit dilemma.” *Journal of Experimental Psychology: General*. https://doi.org/10.1037/a0038199. The article motivates the Horizon Task and first-free-choice analysis.
2. Psych-201 dataset (cached revision): https://huggingface.co/datasets/marcelbinz/Psych-201 . Used from local train cache, revision `5cf12dfa730bff530e45ee92e2e1c9fb24690e98`.
3. Structured original Wilson data, experiments 1–5: https://huggingface.co/datasets/marcelbinz/wilson2014humans (files `exp1.csv`–`exp5.csv`, represented as Parquet in Hub storage). Row-level audit fields: task, trial, horizon, uncertainty, slot values, choice, RT, reward, forced, participant.
4. Psych-201 repository code for `participant_reindexed` provenance: https://github.com/marcelbinz/Psych-201 . Repository code assigns reindexed identifiers during dataset preparation; do not assume the field is a durable participant identity across experiment files.
5. Supplementary materials linked from the paper: https://doi.org/10.1037/a0038199.supp . Detailed experiment-by-experiment variant mapping was not independently verified during this preprocessing run.

## Source audit

The five original task files were staged temporarily under `/tmp` solely to compare extracted choices/rewards/forced status and trial counts. They are not required for downstream preprocessing and are not included in these artifacts. See `experiment_crosswalk.md` and `dataset_summary.json` for row counts and match results.
