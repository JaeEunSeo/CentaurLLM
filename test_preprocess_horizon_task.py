#!/usr/bin/env python3
"""Final data-quality tests; raw-text assertions skip safely for macOS dataless files."""
import csv, json, os, unittest
from pathlib import Path
from collections import Counter
import pyarrow.parquet as pq

OUT=Path("artifacts/horizon_preprocessing")
RAW=OUT/"wilson_raw_transcripts.jsonl"
EXPECTED={"wilson2014humans/exp1.csv":27,"wilson2014humans/exp2.csv":7,
          "wilson2014humans/exp3.csv":70,"wilson2014humans/exp4.csv":80,
          "wilson2014humans/exp5.csv":41}
UF_DATALESS=0x40000000
FULL_PROMPTS=OUT/"horizon_prompts.jsonl"
RAW_OFFLOADED=(RAW.exists() and bool(getattr(RAW.stat(),"st_flags",0)&UF_DATALESS))
FULL_OFFLOADED=(FULL_PROMPTS.exists() and bool(getattr(FULL_PROMPTS.stat(),"st_flags",0)&UF_DATALESS))

def read_csv(path):
    with path.open(encoding="utf-8",newline="") as f:return list(csv.DictReader(f))

class HorizonArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials=pq.read_table(OUT/"horizon_trials.parquet")
        cls.splits=read_csv(OUT/"dataset_splits.csv")
        cls.summary=json.loads((OUT/"dataset_summary.json").read_text())

    def test_transcript_counts_and_provenance(self):
        p=self.summary["psych201"]
        self.assertEqual(p["transcripts"],225)
        self.assertEqual(p["experiment_transcripts"],EXPECTED)
        self.assertEqual(p["psych101_test_flagged_transcripts"],4)
        # Original IDs and raw transcript text remain in the preserved JSONL artifact.
        self.assertGreater(RAW.stat().st_size,0)

    def test_choice_reward_forced_free_and_horizon_counts(self):
        rows=self.trials.select(["transcript_id","game_id","trial_id","total_trials","horizon","is_forced_choice",
          "is_first_free_choice","arm_a_original_label","arm_b_original_label","chosen_arm","observed_reward","information_condition"]).to_pylist()
        self.assertEqual(len(rows),301845)
        forced=sum(r["is_forced_choice"] for r in rows)
        free=len(rows)-forced
        self.assertEqual((forced,free),(160980,140865))
        games={}; choices=Counter(); info=Counter()
        for r in rows:
            k=(r["transcript_id"],r["game_id"])
            g=games.setdefault(k,[]);g.append(r)
            self.assertIn(r["chosen_arm"],(r["arm_a_original_label"],r["arm_b_original_label"]))
            self.assertIsInstance(r["observed_reward"],int)
        self.assertEqual(len(games),40245)
        h=Counter(); ffc=0
        for g in games.values():
            g.sort(key=lambda x:x["trial_id"])
            total=g[0]["total_trials"]; h[g[0]["horizon"]]+=1
            self.assertEqual(len(g),total)
            self.assertEqual([x["trial_id"] for x in g],list(range(1,total+1)))
            self.assertEqual([x["is_forced_choice"] for x in g[:4]],[True]*4)
            self.assertFalse(any(x["is_forced_choice"] for x in g[4:]))
            self.assertEqual(sum(x["is_first_free_choice"] for x in g),1)
            self.assertTrue(g[4]["is_first_free_choice"])
            self.assertEqual(g[4]["trial_id"],5)
            self.assertEqual(g[0]["horizon"],total-4)
            choices.update(["forced"]*4+["free"]*(total-4))
            info[g[0]["information_condition"]]+=1
        self.assertEqual(h,{1:20121,6:20124})
        self.assertEqual(choices,{"forced":160980,"free":140865})
        self.assertEqual(info,{"Unequal Information":20130,"Equal Information":20115})

    def test_reward_history_is_prechoice(self):
        cols=["transcript_id","game_id","trial_id","arm_a_original_label","arm_b_original_label","chosen_arm",
          "observed_reward","n_samples_a_before_choice","n_samples_b_before_choice","reward_history_a_before_choice",
          "reward_history_b_before_choice","mean_reward_a_before_choice","mean_reward_b_before_choice"]
        seen_key=None;hist={}
        for batch in self.trials.select(cols).to_batches(max_chunksize=20000):
            for r in batch.to_pylist():
                key=(r["transcript_id"],r["game_id"])
                if key!=seen_key: seen_key=key;hist={r["arm_a_original_label"]:[],r["arm_b_original_label"]:[]}
                a,b=r["arm_a_original_label"],r["arm_b_original_label"]
                self.assertEqual(r["reward_history_a_before_choice"],hist[a])
                self.assertEqual(r["reward_history_b_before_choice"],hist[b])
                self.assertEqual(r["n_samples_a_before_choice"],len(hist[a]))
                self.assertEqual(r["n_samples_b_before_choice"],len(hist[b]))
                for arm,field in [(a,"mean_reward_a_before_choice"),(b,"mean_reward_b_before_choice")]:
                    val=sum(hist[arm])/len(hist[arm]) if hist[arm] else None
                    got=r[field]
                    self.assertTrue((val is None and got is None) or (val is not None and abs(val-got)<1e-9))
                hist[r["chosen_arm"]].append(r["observed_reward"])

    def test_no_duplicate_trial_rows_and_all_source_crosschecks_match(self):
        ids=list(zip(self.trials["transcript_id"].to_pylist(),self.trials["game_id"].to_pylist(),self.trials["trial_id"].to_pylist()))
        self.assertEqual(len(ids),len(set(ids)))
        checks=self.summary["source_crosscheck"]["per_experiment"]
        self.assertEqual(sum(x["parsed_rows_checked"] for x in checks),301845)
        self.assertEqual(sum(x["missing_source_rows"] for x in checks),0)
        self.assertEqual(sum(x["mismatches"] for x in checks),0)

    def test_participant_group_split_leakage_and_test_holdout(self):
        self.assertEqual(len(self.splits),225)
        self.assertEqual(len({r["transcript_id"] for r in self.splits}),225)
        group_splits={}
        for r in self.splits:
            g=r["participant_group_id"]
            self.assertNotIn(g,group_splits) if g not in group_splits else self.assertEqual(group_splits[g],r["split"])
            group_splits[g]=r["split"]
            if r["is_psych101_test"].lower()=="true":self.assertEqual(r["split"],"psych101_test_holdout")
        self.assertEqual(sum(r["is_psych101_test"].lower()=="true" for r in self.splits),4)
        self.assertEqual(len({r["transcript_id"] for r in self.splits}),225)

    @unittest.skipIf(RAW_OFFLOADED or FULL_OFFLOADED,"raw or full-prefix JSONL is marked macOS UF_DATALESS; direct side-by-side text comparison requires materializing both files")
    def test_full_prefix_has_no_current_choice_reward_or_future_text(self):
        text_by_id={}
        with RAW.open(encoding="utf-8") as f:
            for line in f:
                r=json.loads(line)
                text_by_id[f"{r['study']}::{r['experiment']}::{r['participant']}"]=r["text"]
        prompt_path=OUT/"horizon_prompts.jsonl"
        checked=0
        with prompt_path.open(encoding="utf-8") as f:
            for line in f:
                p=json.loads(line); original=text_by_id[p["transcript_id"]]
                end=int(p["prompt_end_char_offset_in_transcript"])
                self.assertEqual(p["prompt_full_prefix"],original[:end])
                self.assertEqual(end,int(p["answer_start_char_offset_in_transcript"]))
                self.assertTrue(p["prompt_full_prefix"].endswith("You press "))
                suffix=original[end:]
                self.assertTrue(suffix.startswith(f"<<{p['target_choice']}>> and get {p['target_reward']} points."))
                self.assertNotIn(suffix,p["prompt_full_prefix"])
                checked+=1
        self.assertEqual(checked,140865)

if __name__=="__main__":unittest.main(verbosity=2)
