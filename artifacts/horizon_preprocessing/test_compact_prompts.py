#!/usr/bin/env python3
"""Compact prompt index tests and guarded full-prefix reconstruction validation."""
import json, unittest
from collections import Counter
from pathlib import Path
import sys
import pyarrow.parquet as pq
sys.path.insert(0,str(Path(__file__).resolve().parent))
from build_compact_prompts import reconstruct_prompt

OUT=Path(__file__).resolve().parent
RAW=OUT/"wilson_raw_transcripts.jsonl"
FULL=OUT/"horizon_prompts.jsonl"
COMPACT=OUT/"horizon_prompts_compact.parquet"
UF_DATALESS=0x40000000
def is_dataless(path):
    try: return bool(getattr(path.stat(),"st_flags",0) & UF_DATALESS)
    except OSError: return True
RAW_OFFLOADED=RAW.exists() and is_dataless(RAW)
FULL_OFFLOADED=FULL.exists() and is_dataless(FULL)

def prompt_key(row):
    """Stable row key shared by compact index and full-prefix JSONL."""
    if row.get("unique_prompt_id"):
        return str(row["unique_prompt_id"])
    if row.get("transcript_id") is None:
        raise KeyError("row has neither unique_prompt_id nor transcript_id")
    return f"{row['transcript_id']}::game-{int(row['game_id'])}::trial-{int(row['trial_id'])}"

def compare_rows_by_key(compact_rows, full_rows):
    """Compare keyed rows independent of serialization order; fail on dupes or missing keys."""
    compact_map={}
    for row in compact_rows:
        key=prompt_key(row)
        if key in compact_map: raise AssertionError(f"duplicate compact key: {key}")
        compact_map[key]=row
    full_map={}
    for row in full_rows:
        key=prompt_key(row)
        if key in full_map: raise AssertionError(f"duplicate full-prefix key: {key}")
        full_map[key]=row
    if compact_map.keys()!=full_map.keys():
        raise AssertionError(f"key sets differ: compact-only={len(compact_map.keys()-full_map.keys())}, full-only={len(full_map.keys()-compact_map.keys())}")
    for key, c in compact_map.items():
        f=full_map[key]
        if "prompt_full_prefix" not in f: raise AssertionError(f"missing prompt_full_prefix: {key}")
        if "prompt_full_prefix" in c and c["prompt_full_prefix"] != f["prompt_full_prefix"]:
            raise AssertionError(f"prefix mismatch: {key}")
    return len(compact_map)

class CompactPromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table=pq.read_table(COMPACT)

    def test_all_compact_rows_have_unique_ids_and_offsets(self):
        self.assertEqual(self.table.num_rows,140865)
        ids=self.table["unique_prompt_id"].to_pylist()
        self.assertEqual(len(set(ids)),140865)
        offsets=self.table["prompt_end_char_offset"].to_pylist()
        self.assertTrue(all(isinstance(x,int) and x>=0 for x in offsets))
        self.assertEqual(set(self.table["split"].unique().to_pylist()),{
          "sae_training","feature_discovery","feature_validation","final_steering_evaluation","psych101_test_holdout"})
        self.assertNotIn("prompt_full_prefix",self.table.column_names)
        self.assertIn("target_human_choice",self.table.column_names)
        self.assertIn("target_observed_reward",self.table.column_names)

    def test_unicode_character_offset_not_utf8_byte_offset(self):
        text="Å🎯\nYou press <<A>> and get 42 points."
        offset=text.index("<<")
        restored=reconstruct_prompt(text,offset)
        self.assertEqual(restored,text[:offset])
        self.assertTrue(restored.endswith("You press "))
        self.assertNotEqual(offset,len(text[:offset].encode("utf-8")))

    def test_keyed_comparison_is_order_independent(self):
        compact=[{"transcript_id":"t","game_id":1,"trial_id":5},
                 {"transcript_id":"t","game_id":2,"trial_id":5}]
        full=[{"transcript_id":"t","game_id":2,"trial_id":5,"prompt_full_prefix":"b"},
              {"transcript_id":"t","game_id":1,"trial_id":5,"prompt_full_prefix":"a"}]
        self.assertEqual(compare_rows_by_key(compact,full),2)

    def test_keyed_comparison_rejects_duplicate_keys(self):
        row={"transcript_id":"t","game_id":1,"trial_id":5}
        with self.assertRaisesRegex(AssertionError,"duplicate compact key"):
            compare_rows_by_key([row,row],[])

    @unittest.skipIf(RAW_OFFLOADED,"source transcript JSONL is marked compressed,dataless")
    def test_all_compact_offsets_end_before_free_choice_answer(self):
        transcripts={}
        with RAW.open(encoding="utf-8") as f:
            for line in f:
                r=json.loads(line); transcripts[f"{r['study']}::{r['experiment']}::{r['participant']}"]=r["text"]
        failures=[]
        for r in self.table.to_pylist():
            prefix=reconstruct_prompt(transcripts[r["transcript_id"]],r["prompt_end_char_offset"])
            suffix=transcripts[r["transcript_id"]][r["prompt_end_char_offset"]:]
            if not prefix.endswith("You press") or not suffix.startswith(" <<"):
                failures.append((r["unique_prompt_id"],repr(prefix[-20:]),repr(suffix[:20])))
        self.assertEqual(failures,[])

    @unittest.skipIf(RAW_OFFLOADED,"source transcript JSONL is marked compressed,dataless in this execution environment")
    def test_all_140865_reconstructed_prompts_equal_saved_full_prefixes(self):
        if FULL_OFFLOADED: self.skipTest("full-prefix JSONL is marked compressed,dataless in this execution environment")
        # Join by stable prompt key; JSONL and Parquet ordering need not match.
        compact=self.table.to_pylist()
        transcripts={}
        with RAW.open(encoding="utf-8") as f:
            for line in f:
                r=json.loads(line)
                transcripts[f"{r['study']}::{r['experiment']}::{r['participant']}"]=r["text"]
        compact_map={prompt_key(r):r for r in compact}
        pending=set(compact_map)
        with FULL.open(encoding="utf-8") as f:
            for line in f:
                saved=json.loads(line); key=prompt_key(saved)
                self.assertIn(key,pending,f"unexpected or duplicate full-prefix key: {key}")
                row=compact_map[key]
                rebuilt=reconstruct_prompt(transcripts[row["transcript_id"]],row["prompt_end_char_offset"])
                self.assertEqual(rebuilt,saved["prompt_full_prefix"],key)
                pending.remove(key)
        self.assertEqual(pending,set(),f"compact keys missing from full-prefix JSONL: {len(pending)}")

if __name__=="__main__":unittest.main(verbosity=2)
