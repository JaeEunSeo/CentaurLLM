#!/usr/bin/env python3
"""Create a deduplicated prompt index and reconstruct original transcript prefixes."""
from __future__ import annotations
import argparse, json, csv
from collections import defaultdict
from pathlib import Path
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent

def reconstruct_prompt(transcript_text: str, prompt_end_char_offset: int) -> str:
    """Restore the original full transcript prefix using a Unicode codepoint offset."""
    offset=int(prompt_end_char_offset)
    if offset < 0 or offset > len(transcript_text):
        raise ValueError(f"Character offset {offset} outside transcript length {len(transcript_text)}")
    return transcript_text[:offset]

def reconstruct_from_jsonl(compact_row, transcript_jsonl: Path) -> str:
    """Restore one prompt from raw transcript JSONL (linear lookup; use an index for batches)."""
    tid=str(compact_row["transcript_id"])
    with transcript_jsonl.open(encoding="utf-8") as f:
        for line in f:
            rec=json.loads(line)
            rid=f"{rec['study']}::{rec['experiment']}::{rec['participant']}"
            if rid==tid:
                return reconstruct_prompt(rec["text"],int(compact_row["prompt_end_char_offset"]))
    raise KeyError(f"Transcript not found: {tid}")

def build(out_dir: Path) -> dict:
    trials=pq.read_table(out_dir/"horizon_trials.parquet")
    split_map={}
    with (out_dir/"dataset_splits.csv").open(encoding="utf-8",newline="") as f:
        for r in csv.DictReader(f): split_map[r["transcript_id"]]=r
    free=trials.filter(pc.invert(trials["is_forced_choice"]))
    ids=free["transcript_id"].to_pylist()
    split_rows=[split_map.get(tid) for tid in ids]
    if any(r is None for r in split_rows): raise ValueError("Missing split assignment for one or more prompts")
    if len(ids)!=140865 or len(set(zip(ids,free["game_id"].to_pylist(),free["trial_id"].to_pylist())))!=len(ids):
        raise ValueError("Free-choice prompt key count or uniqueness check failed")
    names=[
      "study_id","experiment_id","participant_id","participant_reindexed","transcript_id","game_id","trial_id",
      "total_trials","horizon","remaining_choices","arm_a_original_label","arm_b_original_label","chosen_arm",
      "observed_reward","previous_choice","n_samples_a_before_choice","n_samples_b_before_choice",
      "reward_history_a_before_choice","reward_history_b_before_choice","mean_reward_a_before_choice",
      "mean_reward_b_before_choice","reward_mean_difference","information_condition","information_difference",
      "is_first_free_choice","is_psych101","is_psych101_test","choice_answer_char_offset"]
    compact=free.select(names)
    compact=compact.append_column("unique_prompt_id",pa.array([f"{tid}::game-{int(g)}::trial-{int(t)}" for tid,g,t in zip(ids,free["game_id"].to_pylist(),free["trial_id"].to_pylist())]))
    compact=compact.append_column("prompt_end_char_offset",pa.array(free["choice_answer_char_offset"].to_pylist(),type=pa.int64()))
    compact=compact.append_column("target_human_choice",compact["chosen_arm"])
    compact=compact.append_column("target_observed_reward",compact["observed_reward"])
    compact=compact.append_column("participant_group_id",pa.array([r["participant_group_id"] for r in split_rows]))
    compact=compact.append_column("split",pa.array([r["split"] for r in split_rows]))
    compact=compact.append_column("is_exact_test_provenance_transcript",pa.array([r["is_exact_test_provenance_transcript"].lower()=="true" for r in split_rows]))
    compact=compact.sort_by([("experiment_id","ascending"),("participant_id","ascending"),("game_id","ascending"),("trial_id","ascending")])
    cols=["unique_prompt_id","study_id","experiment_id","participant_id","participant_reindexed",
          "participant_group_id","transcript_id","game_id","trial_id","total_trials","horizon",
          "remaining_choices","arm_a_original_label","arm_b_original_label","prompt_end_char_offset",
          "target_human_choice","target_observed_reward","previous_choice",
          "n_samples_a_before_choice","n_samples_b_before_choice",
          "reward_history_a_before_choice","reward_history_b_before_choice",
          "mean_reward_a_before_choice","mean_reward_b_before_choice","reward_mean_difference",
          "information_condition","information_difference","is_first_free_choice","is_psych101",
          "is_psych101_test","is_exact_test_provenance_transcript","split"]
    compact=compact.select(cols).sort_by([("experiment_id","ascending"),("participant_id","ascending"),("game_id","ascending"),("trial_id","ascending")])
    unique_prompt_ids=len(compact["unique_prompt_id"].unique())
    if compact.num_rows!=140865 or unique_prompt_ids!=compact.num_rows:
        raise ValueError(f"Expected 140865 unique prompt keys, got rows={compact.num_rows}, unique={unique_prompt_ids}")
    target=out_dir/"horizon_prompts_compact.parquet"
    pq.write_table(compact,target,compression="zstd")
    compact_bytes=target.stat().st_size
    full=out_dir/"horizon_prompts.jsonl"
    full_bytes=full.stat().st_size if full.exists() else None
    savings=(1-compact_bytes/full_bytes)*100 if full_bytes else None
    report={"compact_path":target.name,"rows":compact.num_rows,"unique_prompt_ids":int(unique_prompt_ids),
      "columns":cols,"compression":"zstd Parquet","full_prefix_jsonl_bytes":full_bytes,
      "compact_parquet_bytes":compact_bytes,"compact_parquet_mib":round(compact_bytes/1024**2,3),
      "storage_reduction_percent":round(savings,5) if savings is not None else None,
      "reconstruction":"transcript_text[:prompt_end_char_offset]; Python Unicode codepoint offset, not UTF-8 byte offset",
      "original_full_prompt_file_preserved":True,"old_full_prefix_text_comparison":"not run by this builder; source file is marked compressed,dataless in current execution environment"}
    (out_dir/"prompt_storage_comparison.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    # Per split/experiment/condition distribution from the source trial table.
    counts=defaultdict(lambda: {"transcripts":set(),"groups":set(),"games":set(),"trials":0,"forced":0,"free":0,"first_free":0})
    for tid,exp,gid,horizon,cond,forced,first in zip(trials["transcript_id"].to_pylist(),trials["experiment_id"].to_pylist(),trials["game_id"].to_pylist(),trials["horizon"].to_pylist(),trials["information_condition"].to_pylist(),trials["is_forced_choice"].to_pylist(),trials["is_first_free_choice"].to_pylist()):
        sr=split_map[tid]; key=(sr["split"],exp,int(horizon),cond); x=counts[key]
        x["transcripts"].add(tid);x["groups"].add(sr["participant_group_id"]);x["games"].add((tid,gid));x["trials"]+=1
        x["forced"]+=int(forced);x["free"]+=int(not forced);x["first_free"]+=int(first)
    with (out_dir/"split_distribution.csv").open("w",encoding="utf-8",newline="") as f:
        fields=["split","experiment_id","horizon","information_condition","participant_groups","transcripts","games","trials","forced_choices","free_choices","first_free_choices"]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for key,x in sorted(counts.items()):
            split,exp,horizon,cond=key
            w.writerow(dict(split=split,experiment_id=exp,horizon=horizon,information_condition=cond,
              participant_groups=len(x["groups"]),transcripts=len(x["transcripts"]),games=len(x["games"]),trials=x["trials"],
              forced_choices=x["forced"],free_choices=x["free"],first_free_choices=x["first_free"]))
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=HERE);a=p.parse_args()
    print(json.dumps(build(a.out),ensure_ascii=False,indent=2))
if __name__=="__main__":main()
