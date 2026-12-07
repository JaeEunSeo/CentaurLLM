#!/usr/bin/env python3
"""Hash all reconstructed free-choice prefixes and validate compact offsets."""
from __future__ import annotations
import argparse, csv, hashlib, json
from collections import defaultdict
from pathlib import Path
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
RAW=HERE/"wilson_raw_transcripts.jsonl"
COMPACT=HERE/"horizon_prompts_compact.parquet"

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--out",type=Path,default=HERE); a=ap.parse_args()
    rows=pq.read_table(a.out/COMPACT.name).to_pylist()
    transcripts={}
    with (a.out/RAW.name).open(encoding="utf-8") as f:
        for line in f:
            r=json.loads(line); tid=f"{r['study']}::{r['experiment']}::{r['participant']}"
            if tid in transcripts: raise ValueError(f"duplicate transcript id {tid}")
            transcripts[tid]=r["text"]
    by_hash=defaultdict(list); checked=0; marker_errors=[]; prefix_info={}
    for r in rows:
        text=transcripts[r["transcript_id"]]; off=int(r["prompt_end_char_offset"])
        if off<0 or off>len(text): raise ValueError(f"invalid char offset: {r['unique_prompt_id']}")
        prefix=text[:off]
        # Wilson prompts use the answer location right before the model/human response.
        suffix=text[off:off+40]
        if not (prefix.endswith("You press") and suffix.startswith(" <<")):
            marker_errors.append((r["unique_prompt_id"],repr(prefix[-30:])+" | "+repr(suffix)))
        digest=hashlib.sha256(prefix.encode("utf-8")).hexdigest()
        by_hash[digest].append(r); prefix_info[r["unique_prompt_id"]]=(len(prefix),prefix[-40:])
        checked+=1
    groups=[]; excluded=[]
    for digest, members in sorted(by_hash.items()):
        if len(members)<2: continue
        splits=sorted({r["split"] for r in members})
        if len(splits)<2: continue
        group=f"sha256:{digest}"
        groups.append({"duplicate_context_group_id":group,"sha256":digest,"n_prompts":len(members),
                       "n_splits":len(splits),"splits":"|".join(splits),
                       "prompt_ids":"|".join(r["unique_prompt_id"] for r in members),
                       "participants":"|".join(f"{r['experiment_id']}|participant={r['participant_id']}|game={r['game_id']}|trial={r['trial_id']}" for r in members),
                       "human_choices":"|".join(str(r["target_human_choice"]) for r in members),
                       "human_rewards":"|".join(str(r["target_observed_reward"]) for r in members)})
        for r in members:
            excluded.append({"unique_prompt_id":r["unique_prompt_id"],"duplicate_context_group_id":group,
              "sha256":digest,"transcript_id":r["transcript_id"],"experiment_id":r["experiment_id"],
              "participant_id":r["participant_id"],"game_id":r["game_id"],"trial_id":r["trial_id"],
              "split":r["split"],"target_human_choice":r["target_human_choice"],
              "target_observed_reward":r["target_observed_reward"],"exclude_from_downstream":True,
              "reason":"exact same full-prefix context appears across participant-group splits"})
    with (a.out/"duplicate_context_groups.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(groups[0]) if groups else ["duplicate_context_group_id","sha256","n_prompts","n_splits","splits","prompt_ids","participants","human_choices","human_rewards"]);w.writeheader();w.writerows(groups)
    with (a.out/"context_exclusion_manifest.csv").open("w",newline="",encoding="utf-8") as f:
        fields=list(excluded[0]) if excluded else ["unique_prompt_id","duplicate_context_group_id","sha256","transcript_id","experiment_id","participant_id","game_id","trial_id","split","target_human_choice","target_observed_reward","exclude_from_downstream","reason"]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(excluded)
    result={"raw_transcripts":len(transcripts),"compact_prompts_checked":checked,"invalid_or_unexpected_marker_offsets":len(marker_errors),
      "cross_split_duplicate_groups":len(groups),"duplicate_prompt_rows":len(excluded),"hash":"SHA-256 of UTF-8 encoded transcript_text[:prompt_end_char_offset]",
      "prompt_marker_rule":"prompt ends with literal 'You press'; original transcript at the offset begins with ' <<'",
      "outputs":["duplicate_context_groups.csv","context_exclusion_manifest.csv"]}
    # Check the specifically reported pair directly (they should resolve to same hash/group).
    pair=[r for r in rows if r["experiment_id"].endswith("exp4.csv") and r["participant_id"]=="38" and r["game_id"]==1 and r["trial_id"]==5]
    pair+= [r for r in rows if r["experiment_id"].endswith("exp5.csv") and r["participant_id"]=="35" and r["game_id"]==1 and r["trial_id"]==5]
    if len(pair)==2:
        hashes=[hashlib.sha256(transcripts[r["transcript_id"]][:int(r["prompt_end_char_offset"])].encode("utf-8")).hexdigest() for r in pair]
        result["reported_exp4_exp5_example"]={"prompt_ids":[r["unique_prompt_id"] for r in pair],"splits":[r["split"] for r in pair],
          "same_context":hashes[0]==hashes[1],"human_choices":[r["target_human_choice"] for r in pair],"hashes":hashes}
    (a.out/"duplicate_context_validation.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    if marker_errors:
        (a.out/"prompt_offset_marker_errors.csv").write_text("unique_prompt_id,suffix\n"+"".join(f'{i},{s}\n' for i,s in marker_errors),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
