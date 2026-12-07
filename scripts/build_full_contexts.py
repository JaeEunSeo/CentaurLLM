#!/usr/bin/env python3
"""Reconstruct inference contexts from compact metadata + local raw transcripts.

This creates a local, ignored CSV containing participant-level prompt text. Never
commit it. By default it includes first free choices only; --all-free-choices opts
into all free-choice trials (140,865 rows) and preserves each trial's history.
"""
import argparse,csv,json,re
from collections import defaultdict
from pathlib import Path
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]
HORIZON=ROOT/'artifacts/horizon_preprocessing'
GAME=re.compile(r'(?m)^Game\s+(\d+)\. There are\s+\d+ trials in this game\.')
def main():
    p=argparse.ArgumentParser();p.add_argument('--compact',type=Path,default=HORIZON/'horizon_prompts_compact.parquet');p.add_argument('--transcripts',type=Path,default=HORIZON/'wilson_raw_transcripts.jsonl')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--split',default=None);p.add_argument('--experiment',action='append',default=[])
    p.add_argument('--all-free-choices',action='store_true');p.add_argument('--exclusion-manifest',type=Path,default=None);p.add_argument('--exclude-duplicates',action='store_true')
    a=p.parse_args()
    for x in (a.compact,a.transcripts):
        if not x.exists():raise FileNotFoundError(f"Required local research input is missing: {x}")
    table=pq.ParquetFile(a.compact);records=[];needed=set()
    for batch in table.iter_batches(batch_size=8192):
        for r in batch.to_pylist():
            if not a.all_free_choices and not r.get('is_first_free_choice'):continue
            if a.split and r.get('split')!=a.split:continue
            if a.experiment and r.get('experiment_id') not in a.experiment:continue
            records.append(r);needed.add(str(r['transcript_id']))
    if not records:raise ValueError('No real compact rows matched; no output was created')
    excluded=set()
    if a.exclude_duplicates:
        path=a.exclusion_manifest or HORIZON/'context_exclusion_manifest.csv'
        if not path.exists():raise FileNotFoundError(f"Duplicate exclusion requested but manifest missing: {path}")
        with path.open(encoding='utf-8',newline='') as f:
            for row in csv.DictReader(f):
                val=next((row[k] for k in ('unique_prompt_id','prompt_id','context_id') if row.get(k)),None)
                flag=next((row[k].strip().lower() for k in ('exclude_from_downstream','exclude','is_duplicate_exclusion') if row.get(k) is not None),None)
                if val and flag in {'true','1','yes','exclude'}:excluded.add(val)
    texts={}
    with a.transcripts.open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():continue
            rec=json.loads(line);tid=f"{rec['study']}::{rec['experiment']}::{rec['participant']}"
            if tid in needed:texts[tid]=rec['text']
    missing=needed-set(texts)
    if missing:raise ValueError(f"Raw transcript JSONL lacks {len(missing)} requested transcript IDs; sample={sorted(missing)[:3]}")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    fields=['unique_prompt_id','experiment_id','participant_group_id','transcript_id','participant_id','game_id','trial_id','split','horizon','information_condition',
      'arm_a_original_label','arm_b_original_label','target_human_choice','target_observed_reward','reward_mean_difference','information_difference',
      'n_samples_a_before_choice','n_samples_b_before_choice','previous_choice','more_informative_arm','lower_observed_mean_arm',
      'is_psych101','is_psych101_test','is_exact_test_provenance_transcript','prompt_end_char_offset',
      'full_prefix_prompt','game_local_prompt','game_local_with_instructions_prompt','candidate_continuation_arm_a','candidate_continuation_arm_b']
    written=0
    with a.output.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in records:
            uid=str(r['unique_prompt_id'])
            if uid in excluded:continue
            text=texts[str(r['transcript_id'])];off=int(r['prompt_end_char_offset'])
            if not 0<=off<=len(text):raise ValueError(f"Prompt character offset outside transcript: {uid}")
            matches=list(GAME.finditer(text));current=next((m for m in matches if int(m.group(1))==int(r['game_id'])),None)
            first=next((m for m in matches if int(m.group(1))==1),None)
            if current is None or first is None or current.start()>off:raise ValueError(f"Could not locate current/first game heading before prompt offset: {uid}")
            full=text[:off]; local=text[current.start():off]; instruction=text[:first.start()]; instructed=instruction+local
            if not full.endswith('You press'):raise ValueError(f"Full prefix response boundary mismatch: {uid}")
            arm_a=str(r['arm_a_original_label']);arm_b=str(r['arm_b_original_label']);diff=r.get('reward_mean_difference')
            diff=float(diff) if diff not in (None,'') else None
            info=None
            if r.get('information_condition')=='Unequal Information':
                na=int(r['n_samples_a_before_choice']);nb=int(r['n_samples_b_before_choice'])
                if na!=nb:info=arm_a if na<nb else arm_b
            lower=None if diff in (None,0) else (arm_b if diff>0 else arm_a)
            w.writerow({'unique_prompt_id':uid,'experiment_id':r['experiment_id'],'participant_group_id':r['participant_group_id'],
              'transcript_id':r['transcript_id'],'participant_id':r['participant_id'],'game_id':r['game_id'],'trial_id':r['trial_id'],'split':r['split'],
              'horizon':r['horizon'],'information_condition':r['information_condition'],'arm_a_original_label':arm_a,'arm_b_original_label':arm_b,
              'target_human_choice':r['target_human_choice'],'target_observed_reward':r['target_observed_reward'],'reward_mean_difference':diff,
              'information_difference':r.get('information_difference'),'n_samples_a_before_choice':r.get('n_samples_a_before_choice'),
              'n_samples_b_before_choice':r.get('n_samples_b_before_choice'),'previous_choice':r.get('previous_choice'),'more_informative_arm':info,
              'lower_observed_mean_arm':lower,'is_psych101':r.get('is_psych101'),'is_psych101_test':r.get('is_psych101_test'),
              'is_exact_test_provenance_transcript':r.get('is_exact_test_provenance_transcript'),'prompt_end_char_offset':off,
              'full_prefix_prompt':full,'game_local_prompt':local,'game_local_with_instructions_prompt':instructed,
              'candidate_continuation_arm_a':f' <<{arm_a}>>','candidate_continuation_arm_b':f' <<{arm_b}>>'})
            written+=1
    if written==0:raise ValueError('All selected rows were excluded; no context rows were written')
    print(json.dumps({'rows_written':written,'free_choice_scope':'all' if a.all_free_choices else 'first free choice only',
      'split':a.split,'experiments':a.experiment,'duplicate_exclusion_applied':a.exclude_duplicates,'output':str(a.output),
      'warning':'Output contains human-subject prompt text; it is Git-ignored and must stay local to approved compute.'},indent=2))
if __name__=='__main__':main()
