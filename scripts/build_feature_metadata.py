#!/usr/bin/env python3
"""Join aligned activation metadata with prompt contexts and baseline outcomes.

No prompt text is copied to output. The output is still participant-level and
must remain in approved private storage.
"""
import argparse,csv,sys
from pathlib import Path

def read_csv(path):
    with Path(path).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--activation-metadata',required=True,type=Path)
    p.add_argument('--contexts',required=True,type=Path)
    p.add_argument('--baseline',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--variant',default='full_prefix')
    p.add_argument('--include-splits',default='Feature Discovery,Feature Validation')
    a=p.parse_args();allowed={x.strip() for x in a.include_splits.split(',') if x.strip()}
    if not allowed or not allowed.issubset({'Feature Discovery','Feature Validation'}):
        raise ValueError('Feature metadata may include Feature Discovery/Validation only; final/psych101 holdouts are forbidden')
    activation=read_csv(a.activation_metadata);contexts=read_csv(a.contexts);baseline=read_csv(a.baseline)
    c_index={}
    for r in contexts:
        uid=r['unique_prompt_id']
        if uid in c_index:raise ValueError(f'Duplicate context row: {uid}')
        c_index[uid]=r
    b_index={}
    for r in baseline:
        if r.get('prompt_variant')!=a.variant or r.get('inference_status','ok')!='ok':continue
        key=r['unique_prompt_id']
        if key in b_index:raise ValueError(f'Duplicate completed baseline row: {key}/{a.variant}')
        b_index[key]=r
    out=[];seen=set()
    fields=['unique_prompt_id','participant_group_id','split','experiment_id','horizon','information_condition',
      'reward_mean_difference','information_difference','side_difference','prompt_token_length','human_choice',
      'arm_a_original_label','arm_b_original_label','more_informative_arm','lower_observed_mean_arm',
      'more_informative_arm_choice_probability','lower_observed_mean_arm_choice_probability',
      'arm_a_branch_probability_restricted','arm_a_sequence_choice_probability','is_psych101','is_psych101_test']
    for m in activation:
        uid=m['unique_prompt_id']
        if m.get('split') not in allowed:continue
        if uid in seen:raise ValueError(f'Duplicate activation metadata row: {uid}')
        seen.add(uid)
        if uid not in c_index or uid not in b_index:raise ValueError(f'Missing aligned context or baseline result for {uid}')
        c=c_index[uid];b=b_index[uid]
        if c.get('split')!=m.get('split') or b.get('split')!=m.get('split'):
            raise ValueError(f'Split mismatch for {uid}; context={c.get("split")}, activation={m.get("split")}, baseline={b.get("split")}')
        if m.get('participant_group_id')!=c.get('participant_group_id'):
            raise ValueError(f'Participant group mismatch for {uid}')
        if str(c.get('is_psych101_test','')).lower() in {'true','1','yes'} or str(c.get('is_exact_test_provenance_transcript','')).lower() in {'true','1','yes'}:
            raise ValueError(f'Protected Psych-101 test provenance row in feature metadata: {uid}')
        row={k:'' for k in fields}
        row.update({'unique_prompt_id':uid,'participant_group_id':m.get('participant_group_id'),
          'split':m.get('split'),'experiment_id':m.get('experiment_id'),'horizon':m.get('horizon'),
          'information_condition':m.get('information_condition'),'reward_mean_difference':c.get('reward_mean_difference'),
          'information_difference':c.get('information_difference'),'side_difference':c.get('side_difference'),
          'prompt_token_length':b.get('prompt_token_length'),'human_choice':c.get('target_human_choice'),
          'arm_a_original_label':c.get('arm_a_original_label'),'arm_b_original_label':c.get('arm_b_original_label'),
          'more_informative_arm':c.get('more_informative_arm'),'lower_observed_mean_arm':c.get('lower_observed_mean_arm'),
          'more_informative_arm_choice_probability':b.get('more_informative_arm_branch_probability'),
          'lower_observed_mean_arm_choice_probability':b.get('lower_observed_mean_arm_branch_probability'),
          'arm_a_branch_probability_restricted':b.get('arm_a_branch_probability_restricted'),
          'arm_a_sequence_choice_probability':b.get('arm_a_sequence_choice_probability'),
          'is_psych101':c.get('is_psych101'),'is_psych101_test':c.get('is_psych101_test')})
        out.append(row)
    if not out:raise ValueError('No aligned discovery/validation rows; no output written')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(out)
    print(f'Wrote {len(out)} aligned participant-level metadata rows to {a.output}; keep this file private.')
if __name__=='__main__':main()
