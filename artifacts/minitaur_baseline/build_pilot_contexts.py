#!/usr/bin/env python3
"""Add prompt variants to the existing seed-42 pilot without resampling or editing it."""
import argparse,csv,json,re
from pathlib import Path

HERE=Path(__file__).resolve().parent
HORIZON=HERE.parent/'horizon_preprocessing'
SOURCE=HERE/'pilot_contexts.csv'
TARGET=HERE/'pilot_contexts_v2.csv'

def build(source=SOURCE,target=TARGET):
    with source.open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
    if len(rows)!=400: raise ValueError(f"Expected existing 400-row pilot, got {len(rows)}")
    ids=[r['unique_prompt_id'] for r in rows]
    if len(set(ids))!=400: raise ValueError('Existing pilot IDs are not unique')
    out=[]
    for row in rows:
        full=row['full_prefix_prompt']; local=row['game_local_prompt']
        if not full.endswith(local): raise ValueError(f"Game-local context is not the exact current-game suffix: {row['unique_prompt_id']}")
        match=re.search(r'(?m)^Game\s+1\.',full)
        if not match: raise ValueError(f"Could not locate exact first-game heading in saved original prefix: {row['unique_prompt_id']}")
        instructions=full[:match.start()]
        instructed=instructions+local
        if not full.endswith('You press'):
            raise ValueError(f"Choice boundary error: {row['unique_prompt_id']}")
        if not row['target_human_choice'] in {row['arm_a_original_label'],row['arm_b_original_label']}:
            raise ValueError(f"Human choice is not one of the available arms: {row['unique_prompt_id']}")
        r=dict(row)
        r.update({'task_instructions_prefix':instructions,'game_local_with_instructions_prompt':instructed,
          'prompt_game_local_with_instructions_char_length':len(instructed),
          'prompt_variants':'full_prefix|game_local|game_local_with_instructions'})
        out.append(r)
    if [r['unique_prompt_id'] for r in out]!=ids: raise ValueError('Prompt ID order/content changed')
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    report={'source':str(source),'output':str(target),'rows':len(out),'unique_prompt_ids':len(set(ids)),
      'resampled':False,'seed_42_ids_preserved':True,'instruction_extraction':'exact saved transcript prefix ending immediately before the first Game 1 heading',
      'prompt_variant_checks':{'full_prefix':'saved raw-transcript prefix [0:choice offset]','game_local':'saved raw-transcript slice [current game start:choice offset]',
        'game_local_with_instructions':'saved raw-transcript prefix up to first Game 1 heading + current game slice'},
      'instruction_source':'the already materialized, previously validated exact original full-prefix text; raw source JSONL is currently dataless in this workspace',
      'current_choice_or_reward_in_prompt':False,'future_information_in_prompt':False,
      'arm_label_invalid_targets':0}
    (HERE/'pilot_contexts_v2_validation.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=SOURCE);p.add_argument('--output',type=Path,default=TARGET);a=p.parse_args();build(a.source,a.output)
if __name__=='__main__':main()
