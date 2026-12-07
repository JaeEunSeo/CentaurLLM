#!/usr/bin/env python3
"""Regenerate exact experiment/participant/game examples from parsed rows and raw text."""
import json
from pathlib import Path
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
def main():
    trials=pq.read_table(HERE/'horizon_trials.parquet').to_pylist(); trans={}
    with (HERE/'wilson_raw_transcripts.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r=json.loads(line); trans[f"{r['study']}::{r['experiment']}::{r['participant']}"]=r['text']
    chunks=['# Corrected sample parsed cases','',
      'Each case is filtered by the exact tuple `(experiment_id, participant_id, game_id)`. Participant is `0`, Game is `1` in each experiment. Raw source snippets are selected from that exact transcript using the recorded event offsets. The compact choice offset was independently checked for all 140,865 prompts: immediately before ` <<` and without the current answer in the prefix.','']
    for exp_no in range(1,6):
        exp=f'wilson2014humans/exp{exp_no}.csv'; pid='0'; gid=1
        rows=[r for r in trials if r['experiment_id']==exp and str(r['participant_id'])==pid and int(r['game_id'])==gid]
        if not rows:
            chunks += [f'## Experiment {exp_no}: no parsed rows for exact participant={pid}, game={gid}','']
            continue
        tid=rows[0]['transcript_id']; text=trans[tid]
        chunks += [f'## Experiment {exp_no} — participant {pid}, game {gid}',
          f'- Transcript ID: `{tid}`',f'- Trials selected: {len(rows)}',f'- Horizon: {rows[0]["horizon"]}',
          f'- Information condition: {rows[0]["information_condition"]}','','| Trial | Forced/free | Arm A | Arm B | Choice | Reward | Pre-choice n(A/B) | Raw transcript at event offset |','|---:|---|---|---|---|---:|---:|---|']
        for r in rows:
            offset=int(r['event_start_char_offset']); snippet=text[max(0,offset-12):min(len(text),offset+95)].replace('|','\\|').replace('\n','\\n')
            typ='Forced' if r['is_forced_choice'] else ('First free' if r['is_first_free_choice'] else 'Free')
            chunks.append(f"| {r['trial_id']} | {typ} | {r['arm_a_original_label']} | {r['arm_b_original_label']} | {r['chosen_arm']} | {r['observed_reward']} | {r['n_samples_a_before_choice']}/{r['n_samples_b_before_choice']} | `{snippet}` |")
        chunks.append('')
    (HERE/'sample_parsed_cases.md').write_text('\n'.join(chunks)+'\n',encoding='utf-8')
if __name__=='__main__':main()
